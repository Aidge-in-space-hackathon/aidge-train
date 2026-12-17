"""! @brief Boucle de fine-tuning bmshj2018 (factorisé ou hyperprior) depuis les poids CompressAI ou un checkpoint.

Banque de patchs uint8 pré-extraits sur le device, perte λ·255²·MSE + bpp (y et z pour l'hyperprior),
deux optimiseurs (transformées et densités ; quantiles), écrêtage de la norme des gradients, précision
mixte facultative, évaluation PSNR et MS-SSIM sur la validation du split (pas 0 = modèle de base),
contrôle de bout en bout du train binaire avant le checkpoint final, checkpoints atomiques et reprise.
Le contrat est dans docs/conception_finetuning.md (§ 6 et § 7) ; reprise, arrêt et codes de retour
dans docs/conception_entrainement.md (§ 2.3.1, 2.3.2 et 2.4).
"""
import copy
import dataclasses
import math
import os
import random
import re
import struct
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .. import config as paths
from .. import metrics
from ..codecs.base import HEADER, MAGIC, VERSION
from ..coding import factorized_decode
from ..images import convert, from_tensor, to_tensor
from ..nn import SCALE_BOUND, gaussian_likelihood, lower_bound
from ..splits import load_split, split_images, validate_split
from .adapt import (build_model, checkpoint_arch, coding_for, model_from_checkpoint, pretrained_model,
                    purge_caches, to_gray)
from .augment import (augment_batch, bank_size, batch_indices, describe, epoch_summary, legacy_augment,
                      step_generator, validate_augment)
from .config import ConfigError, FinetuneConfig, resolve_path
from .imaging import to_8bit

## Borne inférieure des probabilités avant -log2 (celle de CompressAI).
LIKELIHOOD_MIN = 1e-9
## Cible de la perte auxiliaire de CompressAI : logits des quantiles bas, médian et haut, t = log(2/1e-9 - 1).
AUX_TARGET = math.log(2 / 1e-9 - 1)
## Clés de l'historique du checkpoint.
HISTORY_KEYS = ("step", "loss", "bpp", "psnr", "aux", "eval_step", "eval_psnr", "eval_bpp", "eval_ms_ssim")
## Nouvelles tentatives de os.replace sous Windows (fichier ouvert en lecture) et délai entre deux, en secondes.
REPLACE_RETRIES, REPLACE_DELAY_S = 10, 0.5
## Champs de cfg qui doivent être identiques à ceux du checkpoint repris.
RESUME_KEYS = ("base", "quality", "mode", "lmbda", "init_from", "N", "M")
## Nombre d'images de validation évaluées quand le split a moins d'entrées de validation (échantillon réparti).
MAX_VAL_IMAGES = 24
## Plafond d'images de validation : une par entrée de validation du split jusqu'à ce nombre (borne le temps).
MAX_VAL_GROUPS = 64
## Mode d'un split valable en gris comme en RGB.
ALL_MODES = "tous"
## Côté maximal de l'image du contrôle de bout en bout (recadrage centré) : borne la durée du codage.
ROUNDTRIP_MAX_SIDE = 512


class RoundtripError(RuntimeError):
    """! @brief Le train binaire décodé ne redonne pas exactement les symboles ou l'image : le job échoue (code 1)."""


@dataclass
class TrainResult:
    """! @brief Résultat d'un appel à train()."""

    ## "done" (dernier pas atteint, ou checkpoint déjà complet) ou "cancelled" (should_stop vrai).
    status: str
    ## Dernier pas effectué, égal au pas du checkpoint sauvegardé.
    step: int
    ## Chemin du checkpoint.
    ckpt_path: Path
    ## Historique (clés HISTORY_KEYS).
    history: dict
    ## Dernière évaluation {"psnr", "ms_ssim", "bpp", "source"} (plus "bpp_reel" au dernier pas), ou None.
    final_eval: dict | None
    ## Résultat du contrôle de bout en bout (roundtrip_check()), ou None s'il n'a pas eu lieu.
    roundtrip: dict | None = None


def _say(*args) -> None:
    """! @brief print() immédiat (la sortie est redirigée vers train.log et lue pendant l'entraînement)."""
    print(*args, flush=True)


def seed_everything(seed: int) -> None:
    """! @brief Fixe la graine de random, numpy et torch (CUDA compris).

    @param seed  Graine.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(prefer: str = "auto") -> torch.device:
    """! @brief Choisit le device et applique les réglages de performance.

    Sur CUDA : cudnn.benchmark et TF32. Sur CPU : tous les cœurs sauf un (pour laisser l'interface réactive).
    @param prefer  @c "auto" (CUDA si disponible), @c "cpu" ou @c "cuda".
    @return Le device.
    @throws ConfigError si CUDA est demandé mais absent, ou si @p prefer est inconnu.
    """
    if prefer not in ("auto", "cpu", "cuda"):
        raise ConfigError(f"device : auto, cpu ou cuda attendu (reçu {prefer!r})")
    if prefer == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device : CUDA demandé mais aucun GPU CUDA n'est disponible")
    use_cuda = torch.cuda.is_available() and prefer != "cpu"
    if use_cuda:
        torch.backends.cudnn.benchmark = True          # cuDNN choisit l'algorithme de convolution le plus rapide
        torch.backends.cuda.matmul.allow_tf32 = True   # TF32 sur les GPU Ampere et plus récents
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if prefer == "auto":
        _say("ATTENTION : aucun GPU CUDA détecté, fine-tuning sur CPU (beaucoup plus lent).")
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    return torch.device("cpu")


# ---------------------------------------------------------------- perte et pas

def is_aux_param(name: str) -> bool:
    """! @brief Vrai pour un paramètre de l'optimiseur auxiliaire (quantiles des entropy bottlenecks)."""
    return name.endswith("quantiles")


def split_params(model) -> tuple:
    """! @brief Paramètres des deux optimiseurs.

    @param model  Modèle.
    @return Couple (paramètres principaux, quantiles).
    """
    main, aux = [], []
    for name, p in model.named_parameters():
        (aux if is_aux_param(name) else main).append(p)
    return main, aux


def forward_train(model, x: torch.Tensor, amp: bool = False) -> dict:
    """! @brief Passe avant d'entraînement de CompressAI : bruit uniforme U(-0,5 ; 0,5) sur y (et z).

    Avec @p amp, g_a, g_s, h_a et h_s s'exécutent en fp16 (autocast) ; latents, vraisemblances et perte
    restent en fp32.
    @param model  FactorizedPrior2018 ou ScaleHyperprior2018.
    @param x      Lot B x C x H x W dans [0, 1].
    @param amp    Précision mixte.
    @return Dictionnaire @c x_hat (fp32) et @c likelihoods (liste de tenseurs : y, puis z pour l'hyperprior).
    """
    dev = x.device.type

    def fp16():
        return torch.autocast(dev, dtype=torch.float16, enabled=amp)

    with fp16():
        y = model.g_a(x)
    y = y.float()
    y_t = y + torch.empty_like(y).uniform_(-0.5, 0.5)
    if hasattr(model, "h_a"):
        with fp16():
            z = model.h_a(torch.abs(y))
        z = z.float()
        z_t = z + torch.empty_like(z).uniform_(-0.5, 0.5)
        with fp16():
            scales = model.h_s(z_t)
        scales = lower_bound(scales.float(), SCALE_BOUND)
        likelihoods = [gaussian_likelihood(y_t, scales), model.entropy_bottleneck.likelihood(z_t)]
    else:
        likelihoods = [model.entropy_bottleneck.likelihood(y_t)]
    with fp16():
        x_hat = model.g_s(y_t)
    return {"x_hat": x_hat.float(), "likelihoods": likelihoods}


def rd_loss(out: dict, x: torch.Tensor, lmbda: float):
    """! @brief Perte débit-distorsion de CompressAI, λ·255²·MSE + bpp, sans synchronisation GPU.

    @param out    Sortie de forward_train().
    @param x      Lot d'entrée.
    @param lmbda  λ (convention CompressAI).
    @return Triplet de scalaires (perte, MSE, bpp).
    """
    n_pix = x.shape[0] * x.shape[2] * x.shape[3]
    bpp = sum((-torch.log2(lik.clamp(min=LIKELIHOOD_MIN))).sum() for lik in out["likelihoods"]) / n_pix
    mse = F.mse_loss(out["x_hat"], x)
    return lmbda * 255 ** 2 * mse + bpp, mse, bpp


def aux_loss(bottleneck) -> torch.Tensor:
    """! @brief Perte auxiliaire de CompressAI : Σ |logits(quantiles) - [-t, 0, t]|.

    Les paramètres de la densité sont détachés : seule la position des quantiles est apprise.
    @param bottleneck  aidge_in_space.nn.EntropyBottleneck.
    @return Scalaire.
    """
    v = bottleneck.quantiles                              # C x 1 x 3
    for i in range(len(bottleneck._matrices)):
        v = torch.matmul(F.softplus(bottleneck._matrices[i].detach()), v) + bottleneck._biases[i].detach()
        if i < len(bottleneck._factors):
            v = v + torch.tanh(bottleneck._factors[i].detach()) * torch.tanh(v)
    target = torch.tensor([-AUX_TARGET, 0.0, AUX_TARGET], device=v.device)
    return (v - target).abs().sum()


# ---------------------------------------------------------------- évaluation et contrôle de bout en bout

def _pad(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """! @brief Complète une image 1 x C x H x W par réplication à un multiple de @p multiple."""
    H, W = x.shape[-2:]
    Hp, Wp = math.ceil(H / multiple) * multiple, math.ceil(W / multiple) * multiple
    return F.pad(x, (0, Wp - W, 0, Hp - H), mode="replicate")


@torch.no_grad()
def evaluate(model, base: str, images: list, device, mode: str, real: bool = False) -> dict:
    """! @brief PSNR, MS-SSIM et débit moyens avec vraie quantification (arrondi autour des médianes).

    Le cache des tables de codage du modèle est purgé d'abord. Le débit estimé vient de l'entropie du
    modèle ; avec @p real, le flux est aussi codé pour de bon (codeur arithmétique, sur une copie CPU,
    en-tête du codec compris). L'image reconstruite est écrêtée et ré-arrondie sur 8 bits.
    @param model   Modèle (laissé en mode évaluation).
    @param base    @c "factorized" ou @c "hyperprior".
    @param images  Images uint8 (H x W en gris, H x W x 3 en RGB).
    @param device  Device du modèle.
    @param mode    @c "gris" ou @c "rgb".
    @param real    True pour mesurer aussi le débit réel.
    @return Dictionnaire @c psnr, @c ms_ssim (None si toutes les images sont trop petites), @c bpp et,
            avec @p real, @c bpp_reel.
    """
    model.eval()
    purge_caches(model)
    coding = coding_for(base)
    psnrs, ssims, bpps = [], [], []
    for img in images:
        x = to_tensor(img)
        H, W = x.shape[-2:]
        y = model.g_a(_pad(x, model.pad_multiple).to(device))
        enc = coding.encode(model, y, False)
        rec = from_tensor(model.g_s(enc["y_hat"])[..., :H, :W].float().cpu(), mode)
        psnrs.append(min(metrics.psnr(img, rec), 100.0))
        ssims.append(metrics.ms_ssim(img, rec))
        bpps.append(enc["est_bits"] / (H * W))
    valid = [s for s in ssims if not math.isnan(s)]
    out = {"psnr": float(np.mean(psnrs)), "ms_ssim": float(np.mean(valid)) if valid else None,
           "bpp": float(np.mean(bpps))}
    if real:
        cpu = copy.deepcopy(model).cpu().eval()
        purge_caches(cpu)
        rates = []
        for img in images:
            x = to_tensor(img)
            H, W = x.shape[-2:]
            enc = coding.encode(cpu, cpu.g_a(_pad(x, cpu.pad_multiple)), True)
            rates.append(8 * (struct.calcsize(HEADER) + len(enc["data"])) / (H * W))
        out["bpp_reel"] = float(np.mean(rates))
    return out


def center_crop(image: np.ndarray, max_side: int) -> np.ndarray:
    """! @brief Recadrage centré à @p max_side de côté au plus (un coin d'image est souvent uniforme).

    @param image     Image H x W ou H x W x C.
    @param max_side  Côté maximal.
    @return Vue recadrée de @p image (inchangée si elle tient déjà dans @p max_side).
    """
    H, W = image.shape[:2]
    h, w = min(H, max_side), min(W, max_side)
    top, left = (H - h) // 2, (W - w) // 2
    return image[top:top + h, left:left + w]


def _compare_symbols(ref: torch.Tensor, dec: torch.Tensor, what: str) -> None:
    """! @brief Vérifie que les symboles décodés @p dec sont exactement ceux de l'encodeur @p ref.

    @param ref   Symboles de l'encodeur.
    @param dec   Symboles relus dans le train binaire.
    @param what  Nom du latent dans le message (@c "y" ou @c "z").
    @throws RoundtripError si la forme ou un symbole diffère.
    """
    if dec.shape != ref.shape:
        raise RoundtripError(f"contrôle de bout en bout : symboles de {what} décodés de forme {tuple(dec.shape)} "
                             f"au lieu de {tuple(ref.shape)}")
    if not torch.equal(dec, ref):
        raise RoundtripError(f"contrôle de bout en bout : {int((dec != ref).sum())} symbole(s) de {what} décodé(s) "
                             f"sur {ref.numel()} différent(s) de ceux de l'encodeur")


@torch.no_grad()
def roundtrip_check(model, base: str, image: np.ndarray, max_side: int = ROUNDTRIP_MAX_SIDE) -> dict:
    """! @brief Contrôle de bout en bout du train binaire (docs/conception_finetuning.md, § 2, décision 2).

    Sur CPU : codage arithmétique réel de l'image avec le modèle (tables recalculées), train binaire complet
    (en-tête du codec compris), puis décodage de ce seul train binaire par un modèle reconstruit depuis le
    @c state_dict (ce que le sol relira dans le checkpoint). Les symboles décodés de y doivent être exactement
    round(y - médiane) (médiane nulle pour l'hyperprior) ; pour l'hyperprior, ceux de z aussi, exactement
    round(z - médiane) ; et l'image décodée doit être exactement g_s(ŷ) du modèle encodeur.
    @param model     Modèle (non modifié : le contrôle travaille sur des copies CPU).
    @param base      @c "factorized" ou @c "hyperprior".
    @param image     Image uint8 de validation (recadrage centré à @p max_side de côté au plus).
    @param max_side  Côté maximal de l'image codée.
    @return Dictionnaire @c bits, @c bpp, @c symboles (y et z), @c symboles_z, @c echappements.
    @throws RoundtripError si le codage ou le décodage échoue, ou si un symbole ou un pixel diffère.
    """
    enc_model = copy.deepcopy(model).cpu().eval()
    purge_caches(enc_model)
    dec_model = build_model(base, enc_model.N, enc_model.M, enc_model.in_ch)
    dec_model.load_state_dict(enc_model.state_dict())
    dec_model.eval()
    coding = coding_for(base)
    x = to_tensor(center_crop(image, max_side))
    H, W = x.shape[-2:]
    hyper = base == "hyperprior"
    try:
        y = enc_model.g_a(_pad(x, enc_model.pad_multiple))
        enc = coding.encode(enc_model, y, True)
        stream = struct.pack(HEADER, MAGIC, VERSION, H, W, enc_model.in_ch) + enc["data"]
        hs = struct.calcsize(HEADER)
        magic, version, H2, W2, C2 = struct.unpack(HEADER, stream[:hs])
        if magic != MAGIC or version != VERSION or C2 != dec_model.in_ch:
            raise RoundtripError("en-tête du train binaire illisible")
        m, d = dec_model.pad_multiple, dec_model.downsampling
        shape = (1, dec_model.M, math.ceil(H2 / m) * m // d, math.ceil(W2 / m) * m // d)
        payload = stream[hs:]
        y_dec = coding.decode(dec_model, payload, shape)
        if hyper:
            sym_ref, sym_dec = torch.round(y), torch.round(y_dec)
            z = enc_model.h_a(torch.abs(y))
            med_ref = enc_model.entropy_bottleneck.medians().view(1, -1, 1, 1)
            med_dec = dec_model.entropy_bottleneck.medians().view(1, -1, 1, 1)
            n_z = struct.unpack(">I", payload[:4])[0]
            z_shape = (1, dec_model.N, shape[2] // 4, shape[3] // 4)
            z_dec = factorized_decode(dec_model.entropy_bottleneck, coding.tables(dec_model),
                                      payload[4:4 + n_z], z_shape)
            zsym_ref, zsym_dec = torch.round(z - med_ref), torch.round(z_dec - med_dec)
        else:
            med_ref = enc_model.entropy_bottleneck.medians().view(1, -1, 1, 1)
            med_dec = dec_model.entropy_bottleneck.medians().view(1, -1, 1, 1)
            sym_ref, sym_dec = torch.round(y - med_ref), torch.round(y_dec - med_dec)
        x_ref = enc_model.g_s(enc["y_hat"])[..., :H, :W]
        x_dec = dec_model.g_s(y_dec)[..., :H2, :W2]
    except RoundtripError:
        raise
    except Exception as e:
        raise RoundtripError(f"contrôle de bout en bout : codage ou décodage impossible ({e})") from e
    n_z = 0
    if hyper:
        _compare_symbols(zsym_ref, zsym_dec, "z")
        n_z = int(zsym_ref.numel())
    _compare_symbols(sym_ref, sym_dec, "y")
    if x_dec.shape != x_ref.shape or not torch.equal(x_dec, x_ref):
        gap = (x_dec - x_ref).abs().max().item() if x_dec.shape == x_ref.shape else float("nan")
        raise RoundtripError(f"contrôle de bout en bout : image décodée différente de g_s(ŷ) (écart max {gap:.3g})")
    bits = 8 * len(stream)
    return {"bits": bits, "bpp": bits / (H * W), "symboles": int(sym_ref.numel()) + n_z, "symboles_z": n_z,
            "echappements": int(enc["n_esc"])}


# ---------------------------------------------------------------- données

def _warn_16bit(n: int) -> None:
    """! @brief Avertit que @p n images à plus de 8 bits ont été mises à l'échelle (rien si @p n est nul)."""
    if n:
        _say(f"ATTENTION : {n} image(s) 16 bits ramenée(s) à 8 bits par mise à l'échelle linéaire "
             f"([0, max] vers [0, 255]).")


def _fits_in_crop(path, crop: int) -> bool:
    """! @brief Vrai si une image tient dans un patch (ses deux côtés <= @p crop), lu dans l'en-tête seulement.

    Une image illisible compte comme une tuile : elle sera écartée, avec un avertissement, à l'extraction.
    """
    try:
        with Image.open(path) as img:
            w, h = img.size
    except Exception:
        return True
    return w <= crop and h <= crop


def all_tiles(paths_: list, crop: int) -> bool:
    """! @brief Vrai si toutes les images tiennent dans un patch (tuiles, par exemple 64 x 64 avec un crop de 64).

    Lecture des en-têtes seulement, arrêtée à la première grande image.
    @param paths_  Chemins des images.
    @param crop    Côté des patchs.
    @return True si chaque image a ses deux côtés <= @p crop.
    """
    return all(_fits_in_crop(p, crop) for p in paths_)


def build_patch_bank(paths_: list, n_patches: int, crop: int, in_ch: int, device, seed=None,
                     stats: dict | None = None, keep_all_tiles: bool = True, quiet: bool = False) -> torch.Tensor:
    """! @brief Extrait une fois pour toutes des patchs uint8 (avec le sous-échantillonnage de l'article).

    Par image, réduite d'abord si elle est assez grande (crop / min(w, h) <= 0,75) : un facteur d'échelle
    aléatoire entre max(crop / min(w, h), 0,3) et 0,75 ; une image dont un côté est inférieur à @p crop est
    agrandie à @p crop ; entre les deux, elle est gardée telle quelle. Puis plusieurs recadrages aléatoires
    (n_patches / nombre d'images chacune). Une tuile (deux côtés <= @p crop) ne donne qu'un patch : tous ses
    recadrages seraient identiques. Si le jeu compte plus d'images que de patchs, @p n_patches chemins sont
    tirés au hasard avant tout décodage, sauf si ce sont toutes des tuiles et que @p keep_all_tiles est vrai :
    chaque tuile est alors gardée (aucune perdue, la banque dépasse @p n_patches) tant que la banque tient
    dans config.MAX_BANK_BYTES. Sinon la banque ne dépasse jamais @p n_patches patchs. Avec @p seed, tous les
    tirages (chemins, facteurs, recadrages) viennent d'un générateur propre à graine fixe : la banque ne dépend
    pas de l'état global de random, et une reprise retrouve la même. Les images à plus de 8 bits sont mises à
    l'échelle (to_8bit).
    @param paths_           Chemins des images.
    @param n_patches        Nombre de patchs visé (borne haute de la banque, sauf tuiles gardées).
    @param crop             Côté des patchs.
    @param in_ch            1 (gris) ou 3 (RGB).
    @param device           Device de la banque.
    @param seed             Graine de tous les tirages (défaut : générateur global de random).
    @param stats            Si fourni, reçoit le nombre d'images converties dans @c stats["converted"] (et
                            l'avertissement 16 bits est laissé à l'appelant ; sinon il est écrit ici), et dans
                            @c stats["tiles"] si toutes les images extraites étaient des tuiles.
    @param keep_all_tiles   Garde toutes les tuiles même au-delà de @p n_patches (faux pour un aperçu).
    @param quiet            N'écrit pas la ligne de bilan (aperçu de l'interface).
    @return Tenseur uint8 (n, C, crop, crop) sur @p device.
    @throws ConfigError si aucune image n'est fournie ou lisible.
    """
    from .config import MAX_BANK_BYTES
    if not paths_:
        raise ConfigError("aucune image d'entraînement")
    rng = random.Random(seed) if seed is not None else random
    if len(paths_) > n_patches:
        if (keep_all_tiles and len(paths_) * in_ch * crop * crop <= MAX_BANK_BYTES
                and all_tiles(paths_, crop)):
            n_patches = len(paths_)                    # une tuile par image : aucune n'est perdue
            if not quiet:
                _say(f"{len(paths_)} tuiles de {crop} px au plus : toutes gardées dans la banque (une par image).")
        else:
            paths_ = rng.sample(list(paths_), n_patches)
    base, extra = divmod(n_patches, len(paths_))     # répartition exacte : n_patches au total, jamais plus
    converted = readable = n_tiles = 0
    patches, t0 = [], time.time()
    for i, p in enumerate(paths_):
        try:
            img, was16 = to_8bit(Image.open(p))
            img = img.convert("L" if in_ch == 1 else "RGB")
            img.load()
            converted += was16
        except Exception as e:
            _say(f"ATTENTION : image illisible ignorée ({Path(p).name}) : {e}")
            continue
        w, h = img.size
        f_min = crop / min(w, h)
        if f_min <= 0.75:                       # un facteur aléatoire par image, puis plusieurs recadrages
            f = rng.uniform(max(f_min, 0.3), 0.75)
            img = img.resize((max(crop, round(w * f)), max(crop, round(h * f))), Image.BICUBIC)
        elif f_min > 1:
            img = img.resize((max(w, crop), max(h, crop)), Image.BICUBIC)
        arr = np.asarray(img)
        arr = arr[None] if arr.ndim == 2 else arr.transpose(2, 0, 1)
        H, W = arr.shape[1:]
        count = base + (i < extra)
        readable += 1
        if H == crop and W == crop:                  # tuile : tous ses recadrages sont identiques, un seul patch
            count = min(count, 1)
            n_tiles += 1
        for _ in range(count):
            y0, x0 = rng.randint(0, H - crop), rng.randint(0, W - crop)
            patches.append(arr[:, y0:y0 + crop, x0:x0 + crop].copy())
    if not patches:
        raise ConfigError("aucune image d'entraînement lisible")
    if stats is not None:
        stats["converted"] = stats.get("converted", 0) + converted
        stats["tiles"] = n_tiles == readable          # toutes les images extraites étaient des tuiles
    else:
        _warn_16bit(converted)
    bank = torch.from_numpy(np.stack(patches)).to(device)
    if not quiet:
        _say(f"{len(bank)} patchs {tuple(bank.shape[1:])} en {time.time() - t0:.0f} s, "
             f"{bank.numel() / 2 ** 20:.0f} Mo sur {bank.device}")
    return bank


def sample_batch(bank: torch.Tensor, step: int, batch_size: int, factor: int, seed: int) -> tuple:
    """! @brief Lot d'un pas, tiré sans remise époque par époque, converti en [0, 1], sans augmentation.

    Une époque compte len(bank) x @p factor exemples (augment.batch_indices) ; l'ordre ne dépend que de
    (@p seed, époque) : une reprise rejoue les mêmes lots. Les retournements et autres transformations sont
    faits ensuite par augment.augment_batch (lots d'entraînement seulement).
    @param bank        Banque uint8 de build_patch_bank().
    @param step        Numéro du pas (à partir de 1).
    @param batch_size  Taille du lot.
    @param factor      Facteur d'époque (augment["factor"]).
    @param seed        Graine de la configuration.
    @return Couple (tenseur float sur le device de la banque, numéro d'époque à partir de 1).
    """
    idx, epoch = batch_indices(step, batch_size, len(bank), factor, seed)
    x = bank[torch.from_numpy(idx).to(bank.device)].float().div_(255)
    return x, epoch


def spread_sample(groups: list, n: int) -> list:
    """! @brief Échantillon de @p n éléments réparti régulièrement entre des groupes, puis dans chaque groupe.

    Si @p n est au moins égal au nombre de groupes, chaque groupe donne au moins un élément ; les quotas sont
    ensuite équilibrés (au plus la taille de chaque groupe), et les éléments d'un groupe sont pris à intervalles
    réguliers (jamais simplement les premiers). Sinon, @p n groupes régulièrement espacés donnent chacun leur
    élément du milieu. Déterministe.
    @param groups  Listes d'éléments (ordre conservé dans le résultat).
    @param n       Taille visée.
    @return Liste d'au plus @p n éléments.
    """
    groups = [g for g in groups if g]
    total = sum(len(g) for g in groups)
    if n >= total:
        return [x for g in groups for x in g]
    G = len(groups)
    if n <= G:
        return [groups[i * G // n][len(groups[i * G // n]) // 2] for i in range(n)]
    quota = [0] * G
    left = n
    while left:
        room = [i for i in range(G) if quota[i] < len(groups[i])]
        share = max(1, left // len(room))
        for i in room:
            if not left:
                break
            add = min(share, len(groups[i]) - quota[i], left)
            quota[i] += add
            left -= add
    out = []
    for g, k in zip(groups, quota):
        out.extend(g[int((j + 0.5) * len(g) / k)] for j in range(k))
    return out


def _val_groups(split, val_paths: list) -> list:
    """! @brief Images de validation regroupées par entrée du split (une source par dossier), dans l'ordre du split.

    @param split      Split.
    @param val_paths  Images de validation (split_images).
    @return Liste de listes triées ; une image hors de toute entrée forme un groupe avec son dossier parent.
    """
    root = Path(paths.TRAIN_DIR)
    entries = {PurePosixPath(f).parts: i for i, f in enumerate(split.folders("val"))}
    groups = {}
    for p in val_paths:
        try:
            rel = Path(p).relative_to(root).parts
        except ValueError:
            rel = ()
        key = next((entries[rel[:k]] for k in range(len(rel), 0, -1) if rel[:k] in entries), None)
        groups.setdefault(("e", key) if key is not None else ("d", str(Path(p).parent)), []).append(p)
    order = sorted(groups, key=lambda k: (k[0] != "e", k[1]))
    return [sorted(groups[k]) for k in order]


def _pick_data(cfg: FinetuneConfig) -> tuple:
    """! @brief Images d'entraînement et de validation du split de la configuration (§ 9).

    Un split de mode @c "tous" sert en gris comme en RGB : il est lu dans le mode de la configuration (en RGB,
    les images grises sont écartées comme pour un split RGB). Un split qui fixe un côté maximal de crop
    (@c crop non nul, par exemple 64 pour des tuiles) refuse un crop plus grand. La validation est un
    échantillon réparti (spread_sample) : au moins une image par entrée de validation du split, MAX_VAL_IMAGES
    au moins, MAX_VAL_GROUPS au plus.
    @param cfg  Configuration (@c split, @c mode et @c crop).
    @return Triplet (split, chemins d'entraînement, chemins de validation échantillonnés).
    @throws ConfigError si le split manque, est invalide, d'un autre mode, si le crop dépasse celui du split,
            ou si un ensemble est vide.
    """
    if not cfg.split:
        raise ConfigError("split : fichier de split obligatoire (splits/<nom>.json)")
    split = validate_split(load_split(resolve_path(cfg.split)))
    if split.mode not in (cfg.mode, ALL_MODES):
        raise ConfigError(f"split « {split.name} » en mode {split.mode}, fine-tuning en mode {cfg.mode}")
    max_crop = int(getattr(split, "crop", 0) or 0)
    if max_crop and cfg.crop > max_crop:
        raise ConfigError(f"crop : {cfg.crop} px demandés, mais le split « {split.name} » limite les patchs à "
                          f"{max_crop} px (ses images sont des tuiles de cette taille) ; choisissez crop = {max_crop}")
    as_mode = dataclasses.replace(split, mode=cfg.mode) if split.mode == ALL_MODES else split
    train_paths = split_images(as_mode, "train", warn=_say)
    val_paths = split_images(as_mode, "val", warn=_say)
    if not train_paths:
        raise ConfigError(f"split « {split.name} » : aucune image d'entraînement")
    if not val_paths:
        raise ConfigError(f"split « {split.name} » : aucune image de validation")
    groups = _val_groups(split, val_paths)
    n_val = min(max(MAX_VAL_IMAGES, len(groups)), MAX_VAL_GROUPS)
    return split, train_paths, spread_sample(groups, n_val)


# ---------------------------------------------------------------- modèles et checkpoints

def initial_model(cfg: FinetuneConfig) -> tuple:
    """! @brief Modèle de départ d'un fine-tuning (§ 6.1).

    Sans @c init_from : architecture (base, N, M), poids CompressAI de la qualité, puis to_gray en mode gris.
    Avec : modèle du checkpoint du dépôt (architecture lue dans son @c cfg et son @c pruned), passé en gris
    s'il est RGB et que le mode est gris.
    @param cfg  Configuration.
    @return Triplet (modèle sur CPU, clé @c parent, clé @c pruned).
    @throws ConfigError si @c init_from est absent, n'est pas un fine-tuning, ou n'a pas la base, les
            canaux N et M, ou un mode compatibles.
    """
    if not cfg.init_from:
        rgb, weights = pretrained_model(cfg.base, cfg.quality)
        model = to_gray(rgb) if cfg.mode == "gris" else rgb
        return model, {"kind": "compressai", "ref": weights, "quality": cfg.quality}, None
    path = resolve_path(cfg.init_from)
    if not path.is_file():
        raise ConfigError(f"init_from : checkpoint introuvable : {path}")
    ck = load_checkpoint(path)
    base, in_ch, N, M = checkpoint_arch(ck)
    if base != cfg.base:
        raise ConfigError(f"init_from : checkpoint de base {base}, fine-tuning de base {cfg.base}")
    if (N, M) != (cfg.N, cfg.M):
        raise ConfigError(f"init_from : checkpoint N={N}, M={M}, configuration N={cfg.N}, M={cfg.M} "
                          f"(qualité {cfg.quality})")
    if in_ch < cfg.in_ch:
        raise ConfigError("init_from : un checkpoint gris ne peut pas initialiser un fine-tuning RGB")
    model = model_from_checkpoint(ck)
    if in_ch == 3 and cfg.in_ch == 1:
        model = to_gray(model)
    pruned = ck.get("pruned") if isinstance(ck.get("pruned"), dict) else None
    parent = {"kind": "checkpoint", "ref": path.name, "quality": int(ck["cfg"].get("quality", cfg.quality))}
    return model, parent, pruned


def checkpoint_path(cfg: FinetuneConfig, job_id=None, ckpt_dir=None) -> Path:
    """! @brief Chemin du checkpoint d'une configuration (motif reconnu par le banc d'essai).

    @param cfg       Configuration.
    @param job_id    Numéro du job (suffixe @c _ft{N}), ou None (suffixe @c _ft seul).
    @param ckpt_dir  Dossier (défaut config.CKPT_DIR, lu à l'appel).
    @return Chemin @c bmshj2018-{base}_c{in_ch}_N{N}_M{M}_q{q}_lambda{λ}_ft[{job}].pt.
    """
    ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else paths.CKPT_DIR
    suffix = "_ft" if job_id is None else f"_ft{job_id}"
    return ckpt_dir / (f"bmshj2018-{cfg.base}_c{cfg.in_ch}_N{cfg.N}_M{cfg.M}_q{cfg.quality}"
                       f"_lambda{cfg.effective_lmbda:g}{suffix}.pt")


def save_checkpoint(path: Path, model, optimizer, aux_optimizer, cfg: FinetuneConfig, history: dict, step: int,
                    run_info: dict, parent: dict | None = None, pruned: dict | None = None,
                    roundtrip: dict | None = None) -> Path:
    """! @brief Écrit un checkpoint de façon atomique (fichier temporaire puis os.replace).

    Le contenu est relisible avec torch.load(weights_only=True). Sous Windows, os.replace est
    retenté si le fichier est ouvert en lecture (le banc d'essai). Les caches de codage du modèle
    sont purgés d'abord.
    @param path           Fichier cible.
    @param model          Modèle.
    @param optimizer      Optimiseur principal.
    @param aux_optimizer  Optimiseur des quantiles.
    @param cfg            Configuration.
    @param history        Historique (clés HISTORY_KEYS).
    @param step           Pas atteint.
    @param run_info       Clé @c run (sans @c date, ajoutée ici).
    @param parent         Clé @c parent (@c kind, @c ref, @c quality).
    @param pruned         Clé @c pruned (@c N, @c M, @c kept, @c from), ou None.
    @param roundtrip      Résultat d'un roundtrip_check() réussi : écrit la clé @c roundtrip
                          (@c ok, @c bpp, @c symbols), que seul le checkpoint final vérifié porte et que le
                          banc d'essai exige ; None (checkpoint périodique) : pas de clé.
    @return @p path.
    @throws PermissionError si le remplacement échoue après toutes les tentatives.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    purge_caches(model)
    run = {"job_id": run_info.get("job_id"), "name": str(run_info.get("name", "")),
           "author": str(run_info.get("author", "")), "commit": str(run_info.get("commit", "")),
           "date": datetime.now().isoformat(timespec="seconds")}
    data = {"state_dict": model.state_dict(), "cfg": cfg.to_cfg_dict(),
            "history": {k: list(v) for k, v in history.items()}, "step": int(step),
            "optimizer": optimizer.state_dict(), "aux_optimizer": aux_optimizer.state_dict(), "run": run,
            "parent": parent, "pruned": pruned}
    if roundtrip is not None:
        data["roundtrip"] = {"ok": True, "bpp": float(roundtrip["bpp"]), "symbols": int(roundtrip["symboles"])}
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        torch.save(data, tmp)
        for attempt in range(REPLACE_RETRIES + 1):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == REPLACE_RETRIES:
                    raise
                time.sleep(REPLACE_DELAY_S)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    """! @brief Lit un checkpoint avec torch.load(weights_only=True).

    @param path          Fichier.
    @param map_location  Device de destination des tenseurs.
    @return Le dictionnaire du checkpoint.
    @throws FileNotFoundError si le fichier est absent.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"checkpoint introuvable : {path}")
    return torch.load(path, map_location=map_location, weights_only=True)


def checkpoint_augment(path) -> dict | None:
    """! @brief Augmentation avec laquelle un checkpoint existant a été entraîné, pour reprendre sans la changer.

    @param path  Checkpoint (absent : None).
    @return Le réglage @c cfg["augment"] du checkpoint, normalisé ; augment.legacy_augment() (miroirs seulement)
            pour un checkpoint écrit avant l'augmentation ; None si le fichier n'existe pas.
    @throws ConfigError si le réglage du checkpoint est invalide.
    """
    if not Path(path).exists():
        return None
    cfg = load_checkpoint(path).get("cfg") or {}
    return validate_augment(cfg["augment"]) if "augment" in cfg else legacy_augment()


def _read_ref(gitdir: Path, ref: str) -> str:
    """! @brief Empreinte d'une référence Git (fichier de la référence, puis packed-refs), ou chaîne vide.

    @param gitdir  Dossier Git (celui d'un worktree : son @c commondir est aussi consulté).
    @param ref     Référence, par exemple @c refs/heads/main.
    @return Empreinte lue, ou chaîne vide si la référence est introuvable.
    """
    dirs = [gitdir]
    common = gitdir / "commondir"
    if common.is_file():
        dirs.append((gitdir / common.read_text().strip()).resolve())
    for d in dirs:
        f = d / ref
        if f.is_file():
            return f.read_text().strip()
    for d in dirs:
        packed = d / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    return ""


def git_commit() -> str:
    """! @brief Empreinte (12 caractères) du commit courant, lue sans sous-processus.

    Gère le dossier @c .git, le fichier @c .git d'un worktree, HEAD détaché et packed-refs.
    @return 12 caractères hexadécimaux, ou chaîne vide en cas d'échec (l'image Docker n'a pas git).
    """
    try:
        git = paths.ROOT / ".git"
        if git.is_file():
            text = git.read_text().strip()
            if not text.startswith("gitdir:"):
                return ""
            git = (paths.ROOT / text[len("gitdir:"):].strip()).resolve()
        head = (git / "HEAD").read_text().strip()
        sha = _read_ref(git, head[5:].strip()) if head.startswith("ref:") else head
        return sha[:12] if re.fullmatch(r"[0-9a-f]{40,64}", sha) else ""
    except Exception:
        return ""


def _warn_callback(step: int, exc: Exception) -> None:
    """! @brief Avertit qu'un rappel de métriques a échoué (l'entraînement continue)."""
    _say(f"ATTENTION : métriques non transmises au pas {step} : {exc}")


def _check_resume(ck: dict, cfg: FinetuneConfig, run_info: dict, ckpt_path: Path) -> None:
    """! @brief Refuse de reprendre un checkpoint qui n'est pas celui de ce run.

    @param ck         Checkpoint existant (load_checkpoint()).
    @param cfg        Configuration demandée.
    @param run_info   Clé @c run attendue (@c job_id et @c name sont comparés).
    @param ckpt_path  Chemin du checkpoint, cité dans le message d'erreur.
    @throws ConfigError si la clé @c run manque, si le job ou le nom diffère, ou si un champ de RESUME_KEYS diffère.
    """
    hint = f" Déplacez ou supprimez le fichier pour repartir des poids de départ : {ckpt_path}"
    run = ck.get("run")
    if not isinstance(run, dict):
        raise ConfigError(f"checkpoint existant sans clé « run » : reprise refusée.{hint}")
    if run.get("job_id") != run_info["job_id"] or run.get("name") != run_info["name"]:
        raise ConfigError(f"checkpoint existant d'un autre run (job {run.get('job_id')}, « {run.get('name')} ») : "
                          f"reprise refusée.{hint}")
    old, new = ck.get("cfg", {}), cfg.to_cfg_dict()
    for k in RESUME_KEYS:
        same = k in old and (float(old[k]) == float(new[k]) if k == "lmbda" else old[k] == new[k])
        if not same:
            raise ConfigError(f"checkpoint existant incompatible ({k} : {old.get(k)!r} contre {new[k]!r}) : "
                              f"reprise refusée.{hint}")


def _gpu_mem_mb(device) -> float | None:
    """! @brief Pic de mémoire GPU allouée depuis le début, en Mio (None hors CUDA)."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2 ** 20


def _eval_line(ev: dict, source: str) -> str:
    """! @brief Ligne de journal d'une évaluation."""
    ms = "" if ev["ms_ssim"] is None else f", MS-SSIM {ev['ms_ssim']:.4f}"
    real = f" (réel {ev['bpp_reel']:.4f} bpp)" if "bpp_reel" in ev else ""
    return f"   -> {source} (arrondi) : {ev['bpp']:.4f} bpp{real}, {ev['psnr']:.2f} dB{ms}"


def train(cfg: FinetuneConfig, ckpt_path: Path, *, run_info: dict | None = None, device=None,
          should_stop: Callable[[], bool] | None = None,
          on_metrics: Callable[[int, dict], None] | None = None) -> TrainResult:
    """! @brief Fine-tune (ou reprend) un modèle bmshj2018 et sauvegarde ses checkpoints.

    Déroulement (docs/conception_finetuning.md, § 6) : données du split, modèle de départ (ou reprise),
    évaluation au pas 0 (métrique @c eval avec @c "reference": @c "base"), boucle à deux optimiseurs, puis
    journal, évaluation et sauvegarde périodiques ; au dernier pas, débit réel, contrôle de bout en bout
    du train binaire, puis checkpoint final (seul à porter la clé @c roundtrip). @p should_stop est appelé à la fin de chaque pas sauf le dernier ;
    s'il renvoie vrai, le checkpoint est sauvegardé au pas courant. Un checkpoint déjà complet est rendu tel
    quel (statut @c "done", sans évaluation).
    @param cfg          Configuration.
    @param ckpt_path    Checkpoint à écrire (et à reprendre s'il existe).
    @param run_info     Clé @c run du checkpoint sans @c date (défaut : job None, nom et auteur de @p cfg, commit courant).
    @param device       Device (défaut : select_device("auto")).
    @param should_stop  Appelable sans argument, vrai pour demander l'arrêt.
    @param on_metrics   Appelable (pas, dictionnaire @c kind=train ou @c kind=eval).
    @return Le résultat, de statut @c "done" ou @c "cancelled".
    @throws ConfigError si les données manquent ou si le checkpoint existant ou @c init_from est incompatible.
    @throws RoundtripError si le contrôle de bout en bout échoue (aucun checkpoint final n'est écrit).
    @throws RuntimeError si la perte devient non finie.
    """
    ckpt_path = Path(ckpt_path)
    run_info = {"job_id": None, "name": cfg.name, "author": cfg.author, "commit": git_commit(),
                **(run_info or {})}
    device = device or select_device("auto")

    ck = None
    if ckpt_path.exists():
        ck = load_checkpoint(ckpt_path)
        _check_resume(ck, cfg, run_info, ckpt_path)
        if ck["step"] >= cfg.steps:
            _say(f"Checkpoint déjà complet (pas {ck['step']}) : {ckpt_path}")
            return TrainResult("done", int(ck["step"]), ckpt_path,
                               {k: list(ck["history"].get(k, [])) for k in HISTORY_KEYS}, None)

    split, train_paths, val_paths = _pick_data(cfg)
    stats16 = {"converted": 0}
    val_images = []
    for p in val_paths:
        img, was16 = to_8bit(Image.open(p))
        stats16["converted"] += was16
        val_images.append(convert(img, cfg.mode))
    _say(f"Split « {split.name} » : {len(train_paths)} images d'entraînement, {len(val_images)} de validation")

    start = 1
    if ck is None:
        seed_everything(cfg.seed)
    else:
        start = int(ck["step"]) + 1
        seed_everything(cfg.seed + int(ck["step"]))
    bank = build_patch_bank(train_paths, cfg.n_patches, cfg.crop, cfg.in_ch, device, seed=cfg.seed, stats=stats16)
    _warn_16bit(stats16["converted"])
    factor = cfg.augment["factor"]
    _say(f"Augmentation (lots d'entraînement seulement) : {describe(cfg.augment, cfg.mode)}")
    expected = bank_size(len(train_paths), cfg.n_patches, stats16["tiles"])   # ce qu'annonce l'interface
    if expected != len(bank):
        _say(f"ATTENTION : banque de {len(bank)} patchs au lieu des {expected} annoncés (images illisibles "
             f"ou plafond mémoire) : les époques suivent la banque réelle.")
    _say(epoch_summary(len(bank), factor, cfg.steps, cfg.batch_size)["text"])

    if ck is None:
        model, parent, pruned = initial_model(cfg)
        _say(f"Départ : {parent['ref']} ({'poids CompressAI' if parent['kind'] == 'compressai' else 'checkpoint'}"
             f"{', adapté au gris' if cfg.mode == 'gris' else ''})")
    else:
        model = model_from_checkpoint(ck)
        parent, pruned = ck.get("parent"), ck.get("pruned")
    model.to(device)
    main_params, aux_params = split_params(model)
    opt = torch.optim.Adam(main_params, lr=cfg.lr)
    aux_opt = torch.optim.Adam(aux_params, lr=cfg.aux_lr)
    hist = {k: [] for k in HISTORY_KEYS}
    if ck is not None:
        opt.load_state_dict(ck["optimizer"])
        aux_opt.load_state_dict(ck["aux_optimizer"])
        hist = {k: list(ck["history"].get(k, [])) for k in HISTORY_KEYS}
        _say(f"Reprise au pas {ck['step']} : {ckpt_path}")
    amp = cfg.amp and device.type == "cuda"
    if cfg.amp and not amp:
        _say("ATTENTION : précision mixte (amp) ignorée hors GPU CUDA.")
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    lam = cfg.effective_lmbda

    def emit(step, data):
        """! @brief Transmet des métriques sans jamais interrompre l'entraînement."""
        if on_metrics is not None:
            try:
                on_metrics(step, data)
            except Exception as e:
                _warn_callback(step, e)

    def save(step, fatal=True, verified=None):
        """! @brief Sauvegarde le checkpoint au pas donné ; si @p fatal est faux, un échec est signalé puis ignoré.

        @p verified : résultat du contrôle de bout en bout (checkpoint final seulement), écrit dans la clé
        @c roundtrip.
        """
        try:
            save_checkpoint(ckpt_path, model, opt, aux_opt, cfg, hist, step, run_info, parent, pruned, verified)
        except OSError as e:
            if fatal:
                raise
            _say(f"ATTENTION : sauvegarde périodique impossible au pas {step} ({e}) : "
                 f"l'entraînement continue, nouvelle tentative à la prochaine sauvegarde.")
            return
        _say(f"Checkpoint sauvegardé (pas {step}) : {ckpt_path}")

    def run_eval(step, real=False, reference=None):
        """! @brief Évalue sur la validation, consigne l'historique et transmet la métrique @c eval."""
        ev = evaluate(model, cfg.base, val_images, device, cfg.mode, real=real)
        hist["eval_step"].append(step)
        hist["eval_psnr"].append(ev["psnr"])
        hist["eval_bpp"].append(ev["bpp"])
        hist["eval_ms_ssim"].append(ev["ms_ssim"])
        _say(_eval_line(ev, "modèle de base" if reference else "val"))
        data = {"kind": "eval", **ev, "source": "val", "n_images": len(val_images)}
        if reference:
            data["reference"] = reference
        emit(step, data)
        return {**ev, "source": "val"}

    final_eval = None
    if ck is None:
        final_eval = run_eval(0, reference="base")      # pas 0 : modèle de base, avant toute mise à jour

    decay_step = int(cfg.lr_decay_at * cfg.steps)
    acc = torch.zeros(4, device=device)      # perte, MSE, bpp, aux cumulés SUR le device : pas de synchro à chaque pas
    n, t0, t_log = 0, time.time(), time.time()
    status, step, roundtrip = "done", start - 1, None
    for step in range(start, cfg.steps + 1):
        model.train()
        if step == decay_step:
            for g in opt.param_groups:
                g["lr"] *= 0.1
        x, epoch = sample_batch(bank, step, cfg.batch_size, factor, cfg.seed)
        x = augment_batch(x, cfg.augment, cfg.mode, step_generator(cfg.seed, step))
        opt.zero_grad(set_to_none=True)
        out = forward_train(model, x, amp)
        loss, mse, bpp = rd_loss(out, x, lam)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(main_params, cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        aux_opt.zero_grad(set_to_none=True)
        aux = aux_loss(model.entropy_bottleneck)
        aux.backward()
        aux_opt.step()
        acc += torch.stack([loss.detach(), mse.detach(), bpp.detach(), aux.detach()])
        n += 1

        last = step == cfg.steps
        if not last and should_stop is not None and should_stop():
            save(step)
            status = "cancelled"
            break

        if step % cfg.log_every == 0 or last:
            l, m, b, a = (acc / n).tolist()        # une seule synchro tous les log_every pas
            if not math.isfinite(l):
                raise RuntimeError(f"perte non finie au pas {step} ({l}) : fine-tuning arrêté")
            acc.zero_()
            now = time.time()
            it_s = n / max(now - t_log, 1e-9)
            t_log, n = now, 0
            eta = (cfg.steps - step) / max(it_s, 1e-9)
            psnr = 10 * math.log10(1 / max(m, 1e-10))
            for k, v in (("step", step), ("loss", l), ("bpp", b), ("psnr", psnr), ("aux", a)):
                hist[k].append(v)
            mem = _gpu_mem_mb(device)
            _say(f"step {step:>7}/{cfg.steps} | époque {epoch} | {it_s:5.1f} it/s | reste ~{eta / 60:4.1f} min | "
                 f"loss {l:.4f} | {b:.3f} bpp | {psnr:.2f} dB | aux {a:.1f}"
                 + ("" if mem is None else f" | GPU max {mem:.0f} Mio"))
            data = {"kind": "train", "loss": l, "mse": m, "bpp": b, "psnr": psnr, "aux": a, "it_s": it_s,
                    "eta_s": eta, "lr": float(opt.param_groups[0]["lr"]), "steps": cfg.steps, "epoch": epoch}
            if mem is not None:
                data["gpu_mem_mb"] = mem
            emit(step, data)
        if step % cfg.eval_every == 0 or last:
            final_eval = run_eval(step, real=last)
        if last:
            roundtrip = roundtrip_check(model, cfg.base, val_images[0])
            _say(f"Contrôle de bout en bout réussi : {roundtrip['symboles']} symboles identiques, "
                 f"image décodée identique ({roundtrip['bpp']:.4f} bpp).")
        if step % cfg.save_every == 0 or last:
            save(step, fatal=last, verified=roundtrip)
    if status == "done":
        _say(f"Terminé en {(time.time() - t0) / 60:.1f} min : {ckpt_path}")
    return TrainResult(status, step, ckpt_path, hist, final_eval, roundtrip)
