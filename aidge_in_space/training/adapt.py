"""! @brief Modèles du fine-tuning : construction, chargement d'un checkpoint et adaptation gris.

Le contrat est dans docs/conception_finetuning.md (§ 5 et § 7). L'adaptation gris est exacte au pas 0 :
pour une image grise x, g_a_gris(x) = g_a_rgb(x répliquée) et g_s_gris(ŷ) = moyenne des canaux de g_s_rgb(ŷ).
"""
import copy

import torch
import torch.nn as nn

from ..coding import FactorizedCoding, HyperpriorCoding
from ..nn import FactorizedPrior2018, ScaleHyperprior2018
from .config import ConfigError, channels

## Architecture de chaque base de fine-tuning.
ARCHS = {"factorized": FactorizedPrior2018, "hyperprior": ScaleHyperprior2018}
## Codage entropique de chaque base (classes de aidge_in_space.coding).
CODINGS = {"factorized": FactorizedCoding, "hyperprior": HyperpriorCoding}
## Attributs mis en cache sur un modèle par les codecs (tables de codage, encodeur gelé) : à purger après une mise à jour.
CACHE_ATTRS = ("_ais_tables", "_ais_encoder")


def build_model(base: str, N: int, M: int, in_ch: int = 3):
    """! @brief Architecture non entraînée d'une base.

    @param base   @c "factorized" ou @c "hyperprior".
    @param N      Canaux des couches cachées.
    @param M      Canaux du latent.
    @param in_ch  Canaux de l'image (1 ou 3).
    @return FactorizedPrior2018 ou ScaleHyperprior2018.
    @throws ConfigError si la base est inconnue.
    """
    if base not in ARCHS:
        raise ConfigError(f"base inconnue : {base!r}")
    return ARCHS[base](N, M, in_ch)


def coding_for(base: str):
    """! @brief Codage entropique (aidge_in_space.coding.LatentCoding) d'une base.

    @param base  @c "factorized" ou @c "hyperprior".
    @return Nouvelle instance de FactorizedCoding ou HyperpriorCoding.
    """
    return CODINGS[base]()


def purge_caches(model) -> None:
    """! @brief Supprime les tables de codage et l'encodeur gelé mis en cache sur le modèle (CACHE_ATTRS).

    À appeler après toute mise à jour des poids, avant une évaluation à débit réel ou une sauvegarde.
    @param model  Modèle, modifié en place.
    """
    for attr in CACHE_ATTRS:
        if hasattr(model, attr):
            delattr(model, attr)


def to_gray(model):
    """! @brief Copie d'un modèle RGB adaptée aux images grises, exacte au pas 0.

    Première conv de g_a : somme des poids sur les canaux d'entrée, biais inchangé. Dernière conv transposée
    de g_s : moyenne des poids sur les canaux de sortie (axe 1 d'une ConvTranspose2d) et des biais.
    h_a, h_s et les modèles d'entropie ne changent pas.
    @param model  FactorizedPrior2018 ou ScaleHyperprior2018 à 3 canaux (non modifié).
    @return Nouveau modèle, @c in_ch = 1 ; une copie simple si le modèle est déjà en gris.
    @throws ValueError si le modèle n'a ni 1 ni 3 canaux.
    """
    g = copy.deepcopy(model)
    purge_caches(g)
    if g.in_ch == 1:
        return g
    if g.in_ch != 3:
        raise ValueError(f"adaptation gris : modèle à 1 ou 3 canaux attendu (reçu {g.in_ch})")
    c = g.g_a[0]
    conv = nn.Conv2d(1, c.out_channels, c.kernel_size, stride=c.stride, padding=c.padding)
    conv.weight.data = c.weight.data.sum(dim=1, keepdim=True).clone()
    conv.bias.data = c.bias.data.clone()
    g.g_a[0] = conv.to(c.weight.device)
    d = g.g_s[-1]
    deconv = nn.ConvTranspose2d(d.in_channels, 1, d.kernel_size, stride=d.stride, padding=d.padding,
                                output_padding=d.output_padding)
    deconv.weight.data = d.weight.data.mean(dim=1, keepdim=True).clone()
    deconv.bias.data = d.bias.data.mean().reshape(1).clone()
    g.g_s[-1] = deconv.to(d.weight.device)
    g.in_ch = 1
    return g


def pretrained_model(base: str, quality: int):
    """! @brief Modèle RGB aux poids CompressAI de (base, qualité), téléchargés une fois (empreinte vérifiée).

    @param base     @c "factorized" ou @c "hyperprior".
    @param quality  Qualité CompressAI, de 1 à 8.
    @return Couple (modèle en mode évaluation, nom du fichier de poids).
    @throws Exception si le téléchargement échoue ou si les poids sont incompatibles.
    """
    from ..codecs import bmshj2018                 # import tardif : le module de codecs importe celui-ci
    from ..nn import load_compatible
    model = build_model(base, *channels(quality))
    key = f"bmshj2018-{base}"
    load_compatible(model, bmshj2018.pretrained_state_dict(key, quality))
    return model, bmshj2018.URLS[key][quality]


def checkpoint_arch(ck: dict) -> tuple:
    """! @brief Architecture d'un checkpoint de fine-tuning : base, in_ch, N, M.

    N et M viennent de la clé @c pruned si le checkpoint est élagué, sinon de @c cfg.
    @param ck  Checkpoint (dictionnaire de torch.load).
    @return Quadruplet (base, in_ch, N, M).
    @throws ConfigError si ce n'est pas un checkpoint de fine-tuning (pas de @c cfg["base"]).
    """
    cfg = ck.get("cfg") if isinstance(ck, dict) else None
    if not isinstance(cfg, dict) or cfg.get("base") not in ARCHS:
        raise ConfigError("checkpoint qui n'est pas un fine-tuning bmshj2018 (clé cfg.base absente)")
    pruned = ck.get("pruned")
    if isinstance(pruned, dict):
        N, M = int(pruned["N"]), int(pruned["M"])
    else:
        default = channels(int(cfg.get("quality", 1)))
        N, M = int(cfg.get("N", default[0])), int(cfg.get("M", default[1]))
    return cfg["base"], int(cfg.get("in_ch", 3)), N, M


def model_from_checkpoint(ck: dict):
    """! @brief Modèle d'un checkpoint de fine-tuning, poids chargés.

    @param ck  Checkpoint (dictionnaire de torch.load, clés @c state_dict, @c cfg et éventuellement @c pruned).
    @return Modèle en mode évaluation.
    @throws ConfigError si ce n'est pas un checkpoint de fine-tuning.
    @throws RuntimeError si les poids ne correspondent pas à l'architecture.
    """
    base, in_ch, N, M = checkpoint_arch(ck)
    model = build_model(base, N, M, in_ch)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def load_checkpoint_model(path):
    """! @brief Lit un checkpoint de fine-tuning (torch.load avec weights_only=True) et en construit le modèle.

    @param path  Chemin du checkpoint.
    @return Couple (modèle en mode évaluation, dictionnaire du checkpoint).
    @throws FileNotFoundError si le fichier est absent.
    @throws ConfigError si ce n'est pas un checkpoint de fine-tuning.
    """
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_checkpoint(ck), ck
