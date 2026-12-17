"""! @brief Élagage structuré L1 du factorisé et job de récupération (docs/conception_finetuning.md, décisions 3 et 4, § 11.2).

prune() réduit les canaux cachés N -> N' de g_a et de g_s (M inchangé) d'un checkpoint de fine-tuning vérifié et
écrit un checkpoint @c pruned ; create_recovery_job() met en file le job de récupération (préréglage
@c recuperation) qui part de ce checkpoint.

Le code est générique par axe : AXES associe à chaque axe (« N » aujourd'hui, « M » en vague 2) une fonction qui
décrit, à partir de l'architecture, les coupes (Cut) qu'il touche. Une coupe choisit les canaux gardés à une couche
productrice (norme L1 de ses filtres) et liste les tenseurs indexés par ces canaux. Le format @c pruned
(@c N, @c M, @c kept = {couche productrice: indices gardés triés}, @c from) ne dépend pas de l'axe.

Le checkpoint élagué ne porte pas la clé @c roundtrip (le banc ne découvre pas un modèle non récupéré), ni
d'états d'optimiseurs ; son nom ne contient pas @c _ft (motif bmshj2018.FT_PATTERN des fine-tunés) :
@c bmshj2018-factorized_c{in_ch}_N{N'}_M{M}_q{q}_lambda{λ}_pr{job parent}-N{N}.pt (@c _pr-N{N} si le parent n'a
pas de job), suffixe @c _2, @c _3... si le fichier existe déjà.
"""
import dataclasses
import operator
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch

from .. import config as paths
from ..nn import GDN
from ..training.adapt import build_model, checkpoint_arch, model_from_checkpoint
from ..training.config import PRESETS, FinetuneConfig, preset_configs, resolve_path, schedule_for

## Bases élagables : le factorisé seulement (décision 3, l'hyperprior reste la référence non élaguée).
PRUNABLE_BASES = ("factorized",)
## Le nombre de canaux gardés est un multiple de cette valeur (alignement des accélérateurs, cibles 96 et 64).
CHANNEL_MULTIPLE = 8
## Nombre minimal de canaux gardés.
MIN_CHANNELS = 8
## Champs de la configuration du job de récupération imposés par le checkpoint élagué (jamais surchargés).
FORCED_FIELDS = ("base", "quality", "lmbda", "init_from")
## Champs du @c cfg parent non repris par la récupération : préréglage, calendrier (schedule_for) et identité.
RECOVERY_SKIP = ("name", "author", "steps", "lr", "eval_every", "log_every", "save_every")
## Nombre maximal de suffixes essayés pour ne pas écraser un checkpoint existant.
MAX_SUFFIX = 1000


@dataclass(frozen=True)
class Cut:
    """! @brief Une coupe : canaux gardés à une couche productrice et tenseurs du state_dict indexés par ces canaux."""

    ## Nom de la couche productrice (clé de @c kept), par exemple @c "g_a.0".
    layer: str
    ## Clé du tenseur dont la norme L1 classe les canaux (poids de la couche productrice).
    score_key: str
    ## Axe des canaux dans @c score_key (0 pour une Conv2d, 1 pour une ConvTranspose2d).
    score_axis: int
    ## Tenseurs touchés : couples (clé du state_dict, axes indexés par les canaux gardés).
    targets: tuple


def _out_axis(conv) -> int:
    """! @brief Axe des filtres sortants d'une convolution : 1 pour une ConvTranspose2d, 0 pour une Conv2d."""
    return 1 if isinstance(conv, torch.nn.ConvTranspose2d) else 0


def _in_axis(conv) -> int:
    """! @brief Axe des filtres entrants d'une convolution : 0 pour une ConvTranspose2d, 1 pour une Conv2d."""
    return 0 if isinstance(conv, torch.nn.ConvTranspose2d) else 1


def hidden_cuts(model) -> list:
    """! @brief Coupes de l'axe N : chaque conv de g_a et de g_s suivie d'une (I)GDN puis d'une conv.

    Garder les canaux K d'une telle conv impose : ses sorties K (poids et biais), @c beta[K] et
    @c gamma[K][:, K] de la (I)GDN qui suit, les entrées K de la conv suivante. La dernière conv de chaque
    transformée (latent ou image) n'est pas coupée.
    @param model  FactorizedPrior2018 (noms de clés de CompressAI).
    @return Liste de Cut, dans l'ordre de g_a puis de g_s.
    """
    cuts = []
    for name in ("g_a", "g_s"):
        seq = getattr(model, name)
        for i in range(len(seq) - 2):
            conv, norm, nxt = seq[i], seq[i + 1], seq[i + 2]
            if not isinstance(conv, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)) or not isinstance(norm, GDN):
                continue
            c, g, n = f"{name}.{i}", f"{name}.{i + 1}", f"{name}.{i + 2}"
            out = _out_axis(conv)
            cuts.append(Cut(c, f"{c}.weight", out,
                            ((f"{c}.weight", (out,)), (f"{c}.bias", (0,)), (f"{g}.beta", (0,)),
                             (f"{g}.gamma", (0, 1)), (f"{n}.weight", (_in_axis(nxt),)))))
    return cuts


def _latent_cuts(model) -> list:
    """! @brief Coupes de l'axe M (vague 2) : pas encore disponibles.

    @param model  Modèle.
    @throws ValueError toujours.
    """
    raise ValueError("élagage des canaux M du latent : prévu en vague 2, pas encore disponible")


## Axes d'élagage : fonction qui décrit, à partir de l'architecture, les coupes touchées par l'axe.
AXES = {"N": hidden_cuts, "M": _latent_cuts}


def l1_kept(weight: torch.Tensor, axis: int, n_keep: int) -> list:
    """! @brief Indices des @p n_keep canaux de plus forte norme L1 le long de @p axis, triés par indice.

    Les égalités sont départagées par l'indice le plus petit (tri stable), pour un résultat déterministe.
    @param weight  Poids de la couche productrice.
    @param axis    Axe des canaux.
    @param n_keep  Nombre de canaux gardés.
    @return Liste d'entiers triée, sans doublon, de longueur @p n_keep.
    """
    dims = tuple(d for d in range(weight.dim()) if d != axis)
    norms = weight.detach().abs().sum(dim=dims)
    order = torch.argsort(norms, descending=True, stable=True)
    return sorted(order[:n_keep].tolist())


def _prune_state(model, n_keep: int, axis: str = "N") -> tuple:
    """! @brief state_dict élagué d'un modèle sur un axe et indices gardés par couche productrice.

    Les normes sont calculées sur les poids d'origine, toutes les coupes d'abord, puis appliquées : l'ordre des
    coupes ne change pas le résultat. Avec @p n_keep égal à la largeur de l'axe, le state_dict rendu est identique
    bit à bit à celui du modèle.
    @param model   Modèle (non modifié).
    @param n_keep  Canaux gardés à chaque couche productrice de l'axe.
    @param axis    Clé de AXES.
    @return Couple (state_dict élagué, @c kept = {couche: indices triés}).
    @throws ValueError si l'axe est inconnu ou indisponible.
    """
    if axis not in AXES:
        raise ValueError(f"axe d'élagage inconnu : {axis!r} (attendu : {', '.join(AXES)})")
    cuts = AXES[axis](model)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    kept = {c.layer: l1_kept(sd[c.score_key], c.score_axis, n_keep) for c in cuts}
    for c in cuts:
        idx = torch.tensor(kept[c.layer], dtype=torch.long)
        for key, axes in c.targets:
            t = sd[key]
            for ax in axes:
                t = t.index_select(ax, idx)
            sd[key] = t.contiguous()
    return sd, kept


def _check_target(n_cible, N: int) -> int:
    """! @brief Vérifie le nombre de canaux visé.

    @param n_cible  Canaux gardés demandés.
    @param N        Canaux du checkpoint.
    @return @p n_cible en entier.
    @throws ValueError si ce n'est pas un entier, s'il est inférieur à MIN_CHANNELS, non multiple de
            CHANNEL_MULTIPLE, ou s'il ne retire aucun canal (>= N).
    """
    if isinstance(n_cible, bool):
        raise ValueError(f"élagage : nombre de canaux entier attendu (reçu {n_cible!r})")
    try:
        n = operator.index(n_cible)
    except TypeError:
        raise ValueError(f"élagage : nombre de canaux entier attendu (reçu {n_cible!r})") from None
    if n < MIN_CHANNELS or n % CHANNEL_MULTIPLE:
        raise ValueError(f"élagage : N' = {n} refusé, multiple de {CHANNEL_MULTIPLE} d'au moins {MIN_CHANNELS} attendu")
    if n >= N:
        raise ValueError(f"élagage : N' = {n} ne retire aucun canal (le checkpoint a N = {N})")
    return n


def pruned_name(cfg: dict, in_ch: int, n_keep: int, M: int, N: int, parent_job) -> str:
    """! @brief Nom du checkpoint élagué, hors du motif @c _ft des fine-tunés.

    @param cfg         @c cfg du checkpoint parent (@c base, @c quality, @c lmbda).
    @param in_ch       Canaux de l'image.
    @param n_keep      Canaux gardés N'.
    @param M           Canaux du latent.
    @param N           Canaux du parent.
    @param parent_job  Numéro du job du parent, ou None.
    @return @c bmshj2018-{base}_c{in_ch}_N{N'}_M{M}_q{q}_lambda{λ}_pr{job}-N{N}.pt.
    """
    job = "" if parent_job is None else str(parent_job)
    return (f"bmshj2018-{cfg['base']}_c{in_ch}_N{n_keep}_M{M}_q{int(cfg.get('quality', 0))}"
            f"_lambda{float(cfg['lmbda']):g}_pr{job}-N{N}.pt")


def _save_new(data: dict, path: Path) -> Path:
    """! @brief Écrit un checkpoint sans jamais écraser un fichier existant (suffixe @c _2, @c _3...).

    Le contenu est écrit dans un fichier temporaire puis publié par lien physique (échoue si la cible existe) ;
    sans liens physiques, par renommage vers un nom encore libre.
    @param data  Dictionnaire du checkpoint.
    @param path  Nom souhaité.
    @return Chemin réellement écrit.
    @throws FileExistsError si MAX_SUFFIX noms sont déjà pris.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    torch.save(data, tmp)
    try:
        for k in range(1, MAX_SUFFIX + 1):
            cand = path if k == 1 else path.with_name(f"{path.stem}_{k}{path.suffix}")
            try:
                os.link(tmp, cand)
                return cand
            except FileExistsError:
                continue
            except OSError:
                if cand.exists():
                    continue
                os.replace(tmp, cand)
                return cand
        raise FileExistsError(f"élagage : {MAX_SUFFIX} noms déjà pris pour {path.name}")
    finally:
        tmp.unlink(missing_ok=True)


def prune(checkpoint, n_cible, out_dir=None, axis: str = "N") -> Path:
    """! @brief Élague N -> N' un checkpoint factorisé vérifié (g_a et g_s, M inchangé) et écrit le checkpoint élagué.

    Le checkpoint écrit garde le @c cfg du parent (N et M mis à jour), sans clé @c roundtrip ni états
    d'optimiseurs, @c step 0, @c history vide, @c parent = {@c kind "checkpoint", @c ref, @c quality} et
    @c pruned = {@c N, @c M, @c kept, @c from}. Il est lisible avec torch.load(weights_only=True).
    @param checkpoint  Chemin du checkpoint de fine-tuning (absolu ou relatif au dépôt).
    @param n_cible     Canaux cachés gardés N' (multiple de CHANNEL_MULTIPLE, au moins MIN_CHANNELS, < N).
    @param out_dir     Dossier de sortie ; None : config.CKPT_DIR (lu à l'appel).
    @param axis        Axe élagué ; seul @c "N" est disponible.
    @return Chemin du checkpoint élagué (jamais un fichier existant).
    @throws FileNotFoundError si le checkpoint est absent.
    @throws ValueError (dont ConfigError) si ce n'est pas un fine-tuning, si la base n'est pas le factorisé, si
            le checkpoint n'a pas passé le contrôle de bout en bout (clé @c roundtrip), ou si @p n_cible est invalide.
    """
    from ..codecs.bmshj2018 import is_verified
    from ..training.loop import git_commit, load_checkpoint
    if axis != "N":
        raise ValueError(f"élagage : seul l'axe N est disponible (reçu {axis!r})")
    src = resolve_path(checkpoint)
    ck = load_checkpoint(src)
    if not isinstance(ck, dict):
        raise ValueError(f"élagage : {src.name} n'est pas un checkpoint de fine-tuning")
    base, in_ch, N, M = checkpoint_arch(ck)
    if base not in PRUNABLE_BASES:
        raise ValueError(f"élagage : base {base} refusée, seul le factorisé s'élague (l'hyperprior reste la référence)")
    if not is_verified(ck):
        raise ValueError(f"élagage : {src.name} n'a pas passé le contrôle de bout en bout (clé roundtrip absente) : "
                         "partez du checkpoint final d'un fine-tuning réussi")
    n = _check_target(n_cible, N)
    model = model_from_checkpoint(ck)
    sd, kept = _prune_state(model, n, axis)
    build_model(base, n, M, in_ch).load_state_dict(sd)      # contrôle strict des formes avant d'écrire
    cfg = dict(ck["cfg"])
    cfg.update(N=n, M=M)
    run = ck.get("run") if isinstance(ck.get("run"), dict) else {}
    parent_name = str(run.get("name") or "")
    data = {"state_dict": sd, "cfg": cfg, "history": {}, "step": 0, "optimizer": None, "aux_optimizer": None,
            "run": {"job_id": None, "name": f"{parent_name or 'run'} élagué N{n}", "author": str(run.get("author") or ""),
                    "commit": git_commit(), "date": datetime.now().isoformat(timespec="seconds")},
            "parent": {"kind": "checkpoint", "ref": src.name, "quality": int(cfg.get("quality", 1))},
            "pruned": {"N": n, "M": M, "kept": kept, "from": src.name}}
    folder = Path(out_dir) if out_dir is not None else Path(paths.CKPT_DIR)
    return _save_new(data, folder / pruned_name(cfg, in_ch, n, M, N, run.get("job_id")))


def _portable(path: Path) -> str:
    """! @brief Chemin relatif au dépôt en notation POSIX si possible, sinon absolu (comme dans les jobs de l'interface)."""
    try:
        return path.resolve().relative_to(Path(paths.ROOT).resolve()).as_posix()
    except ValueError:
        return str(path)


def recovery_config(pruned_path, name: str, author: str = "", **overrides) -> FinetuneConfig:
    """! @brief Configuration du job de récupération d'un checkpoint élagué (préréglage @c recuperation).

    Base, qualité et λ viennent du @c cfg du checkpoint élagué (le préréglage accepterait une autre qualité, qui
    changerait λ) ; mode, split, crop, lots, patchs, graine, augmentation et autres réglages aussi ; pas et pas
    d'apprentissage viennent du préréglage, le calendrier (évaluation, journal, sauvegarde) de schedule_for().
    @param pruned_path  Checkpoint élagué (clé @c pruned).
    @param name         Nom du run.
    @param author       Auteur.
    @param overrides    Autres champs de FinetuneConfig (par exemple @c steps, @c split), sauf FORCED_FIELDS.
    @return Configuration validée, @c init_from = @p pruned_path.
    @throws ValueError (dont ConfigError) si le checkpoint n'est pas élagué, si un champ imposé est surchargé, si
            le split est absent ou si un réglage est invalide.
    """
    from ..training.loop import load_checkpoint
    forced = sorted(set(overrides) & set(FORCED_FIELDS))
    if forced:
        raise ValueError(f"récupération : {', '.join(forced)} viennent du checkpoint élagué et ne se changent pas")
    path = resolve_path(pruned_path)
    ck = load_checkpoint(path)
    if not isinstance(ck, dict) or not isinstance(ck.get("pruned"), dict) or not isinstance(ck.get("cfg"), dict):
        raise ValueError(f"récupération : {path.name} n'est pas un checkpoint élagué (clé pruned absente)")
    cfg = ck["cfg"]
    known = {f.name for f in dataclasses.fields(FinetuneConfig)}
    fields = {k: v for k, v in cfg.items() if k in known and k not in RECOVERY_SKIP and k not in FORCED_FIELDS}
    fields.update(overrides)
    steps = int(fields.get("steps", PRESETS["recuperation"]["fields"]["steps"]))
    fields = {**schedule_for(steps), **fields}
    split = fields.get("split") or ""
    if not split or not resolve_path(split).is_file():
        raise ValueError(f"récupération : split introuvable ({split or 'aucun'}) : donnez split=...")
    (c,) = preset_configs("recuperation", **fields, name=name, author=author, init_from=_portable(path),
                          base=cfg["base"], quality=int(cfg["quality"]), lmbda=float(cfg["lmbda"]))
    if (c.N, c.M) != (int(ck["pruned"]["N"]), int(ck["pruned"]["M"])):
        raise ValueError(f"récupération : init_from illisible depuis {c.init_from} (N et M du checkpoint élagué)")
    return c


def create_recovery_job(pruned_path, name: str, author: str = "", store=None, **overrides) -> int:
    """! @brief Met en file le job de récupération (préréglage @c recuperation) d'un checkpoint élagué.

    @param pruned_path  Checkpoint élagué écrit par prune().
    @param name         Nom du run (obligatoire).
    @param author       Auteur.
    @param store        JobStore ; None : la file par défaut (config.RUNS_DIR).
    @param overrides    Champs de FinetuneConfig à changer (voir recovery_config()).
    @return Identifiant du job créé.
    @throws ValueError si la configuration est refusée (voir recovery_config()) ou si le nom est vide.
    """
    from ..jobs import JobStore
    cfg = recovery_config(pruned_path, name, author, **overrides)
    store = store if store is not None else JobStore()
    return store.submit(cfg.to_job())
