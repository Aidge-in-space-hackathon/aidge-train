"""! @brief Modèles sources de l'onglet 5 : fine-tunés vérifiés, élagués et anciens Ballé 2017.

Le module n'importe pas torch à l'import : seules les fonctions qui lisent un checkpoint le font
(@c torch.load avec @c weights_only=True, en @c mmap quand c'est possible, ce qui évite de copier les poids ;
la lecture du fichier reste inévitable pour connaître @c cfg, @c run, @c parent et @c pruned). Un checkpoint
illisible est ignoré, jamais une exception.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import config

## Type d'un fine-tuning vérifié (clé @c roundtrip réussie).
KIND_FINETUNE = "finetune"
## Type d'un checkpoint élagué (clé @c pruned non vide, pas de @c roundtrip exigé).
KIND_PRUNED = "pruned"
## Type d'un ancien checkpoint Ballé 2017 (@c bls2017_*).
KIND_LEGACY = "legacy"
## Groupe des anciens checkpoints, toujours en fin de liste.
LEGACY_GROUP = "ancien"
## Motif des anciens checkpoints Ballé 2017.
LEGACY_PATTERN = "bls2017_*.pt"
## Noms des bases bmshj2018 affichés.
BASE_NAMES = {"factorized": "factorisé", "hyperprior": "hyperprior"}
## Cache des métadonnées : chemin -> ((mtime_ns, taille), métadonnées ou None).
_CACHE: dict = {}


@dataclass
class Source:
    """! @brief Un modèle que l'on peut optimiser."""

    ## Identifiant stable : nom du fichier.
    id: str
    ## Chemin du checkpoint.
    path: Path
    ## Libellé lisible, par exemple « ft74 · factorisé RGB N128 · λ 0,0067 ».
    label: str
    ## Série affichée dans les menus (nom du run, base, canaux, N ; @c ancien pour les Ballé 2017).
    group: str
    ## @c factorized, @c hyperprior ou @c balle2017.
    base: str
    ## Canaux de l'image (1 gris, 3 RGB).
    in_ch: int
    ## Canaux des couches cachées (après élagage pour un modèle élagué).
    N: int
    ## Canaux du latent (None pour un ancien Ballé 2017).
    M: int | None
    ## Qualité CompressAI de départ (0 si inconnue).
    quality: int
    ## λ de l'entraînement.
    lmbda: float
    ## Clé @c parent du checkpoint (@c kind, @c ref, @c quality), None si absente.
    parent: dict | None
    ## Clé @c pruned (@c N, @c M, @c kept, @c from), None si non élagué.
    pruned: dict | None
    ## @c finetune, @c pruned ou @c legacy.
    kind: str
    ## Numéro de job de l'entraînement (None si inconnu).
    job: int | None = None
    ## Nom du run.
    run: str = ""
    ## Pas atteints.
    step: int = field(default=0)


def format_lmbda(lmbda) -> str:
    """! @brief λ avec la virgule française (0.0067 donne « 0,0067 »).

    @param lmbda  Valeur du λ.
    @return Texte.
    """
    return f"{float(lmbda):g}".replace(".", ",")


def source_label(kind: str, job, base: str, in_ch: int, N: int, lmbda) -> str:
    """! @brief Libellé d'un modèle : « ft74 · factorisé RGB N128 · λ 0,0067 » (« pr12 », « ancien » ailleurs).

    @param kind   @c finetune, @c pruned ou @c legacy.
    @param job    Numéro de job (None accepté).
    @param base   @c factorized, @c hyperprior ou @c balle2017.
    @param in_ch  Canaux de l'image.
    @param N      Canaux des couches cachées.
    @param lmbda  λ.
    @return Texte.
    """
    color = "gris" if in_ch == 1 else "RGB"
    tag = {KIND_PRUNED: "pr", KIND_FINETUNE: "ft"}.get(kind)
    head = "ancien" if tag is None else f"{tag}{'' if job is None else job}"
    name = "Ballé 2017" if base == "balle2017" else BASE_NAMES.get(base, base)
    return f"{head} · {name} {color} N{N} · λ {format_lmbda(lmbda)}"


## Numéro de job dans le nom d'un fine-tuné (@c _ft74) ou d'un élagué (@c _pr74-N128).
_JOB_IN_NAME = re.compile(r"_(?:ft|pr)(\d+)")


def _label_job(kind: str, job, meta: dict, path: Path):
    """! @brief Numéro de job affiché dans le libellé : celui du job pour un fine-tuné, celui du parent pour un élagué.

    Un élagué n'a pas de job propre (@c run.job_id est None) : on reprend celui de son parent, lu dans la clé
    @c parent ou @c pruned.from (nom @c _ft74), à défaut dans le nom de son propre fichier (@c _pr74-N128).
    @param kind  Type du modèle.
    @param job   @c run.job_id du checkpoint.
    @param meta  Métadonnées de _read_meta().
    @param path  Fichier du checkpoint.
    @return Numéro de job ou None.
    """
    if kind != KIND_PRUNED or job is not None:
        return job
    refs = [str((meta.get("parent") or {}).get("ref") or ""), str((meta.get("pruned") or {}).get("from") or ""), path.name]
    for ref in refs:
        found = _JOB_IN_NAME.search(Path(ref).name)
        if found:
            return int(found.group(1))
    return None


def _group_of(kind: str, run: str, base: str, in_ch: int, N: int) -> str:
    """! @brief Série d'un modèle (nom du run, base, canaux, N de départ).

    @param kind   Type du modèle.
    @param run    Nom du run.
    @param base   Base.
    @param in_ch  Canaux de l'image.
    @param N      Canaux cachés.
    @return Texte.
    """
    if kind == KIND_LEGACY:
        return LEGACY_GROUP
    color = "gris" if in_ch == 1 else "RGB"
    return f"{run or 'run'} · {BASE_NAMES.get(base, base)} {color} N{N}"


def _read_meta(path: Path):
    """! @brief Métadonnées d'un checkpoint, mises en cache par (date, taille) ; None si illisible.

    Charge avec @c torch.load(weights_only=True, mmap=True) puis ne garde que des scalaires.
    @param path  Fichier.
    @return Dictionnaire @c cfg, @c run, @c parent, @c pruned, @c verified, @c step, ou None.
    """
    try:
        st = path.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    meta = None
    try:
        import torch                              # import tardif : le module reste léger
        try:
            ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            ck = torch.load(path, map_location="cpu", weights_only=True)
        try:
            if isinstance(ck, dict) and isinstance(ck.get("cfg"), dict):
                rt = ck.get("roundtrip")
                meta = {"cfg": dict(ck["cfg"]),
                        "run": dict(ck["run"]) if isinstance(ck.get("run"), dict) else {},
                        "parent": dict(ck["parent"]) if isinstance(ck.get("parent"), dict) else None,
                        "pruned": dict(ck["pruned"]) if isinstance(ck.get("pruned"), dict) else None,
                        "verified": isinstance(rt, dict) and rt.get("ok") is True,
                        "step": int(ck.get("step", 0) or 0)}
        finally:
            del ck                                # libère le mmap (Windows)
    except Exception:
        meta = None
    _CACHE[path] = (stamp, meta)
    return meta


def _source_of(path: Path):
    """! @brief Source décrite par un checkpoint, ou None s'il est illisible, non vérifié ou inconnu.

    @param path  Fichier.
    @return Source (sans groupe final : celui des élagués est fixé par list_sources), ou None.
    """
    meta = _read_meta(path)
    if meta is None:
        return None
    cfg, run = meta["cfg"], meta["run"]
    job = run.get("job_id")
    try:
        if path.name.startswith("bls2017_"):
            N, lm = int(cfg["N"]), float(cfg["lmbda"])
            in_ch = int(cfg["in_ch"])
            return Source(path.name, path, source_label(KIND_LEGACY, job, "balle2017", in_ch, N, lm), LEGACY_GROUP,
                          "balle2017", in_ch, N, None, 0, lm, meta["parent"], None, KIND_LEGACY, job,
                          str(run.get("name") or ""), meta["step"])
        from ..training.adapt import checkpoint_arch
        base, in_ch, N, M = checkpoint_arch(meta)
        pruned = meta["pruned"]
        if pruned is None and not meta["verified"]:
            return None
        kind = KIND_PRUNED if pruned is not None else KIND_FINETUNE
        lm = float(cfg["lmbda"])
        name = str(run.get("name") or "")
        return Source(path.name, path, source_label(kind, _label_job(kind, job, meta, path), base, in_ch, N, lm), _group_of(kind, name, base, in_ch, N),
                      base, in_ch, N, M, int(cfg.get("quality", 0)), lm, meta["parent"], pruned, kind, job, name,
                      meta["step"])
    except Exception:
        return None


def _parent_name(src: Source):
    """! @brief Nom du fichier parent d'un modèle (clé @c parent de type checkpoint, sinon @c pruned.from).

    @param src  Source.
    @return Nom de fichier ou None.
    """
    if src.parent and src.parent.get("kind") == "checkpoint" and src.parent.get("ref"):
        return Path(str(src.parent["ref"])).name
    if src.pruned and isinstance(src.pruned.get("from"), str) and src.pruned["from"]:
        return Path(src.pruned["from"]).name
    return None


def list_sources(ckpt_dir=None) -> list:
    """! @brief Modèles optimisables : séries fine-tunées (élagués sous leur parent), puis anciens Ballé 2017.

    Un fine-tuné doit porter @c roundtrip ; un élagué est retenu sans. Les fichiers illisibles sont ignorés.
    @param ckpt_dir  Dossier des checkpoints ; None : config.CKPT_DIR (lu à l'appel).
    @return Liste de Source.
    """
    ckpt_dir = Path(config.CKPT_DIR if ckpt_dir is None else ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    found = [s for s in (_source_of(p) for p in sorted(ckpt_dir.glob("*.pt"))) if s is not None]
    legacy = sorted((s for s in found if s.kind == KIND_LEGACY), key=lambda s: (s.in_ch, s.N, s.lmbda, s.id))
    modern = [s for s in found if s.kind != KIND_LEGACY]
    by_id = {s.id: s for s in modern}
    children: dict = {}
    roots = []
    for s in modern:
        parent = by_id.get(_parent_name(s) or "")
        if s.kind == KIND_PRUNED and parent is not None and parent is not s:
            children.setdefault(parent.id, []).append(s)
            s.group = parent.group
        else:
            roots.append(s)
    for s in modern:                                  # un élagué dont le parent est un élagué hérite de sa série
        if s.kind == KIND_PRUNED and _parent_name(s) in by_id:
            s.group = by_id[_parent_name(s)].group
    order = lambda s: (s.group, s.base, s.in_ch, s.lmbda, -1 if s.job is None else s.job, s.id)  # noqa: E731
    out, seen = [], set()

    def add(s):
        """! @brief Ajoute un modèle puis ses élagués (récursif, sans boucle).

        @param s  Source.
        """
        if s.id in seen:
            return
        seen.add(s.id)
        out.append(s)
        for c in sorted(children.get(s.id, []), key=lambda c: (-1 if c.job is None else c.job, c.id)):
            add(c)

    for s in sorted(roots, key=order):
        add(s)
    for s in modern:                                  # filet : cycle de parents, rien ne doit disparaître
        add(s)
    return out + legacy


def group_choices(sources) -> list:
    """! @brief Choix d'un menu Gradio : couples (libellé précédé de sa série, identifiant), dans l'ordre de la liste.

    @param sources  Liste de Source.
    @return Liste de couples (libellé, id).
    """
    return [(f"{s.group} : {s.label}", s.id) for s in sources]


def lineage(source, ckpt_dir=None) -> list:
    """! @brief Chaîne des parents d'un modèle, du pré-entraîné jusqu'au modèle lui-même.

    Chaque noeud est un dictionnaire @c kind (@c compressai, @c finetune, @c pruned, @c legacy, @c checkpoint),
    avec @c ref (poids CompressAI ou nom de fichier), @c name, @c job, @c quality selon le cas. Un parent
    introuvable ou illisible donne un noeud @c absent à vrai et arrête la chaîne.
    @param source    Source, chemin ou nom de fichier d'un checkpoint.
    @param ckpt_dir  Dossier où chercher les parents ; None : config.CKPT_DIR, ou le dossier du chemin donné.
    @return Liste de dictionnaires, racine d'abord ; vide si le modèle lui-même est illisible.
    """
    if isinstance(source, Source):
        path = source.path
    else:
        path = Path(source)
        if ckpt_dir is None and path.parent != Path("."):
            ckpt_dir = path.parent
    ckpt_dir = Path(config.CKPT_DIR if ckpt_dir is None else ckpt_dir)
    if not path.is_absolute() and not path.exists():
        path = ckpt_dir / path.name
    chain, seen = [], set()
    while True:
        meta = _read_meta(path) if path.is_file() else None
        if meta is None:
            chain.append({"kind": "checkpoint", "ref": path.name, "absent": True})
            break
        seen.add(path.name)
        run, parent = meta["run"], meta["parent"]
        kind = (KIND_LEGACY if path.name.startswith("bls2017_")
                else KIND_PRUNED if meta["pruned"] is not None else KIND_FINETUNE)
        node = {"kind": kind, "ref": path.name, "name": str(run.get("name") or ""), "job": run.get("job_id"),
                "quality": int(meta["cfg"].get("quality", 0) or 0)}
        chain.append(node)
        if not parent or not parent.get("ref"):
            break
        if parent.get("kind") != "checkpoint":
            chain.append({"kind": "compressai", "ref": str(parent["ref"]), "quality": parent.get("quality")})
            break
        nxt = ckpt_dir / Path(str(parent["ref"])).name
        if nxt.name in seen:
            break
        path = nxt
    return chain[::-1]
