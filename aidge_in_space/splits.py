"""! @brief Splits des données : quels dossiers de data/train servent à l'entraînement, à la validation et au test.

Un split est un fichier JSON versionné (splits/<nom>.json), sans aucune image :

    {"name": "lunaire-v1", "mode": "gris",
     "train": ["change3-pcam/station-01"], "val": ["change3-pcam/station-02"], "test": ["curiosity/sol-0100"]}

Les chemins sont relatifs à data/train (config.TRAIN_DIR). Un dossier n'apparaît que dans un seul ensemble,
et un dossier d'un ensemble n'en contient pas un autre ; au moins un dossier est réservé au test.
Contrat : docs/conception_finetuning.md (§ 9). Module sans torch.
"""
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from . import config
from .training.config import MODES, ConfigError

## Ensembles d'un split, dans l'ordre.
PARTS = ("train", "val", "test")
## Clés acceptées dans le fichier JSON.
KEYS = ("name", "mode") + PARTS
## Extensions d'images reconnues (les mêmes que aidge_in_space.images.IMAGE_EXTS, sans importer torch).
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images(folder) -> list:
    """! @brief Images d'un dossier et de ses sous-dossiers, triées par chemin (comme aidge_in_space.images.list_images).

    @param folder  Dossier à parcourir (absent : liste vide).
    @return Chemins dont l'extension figure dans IMAGE_EXTS.
    """
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


@dataclass(frozen=True)
class Split:
    """! @brief Répartition des dossiers de données entre entraînement, validation et test."""

    ## Nom du split (par exemple « lunaire-v1 »).
    name: str
    ## Mode d'image : @c "gris" ou @c "rgb".
    mode: str
    ## Dossiers d'entraînement, relatifs à data/train.
    train: tuple
    ## Dossiers de validation (évaluation pendant le fine-tuning).
    val: tuple
    ## Dossiers de test (jamais vus pendant le fine-tuning).
    test: tuple

    def folders(self, part: str) -> tuple:
        """! @brief Dossiers d'un ensemble.

        @param part  @c "train", @c "val" ou @c "test".
        @return Tuple de chemins relatifs.
        @throws ValueError si l'ensemble est inconnu.
        """
        if part not in PARTS:
            raise ValueError(f"ensemble inconnu : {part!r} (train, val ou test attendu)")
        return getattr(self, part)


def _folder_list(part, value):
    """! @brief Liste de dossiers d'un ensemble, normalisée en chemins POSIX relatifs.

    @throws ConfigError si ce n'est pas une liste de chemins relatifs non vides sans « .. ».
    """
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"split : « {part} » doit être une liste de dossiers (reçu {value!r})")
    out = []
    for v in value:
        p = PurePosixPath(v.strip().replace("\\", "/"))
        if not v.strip() or p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
            raise ConfigError(f"split : dossier invalide dans « {part} » : {v!r} (chemin relatif à data/train attendu)")
        out.append(p.as_posix())
    return tuple(out)


def split_from_dict(d: dict) -> Split:
    """! @brief Construit un Split depuis le dictionnaire d'un fichier JSON.

    @param d  Dictionnaire avec les clés KEYS.
    @return Le split (non validé contre le disque : voir validate_split()).
    @throws ConfigError si une clé manque ou est inconnue, ou si une valeur est invalide.
    """
    if not isinstance(d, dict):
        raise ConfigError("split : un objet JSON est attendu à la racine")
    unknown = [k for k in d if k not in KEYS]
    if unknown:
        raise ConfigError(f"split : clé inconnue : {unknown[0]!r}")
    missing = [k for k in KEYS if k not in d]
    if missing:
        raise ConfigError(f"split : clé manquante : {missing[0]!r}")
    if not isinstance(d["name"], str) or not d["name"].strip():
        raise ConfigError(f"split : nom non vide attendu (reçu {d['name']!r})")
    if d["mode"] not in MODES:
        raise ConfigError(f"split : mode gris ou rgb attendu (reçu {d['mode']!r})")
    return Split(d["name"].strip(), d["mode"], *(_folder_list(p, d[p]) for p in PARTS))


def load_split(path) -> Split:
    """! @brief Lit un fichier de split (JSON, UTF-8).

    @param path  Fichier JSON.
    @return Le split (non validé contre le disque : voir validate_split()).
    @throws ConfigError si le fichier est absent, illisible ou invalide.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"split introuvable : {path}") from None
    except (OSError, ValueError) as e:
        raise ConfigError(f"split illisible ({path.name}) : {e}") from e
    return split_from_dict(data)


def _overlaps(a: str, b: str) -> bool:
    """! @brief Vrai si deux dossiers relatifs sont égaux ou si l'un contient l'autre."""
    pa, pb = PurePosixPath(a).parts, PurePosixPath(b).parts
    n = min(len(pa), len(pb))
    return pa[:n] == pb[:n]


def validate_split(split: Split, root=None) -> Split:
    """! @brief Vérifie un split contre le disque.

    Chaque ensemble a au moins un dossier ; aucun dossier n'apparaît dans deux ensembles (ni ne contient
    un dossier d'un autre ensemble) ; chaque dossier existe sous @p root.
    @param split  Split à vérifier.
    @param root   Dossier des données ; None : config.TRAIN_DIR (lu à l'appel).
    @return Le même split.
    @throws ConfigError au premier problème, avec un message qui le nomme.
    """
    root = Path(root) if root is not None else Path(config.TRAIN_DIR)
    for part in PARTS:
        if not split.folders(part):
            what = "au moins un site entier doit être réservé au test" if part == "test" else "dossier attendu"
            raise ConfigError(f"split « {split.name} » : ensemble « {part} » vide ({what})")
    for i, a in enumerate(PARTS):
        for b in PARTS[i + 1:]:
            for fa in split.folders(a):
                for fb in split.folders(b):
                    if _overlaps(fa, fb):
                        raise ConfigError(f"split « {split.name} » : « {fa} » ({a}) et « {fb} » ({b}) se recouvrent ; "
                                          f"un dossier source n'appartient qu'à un seul ensemble")
    for part in PARTS:
        for f in split.folders(part):
            if not (root / f).is_dir():
                raise ConfigError(f"split « {split.name} » : dossier absent ({part}) : {root / f}")
    return split


def is_gray_rgb(path) -> bool:
    """! @brief Vrai si une image est en fait grise : mode sans couleur, ou trois canaux égaux.

    @param path  Fichier image.
    @return True pour une image sans information de couleur.
    """
    with Image.open(path) as img:
        if img.mode not in ("RGB", "RGBA", "P", "CMYK", "YCbCr", "LAB", "HSV"):
            return True
        a = np.asarray(img.convert("RGB"))
    return bool(np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]))


def split_images(split: Split, part: str, root=None, warn=None) -> list:
    """! @brief Images d'un ensemble d'un split.

    En RGB, une image dont les trois canaux sont égaux (ou sans couleur) est écartée avec un avertissement :
    elle n'est jamais comptée comme couleur.
    @param split  Split (validé ou non).
    @param part   @c "train", @c "val" ou @c "test".
    @param root   Dossier des données ; None : config.TRAIN_DIR (lu à l'appel).
    @param warn   Fonction appelée avec chaque avertissement ; None : print.
    @return Chemins des images, triés, sans doublon.
    @throws ValueError si l'ensemble est inconnu.
    """
    root = Path(root) if root is not None else Path(config.TRAIN_DIR)
    warn = warn or (lambda msg: print(msg, flush=True))
    paths = sorted({p for f in split.folders(part) for p in list_images(root / f)})
    if split.mode != "rgb":
        return paths
    kept, gray = [], []
    for p in paths:
        try:
            (gray if is_gray_rgb(p) else kept).append(p)
        except Exception as e:
            warn(f"ATTENTION : image illisible ignorée ({p.name}) : {e}")
    if gray:
        names = ", ".join(p.name for p in gray[:5]) + (" …" if len(gray) > 5 else "")
        warn(f"ATTENTION : {len(gray)} image(s) grise(s) écartée(s) de « {part} » en RGB : {names}")
    return kept


def splits_dir() -> Path:
    """! @brief Dossier des fichiers de split versionnés : splits/ à la racine du dépôt (config.ROOT lu à l'appel).

    @return Chemin du dossier (peut ne pas exister).
    """
    return Path(config.ROOT) / "splits"


def list_splits(folder=None) -> list:
    """! @brief Fichiers de split d'un dossier, triés par nom.

    @param folder  Dossier ; None : splits_dir().
    @return Chemins des fichiers @c *.json (liste vide si le dossier est absent).
    """
    folder = Path(folder) if folder is not None else splits_dir()
    return sorted(folder.glob("*.json")) if folder.is_dir() else []
