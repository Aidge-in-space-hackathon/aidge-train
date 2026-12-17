"""! @brief Splits des données : ce qui, dans data/train, sert à l'entraînement, à la validation et au test.

Un split est un fichier JSON, sans aucune image :

    {"name": "lunaire-v1", "mode": "gris",
     "train": ["change3-pcam/station-01"], "val": ["change3-pcam/station-02"], "test": ["curiosity/sol-0100"]}

Les entrées sont des dossiers ou des images, en chemins relatifs à data/train (config.TRAIN_DIR). Une entrée
n'apparaît que dans un seul ensemble et n'en contient pas une d'un autre ensemble ; chaque ensemble en a au
moins une. Deux clés facultatives : @c test_set nomme un jeu de test rangé hors de data/train (@c test peut alors être vide),
@c crop borne le côté des morceaux d'entraînement. Le mode @c "tous" vaut pour le gris et le RGB.

Les splits écrits à la main sont versionnés dans splits/ ; les splits automatiques (auto_split())
sont générés dans data/splits/, partagé entre l'interface et le worker.
Contrat : docs/conception_finetuning.md (§ 9). Module sans torch.
"""
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from . import config, viveris
from .training.config import MODES, ConfigError

## Ensembles d'un split, dans l'ordre.
PARTS = ("train", "val", "test")
## Clés obligatoires du fichier JSON.
KEYS = ("name", "mode") + PARTS
## Clés facultatives du fichier JSON.
OPTIONAL_KEYS = ("test_set", "crop")
## Mode d'un split valable en gris comme en RGB.
SPLIT_ALL = "tous"
## Extensions d'images reconnues (les mêmes que aidge_in_space.images.IMAGE_EXTS, sans importer torch).
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
## Part d'un split automatique réservée à la validation, et autant au test (au moins une entrée chacun).
AUTO_HELD_OUT = 0.1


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
    ## Mode d'image : @c "gris", @c "rgb" ou SPLIT_ALL.
    mode: str
    ## Dossiers d'entraînement, relatifs à data/train.
    train: tuple
    ## Dossiers de validation (évaluation pendant le fine-tuning).
    val: tuple
    ## Dossiers de test (jamais vus pendant le fine-tuning).
    test: tuple
    ## Jeu de test rangé hors de data/train (dossier de data), vide si le test est dans @c test.
    test_set: str = ""
    ## Côté maximal des morceaux d'entraînement, en pixels (0 : libre).
    crop: int = 0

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

    @param d  Dictionnaire avec les clés KEYS, et au choix OPTIONAL_KEYS.
    @return Le split (non validé contre le disque : voir validate_split()).
    @throws ConfigError si une clé manque ou est inconnue, ou si une valeur est invalide.
    """
    if not isinstance(d, dict):
        raise ConfigError("split : un objet JSON est attendu à la racine")
    unknown = [k for k in d if k not in KEYS + OPTIONAL_KEYS]
    if unknown:
        raise ConfigError(f"split : clé inconnue : {unknown[0]!r}")
    missing = [k for k in KEYS if k not in d]
    if missing:
        raise ConfigError(f"split : clé manquante : {missing[0]!r}")
    if not isinstance(d["name"], str) or not d["name"].strip():
        raise ConfigError(f"split : nom non vide attendu (reçu {d['name']!r})")
    if d["mode"] not in (*MODES, SPLIT_ALL):
        raise ConfigError(f"split : mode gris, rgb ou tous attendu (reçu {d['mode']!r})")
    test_set = d.get("test_set", "")
    if not isinstance(test_set, str) or any(c in test_set for c in "/\\:") or test_set.strip(".") != test_set:
        raise ConfigError(f"split : « test_set » doit être un nom de dossier simple (reçu {test_set!r})")
    crop = d.get("crop", 0)
    if isinstance(crop, bool) or not isinstance(crop, int) or crop < 0:
        raise ConfigError(f"split : « crop » doit être un entier positif ou nul (reçu {crop!r})")
    return Split(d["name"].strip(), d["mode"], *(_folder_list(p, d[p]) for p in PARTS), test_set, crop)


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


def _check_disjoint(split: Split):
    """! @brief Vérifie qu'aucune entrée n'est égale à une entrée d'un autre ensemble, ni contenue dedans.

    Le coût reste linéaire : un split automatique liste des milliers d'images.
    @param split  Split à vérifier.
    @throws ConfigError au premier recouvrement.
    """
    def overlap(a, part_a, b, part_b):
        """! @brief Erreur de recouvrement entre deux entrées."""
        return ConfigError(f"split « {split.name} » : « {a} » ({part_a}) et « {b} » ({part_b}) se recouvrent ; "
                           f"un dossier source n'appartient qu'à un seul ensemble")

    owner = {}
    for part in PARTS:
        for f in split.folders(part):
            other, other_part = owner.setdefault(PurePosixPath(f).parts, (f, part))
            if other_part != part:
                raise overlap(other, other_part, f, part)
    for key, (f, part) in owner.items():
        for n in range(len(key)):
            parent = owner.get(key[:n])
            if parent and parent[1] != part:
                raise overlap(*parent, f, part)


def validate_split(split: Split, root=None) -> Split:
    """! @brief Vérifie un split contre le disque.

    Chaque ensemble a au moins une entrée (le test peut être vide si et seulement si @c test_set est rempli, et
    le dossier de ce jeu n'est pas exigé) ; aucune entrée n'apparaît dans deux ensembles (ni ne contient
    une entrée d'un autre ensemble) ; chaque dossier ou image existe sous @p root.
    @param split  Split à vérifier.
    @param root   Dossier des données ; None : config.TRAIN_DIR (lu à l'appel).
    @return Le même split.
    @throws ConfigError au premier problème, avec un message qui le nomme.
    """
    root = Path(root) if root is not None else Path(config.TRAIN_DIR)
    for part in PARTS:
        if not split.folders(part) and not (part == "test" and split.test_set):
            what = "au moins un site entier doit être réservé au test" if part == "test" else "dossier attendu"
            raise ConfigError(f"split « {split.name} » : ensemble « {part} » vide ({what})")
    _check_disjoint(split)
    for part in PARTS:
        for f in split.folders(part):
            path = root / f
            if not (path.is_dir() or (path.suffix.lower() in IMAGE_EXTS and path.is_file())):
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
    found = set()
    for f in split.folders(part):
        path = root / f
        if path.suffix.lower() in IMAGE_EXTS and path.is_file():
            found.add(path)
        else:
            found.update(list_images(path))
    paths = sorted(found)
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


def auto_splits_dir(train_dir=None) -> Path:
    """! @brief Dossier des splits automatiques : splits/ à côté des jeux (data/splits).

    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR (lu à l'appel).
    @return Chemin du dossier (peut ne pas exister).
    """
    return Path(config.TRAIN_DIR if train_dir is None else train_dir).parent / "splits"


def list_splits(folder=None) -> list:
    """! @brief Fichiers de split d'un dossier, triés par nom.

    @param folder  Dossier ; None : splits_dir() puis auto_splits_dir().
    @return Chemins des fichiers @c *.json (liste vide si le dossier est absent).
    """
    folders = [Path(folder)] if folder is not None else [splits_dir(), auto_splits_dir()]
    return [p for d in folders if d.is_dir() for p in sorted(d.glob("*.json"))]


def auto_split(dataset: str, mode: str, train_dir=None) -> Path:
    """! @brief Découpe un jeu d'images en entraînement, validation et test, et écrit le split.

    Si le jeu est rangé en au moins trois sous-dossiers (sites, séquences) sans image à sa racine, des
    sous-dossiers entiers sont répartis, les derniers par ordre de nom allant à la validation puis au test.
    Sinon ce sont les images, dans un ordre pseudo-aléatoire reproductible (empreinte du chemin). La validation
    et le test reçoivent chacun AUTO_HELD_OUT des entrées, au moins une.
    En RGB, les images grises sont écartées avant le découpage.
    Le jeu Viveris fait exception : son split par source (splits/viveris.json) est toujours rendu tel quel, un
    découpage aléatoire séparerait des sources liées et prendrait un test dans le train.
    Le nom du fichier contient une empreinte du découpage : un split déjà écrit n'est jamais modifié, un jeu
    qui a changé en produit un nouveau.
    @param dataset    Nom du jeu (dossier de data/train).
    @param mode       @c "gris" ou @c "rgb".
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @return Chemin du fichier de split.
    @throws ConfigError si le jeu est absent ou contient moins de trois images utilisables.
    """
    train_dir = Path(config.TRAIN_DIR if train_dir is None else train_dir)
    if mode not in MODES:
        raise ConfigError(f"split : mode gris ou rgb attendu (reçu {mode!r})")
    if dataset == viveris.TRAIN_SET:
        path = splits_dir() / f"{viveris.TRAIN_SET}.json"
        if not path.is_file():
            raise ConfigError(f"split introuvable : {path}")
        return path
    root = train_dir / (dataset or "")
    if not dataset or not root.is_dir():
        raise ConfigError("Choisissez un jeu d'images pour le split automatique (ou ajoutez-en un avec "
                          "« Ajouter des images »).")
    images = list_images(root)
    if mode == "rgb":
        images = split_images(Split(dataset, mode, (dataset,), (), ()), "train", train_dir)
    if len(images) < len(PARTS):
        what = "en couleur " if mode == "rgb" else ""
        raise ConfigError(f"Jeu « {dataset} » : au moins {len(PARTS)} images {what}sont nécessaires pour le découper "
                          f"({len(images)} trouvée(s)).")
    relative = [p.relative_to(train_dir) for p in images]
    folders = sorted({"/".join(p.parts[:2]) for p in relative if len(p.parts) > 2})
    if len(folders) >= len(PARTS) and all(len(p.parts) > 2 for p in relative):
        units = folders
    else:
        units = sorted((p.as_posix() for p in relative), key=lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
    n = max(1, round(len(units) * AUTO_HELD_OUT))
    parts = {"train": sorted(units[:-2 * n]), "val": sorted(units[-2 * n:-n]), "test": sorted(units[-n:])}
    digest = hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:8]
    name = f"auto-{dataset}-{mode}-{digest}"
    path = auto_splits_dir(train_dir) / f"{name}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        tmp.write_text(json.dumps({"name": name, "mode": mode, **parts}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(path)
    return path
