"""! @brief Onglets « Entraîner » (avec l'ajout d'images) et « Suivre » de l'interface Gradio.

L'interface n'entraîne jamais elle-même : elle écrit des jobs dans la file (aidge_in_space.jobs.JobStore)
et lit leurs statuts, leurs métriques et leurs journaux. Toute la logique est dans des fonctions pures,
testables sans lancer Gradio ; les callbacks de build_tabs() n'en sont que de minces adaptateurs qui
convertissent les erreurs en messages simples (gr.Error, gr.Warning). Contrat : docs/conception_entrainement.md, § 2.7,
et docs/conception_finetuning.md, § 8 (les jobs sont des fine-tunings bmshj2018, FinetuneConfig).

Les actions sur un job (cancel_job, requeue_job, job_action, job_choices, worker_banner) servent aussi à l'onglet
5 (aidge_in_space.ui_optim) : elles tiennent compte du type du job (@c train ou @c optim).
"""
import copy
import functools
import http.client
import math
import os
import re
import shutil
import tarfile
import threading
import time
import unicodedata
import uuid
import zipfile
from pathlib import Path

import gradio as gr
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from . import config, pcam, ui_style, viveris
from .dataset_catalog import CATALOG, download_archive
from .images import IMAGE_EXTS, MODE_LABELS, list_images
from .jobs import STATUS_LABELS, JobStore, is_legacy
from .splits import AUTO_HELD_OUT, SPLIT_ALL, auto_split, list_splits, load_split, splits_dir, validate_split
from .training import augment as aug
from .training.imaging import to_8bit
from .training.config import BASES, LAMBDAS, PRESETS, FinetuneConfig, preset_configs, resolve_path, schedule_for

## Qualités CompressAI proposées (point de départ du fine-tuning).
QUALITY_CHOICES = list(LAMBDAS)
## Bases proposées : (libellé, clé de training.config.BASES).
BASE_CHOICES = [("Factorisé (voie carte)", "factorized"), ("Hyperprior (référence)", "hyperprior")]
## Choix de λ proposés (convention CompressAI) : ceux des qualités et ceux de l'échelle de débit minimal.
LAMBDA_CHOICES = sorted(set(LAMBDAS.values()) | {0.0009, 0.00045})
## Valeur du menu Split qui découpe le jeu d'images choisi (splits.auto_split()).
AUTO_SPLIT = "auto"
## Libellé de AUTO_SPLIT.
AUTO_SPLIT_LABEL = "Automatique (découpe le jeu d'images choisi)"
## Libellé du préréglage libre.
CUSTOM_PRESET = "Personnalisé"
## Libellé du préréglage qui repart d'un modèle déjà fine-tuné (il demande un checkpoint de départ).
RECOVERY_PRESET = "Récupération (repartir d'un modèle fine-tuné)"
## Libellé ajouté aux anciens entraînements Ballé 2017 (depuis zéro), lisibles mais non relançables.
LEGACY_LABEL = "historique (Ballé 2017)"
## Motif des checkpoints bmshj2018 dans config.CKPT_DIR (départ possible d'une récupération, après tri par clé).
FINETUNED_PATTERN = "bmshj2018-*.pt"
## Préréglages affichés -> clé de training.config.PRESETS, ou None (réglages libres).
PRESET_CHOICES = {"Test rapide (quelques minutes)": "test_rapide",
                  "Échelle de débit minimal (5 modèles)": "echelle_debit_minimal",
                  RECOVERY_PRESET: "recuperation",
                  CUSTOM_PRESET: None}
## Réglages du formulaire hors préréglage (ceux de FinetuneConfig par défaut).
FORM_DEFAULTS = {k: v for k, v in FinetuneConfig().to_dict().items()
                 if k in ("base", "quality", "steps", "batch_size", "lr", "crop", "n_patches", "seed")}
## Libellé de la ligne horizontale du modèle de base sur les courbes.
BASE_LINE_LABEL = "modèle de base"
## Capacité BRAM du Zynq-7020 retenue (voir config.BRAM_BYTES).
BRAM_BYTES = config.BRAM_BYTES
## Taille d'image pour l'estimation des MAC par pixel.
ESTIMATE_SHAPE = (256, 256)
## Côté minimal conseillé d'une image d'entraînement (avertissement en dessous).
MIN_SIDE = 256
## Taille maximale par défaut d'un envoi, en Mo (surchargée par AIDGE_MAX_UPLOAD_MB).
DEFAULT_MAX_UPLOAD_MB = 500
## Taille décompressée maximale d'une archive : ce facteur fois la limite d'envoi.
UNZIP_FACTOR = 2
## Nombre maximal de fichiers dans une archive.
MAX_ZIP_FILES = 50_000
## Noms réservés de Windows, refusés tels quels.
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                    *(f"LPT{i}" for i in range(1, 10))}
## Période de rafraîchissement de l'onglet Suivre, en secondes.
REFRESH_S = 5
## Code navigateur lancé après la conversion ONNX : télécharge le fichier reçu (valeur d'un gr.File).
ONNX_DOWNLOAD_JS = """(f) => {
    if (f && f.url) {
        const a = document.createElement("a");
        a.href = f.url;
        a.download = f.orig_name || "";
        document.body.appendChild(a);
        a.click();
        a.remove();
    }
    return [];
}"""
## Nombre de vignettes montrées par jeu d'images.
N_SAMPLES = 6
## Colonnes du tableau des entraînements.
TABLE_COLUMNS = ["n°", "nom", "auteur", "statut", "λ", "N", "mode", "progression (%)", "temps restant", "créé le"]
## Ce que traite chaque type de job, pour les messages (« les entraînements restent en attente »).
KIND_NOUNS = {"train": "entraînements", "optim": "optimisations Aidge"}
## Octets lus en fin de train.log pour en extraire les dernières lignes.
LOG_TAIL_BYTES = 65536
## Nombre maximal de messages d'avertissement affichés en fenêtre après un envoi.
MAX_WARNINGS = 5
## Copie par blocs de cette taille (octets).
_CHUNK = 1 << 20


# ---------------------------------------------------------------- jeux d'images

def max_upload_mb():
    """! @brief Taille maximale d'un envoi, en Mo.

    @return AIDGE_MAX_UPLOAD_MB (entier > 0) ou DEFAULT_MAX_UPLOAD_MB.
    @throws ValueError si la variable est mal formée.
    """
    raw = os.environ.get("AIDGE_MAX_UPLOAD_MB")
    if raw is None or not raw.strip():
        return DEFAULT_MAX_UPLOAD_MB
    try:
        value = int(raw.strip())
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"AIDGE_MAX_UPLOAD_MB mal formé : un entier strictement positif est attendu (reçu {raw!r})")
    return value


def safe_name(name, max_len=60):
    """! @brief Nom de dossier ou de fichier assaini (ASCII, sans séparateur ni point de tête).

    Exemples : @c "Lune LRO (été)" donne @c "Lune_LRO_ete", @c "../../etc" donne @c "etc", @c "con" donne @c "_con".
    @param name     Nom d'origine.
    @param max_len  Longueur maximale du résultat.
    @return Le nom assaini.
    @throws ValueError si le résultat est vide.
    """
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("._-")
    s = s[:max_len].rstrip("._-")
    if not s:
        raise ValueError(f"nom invalide : {name!r}")
    if s.split(".")[0].upper() in WINDOWS_RESERVED:
        s = "_" + s
    return s


class _Names:
    """! @brief Attribution de noms de fichiers libres dans un dossier, en temps amorti constant.

    Le contenu du dossier est lu une seule fois ; ensuite chaque nom de base garde en mémoire son prochain
    suffixe à essayer (@c stem, @c stem_2, @c stem_3…), si bien que n fichiers de même nom coûtent O(n).
    La comparaison ignore la casse (Windows). Aucun nom déjà présent n'est jamais rendu.
    """

    def __init__(self, folder):
        """! @brief Lit le contenu du dossier (vide s'il n'existe pas).
        @param folder  Dossier dont les noms sont réservés.
        """
        ## Dossier géré.
        self.folder = Path(folder)
        ## Noms (en minuscules) déjà pris.
        self._taken = {p.name.lower() for p in self.folder.iterdir()} if self.folder.is_dir() else set()
        ## Prochain indice à essayer, par nom complet en minuscules.
        self._next = {}

    def free(self, stem, suffix):
        """! @brief Réserve et renvoie le premier chemin libre folder/stem+suffix, puis stem_2, stem_3…
        @param stem    Nom sans extension.
        @param suffix  Extension avec le point.
        @return Le chemin réservé (le fichier n'est pas créé).
        """
        key = f"{stem}{suffix}".lower()
        k = self._next.get(key, 1)
        while True:
            name = f"{stem}{suffix}" if k == 1 else f"{stem}_{k}{suffix}"
            k += 1
            if name.lower() not in self._taken:
                break
        self._taken.add(name.lower())
        self._next[key] = k
        return self.folder / name


## Verrou qui sérialise le déplacement des fichiers préparés vers un jeu (deux envois simultanés).
_MOVE_LOCK = threading.Lock()
## Préfixe des dossiers de préparation d'un envoi (nom caché, ignoré par list_datasets).
STAGING_PREFIX = ".envoi-"


def _dangerous_member(info):
    """! @brief Indique si un membre d'archive est dangereux (chemin absolu, « .. », lien, chiffré).

    @param info  zipfile.ZipInfo du membre.
    @return Vrai si l'archive entière doit être refusée.
    """
    name = info.filename
    if name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return True
    if ".." in re.split(r"[/\\]", name):
        return True
    if ((info.external_attr >> 16) & 0o170000) == 0o120000:
        return True
    return bool(info.flag_bits & 0x1)


def _member_target(filename, names):
    """! @brief Choisit où écrire un membre d'archive, à plat, sous un nom assaini.

    @param filename  Nom du membre dans l'archive.
    @param names     _Names du dossier de destination.
    @return Couple (chemin réservé, None) pour une image, (None, message) pour un membre à ignorer.
    """
    parts = [p for p in re.split(r"[/\\]", filename) if p]
    base = parts[-1] if parts else ""
    if "__MACOSX" in parts or base.startswith("."):
        return None, f"« {filename} » ignoré (fichier système ou caché)."
    suffix = Path(base).suffix.lower()
    if suffix not in IMAGE_EXTS:
        return None, f"« {filename} » ignoré (ce n'est pas une image)."
    try:
        stem = safe_name(Path(base).stem)
    except ValueError:
        stem = "image"
    return names.free(stem, suffix), None


def _copy_member(src, target, total, max_total_bytes):
    """! @brief Copie en flux un membre d'archive, en comptant les octets réellement écrits (bombe d'archive).

    @param src              Flux binaire du membre.
    @param target           Fichier à écrire.
    @param total            Octets déjà extraits de l'archive.
    @param max_total_bytes  Taille décompressée maximale cumulée.
    @return Le nouveau total.
    @throws ValueError si la limite est dépassée.
    """
    with open(target, "wb") as out:
        while True:
            block = src.read(_CHUNK)
            if not block:
                return total
            total += len(block)
            if total > max_total_bytes:
                raise ValueError(f"archive refusée : taille décompressée supérieure à "
                                 f"{max_total_bytes / 2 ** 20:.0f} Mo")
            out.write(block)


def extract_zip(zip_path, dest, max_total_bytes, max_files=MAX_ZIP_FILES, names=None):
    """! @brief Extrait les images d'une archive zip, à plat, après contrôle de tous les membres.

    Aucun fichier n'est écrit avant que tous les noms aient été contrôlés (zip slip : chemins absolus,
    « .. », liens symboliques, archive chiffrée). La taille décompressée est bornée deux fois : sur les
    tailles déclarées, puis sur les octets réellement copiés (bombe zip).
    @param zip_path         Archive.
    @param dest             Dossier de destination (créé si besoin).
    @param max_total_bytes  Taille décompressée maximale cumulée.
    @param max_files        Nombre maximal de membres.
    @param names            _Names partagé entre plusieurs appels ; None : un nouveau, lu dans @c dest.
    @return Couple (images écrites, messages).
    @throws ValueError si l'archive est illisible, dangereuse ou trop grosse.
    """
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError):
        raise ValueError("archive zip illisible") from None
    written, messages = [], []
    with zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ValueError(f"archive refusée : {len(infos)} fichiers, au plus {max_files} autorisés")
        for info in infos:
            if _dangerous_member(info):
                raise ValueError(f"archive refusée : chemin dangereux « {info.filename} »")
        declared = sum(i.file_size for i in infos)
        if declared > max_total_bytes:
            raise ValueError(f"archive refusée : taille décompressée {declared / 2 ** 20:.0f} Mo "
                             f"supérieure à {max_total_bytes / 2 ** 20:.0f} Mo")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        names = names or _Names(dest)
        total = 0
        try:
            for info in infos:
                if info.is_dir():
                    continue
                target, message = _member_target(info.filename, names)
                if target is None:
                    messages.append(message)
                    continue
                written.append(target)             # enregistré avant l'écriture : nettoyé en cas d'échec
                with zf.open(info) as src:
                    total = _copy_member(src, target, total, max_total_bytes)
        except BaseException as e:
            for p in written:
                p.unlink(missing_ok=True)
            if isinstance(e, (zipfile.BadZipFile, RuntimeError, OSError, EOFError)):
                raise ValueError("archive zip illisible") from None
            raise
    return written, messages


def extract_tar(tar_path, dest, max_total_bytes, max_files=MAX_ZIP_FILES):
    """! @brief Extrait les images d'une archive tar (compressée ou non), à plat.

    Le contenu est lu en flux et écrit sous un nom assaini : ni les chemins de l'archive ni ses liens, ignorés,
    ne peuvent faire écrire hors de @p dest.
    @param tar_path         Archive.
    @param dest             Dossier de destination (créé si besoin).
    @param max_total_bytes  Taille décompressée maximale cumulée.
    @param max_files        Nombre maximal de membres.
    @return Couple (images écrites, messages).
    @throws ValueError si l'archive est illisible ou trop grosse.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    names, written, messages = _Names(dest), [], []
    total = 0
    try:
        with tarfile.open(tar_path) as tf:
            for i, info in enumerate(tf, start=1):
                if i > max_files:
                    raise ValueError(f"archive refusée : plus de {max_files} fichiers")
                if not info.isfile():
                    continue
                target, message = _member_target(info.name, names)
                if target is None:
                    messages.append(message)
                    continue
                written.append(target)             # enregistré avant l'écriture : nettoyé en cas d'échec
                total = _copy_member(tf.extractfile(info), target, total, max_total_bytes)
    except BaseException as e:
        for p in written:
            p.unlink(missing_ok=True)
        if isinstance(e, (tarfile.TarError, OSError, EOFError)):
            raise ValueError("archive tar illisible") from None
        raise
    return written, messages


def _check_image(path):
    """! @brief Vérifie qu'une image est lisible.

    @param path  Fichier image.
    @return (largeur, hauteur).
    @throws Exception si PIL ne sait pas la lire (y compris DecompressionBombError).
    """
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        return im.size


def _to_8bit_file(path):
    """! @brief Lit une image et la ramène à 8 bits si elle ne l'est pas.

    L'image ouverte est libérée avant le retour : Pillow projette parfois le fichier en mémoire (TIFF non
    compressé), ce qui empêcherait de le réécrire sous Windows.
    @param path  Fichier image.
    @return Couple (image 8 bits, format du fichier), ou (None, None) si l'image n'a pas besoin de conversion.
    """
    with Image.open(path) as im:
        fmt = im.format
        im.load()
        img8, changed = to_8bit(im)
    return (img8, fmt) if changed else (None, None)


def create_dataset(name, files, train_dir=None, max_upload_mb=None):
    """! @brief Crée (ou complète) un jeu d'images d'entraînement à partir de fichiers et d'archives zip.

    Tout est extrait et vérifié dans un dossier de préparation unique à l'envoi (@c .envoi-xxxx dans le dossier
    des jeux). Si quoi que ce soit échoue, seul ce dossier est supprimé : un jeu existant n'est pas modifié et
    deux envois simultanés ne s'effacent pas. En cas de succès, les images sont déplacées dans le jeu
    (créé si besoin) sans écraser aucun fichier (suffixe @c _2, @c _3…). Les images illisibles sont écartées,
    les images 16 bits ou flottantes sont converties en 8 bits (mise à l'échelle sur leur valeur maximale)
    et une image de moins de MIN_SIDE pixels de côté est gardée avec un avertissement.
    @param name           Nom du jeu (assaini).
    @param files          Chemins des fichiers envoyés (images ou zip).
    @param train_dir      Dossier des jeux ; None : config.TRAIN_DIR lu à l'appel.
    @param max_upload_mb  Taille maximale de l'envoi en Mo ; None : max_upload_mb().
    @return Couple (dossier du jeu, messages).
    @throws ValueError si le nom est invalide, s'il n'y a aucun fichier, si l'envoi est trop gros,
            si une archive est refusée ou si l'envoi ne contient aucune image valide.
    """
    folder_name = safe_name(name or "")
    paths = [Path(f) for f in (files or [])]
    if not paths:
        raise ValueError("Déposez au moins une image ou une archive zip.")
    limit_mb = globals()["max_upload_mb"]() if max_upload_mb is None else max_upload_mb
    sent = sum(p.stat().st_size for p in paths if p.exists())
    if sent > limit_mb * 2 ** 20:
        raise ValueError(f"Envoi trop gros : {sent / 2 ** 20:.0f} Mo, la limite est de {limit_mb} Mo.")
    root = Path(train_dir) if train_dir is not None else Path(config.TRAIN_DIR)
    dest = root / folder_name
    stage = root / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
    stage.mkdir(parents=True)
    messages, images = [], []
    unzip_budget = UNZIP_FACTOR * limit_mb * 2 ** 20
    try:
        names = _Names(stage)
        for p in paths:
            ext = p.suffix.lower()
            if ext == ".zip":
                got, msgs = extract_zip(p, stage, unzip_budget, names=names)
                unzip_budget -= sum(g.stat().st_size for g in got)
                images += got
                messages += msgs
            elif ext in IMAGE_EXTS:
                try:
                    stem = safe_name(p.stem)
                except ValueError:
                    stem = "image"
                target = names.free(stem, ext)
                shutil.copyfile(p, target)
                images.append(target)
            else:
                messages.append(f"« {p.name} » ignoré (ni image, ni archive zip).")
        valid, converted = [], 0
        for img in images:
            try:
                w, h = _check_image(img)
                img8, fmt = _to_8bit_file(img)
                if img8 is not None:
                    img8.save(img, format=fmt)
                    converted += 1
            except Exception:
                img.unlink(missing_ok=True)
                messages.append(f"« {img.name} » supprimé : image illisible.")
                continue
            valid.append(img)
            if min(w, h) < MIN_SIDE:
                messages.append(f"« {img.name} » fait {w} x {h} px (moins de {MIN_SIDE}) : elle sera agrandie.")
        if converted:
            messages.append(f"{converted} image{'s' if converted > 1 else ''} en 16 bits "
                            f"{'ont été converties' if converted > 1 else 'a été convertie'} en 8 bits "
                            f"(mise à l'échelle sur leur valeur maximale).")
        if not valid:
            raise ValueError("Aucune image valide dans les fichiers envoyés.")
        with _MOVE_LOCK:
            dest.mkdir(parents=True, exist_ok=True)
            final = _Names(dest)
            for img in valid:
                os.replace(img, final.free(img.stem, img.suffix))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return dest, messages


def _install_file_list(entry, stage, root, report):
    """! @brief Installe un jeu du catalogue fourni en liste de fichiers PCAM (une prise = un fichier).

    Pour une même prise, seul le meilleur niveau de la liste est téléchargé. Chaque fichier est vérifié,
    converti en PNG par pcam.import_products puis supprimé. Le jeu n'apparaît dans @p root qu'une fois complet.
    @param entry   CatalogEntry dont @c files n'est pas vide.
    @param stage   Dossier de préparation (vide, supprimé par l'appelant).
    @param root    Dossier des jeux.
    @param report  Fonction (fraction, description) de suivi.
    @return Dossier du jeu installé.
    @throws ValueError si un fichier est refusé (empreinte ou taille) ou si la place manque dans le jeu.
    @throws OSError si le réseau ou le disque échoue.
    """
    by_name = {Path(f.url).name: f for f in entry.files}
    chosen = pcam.choose_products([(Path(name), f.folder) for name, f in by_name.items()])
    total = sum(by_name[p.name].size_bytes for p, *_ in chosen)
    done = 0
    for path, station, shot, level in chosen:
        f = by_name[path.name]
        raw = stage / path.name
        download_archive(f, raw, lambda x, base=done: report((base + x * f.size_bytes) / total,
                                                             f"Téléchargement de {entry.key}"))
        pcam.import_products([(raw, station)], stage / "images")
        raw.unlink()
        done += f.size_bytes
    final = root / entry.key
    if final.is_dir():
        final.rmdir()    # dossier vide laissé par un essai précédent ; un dossier avec contenu n'arrive pas ici
    os.replace(stage / "images", final)
    return final


def install_catalog_dataset(key, train_dir=None, progress=None):
    """! @brief Télécharge un jeu du catalogue et l'installe dans le dossier des jeux.

    Un jeu déjà présent n'est pas retéléchargé. Sinon, l'archive est vérifiée, extraite dans un dossier de
    préparation, puis ses images passent par create_dataset (mêmes contrôles et même tout ou rien qu'un envoi).
    Un jeu Hugging Face (Viveris) est installé par viveris.install() et n'est présent qu'avec son jeu de test.
    Le dossier de préparation porte un nom fixe : s'il reste d'un arrêt brutal, le prochain essai le supprime.
    Appels à sérialiser pour un même jeu (concurrency_limit=1 côté Gradio).
    @param key        Clé de dataset_catalog.CATALOG.
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR lu à l'appel.
    @param progress   Fonction appelée avec (fraction ou None, description), ou None.
    @return Triplet (dossier du jeu, messages, vrai si le jeu vient d'être installé).
    @throws ValueError si le jeu est inconnu, si le disque manque de place ou si le téléchargement échoue.
    """
    entry = CATALOG.get(key)
    if entry is None:
        raise ValueError("Choisissez un jeu à télécharger.")
    root = Path(train_dir) if train_dir is not None else Path(config.TRAIN_DIR)
    dest = root / entry.key
    if dest.is_dir() and list_images(dest) and (not entry.repo_id or list_images(root.parent / viveris.TEST_SET)):
        return dest, [], False
    root.mkdir(parents=True, exist_ok=True)
    needed = entry.size_bytes + 2 * entry.unpacked_mb * 2 ** 20    # archive, images extraites, copie dans le jeu
    free = shutil.disk_usage(root).free
    if free < needed:
        raise ValueError(f"Pas assez de place sur le disque : {needed / 2 ** 30:.1f} Gio nécessaires, "
                         f"{free / 2 ** 30:.1f} Gio libres.")
    report = progress or (lambda *_: None)
    stage = root / f"{STAGING_PREFIX}telechargement-{entry.key}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    try:
        if entry.repo_id:
            return dest, viveris.install(entry, stage, root, report), True
        if entry.files:
            return _install_file_list(entry, stage, root, report), [], True
        archive = stage / "archive"
        download_archive(entry, archive, lambda f: report(f, f"Téléchargement de {entry.key}"))
        report(None, "Extraction et vérification des images")
        budget = (entry.unpacked_mb + 1) * 2 ** 20
        extract = extract_zip if zipfile.is_zipfile(archive) else extract_tar
        images, _ = extract(archive, stage / "images", budget, max_files=2 * entry.n_images + 100)
        archive.unlink()
        folder, messages = create_dataset(entry.key, images, train_dir=root, max_upload_mb=entry.unpacked_mb + 1)
    except (OSError, http.client.HTTPException) as e:
        raise ValueError(f"Échec du téléchargement de « {entry.key} » : {e}. Réessayez.") from None
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return folder, messages, True


def catalog_choices():
    """! @brief Jeux du catalogue pour un menu : couples (libellé, clé)."""
    return [(e.label, e.key) for e in CATALOG.values()]


def catalog_details(key):
    """! @brief Fiche d'un jeu du catalogue, en Markdown (vide si le jeu est inconnu)."""
    e = CATALOG.get(key)
    if e is None:
        return ""
    text = (f"{e.description}\n\n{e.n_images} images, téléchargement de {e.size_bytes / 10 ** 6:.0f} Mo. "
            f"Licence : {e.license}. [Source]({e.source})")
    if e.advice:
        text += f"\n\n**Conseil :** {e.advice}"
    return f"{text}\n\n**Source et citation :** {e.credit}" if e.credit else text


def list_datasets(train_dir=None):
    """! @brief Jeux d'images d'entraînement existants.

    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @return Liste triée par nom de dictionnaires @c name, @c path, @c n_images et @c samples (6 vignettes au plus).
    """
    root = Path(train_dir) if train_dir is not None else Path(config.TRAIN_DIR)
    out = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        imgs = list_images(d)
        if imgs:
            out.append({"name": d.name, "path": d, "n_images": len(imgs), "samples": imgs[:N_SAMPLES]})
    return out


def dataset_choices(train_dir=None):
    """! @brief Jeux d'entraînement pour un menu : couples (« nom (k images) », nom)."""
    return [(f"{d['name']} ({d['n_images']} images)", d["name"]) for d in list_datasets(train_dir)]


def dataset_samples(name, train_dir=None):
    """! @brief Vignettes d'un jeu : chemins d'images (liste vide si le jeu est absent)."""
    for d in list_datasets(train_dir):
        if d["name"] == name:
            return [str(p) for p in d["samples"]]
    return []


# ---------------------------------------------------------------- onglet Entraîner

@functools.lru_cache(maxsize=64)
def _estimate(mode, base, quality):
    """! @brief Calcul (mis en cache) de estimate()."""
    from .profiling import profile_module, summarize
    from .training.adapt import build_model
    from .training.config import channels
    in_ch = 1 if mode == "gris" else 3
    N, M = channels(quality)
    model = build_model(base, N, M, in_ch)
    s = summarize(profile_module(model.g_a, (1, in_ch) + ESTIMATE_SHAPE))
    params = int(s["paramètres"])
    mac_px = s["GMAC"] * 1e9 / (ESTIMATE_SHAPE[0] * ESTIMATE_SHAPE[1])
    fits = params <= BRAM_BYTES
    kib = params / 1024
    # Nombre avec une espace pour les milliers.
    def sp(v):
        return f"{v:,.0f}".replace(",", " ")

    md = (f"**Encodeur embarqué** (`g_a`, {MODE_LABELS[mode].lower()}, N={N}, M={M}) : **{sp(params)}** paramètres, "
          f"**{sp(mac_px)}** MAC par pixel, poids en INT8 : **{sp(kib)} Kio**.\n\n"
          f"Tient dans la mémoire BRAM du Zynq-7020 (environ {BRAM_BYTES / 1024:.0f} Kio) : "
          f"**{'oui' if fits else 'non'}**.")
    return {"params": params, "mac_per_pixel": float(mac_px), "int8_bytes": params, "int8_kib": kib,
            "bram_bytes": BRAM_BYTES, "fits_bram": fits, "markdown": md}


def estimate(mode, base, quality):
    """! @brief Coût de l'encodeur embarqué d'un réglage (paramètres, MAC par pixel, poids INT8, tient dans la BRAM).

    @param mode     @c "gris" ou @c "rgb".
    @param base     @c "factorized" ou @c "hyperprior" (seul g_a est compté).
    @param quality  Qualité CompressAI (1 à 8), qui fixe N et M.
    @return Dictionnaire @c params, @c mac_per_pixel, @c int8_bytes, @c int8_kib, @c bram_bytes, @c fits_bram, @c markdown.
    @throws ValueError si le mode, la base ou la qualité est invalide.
    """
    if mode not in MODE_LABELS:
        raise ValueError(f"mode invalide : {mode!r}")
    if base not in BASES:
        raise ValueError(f"base invalide : {base!r}")
    if isinstance(quality, bool) or not isinstance(quality, (int, float)) or quality not in LAMBDAS:
        raise ValueError(f"qualité : entier de 1 à 8 attendu (reçu {quality!r})")
    return dict(_estimate(mode, base, int(quality)))


def preset_values(preset):
    """! @brief Valeurs des champs du formulaire pour un préréglage.

    @param preset  Libellé d'un préréglage de PRESET_CHOICES.
    @return Dictionnaire @c quality, @c lambdas, @c steps, @c batch_size, @c lr, @c crop, @c n_patches, @c seed ;
            vide pour « Personnalisé ». @c lambdas est vide : λ de la qualité (ou ceux du préréglage, voir launch_jobs()).
    @throws ValueError si le préréglage est inconnu.
    """
    if preset not in PRESET_CHOICES:
        raise ValueError(f"préréglage inconnu : {preset!r}")
    key = PRESET_CHOICES[preset]
    if key is None:
        return {}
    p = PRESETS[key]
    first = {**FORM_DEFAULTS, **p["fields"], **p["jobs"][0]}
    out = {k: first[k] for k in ("quality", "steps", "batch_size", "lr", "crop", "n_patches", "seed")}
    out["lambdas"] = []
    return out


def needs_init_from(preset):
    """! @brief Vrai si le préréglage demande un checkpoint de départ (« Récupération »).

    @param preset  Libellé de PRESET_CHOICES, ou None.
    @return True pour le préréglage @c recuperation.
    """
    return PRESET_CHOICES.get(preset) == "recuperation"


def _start_kind(path):
    """! @brief Rôle d'un checkpoint comme départ de récupération : @c "pruned", @c "verified" ou None.

    Un checkpoint élagué (clé @c pruned non nulle) n'a pas de clé @c roundtrip : il est accepté pour cela. Un
    fine-tuné ne l'est que s'il porte un contrôle de bout en bout réussi (checkpoint final).
    @param path  Fichier du checkpoint.
    @return Couple (@c "pruned" ou @c "verified", détail N et M) ; None si illisible, périodique ou d'un autre format.
    """
    import torch
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        return None
    if not isinstance(ck, dict):
        return None
    pruned = ck.get("pruned")
    if isinstance(pruned, dict):
        return "pruned", f"N{pruned.get('N')} M{pruned.get('M')}"
    rt = ck.get("roundtrip")
    if isinstance(rt, dict) and rt.get("ok") is True:
        return "verified", ""
    return None


def finetuned_choices(ckpt_dir=None):
    """! @brief Checkpoints proposés au départ d'une récupération : élagués, et fine-tunés vérifiés.

    @param ckpt_dir  Dossier des checkpoints ; None : config.CKPT_DIR (lu à l'appel).
    @return Couples (libellé, chemin), triés par nom ; le libellé indique « élagué N.. M.. » ou « vérifié » ; chemins
            relatifs au dépôt (notation POSIX) si possible. Les fichiers illisibles et les checkpoints périodiques
            (sans @c roundtrip ni @c pruned) sont omis.
    """
    folder = Path(config.CKPT_DIR if ckpt_dir is None else ckpt_dir)
    try:
        paths = sorted(folder.glob(FINETUNED_PATTERN))
    except OSError:
        return []
    out = []
    for p in paths:
        kind = _start_kind(p)
        if kind is None:
            continue
        tag = f"élagué {kind[1]}" if kind[0] == "pruned" else "vérifié"
        out.append((f"{p.name} ({tag})", _portable_path(p)))
    return out


def split_choices(folder=None):
    """! @brief Splits proposés : couples (« nom (mode) », chemin relatif au dépôt).

    @param folder  Dossier des splits ; None : splits/ à la racine du dépôt.
    @return Liste de couples, triée par nom de fichier ; un fichier illisible est signalé dans son libellé.
    """
    out = []
    for path in list_splits(folder):
        try:
            s = load_split(path)
            label = f"{s.name} ({'gris ou couleur' if s.mode == SPLIT_ALL else s.mode})"
        except ValueError:
            label = f"{path.stem} (illisible)"
        out.append((label, _portable_path(path)))
    return out


def form_split_choices():
    """! @brief Choix du menu Split : le split automatique, puis ceux de split_choices().

    @return Liste de couples (libellé, valeur) ; la valeur du premier est AUTO_SPLIT.
    """
    return [(AUTO_SPLIT_LABEL, AUTO_SPLIT)] + split_choices()


def split_crop(split, dataset=None) -> int:
    """! @brief Côté maximal des morceaux imposé par le split choisi dans le formulaire.

    @param split    Valeur du menu Split (fichier, ou AUTO_SPLIT).
    @param dataset  Jeu d'images, utile au split automatique.
    @return Taille en pixels ; 0 si le split n'impose rien ou est illisible.
    """
    if split == AUTO_SPLIT:
        if dataset != viveris.TRAIN_SET:
            return 0
        split = splits_dir() / f"{viveris.TRAIN_SET}.json"
    if not split:
        return 0
    try:
        return load_split(resolve_path(str(split))).crop
    except ValueError:
        return 0


def fit_crop(split, dataset, preset, crop, forced) -> tuple:
    """! @brief « Taille des morceaux » à afficher quand le split, le jeu ou le préréglage change.

    @param split    Valeur du menu Split.
    @param dataset  Jeu d'images choisi.
    @param preset   Préréglage choisi.
    @param crop     Valeur actuelle du champ.
    @param forced   Vrai si le champ a été réglé par un split précédent.
    @return Couple (valeur du champ, nouveau @p forced). En quittant un split qui l'imposait, la valeur du
            préréglage revient.
    """
    limit = split_crop(split, dataset)
    if limit:
        return limit, True
    if forced:
        return preset_values(preset).get("crop", FORM_DEFAULTS["crop"]) if preset else FORM_DEFAULTS["crop"], False
    return crop, False


def strength_step(technique) -> float:
    """! @brief Pas du curseur d'intensité d'une technique : une puissance de dix, environ 1/50 de l'étendue.

    @param technique  aug.Technique avec intensité (@c has_strength).
    @return Pas du curseur (0,01 pour une étendue de 0,5 à 1 ; 1 pour 180 degrés).
    """
    span = (technique.strength_max or 1.0) - (technique.strength_min or 0.0)
    return float(10 ** math.floor(math.log10(max(span, 1e-6) / 50)))


def augment_from_form(factor, values) -> dict:
    """! @brief Dictionnaire d'augmentation construit depuis les champs du formulaire.

    @param factor  Facteur d'époque.
    @param values  Valeurs à plat, dans l'ordre de aug.TECHNIQUES : case, probabilité, puis intensité pour les
                   seules techniques qui en ont une.
    @return Dictionnaire au format de aug.default_augment() (non validé : launch_jobs() le fait).
    @throws ValueError si le facteur est vide ou si les valeurs ne correspondent pas aux techniques.
    """
    vals = list(values or [])
    out = {"factor": _num("facteur d'augmentation", factor)}
    i = 0
    for t in aug.TECHNIQUES:
        width = 3 if t.has_strength else 2
        if i + width > len(vals):
            raise ValueError("Réglages d'augmentation incomplets.")
        out[t.key] = {"on": bool(vals[i]), "p": vals[i + 1], "strength": vals[i + 2] if t.has_strength else 0.0}
        i += width
    if i != len(vals):
        raise ValueError("Réglages d'augmentation en trop.")
    return out


def augment_form_values(augment) -> list:
    """! @brief Valeurs des champs d'augmentation du formulaire pour un dictionnaire (inverse d'augment_from_form()).

    @param augment  Dictionnaire d'augmentation (validé ou non).
    @return Liste à plat : facteur, puis case, probabilité et (si la technique en a une) intensité de chaque
            technique, dans l'ordre des composants @c t_factor et @c aug_inputs. Une technique absente prend
            son réglage par défaut.
    """
    full = aug.validate_augment(augment)
    out = [full["factor"]]
    for t in aug.TECHNIQUES:
        e = full[t.key]
        out += [e["on"], e["p"]] + ([e["strength"]] if t.has_strength else [])
    return out


def augment_visibility(mode) -> list:
    """! @brief Techniques affichées pour un mode d'image.

    @param mode  @c "gris" ou @c "rgb".
    @return Un booléen par technique de aug.TECHNIQUES : vrai si elle s'applique dans ce mode.
    """
    return [mode in t.modes for t in aug.TECHNIQUES]


def train_bank_info(split, dataset=None, train_dir=None):
    """! @brief Images d'entraînement d'un split et indication « tuiles », pour calculer la banque de patchs.

    Une image de la taille des morceaux ne donne qu'un patch : le split le garantit quand il borne la taille des
    morceaux (@c crop non nul, comme Viveris). Les images d'autres jeux ne sont pas ouvertes pour le vérifier.
    @param split      Valeur du menu Split (fichier, ou AUTO_SPLIT).
    @param dataset    Jeu d'images, utile au split automatique.
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @return Couple (nombre d'images, vrai si ce sont des tuiles), ou None si le split ne peut pas être résolu.
    """
    n = count_train_images(split, dataset, train_dir)
    return None if n is None else (n, bool(split_crop(split, dataset)))


def count_train_images(split, dataset=None, train_dir=None):
    """! @brief Nombre d'images d'entraînement d'un split, compté sans ouvrir aucune image.

    Pour le split automatique d'un jeu (hors Viveris), le découpage n'est pas écrit : le nombre est celui du jeu
    moins la validation et le test (AUTO_HELD_OUT chacun). En RGB, les images grises écartées à l'entraînement
    ne sont pas retirées.
    @param split      Valeur du menu Split (fichier, ou AUTO_SPLIT).
    @param dataset    Jeu d'images, utile au split automatique.
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @return Nombre d'images, ou None si le split ne peut pas être résolu.
    """
    root = Path(train_dir) if train_dir is not None else Path(config.TRAIN_DIR)
    try:
        if split == AUTO_SPLIT:
            if dataset != viveris.TRAIN_SET:
                n = len(list_images(root / dataset)) if dataset else 0
                return n - 2 * max(1, round(n * AUTO_HELD_OUT)) if n >= 3 else None
            split = splits_dir() / f"{viveris.TRAIN_SET}.json"
        if not split:
            return None
        s = load_split(resolve_path(str(split)))
        n = sum(1 if (root / f).is_file() else len(list_images(root / f)) for f in s.train)
    except (ValueError, OSError):
        return None
    return n or None


def epoch_text(info, factor, steps, batch_size, n_patches) -> str:
    """! @brief Phrase d'époque (aug.epoch_summary) sur la banque réelle (aug.bank_size), ou « inconnu ».

    @param info        Couple de train_bank_info(), ou None.
    @param factor      Facteur d'augmentation.
    @param steps       Nombre de pas.
    @param batch_size  Taille du lot.
    @param n_patches   Nombre de morceaux gardés en mémoire.
    @return Texte pour le formulaire.
    """
    if info is None:
        return "Exemples d'entraînement par époque : inconnu (choisissez un jeu d'images et un split)."
    try:
        bank = aug.bank_size(info[0], int(n_patches), info[1])
        return aug.epoch_summary(bank, factor, steps, batch_size)["text"]
    except (TypeError, ValueError):
        return "Résumé de l'époque indisponible pour ces réglages."


def preview_paths(split, dataset, train_dir=None) -> list:
    """! @brief Images d'où tirer l'aperçu : celles du split choisi, sinon le dossier du jeu.

    @param split      Valeur du menu Split.
    @param dataset    Jeu d'images.
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @return Chemins (liste vide si rien n'est trouvé).
    """
    root = Path(train_dir) if train_dir is not None else Path(config.TRAIN_DIR)
    if split == AUTO_SPLIT and dataset == viveris.TRAIN_SET:
        split = splits_dir() / f"{viveris.TRAIN_SET}.json"
    if split and split != AUTO_SPLIT:
        try:
            s = load_split(resolve_path(str(split)))
            found = [p for f in s.train for p in ([root / f] if (root / f).is_file() else list_images(root / f))]
            if found:
                return found
        except (ValueError, OSError):
            pass
    return list_images(root / dataset) if dataset else []


def preview_images(split, dataset, mode, crop, seed, augment, train_dir=None, n=8) -> list:
    """! @brief Aperçu de l'augmentation : exemples transformés comme à l'entraînement, rien écrit sur disque.

    @param split      Valeur du menu Split.
    @param dataset    Jeu d'images.
    @param mode       @c "gris" ou @c "rgb".
    @param crop       Taille des morceaux.
    @param seed       Graine (celle du formulaire : même graine, même aperçu).
    @param augment    Dictionnaire d'augmentation (augment_from_form()).
    @param train_dir  Dossier des jeux ; None : config.TRAIN_DIR.
    @param n          Nombre d'exemples.
    @return Liste d'images PIL.
    @throws ValueError (dont ConfigError) si aucun jeu ou aucune image n'est disponible, ou si un réglage est invalide.
    """
    paths = preview_paths(split, dataset, train_dir)
    if not dataset and not paths:
        raise ValueError("Choisissez d'abord un jeu d'images (ou ajoutez-en un avec « Ajouter des images »).")
    if not paths:
        raise ValueError(f"Aucune image dans le jeu « {dataset} » : ajoutez-en pour voir un aperçu.")
    if mode not in MODE_LABELS:
        raise ValueError("Choisissez le mode (gris ou couleur).")
    return aug.preview(paths, augment, mode, _num("taille des morceaux", crop), _num("graine", seed), n)


def _portable_path(path):
    """! @brief Chemin relatif à config.ROOT en notation POSIX si possible, sinon absolu."""
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return str(p)


def _num(field, v):
    """! @brief Nombre d'un champ de formulaire (un flottant entier devient entier).

    @throws ValueError si la valeur est vide ou n'est pas un nombre.
    """
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{field} : un nombre est attendu.")
    return int(v) if float(v) == int(v) else v


def launch_jobs(store, name, author, split, mode, base, quality, lambdas, steps, batch_size, lr, crop,
                n_patches, seed, preset=None, train_dir=None, init_from=None, dataset=None, augment=None):
    """! @brief Crée les jobs de fine-tuning d'un formulaire (tout ou rien).

    Un job par λ coché (aucun λ coché : un job au λ de la qualité). Avec le préréglage à plusieurs jobs
    (« Échelle de débit minimal »), ce sont ses jobs (qualité et λ propres) qui sont créés, avec les autres
    réglages du formulaire. Toutes les configurations sont validées avant la première soumission.
    @param store       JobStore.
    @param name        Nom du run (obligatoire).
    @param author      Auteur (facultatif).
    @param split       Fichier de split (relatif au dépôt ou absolu), voir split_choices(), ou AUTO_SPLIT.
    @param mode        @c "gris" ou @c "rgb" (doit être celui du split, sauf split de mode « tous »).
    @param base        @c "factorized" ou @c "hyperprior".
    @param quality     Qualité CompressAI de départ (1 à 8).
    @param lambdas     Valeurs de λ (convention CompressAI, dédupliquées, triées) ; vide : λ de la qualité.
    @param steps       Nombre de pas.
    @param batch_size  Patchs par lot.
    @param lr          Pas d'apprentissage.
    @param crop        Côté des patchs (multiple de 64).
    @param n_patches   Patchs pré-extraits.
    @param seed        Graine.
    @param preset      Libellé de PRESET_CHOICES, ou None.
    @param train_dir   Dossier des données du split ; None : config.TRAIN_DIR.
    @param init_from   Checkpoint fine-tuné de départ ; obligatoire avec le préréglage de récupération, ignoré sinon.
    @param dataset     Jeu d'images découpé quand @p split vaut AUTO_SPLIT, ignoré sinon.
    @param augment     Dictionnaire d'augmentation (augment_from_form()), validé avec la configuration ; None :
                       réglage par défaut. Les préréglages ne le changent pas.
    @return Identifiants des jobs créés, dans l'ordre de création.
    @throws ValueError (dont ConfigError) si le nom est vide, si le split est absent, invalide ou d'un autre
            mode, ou si un réglage est invalide.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("Donnez un nom au run.")
    if mode not in MODE_LABELS:
        raise ValueError("Choisissez le mode (gris ou couleur).")
    if not split:
        raise ValueError("Choisissez un split (fichier splits/<nom>.json : dossiers d'entraînement, de "
                         "validation et de test).")
    if split == AUTO_SPLIT:
        split = str(auto_split(dataset, mode, train_dir))
    s = validate_split(load_split(resolve_path(split)), train_dir)
    if s.mode not in (mode, SPLIT_ALL):
        raise ValueError(f"Le split « {s.name} » est en mode {s.mode} : choisissez ce mode ou un autre split.")
    if s.crop and _num("crop", crop) > s.crop:
        raise ValueError(f"Le split « {s.name} » impose des morceaux de {s.crop} px au plus : réglez la « Taille "
                         "des morceaux ».")
    lams = sorted({float(_num("λ", v)) for v in (lambdas or [])}) or [None]
    steps = _num("nombre de pas", steps)
    common = {"name": name, "author": (author or "").strip(), "split": _portable_path(resolve_path(split)),
              "mode": mode, "base": base, "steps": steps, "batch_size": _num("batch", batch_size), "lr": lr,
              "crop": _num("crop", crop), "n_patches": _num("patchs", n_patches), "seed": _num("graine", seed),
              **schedule_for(steps)}
    if augment is not None:
        common["augment"] = augment
    key = PRESET_CHOICES.get(preset)
    if key == "recuperation":
        if not init_from:
            raise ValueError("Choisissez le modèle fine-tuné de départ de la récupération.")
        common["init_from"] = str(init_from)
    if key is not None and len(PRESETS[key]["jobs"]) > 1:
        configs = preset_configs(key, **common)
    else:
        q = _num("qualité", quality)
        configs = [FinetuneConfig.from_dict({**common, "quality": q, "lmbda": lam}) for lam in lams]
    return [store.submit(c.to_job()) for c in configs]


def format_duration(seconds):
    """! @brief Durée lisible : @c "-" (inconnue), @c "< 1 min", @c "12 min" ou @c "2 h 05 min"."""
    if seconds is None:
        return "-"
    if seconds < 60:
        return "< 1 min"
    if seconds < 3600:
        return f"{int(seconds // 60)} min"
    return f"{int(seconds // 3600)} h {int(seconds % 3600 // 60):02d} min"


def job_progress(job, metrics_train, now):
    """! @brief Progression d'un job et temps restant estimé.

    @param job            Le job.
    @param metrics_train  Métriques @c train du job (JobStore.metrics).
    @param now            Heure courante (secondes Unix).
    @return Couple (progression en %, secondes restantes ou None). Le temps restant n'existe que pour un job
            en cours qui a déjà écrit une métrique.
    """
    pct = 100.0 if job.status == "done" else round(100 * job.last_step / max(1, job.steps), 1)
    eta = None
    if job.status == "running" and metrics_train:
        last = metrics_train[-1]
        if "eta_s" in last:
            eta = max(0.0, float(last["eta_s"]) - (now - float(last["created_at"])))
    return pct, eta


def status_label(job):
    """! @brief Statut affiché d'un job (avec la demande d'annulation en cours)."""
    if job.status == "running" and job.cancel_requested:
        return "Annulation demandée"
    return STATUS_LABELS[job.status]


def job_title(job):
    """! @brief Nom affiché d'un job : celui du run, suivi de LEGACY_LABEL pour un ancien entraînement Ballé 2017."""
    return f"{job.name} [{LEGACY_LABEL}]" if is_legacy(job) else job.name


def lmbda_text(v):
    """! @brief λ affiché sans zéros inutiles."""
    return f"{v:g}"


## Statuts d'un job en attente, en cours ou relançable : toujours visibles, quel que soit leur âge.
OPEN_STATUSES = ("queued", "running", "failed", "cancelled", "interrupted")
## Nombre de jobs récents toujours listés.
RECENT_JOBS = 200


def visible_jobs(store, kind=None):
    """! @brief Jobs à afficher : les RECENT_JOBS plus récents et tous les jobs non terminés, sans doublon.

    @param store  JobStore.
    @param kind   Type de job (« train », « optim ») ; None : tous, par exemple pour détecter les jobs terminés.
    @return Liste de Job, id décroissant.
    """
    jobs = {j.id: j for j in store.list_jobs(limit=RECENT_JOBS, kind=kind)}
    jobs.update({j.id: j for j in store.list_jobs(limit=None, statuses=OPEN_STATUSES, kind=kind)})
    return [jobs[k] for k in sorted(jobs, reverse=True)]


def format_date(seconds):
    """! @brief Date locale lisible (« 2026-11-03 14:05 »), ou « - » si elle est inconnue."""
    return "-" if seconds is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


def jobs_table(store, now=None):
    """! @brief Tableau des entraînements, du plus récent au plus ancien. Les optimisations Aidge sont dans l'onglet 5.

    @param store  JobStore.
    @param now    Heure courante ; None : time.time().
    @return DataFrame aux colonnes TABLE_COLUMNS.
    """
    now = time.time() if now is None else now
    rows = []
    for job in visible_jobs(store, "train"):
        train = store.metrics(job.id, "train") if job.status == "running" else []
        pct, eta = job_progress(job, train, now)
        rows.append({"n°": job.id, "nom": job_title(job), "auteur": job.author, "statut": status_label(job),
                     "λ": lmbda_text(job.lmbda), "N": job.N, "mode": "gris" if job.in_ch == 1 else "rgb",
                     "progression (%)": pct, "temps restant": format_duration(eta), "créé le": format_date(job.created_at)})
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def job_choices(store, kind="train"):
    """! @brief Jobs d'un type pour un menu : couples (« n°12 · nom · λ=2048 · En cours », identifiant).

    @param store  JobStore.
    @param kind   Type de job : « train » pour l'onglet Suivre, « optim » pour l'onglet 5.
    @return Liste de couples, du plus récent au plus ancien.
    """
    return [(f"n°{j.id} · {job_title(j)} · λ={lmbda_text(j.lmbda)} · {status_label(j)}", j.id)
            for j in visible_jobs(store, kind)]


def log_tail(path, n_lines):
    """! @brief Dernières lignes non vides d'un journal ; « (journal vide) » s'il est absent ou vide.

    @param path     Fichier journal (seuls ses LOG_TAIL_BYTES derniers octets sont lus).
    @param n_lines  Nombre de lignes à garder.
    @return Texte des lignes, séparées par des sauts de ligne.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - LOG_TAIL_BYTES))
            data = f.read()
    except OSError:
        return "(journal vide)"
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln for ln in text.split("\n") if ln.strip()]
    return "\n".join(lines[-n_lines:]) if lines else "(journal vide)"


def split_eval(metrics):
    """! @brief Sépare les évaluations de la ligne du modèle de base.

    @param metrics  Métriques d'un job (JobStore.metrics).
    @return Couple (évaluations du fine-tuning, évaluation du modèle de base ou None). Cette dernière est la
            métrique @c eval portant @c "reference": @c "base" (pas 0) ; elle est tracée en ligne horizontale.
    """
    ev = [m for m in metrics if m["kind"] == "eval" and m.get("reference") != "base"]
    base = next((m for m in metrics if m["kind"] == "eval" and m.get("reference") == "base"), None)
    return ev, base


def _curves(metrics):
    """! @brief Figure (perte, débit, PSNR, plus MS-SSIM si mesuré) à partir des métriques d'un job.

    Le modèle de base (évaluation au pas 0) est une ligne horizontale pointillée sur les courbes de débit,
    de PSNR et de MS-SSIM ; l'axe MS-SSIM n'existe que si une évaluation en porte la valeur.
    """
    train = [m for m in metrics if m["kind"] == "train"]
    ev, base = split_eval(metrics)
    source = ev[-1].get("source") if ev else None
    ev_label = {"kodak": "Kodak (arrondi)", "val": "images de validation (arrondi)",
                "eval": "images d'évaluation (arrondi)"}.get(source, "jeu d'entraînement (arrondi)")
    has_ssim = any(m.get("ms_ssim") is not None for m in ev + ([base] if base else []))
    fig = Figure(figsize=(16 if has_ssim else 12, 3.4))
    axes = fig.subplots(1, 4 if has_ssim else 3)
    ax_l, ax_b, ax_p = axes[:3]
    steps = [m["step"] for m in train]
    ax_l.plot(steps, [m["loss"] for m in train], color="tab:blue")
    ax_l.set_title("Perte")
    ax_b.plot(steps, [m["bpp"] for m in train], color="tab:blue", label="entraînement (bruit)")
    ax_p.plot(steps, [m["psnr"] for m in train], color="tab:blue", label="entraînement (bruit)")
    if ev:
        ax_b.plot([m["step"] for m in ev], [m["bpp"] for m in ev], "o-", color="tab:orange", label=ev_label)
        ax_p.plot([m["step"] for m in ev], [m["psnr"] for m in ev], "o-", color="tab:orange", label=ev_label)
    ax_b.set_title("Débit (bpp)")
    ax_p.set_title("PSNR (dB)")
    plots = [(ax_b, "bpp"), (ax_p, "psnr")]
    if has_ssim:
        ax_s = axes[3]
        pts = [m for m in ev if m.get("ms_ssim") is not None]
        ax_s.plot([m["step"] for m in pts], [m["ms_ssim"] for m in pts], "o-", color="tab:orange", label=ev_label)
        ax_s.set_title("MS-SSIM")
        plots.append((ax_s, "ms_ssim"))
    if base:
        for ax, key in plots:
            if base.get(key) is not None:
                ax.axhline(base[key], color="tab:gray", linestyle="--", label=BASE_LINE_LABEL)
    for ax in axes:
        ax.set_xlabel("pas")
        ax.grid(alpha=0.3)
    if train or ev or base:
        for ax, _ in plots:
            ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _summary(job):
    """! @brief Synthèse Markdown d'un entraînement : statut, réglages, checkpoint, erreur."""
    c = job.config
    lines = [f"**n°{job.id} · {job_title(job)}** ({job.author or 'auteur inconnu'}) : **{status_label(job)}**, "
             f"pas {job.last_step} sur {job.steps}.",
             f"- Réglages : {'gris' if job.in_ch == 1 else 'RGB'}, N={job.N}, λ={lmbda_text(job.lmbda)}, "
             f"batch {c.get('batch_size', '?')}, lr {c.get('lr', '?')}, patchs {c.get('crop', '?')} px, "
             f"graine {c.get('seed', '?')}.",
             f"- Images d'entraînement : `{c.get('train_dir', '?')}`."]
    if job.ckpt_path:
        lines.append(f"- Checkpoint : `{job.ckpt_path}`.")
    if job.error:
        lines.append(f"- Message d'erreur :\n\n```\n{job.error}\n```")
    return "\n".join(lines)


def job_details(store, job_id, n_log_lines=50):
    """! @brief Détail d'un entraînement : courbes, fin du journal, synthèse.

    @param store        JobStore.
    @param job_id       Identifiant, ou None.
    @param n_log_lines  Nombre de lignes de train.log à renvoyer.
    @return Triplet (figure matplotlib, texte du journal, Markdown de synthèse) ; (None, "", invitation)
            si @p job_id est None.
    @throws KeyError si le job est inconnu.
    """
    if job_id is None:
        return None, "", "Sélectionnez un job."
    job = store.get(int(job_id))
    metrics = store.metrics(job.id)
    return _curves(metrics), log_tail(store.job_dir(job.id) / "train.log", n_log_lines), _summary(job)


def job_model_file(store, job_id):
    """! @brief Checkpoint à télécharger pour un job.

    @param store   JobStore.
    @param job_id  Identifiant du job, ou None.
    @return Chemin du checkpoint s'il existe sur le disque, sinon None (job inconnu, pas encore de checkpoint).
    """
    if job_id is None:
        return None
    try:
        path = store.get(int(job_id)).ckpt_path
    except KeyError:
        return None
    return str(path) if path and Path(path).is_file() else None


def job_onnx_file(store, job_id):
    """! @brief Convertit en ONNX l'encodeur du checkpoint d'un job, pour le téléchargement.

    Le fichier, `<nom du checkpoint>_encodeur.onnx`, est écrit dans le sous-dossier `onnx` du dossier du
    checkpoint (Gradio ne sert que config.CKPT_DIR) et réutilisé tant que le checkpoint n'a pas changé (aidge_in_space.backends.export_checkpoint_encoder).
    @param store   JobStore.
    @param job_id  Identifiant du job, ou None.
    @return Chemin du fichier ONNX.
    @throws ValueError avec un message pour l'utilisateur : pas de job choisi, job inconnu, pas encore
            de checkpoint, ou conversion impossible.
    """
    if job_id is None:
        raise ValueError("Sélectionnez d'abord un entraînement.")
    try:
        job = store.get(int(job_id))
    except KeyError:
        raise ValueError("Ce job n'existe plus.") from None
    ckpt = job_model_file(store, job.id)
    if ckpt is None:
        raise ValueError("Pas encore de modèle à convertir : attendez le premier point de sauvegarde.")
    from . import backends                             # importe torch : seulement au premier clic
    dest = Path(ckpt).parent / "onnx" / f"{Path(ckpt).stem}_encodeur.onnx"
    try:
        return str(backends.export_checkpoint_encoder(ckpt, dest))
    except Exception as e:
        raise ValueError(f"Conversion en ONNX impossible : {e}") from e


def cancel_job(store, job_id, confirmed):
    """! @brief Annule un job après confirmation.

    @param store      JobStore.
    @param job_id     Identifiant du job.
    @param confirmed  Case de confirmation cochée.
    @return Message de confirmation.
    @throws ValueError si la confirmation manque ou si le job est déjà terminé.
    @throws KeyError si le job est inconnu.
    """
    if not confirmed:
        raise ValueError("Cochez la case de confirmation pour annuler.")
    kind = store.get(int(job_id)).kind
    result = store.cancel(int(job_id))
    if result == "cancelled":
        return f"Le job n°{job_id} était en attente : il est annulé."
    if kind == "optim":
        return f"Annulation demandée pour le job n°{job_id} : il s'arrêtera à la fin de l'étape en cours."
    return f"Annulation demandée pour le job n°{job_id} : il s'arrêtera dans quelques secondes."


def requeue_job(store, job_id):
    """! @brief Remet en file un job en échec, annulé ou interrompu.

    Un entraînement reprend à son dernier checkpoint ; une optimisation Aidge recommence depuis le début.
    @param store   JobStore.
    @param job_id  Identifiant du job.
    @return Message de confirmation.
    @throws ValueError si le job n'est pas relançable, ou si c'est un ancien entraînement Ballé 2017 (historique).
    @throws KeyError si le job est inconnu.
    """
    job = store.get(int(job_id))
    if is_legacy(job):
        raise ValueError(f"Ce job est un ancien entraînement Ballé 2017 ({LEGACY_LABEL}) : il ne peut plus être "
                         "relancé. Lancez un nouveau fine-tuning depuis l'onglet 1. Fine-tuner.")
    kind = job.kind
    store.requeue(int(job_id))
    if kind == "optim":
        return f"Le job n°{job_id} est de nouveau en attente : l'optimisation recommencera depuis le début."
    return f"Le job n°{job_id} est de nouveau en attente : il reprendra à son dernier point de sauvegarde."


def job_action(action, store, job_id, *args, missing="Sélectionnez d'abord un entraînement."):
    """! @brief Adaptateur Gradio commun des actions sur un job (cancel_job, requeue_job, duplicate_config).

    @param action   Fonction pure appelée comme @c action(store, job_id, *args).
    @param store    JobStore.
    @param job_id   Job choisi, ou None.
    @param args     Arguments suivants de @p action.
    @param missing  Message quand aucun job n'est choisi.
    @return Le résultat de @p action.
    @throws gradio.Error avec un message simple si aucun job n'est choisi, si l'action est refusée ou si le job a disparu.
    """
    if job_id is None:
        raise gr.Error(missing)
    try:
        return action(store, job_id, *args)
    except (ValueError, KeyError) as e:
        raise gr.Error(str(e.args[0]) if isinstance(e, ValueError) else "Ce job n'existe plus.") from None


def duplicate_config(store, job_id):
    """! @brief Valeurs du formulaire de fine-tuning pour refaire un job avec les mêmes réglages.

    @param store   JobStore.
    @param job_id  Identifiant du job.
    @return Dictionnaire @c name (« nom (copie) »), @c author, @c split, @c mode, @c preset, @c base, @c quality,
            @c lambdas, @c steps, @c batch_size, @c lr, @c crop, @c n_patches, @c seed, @c init_from, et @c augment
            (celui du job ; @c legacy_augment() pour un job enregistré avant l'augmentation).
    @throws KeyError si le job est inconnu.
    @throws ValueError si le job est une optimisation Aidge, ou un ancien entraînement Ballé 2017 (historique).
    """
    job = store.get(int(job_id))
    if job.kind == "optim":
        raise ValueError("Ce job est une optimisation Aidge : réglez-la dans l'onglet 5.")
    if is_legacy(job):
        raise ValueError("Ce job est un ancien entraînement Ballé 2017 (historique) : ses réglages ne s'appliquent "
                         "plus au fine-tuning.")
    c = FinetuneConfig.from_job(job.config)
    return {"name": f"{job.name} (copie)", "author": job.author, "split": c.split, "mode": c.mode,
            "preset": CUSTOM_PRESET, "base": c.base, "quality": c.quality, "lambdas": [c.effective_lmbda],
            "steps": c.steps, "batch_size": c.batch_size, "lr": c.lr, "crop": c.crop, "n_patches": c.n_patches,
            "seed": c.seed, "init_from": c.init_from or None, "augment": copy.deepcopy(c.augment)}


def worker_banner(store, kind="train"):
    """! @brief Message sur la présence d'un worker, avec la marche à suivre s'il n'y en a pas.

    @param store  JobStore.
    @param kind   Type de job suivi par l'onglet (« train », « optim ») : il choisit les mots du message.
    @return Texte Markdown. L'alerte sur les temps faussés porte sur tous les jobs en cours, quel que soit leur type.
    """
    noun = KIND_NOUNS.get(kind, "jobs")
    if store.worker_alive():
        msg = f"🟢 **Worker actif.** Les {noun} en file sont pris en charge."
    else:
        msg = (f"🔴 **Aucun worker actif : les {noun} restent en attente.** Double-cliquez sur "
               "`scripts\\lancer_plateforme.bat`, ou lancez `docker compose up worker`.")
    running = {j.kind for j in store.list_jobs(limit=None, statuses=("running",))}
    if running:
        what = "Un entraînement" if running == {"train"} else ("Une optimisation Aidge" if running == {"optim"} else "Un job")
        msg += (f"\n\n⚠️ {what} est en cours sur cette machine : les temps mesurés dans les onglets Tester "
                "et Valider seront faussés tant qu'il tourne.")
    return msg


def new_done_jobs(store, seen):
    """! @brief Détecte les jobs qui viennent de se terminer.

    @param store  JobStore.
    @param seen   Identifiants des jobs terminés déjà connus ; None au premier appel.
    @return Couple (identifiants des jobs terminés, vrai s'il y en a de nouveaux). Jamais vrai au premier appel.
    """
    done = {j.id for j in visible_jobs(store) if j.status == "done"}
    return done, (seen is not None and bool(done - seen))


## Jobs terminés pris en compte par le dernier rechargement des codecs (None : jamais). État du registre de codecs,
## partagé par toutes les sessions du serveur.
_codecs_loaded = None
## Verrou : un seul rechargement à la fois pour toute l'app.
_codecs_lock = threading.Lock()


def mark_codecs_loaded(done):
    """! @brief Enregistre l'ensemble des jobs terminés couverts par le registre de codecs actuel.

    @param done  Identifiants des jobs terminés (ensemble).
    """
    global _codecs_loaded
    with _codecs_lock:
        _codecs_loaded = frozenset(done)


def codecs_stale(done, loaded):
    """! @brief Vrai si le registre de codecs ne couvre pas l'ensemble courant des jobs terminés.

    @param done    Identifiants des jobs terminés à l'instant.
    @param loaded  Identifiants pris en compte par le dernier rechargement (None : jamais rechargé).
    @return Vrai si @p loaded est None ou diffère de @p done.
    """
    return loaded is None or frozenset(done) != loaded


def codec_updates(done, mode_value, reload_fn, menus_fn, n_outputs):
    """! @brief Mises à jour des menus de codecs d'une session, avec au plus un rechargement par changement.

    Si le registre est périmé (voir codecs_stale), @p reload_fn (qui relance discover()) est appelée une seule
    fois pour toute l'app, sous verrou ; les autres sessions n'ont qu'à relire le registre via @p menus_fn.
    @param done        Identifiants des jobs terminés à l'instant.
    @param mode_value  Mode courant de la session.
    @param reload_fn   Rechargement complet des codecs (renvoie les mises à jour des menus).
    @param menus_fn    Relecture du registre sans redécouverte ; None : rien à mettre à jour hors rechargement.
    @param n_outputs   Nombre de composants de sortie (pour les gr.update vides).
    @return Tuple de @p n_outputs gr.update.
    """
    global _codecs_loaded
    with _codecs_lock:
        if codecs_stale(done, _codecs_loaded):
            out = tuple(reload_fn(mode_value))
            _codecs_loaded = frozenset(done)
            return out
    if menus_fn is None:
        return tuple(gr.update() for _ in range(n_outputs))
    return tuple(menus_fn(mode_value))


def choice_update(choices, current):
    """! @brief gr.update d'un menu : nouveaux choix, valeur courante gardée si elle existe encore.

    @param choices  Liste de couples (libellé, valeur).
    @param current  Valeur actuellement choisie dans la session.
    @return gr.update(choices, value) ; sans valeur courante valide, la première valeur (ou None).
    """
    values = [v for _, v in choices]
    return gr.update(choices=choices, value=current if current in values else (values[0] if values else None))


# ---------------------------------------------------------------- assemblage Gradio

def _form_updates(vals, store_choices_ds):
    """! @brief gr.update pour chaque champ du formulaire à partir d'un dictionnaire de valeurs.

    @param vals              Dictionnaire de valeurs (clés absentes : champ inchangé).
    @param store_choices_ds  Splits existants (chemins ; un split absent laisse le champ inchangé).
    @return Liste de gr.update dans l'ordre FORM_KEYS.
    """
    out = []
    for k in FORM_KEYS:
        if k not in vals or (k == "split" and vals[k] not in store_choices_ds):
            out.append(gr.update())
        elif k == "lambdas":
            out.append(gr.update(choices=sorted(set(LAMBDA_CHOICES) | set(vals[k])), value=vals[k]))
        else:
            out.append(gr.update(value=vals[k]))
    return out


## Champs du formulaire de fine-tuning, dans l'ordre des composants.
FORM_KEYS = ["preset", "name", "author", "split", "mode", "base", "quality", "lambdas", "steps", "batch_size",
             "lr", "crop", "n_patches", "seed", "init_from"]


def _initial_estimate(vals):
    """! @brief Encart d'estimation initial du formulaire (texte vide si le calcul échoue)."""
    try:
        return estimate("gris", vals.get("base", "factorized"), vals["quality"])["markdown"]
    except Exception:
        return ""


def build_tabs(store=None, tabs=None):
    """! @brief Crée les onglets « 1. Fine-tuner » et « 2. Suivre » (à appeler dans le gr.Tabs de l'app).

    Les onglets suivants, créés après ceux-ci par l'app, sont reliés ensuite par la fonction renvoyée.
    @param store  JobStore ; None : JobStore() créé ici.
    @param tabs   gr.Tabs de l'app ; s'il est fourni, « Lancer » ouvre l'onglet Suivre, « Dupliquer » l'onglet
                  Entraîner et « Tester ce modèle » l'onglet Tester.
    @return Fonction @c connect(mode, reload_outputs, reload_fn, menus_fn, open_model_fn, open_model_outputs), à
            appeler une fois tous les onglets créés. @c mode est le gr.Radio d'entrée de @c reload_fn ; @c reload_fn
            (rechargement des codecs : reçoit le mode, renvoie un tuple de gr.update pour @c reload_outputs) et
            @c menus_fn (idem sans redécouvrir les codecs) rafraîchissent les menus ; @c open_model_fn reçoit le
            chemin du checkpoint d'un job et renvoie les gr.update de @c open_model_outputs.

    Les choix calculés à la construction sont rafraîchis à chaque chargement de session (événement @c load du
    gr.Blocks courant) et, pour les jeux, à l'ouverture de l'onglet Fine-tuner.
    """
    store = store or JobStore()
    mark_codecs_loaded({j.id for j in visible_jobs(store) if j.status == "done"})
    ds_choices = dataset_choices()
    ds_names = [v for _, v in ds_choices]
    sp_choices = form_split_choices()
    first = {**FORM_DEFAULTS, **preset_values(next(iter(PRESET_CHOICES)))}
    limit0 = split_crop(AUTO_SPLIT, ds_names[0] if ds_names else None)
    count0 = train_bank_info(AUTO_SPLIT, ds_names[0] if ds_names else None)
    if limit0:
        first["crop"] = limit0
    nav = [tabs] if tabs is not None else []
    jobs0 = job_choices(store)

    # Mise à jour de la sélection d'onglet (liste vide sans gr.Tabs).
    def go(tab_id):
        return [gr.Tabs(selected=tab_id)] if tabs is not None else []

    # ------------------------------------------------ Entraîner
    with gr.Tab("1. Fine-tuner", id="entrainement") as tab_train:
        ui_style.intro("**Spécialisez un modèle de compression pré-entraîné (Ballé 2018) sur vos images.** Partez d'un "
                       "préréglage, choisissez un split, ajustez si besoin, puis lancez. Un modèle est fine-tuné pour "
                       "chaque λ coché (aucun : le λ de la qualité).",
                       "l'onglet **2. Suivre** s'ouvre tout seul pour montrer la progression.")
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with ui_style.card("Point de départ"):
                    t_preset = gr.Radio(list(PRESET_CHOICES), value=next(iter(PRESET_CHOICES)), label="Préréglage",
                                        info="Remplit les réglages ; vous pouvez ensuite les modifier. L'échelle de "
                                        "débit crée 5 modèles d'une même série.")
                    t_init = gr.Dropdown(finetuned_choices(), value=None, visible=False, label="Modèle fine-tuné de départ",
                                         info="Checkpoint (bmshj2018-..._ft<n>.pt) dont la récupération repart.")
                    with gr.Row():
                        t_name = gr.Textbox(label="Nom du run", placeholder="lune-essai-1",
                                            info="Regroupe les modèles de cet entraînement.")
                        t_author = gr.Textbox(label="Auteur", info="Facultatif : votre prénom.")
                with ui_style.card("Images d'entraînement", "Le split dit quelles images servent à l'entraînement, "
                                   "à la validation et au test."):
                    t_split = gr.Dropdown(sp_choices, value=AUTO_SPLIT, label="Split",
                                          info="Automatique : 80 / 10 / 10 du jeu d'images ci-dessous. Les autres "
                                          "choix ont leurs propres dossiers et ignorent ce menu. Le jeu "
                                          "Viveris garde toujours son split par source.")
                    t_dataset = gr.Dropdown(ds_choices, value=ds_names[0] if ds_names else None, label="Jeu d'images")
                    d_gallery = gr.Gallery(dataset_samples(ds_names[0]) if ds_names else [], label="Aperçu du jeu",
                                           show_label=False, columns=6, height=130, object_fit="contain")
                    with gr.Accordion("Ajouter des images", open=not ds_names):
                        c_pick = gr.Dropdown(catalog_choices(), value=next(iter(CATALOG)),
                                             label="Télécharger un jeu prêt à l'emploi")
                        c_details = gr.Markdown(catalog_details(next(iter(CATALOG))))
                        c_go = gr.Button("Télécharger")
                        c_status = gr.Markdown()
                        d_name = gr.Textbox(label="… ou créer un jeu : nom",
                                            info="Un nom court, par exemple « lune-lro ». "
                                            "Si le jeu existe déjà, les images y sont ajoutées.")
                        d_files = gr.File(label="Images ou archive zip", file_count="multiple",
                                          file_types=sorted(IMAGE_EXTS) + [".zip"])
                        d_go = gr.Button("Créer le jeu")
                        d_status = gr.Markdown()
            with gr.Column(scale=1, min_width=320):
                with ui_style.card("Réglages du modèle"):
                    t_mode = gr.Radio([(v, k) for k, v in MODE_LABELS.items()], value="gris", label="Mode",
                                      info="Le type d'images que le modèle saura compresser.")
                    t_base = gr.Radio(BASE_CHOICES, value=first["base"], label="Modèle de départ",
                                      info="Poids pré-entraînés de CompressAI (Ballé 2018).")
                    t_quality = gr.Dropdown(QUALITY_CHOICES, value=first["quality"], label="Qualité de départ",
                                            info="1 = débit le plus bas ; fixe N, M et le λ par défaut.")
                    t_lambdas = gr.CheckboxGroup(LAMBDA_CHOICES, value=first["lambdas"], label="Valeurs de λ",
                                                 info="Convention CompressAI : perte λ·255²·MSE + bpp. Ancienne "
                                                 "convention (Ballé 2017) : λ_2017 = λ · 65 025. Aucun coché : "
                                                 "le λ de la qualité.")
                    t_steps = gr.Number(value=first["steps"], precision=0, minimum=1, label="Nombre de pas",
                                        info="Durée du fine-tuning : plus de pas, plus de temps de calcul.")
                    with gr.Accordion("Réglages avancés", open=False):
                        t_batch = gr.Number(value=first["batch_size"], precision=0, minimum=1, label="Taille du lot",
                                            info="Nombre de morceaux d'image traités ensemble.")
                        t_lr = gr.Number(value=first["lr"], minimum=1e-7, maximum=0.01, label="Pas d'apprentissage",
                                         info="Vitesse d'apprentissage (1e-4 convient en général).")
                        t_crop = gr.Number(value=first["crop"], precision=0, minimum=64, label="Taille des morceaux",
                                           info="Côté des morceaux d'image, multiple de 64.")
                        t_patches = gr.Number(value=first["n_patches"], precision=0, minimum=1,
                                              label="Nombre de morceaux gardés en mémoire",
                                              info="Plus il est grand, plus la mémoire utilisée augmente.")
                        t_seed = gr.Number(value=first["seed"], precision=0, minimum=0, label="Graine aléatoire",
                                           info="Pour refaire exactement le même entraînement.")
                with gr.Accordion("Augmentation des données", open=False):
                    ui_style.hint("Les transformations sont appliquées à la volée, sur les images d'**entraînement "
                                  "seulement** : jamais sur la validation ni sur le test, et rien n'est écrit sur le disque. "
                                  "Bruit et flou sont désactivés par défaut : ils faussent le compromis débit / "
                                  "distorsion (le modèle apprendrait à compresser du bruit que le test ne contient pas). "
                                  "Il n'y a pas de case « recadrage aléatoire » : sans effet sur des tuiles de 64 px, et "
                                  "la banque de morceaux le fait déjà sur les grandes images.")
                    with gr.Row():
                        t_factor = gr.Number(value=aug.DEFAULT_FACTOR, precision=0, minimum=aug.FACTOR_MIN,
                                             maximum=aug.FACTOR_MAX, label="Facteur d'augmentation",
                                             info=f"De {aug.FACTOR_MIN} à {aug.FACTOR_MAX}. Règle seulement la "
                                             "longueur d'une époque (chaque image y est vue ce nombre de fois, avec un "
                                             "tirage différent) : la durée de l'entraînement reste fixée par le "
                                             "nombre de pas.")
                        t_epoch = gr.Markdown(epoch_text(count0, aug.DEFAULT_FACTOR, first["steps"],
                                                         first["batch_size"], first["n_patches"]))
                    t_count = gr.State(count0)
                    # Dans un gr.Tab, comme tout composant : un enfant direct de gr.Tabs décale les onglets suivants.
                    s_forced = gr.State(bool(limit0))
                    aug_inputs, aug_groups = [], []
                    for tech, d in ((t, aug.default_augment()[t.key]) for t in aug.TECHNIQUES):
                        with gr.Group(visible="gris" in tech.modes) as group:
                            a_on = gr.Checkbox(value=d["on"], label=tech.label, info=tech.help)
                            with gr.Row():
                                a_p = gr.Slider(0, 1, value=d["p"], step=0.05, label="Probabilité")
                                fields = [a_on, a_p]
                                if tech.has_strength:
                                    fields.append(gr.Slider(tech.strength_min, tech.strength_max, value=d["strength"],
                                                            step=strength_step(tech),
                                                            label=f"Intensité ({tech.unit})"))
                        aug_inputs += fields
                        aug_groups.append(group)
                    p_go = gr.Button("Aperçu")
                    p_gallery = gr.Gallery(label="Exemples augmentés", columns=4, height=260, object_fit="contain")
                    ui_style.hint("**Aperçu** : 8 morceaux du jeu choisi, transformés comme à l'entraînement avec la "
                                  "graine du formulaire.")
                with ui_style.card("Coût estimé à bord", "Ce que l'encodeur demandera à la carte. MAC : opérations de "
                                   "calcul, moins il y en a, plus il est léger."):
                    t_estimate = gr.Markdown(_initial_estimate(first))
                t_go = gr.Button("Lancer l'entraînement", variant="primary", elem_classes="main-action")
                t_result = gr.Markdown()
    form = [t_preset, t_name, t_author, t_split, t_mode, t_base, t_quality, t_lambdas, t_steps, t_batch, t_lr,
            t_crop, t_patches, t_seed, t_init]

    # ------------------------------------------------ Suivre
    with gr.Tab("2. Suivre", id="suivi"):
        ui_style.intro("**Regardez où en sont les entraînements.** Ils tournent en arrière-plan : vous pouvez fermer "
                       "cette page sans les interrompre. Elle se met à jour toute seule.",
                       "une fois un entraînement terminé, cliquez sur **Tester ce modèle**.")
        s_banner = gr.Markdown(worker_banner(store), elem_classes="status-banner")
        ui_style.hint("Les optimisations Aidge se suivent dans l'onglet **5. Optimisation Aidge**.")
        s_table = gr.Dataframe(jobs_table(store), label="Entraînements", interactive=False, wrap=True)
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with ui_style.card("Entraînement choisi"):
                    s_pick = gr.Dropdown(jobs0, value=jobs0[0][1] if jobs0 else None, label="Entraînement à examiner")
                    s_summary = gr.Markdown("Sélectionnez un entraînement.")
                    s_test = gr.Button("Tester ce modèle", variant="primary")
                    with gr.Row():
                        s_requeue = gr.Button("Relancer")
                        s_dup = gr.Button("Dupliquer la configuration")
                    ui_style.hint("**Relancer** reprend à la dernière sauvegarde un entraînement échoué, annulé ou "
                                  "interrompu (pas pour un ancien entraînement « historique »). **Dupliquer** recopie ses "
                                  "réglages dans l'onglet Fine-tuner.")
                    s_msg = gr.Markdown()
                    ui_style.hint("**Modèle entraîné** (checkpoint .pt, à télécharger) :")
                    s_file = gr.File(label="Modèle entraîné (checkpoint .pt, à télécharger)", show_label=False,
                                     interactive=False, elem_classes="compact-file",
                                     value=job_model_file(store, jobs0[0][1] if jobs0 else None))
                    s_onnx_go = gr.Button("Convertir en ONNX et télécharger", size="sm")
                    s_onnx = gr.File(label="Encodeur ONNX", show_label=False, interactive=False,
                                     elem_classes="compact-file", visible=False)
                    ui_style.hint("**ONNX** : l'encodeur seul (partie embarquée, GDN gelées), l'entrée d'Aidge. "
                                  "Images de taille libre, multiple de 16.")
                    with gr.Accordion("Annuler cet entraînement", open=False):
                        with gr.Row():
                            s_confirm = gr.Checkbox(label="Je confirme l'annulation")
                            s_cancel = gr.Button("Annuler", variant="stop")
            with gr.Column(scale=2, min_width=320):
                with ui_style.card("Courbes", "**Perte** : doit descendre. **Débit** : bits par pixel, plus bas signifie "
                                   "plus compressé. **PSNR** : qualité de l'image, plus haut est meilleur."):
                    s_plot = gr.Plot(label="Courbes", show_label=False)
                with gr.Accordion("Journal", open=False):
                    s_log = gr.Textbox(label="Fin du journal (50 dernières lignes)", lines=12, max_lines=12,
                                       interactive=False)
        s_seen = gr.State(None)
        s_choices = gr.State(None)
        timer = gr.Timer(REFRESH_S)

    # ---- callbacks des jeux d'images
    # Adaptateur de create_dataset.
    def on_create(name, files):
        try:
            dest, msgs = create_dataset(name, files)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        for m in msgs[:MAX_WARNINGS]:
            gr.Warning(m)
        return dataset_ready(dest, msgs, 20)

    # État du formulaire une fois un jeu prêt : au plus max_msgs remarques affichées.
    def dataset_ready(dest, msgs, max_msgs):
        n = next((d["n_images"] for d in list_datasets() if d["name"] == dest.name), 0)
        status = f"Jeu **{dest.name}** prêt : {n} images."
        if msgs:
            status += "\n\n" + "\n".join(f"- {m}" for m in msgs[:max_msgs])
            if len(msgs) > max_msgs:
                status += f"\n- … et {len(msgs) - max_msgs} autres remarques."
        return status, dataset_samples(dest.name), gr.update(choices=dataset_choices(), value=dest.name)

    # Adaptateur de install_catalog_dataset. Pas de fenêtres d'avertissement : les remarques sont connues d'avance.
    def on_download(key, progress=gr.Progress()):
        try:
            dest, msgs, installed = install_catalog_dataset(key, progress=lambda f, desc: progress(f, desc=desc))
        except ValueError as e:
            raise gr.Error(str(e)) from None
        if not installed:
            gr.Info(f"Le jeu « {dest.name} » est déjà présent : rien à télécharger.")
        return dataset_ready(dest, msgs, 3)

    d_go.click(on_create, [d_name, d_files], [d_status, d_gallery, t_dataset])
    t_dataset.change(lambda n: dataset_samples(n), t_dataset, d_gallery, show_progress="hidden")
    c_pick.input(catalog_details, c_pick, c_details)
    # Un téléchargement à la fois : un second clic attend, puis constate que le jeu est présent.
    c_go.click(on_download, c_pick, [c_status, d_gallery, t_dataset], concurrency_limit=1)

    # ---- callbacks Entraîner
    # Remplit le formulaire avec un préréglage.
    def on_preset(preset):
        try:
            vals = preset_values(preset)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        vals.pop("preset", None)
        ups = _form_updates(vals, splits_now())[1:]
        ups[-1] = gr.update(visible=needs_init_from(preset), choices=finetuned_choices())
        return ups

    # Splits existants à l'instant (chemins).
    def splits_now():
        return [v for _, v in form_split_choices()]

    # Met à jour l'encart d'estimation.
    def on_estimate(m, b, q):
        try:
            return estimate(m, b, q)["markdown"]
        except (ValueError, TypeError):
            return "Estimation indisponible pour ces réglages."

    # Un split qui borne les morceaux (tuiles de 64 px) règle le champ, y compris après un préréglage.
    crop_args = (fit_crop, [t_split, t_dataset, t_preset, t_crop, s_forced], [t_crop, s_forced])
    t_preset.input(on_preset, t_preset, form[1:]).then(*crop_args, show_progress="hidden")
    t_split.change(*crop_args, show_progress="hidden")
    t_dataset.change(*crop_args, show_progress="hidden")
    for comp in (t_mode, t_base, t_quality):
        comp.change(on_estimate, [t_mode, t_base, t_quality], t_estimate, show_progress="hidden")

    # Adaptateur de launch_jobs : ouvre le suivi sur le premier entraînement créé.
    def on_launch(*vals):
        n = len(FORM_KEYS)
        v = dict(zip(FORM_KEYS, vals[:n]))
        try:
            ids = launch_jobs(store, v["name"], v["author"], v["split"], v["mode"], v["base"], v["quality"],
                              v["lambdas"], v["steps"], v["batch_size"], v["lr"], v["crop"], v["n_patches"],
                              v["seed"], preset=v["preset"], init_from=v["init_from"], dataset=vals[n],
                              augment=augment_from_form(vals[n + 1], vals[n + 2:]))
        except ValueError as e:
            raise gr.Error(str(e)) from None
        txt = "Entraînements créés : " + ", ".join(f"n°{i}" for i in ids) + "."
        if v["split"] == AUTO_SPLIT:
            txt += f" Split automatique : `{store.get(ids[0]).config['split']}`."
        gr.Info(txt)
        return [txt, jobs_table(store), gr.update(choices=job_choices(store), value=ids[0])] + go("suivi")

    t_go.click(on_launch, form + [t_dataset, t_factor] + aug_inputs, [t_result, s_table, s_pick] + nav)

    # ---- callbacks Augmentation
    # Images d'entraînement du split : recomptées quand le split ou le jeu change, pas à chaque frappe.
    def on_count(split, dataset):
        return train_bank_info(split, dataset)

    # Exemples effectifs par époque, à partir du compte mémorisé.
    def on_epoch(count, factor, steps, batch, patches):
        return epoch_text(count, factor, steps, batch, patches)

    epoch_args = (on_epoch, [t_count, t_factor, t_steps, t_batch, t_patches], t_epoch)
    for comp in (t_split, t_dataset):
        comp.change(on_count, [t_split, t_dataset], t_count, show_progress="hidden").then(*epoch_args, show_progress="hidden")
    for comp in (t_factor, t_steps, t_batch, t_patches):
        comp.change(*epoch_args, show_progress="hidden")
    # Techniques propres à un mode : masquées dans l'autre.
    t_mode.change(lambda m: [gr.update(visible=v) for v in augment_visibility(m)], t_mode, aug_groups,
                  show_progress="hidden")

    # Adaptateur de preview_images : erreurs affichées sans trace.
    def on_preview(split, dataset, mode, crop, seed, factor, *vals):
        try:
            return preview_images(split, dataset, mode, crop, seed, augment_from_form(factor, vals))
        except (ValueError, OSError) as e:
            raise gr.Error(str(e)) from None

    p_go.click(on_preview, [t_split, t_dataset, t_mode, t_crop, t_seed, t_factor] + aug_inputs, p_gallery)

    # ---- callbacks Suivre
    # Détail d'un job pour les trois zones d'affichage.
    def show(job_id):
        try:
            return job_details(store, job_id)
        except KeyError:
            return None, "", "Ce job n'existe plus."

    s_pick.change(show, s_pick, [s_plot, s_log, s_summary], show_progress="hidden")
    s_pick.change(lambda j: job_model_file(store, j), s_pick, s_file, show_progress="hidden")
    s_pick.change(lambda j: gr.update(value=None, visible=False), s_pick, s_onnx, show_progress="hidden")

    # Adaptateur de job_onnx_file : la conversion n'a lieu qu'au clic.
    def on_onnx(job_id):
        try:
            return gr.update(value=job_onnx_file(store, job_id), visible=True)
        except ValueError as e:
            raise gr.Error(str(e)) from None

    # Une conversion à la fois ; une fois le fichier prêt, le navigateur le télécharge aussitôt.
    s_onnx_go.click(on_onnx, s_pick, s_onnx, concurrency_limit=1).success(
        None, s_onnx, None, js=ONNX_DOWNLOAD_JS)

    # Adaptateur de cancel_job.
    def on_cancel(job_id, ok):
        return job_action(cancel_job, store, job_id, ok), False

    # Adaptateur de requeue_job.
    def on_requeue(job_id):
        return job_action(requeue_job, store, job_id)

    # Adaptateur de duplicate_config.
    def on_dup(job_id):
        vals = job_action(duplicate_config, store, job_id)
        names = splits_now()
        if vals["split"] not in names:
            gr.Warning(f"Le split « {vals['split']} » n'existe plus : choisissez-en un autre.")
        gr.Info("Configuration copiée dans l'onglet Fine-tuner.")
        return _form_updates(vals, names) + [gr.update(value=v) for v in augment_form_values(vals["augment"])] \
            + go("entrainement")

    s_cancel.click(on_cancel, [s_pick, s_confirm], [s_msg, s_confirm])
    s_requeue.click(on_requeue, s_pick, s_msg)
    s_dup.click(on_dup, s_pick, form + [t_factor] + aug_inputs + nav)

    # Ouverture de l'onglet Fine-tuner : jeux et splits créés depuis une autre session.
    def on_train_tab(current, current_split):
        return choice_update(dataset_choices(), current), choice_update(form_split_choices(), current_split)

    tab_train.select(on_train_tab, [t_dataset, t_split], [t_dataset, t_split], show_progress="hidden")

    # Relie ce qui dépend des onglets créés ensuite par l'app (voir la description de la valeur renvoyée).
    def connect(mode, reload_outputs, reload_fn, menus_fn=None, open_model_fn=None, open_model_outputs=()):
        reload_outputs = list(reload_outputs)

        # Rafraîchissement périodique : tableau, bannière, détail du job, rechargement des codecs.
        def on_tick(m, job_id, seen, last_choices):
            done, fresh = new_done_jobs(store, seen)
            reload = (codec_updates(done, m, reload_fn, menus_fn, len(reload_outputs)) if fresh
                      else tuple(gr.update() for _ in reload_outputs))
            choices = job_choices(store)
            pick = gr.update(choices=choices) if choices != last_choices else gr.update()
            fig, log, summary = show(job_id) if job_id is not None else (gr.update(), gr.update(), gr.update())
            model = job_model_file(store, job_id) if job_id is not None else None
            return (jobs_table(store), worker_banner(store), pick, fig, log, summary, done, choices,
                    model) + reload

        timer.tick(on_tick, [mode, s_pick, s_seen, s_choices],
                   [s_table, s_banner, s_pick, s_plot, s_log, s_summary, s_seen, s_choices, s_file]
                   + reload_outputs,
                   show_progress="hidden")

        # Chargement d'une session : jeux, jobs et codecs d'après l'état actuel du serveur.
        def on_load(m, train_ds, job_id):
            ds = choice_update(dataset_choices(), train_ds)
            jobs = job_choices(store)
            done = {j.id for j in visible_jobs(store) if j.status == "done"}
            reload = codec_updates(done, m, reload_fn, menus_fn, len(reload_outputs))
            return (ds, dataset_samples(ds["value"]) if ds["value"] else [], choice_update(jobs, job_id),
                    jobs_table(store), jobs, done) + reload

        gr.context.Context.root_block.load(
            on_load, [mode, t_dataset, s_pick],
            [t_dataset, d_gallery, s_pick, s_table, s_choices, s_seen] + reload_outputs,
            show_progress="hidden")

        # « Tester ce modèle » : ouvre l'onglet Tester sur le modèle du job choisi.
        def on_test(job_id):
            if job_id is None:
                raise gr.Error("Sélectionnez d'abord un entraînement.")
            try:
                ckpt = store.get(int(job_id)).ckpt_path
            except KeyError:
                raise gr.Error("Ce job n'existe plus.") from None
            return list(open_model_fn(ckpt)) + go("tester")

        if open_model_fn is not None:
            s_test.click(on_test, s_pick, list(open_model_outputs) + nav)

    return connect
