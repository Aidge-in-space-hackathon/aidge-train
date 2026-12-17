"""! @brief Import des images PCAM de Chang'e 3 (format PDS3) vers des PNG 8 bits (module léger, sans torch).

La caméra panoramique du rover Yutu fournit des fichiers PDS3 : une étiquette ASCII suivie des pixels. Le niveau
2C est une image couleur 8 bits déjà dématricée ; les niveaux 2B et 2A sont la mosaïque de Bayer brute, en 16 bits
(valeurs sur 10 bits), qui devient ici une image grise : superpixel 2 x 2 (R, (G1 + G2) / 2, B) puis luminance
BT.601, donc la moitié de la définition (1176 x 864 pour une prise pleine résolution).

Rien n'est codé en dur sur la taille de l'en-tête : le pointeur @c ^IMAGE (numéro d'enregistrement) et
@c RECORD_BYTES de l'étiquette donnent le début des pixels. L'ordre de la mosaïque n'est pas dans l'étiquette ;
il a été établi en comparant des fichiers 2B à leur 2C : R en haut à gauche, B en bas à droite (RGGB).
"""
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .training.imaging import to_8bit

## Octets lus au début d'un fichier pour trouver l'étiquette (elles font quelques Ko).
LABEL_MAX_BYTES = 65536
## Niveaux de produit gérés, du préféré au dernier recours.
LEVEL_PRIORITY = ("2C", "2B", "2A")
## Pondération BT.601 de la luminance (la même que Image.convert("L")).
LUMA_601 = (0.299, 0.587, 0.114)
## SAMPLE_TYPE gérés (petit boutisme ; UNSIGNED_INTEGER sans précision n'est lu qu'en 8 bits, voir parse_label).
SAMPLE_TYPES = ("LSB_UNSIGNED_INTEGER", "UNSIGNED_INTEGER")
## Rangements des bandes gérés pour une image couleur : les trois valeurs d'un pixel se suivent. Les 2C de PCAM
## déclarent SAMPLE_INTERLEAVED (terme PDS3, vérifié sur le miroir CASDC) ; PIXEL_INTERLEAVED est accepté comme synonyme.
BAND_STORAGE = ("SAMPLE_INTERLEAVED", "PIXEL_INTERLEAVED")
## Prise : identifiant sans le niveau, par exemple « PCAML-C-001_SCI_N_20131224185403_0006 ».
_SHOT = re.compile(r"^(?P<shot>.+?)_A_(?P<level>2[ABC])$")


def parse_label(head):
    """! @brief Lit l'étiquette PDS3 d'un fichier PCAM.

    @param head  Premiers octets du fichier (au moins toute l'étiquette).
    @return Dictionnaire de l'objet IMAGE : @c image_offset (octets), @c lines, @c line_samples, @c bands,
            @c sample_bits, @c sample_type, plus @c level (PRODUCT_LEVEL).
    @throws ValueError si l'étiquette est absente, incomplète ou décrit un format non géré.
    """
    text = bytes(head).decode("latin-1")
    end = re.search(r"^END\s*$", text, re.M)
    text = text[:end.start()] if end else text
    if "PDS_VERSION_ID" not in text:
        raise ValueError("Pas d'étiquette PDS3 en tête du fichier.")
    flat = {}
    for key, value in re.findall(r"^\s*([\^A-Za-z_]+)\s*=\s*(.*?)\s*$", text, re.M):
        flat.setdefault(key, value.strip('"'))
    block = re.search(r"OBJECT\s*=\s*IMAGE\b(.*?)END_OBJECT", text, re.S)
    inner = dict(re.findall(r"^\s*([A-Za-z_]+)\s*=\s*(.*?)\s*$", block.group(1), re.M)) if block else {}
    try:
        record = int(flat["RECORD_BYTES"])
        out = {"image_offset": (int(flat["^IMAGE"]) - 1) * record,
               "lines": int(inner["LINES"]), "line_samples": int(inner["LINE_SAMPLES"]),
               "bands": int(inner.get("BANDS", "1")), "sample_bits": int(inner["SAMPLE_BITS"]),
               "sample_type": inner["SAMPLE_TYPE"], "level": flat.get("PRODUCT_LEVEL", "")}
    except (KeyError, ValueError) as e:
        raise ValueError(f"Étiquette PDS3 incomplète : {e}") from None
    storage = inner.get("BAND_STORAGE_TYPE", flat.get("BAND_STORAGE_TYPE", "")).strip('"')
    if out["sample_bits"] not in (8, 16):
        raise ValueError(f"Format PDS3 non géré : {out['sample_bits']} bits par échantillon (8 ou 16 attendus).")
    if out["bands"] not in (1, 3):
        raise ValueError(f"Format PDS3 non géré : {out['bands']} bandes (1 ou 3 attendues).")
    if out["sample_type"] not in SAMPLE_TYPES:
        raise ValueError(f"Format PDS3 non géré : SAMPLE_TYPE {out['sample_type']} (gérés : "
                         f"{', '.join(SAMPLE_TYPES)}). Un type MSB donnerait une image fausse.")
    if out["bands"] > 1 and storage and storage not in BAND_STORAGE:
        raise ValueError(f"Format PDS3 non géré : BAND_STORAGE_TYPE {storage} (gérés : {', '.join(BAND_STORAGE)}, "
                         "les bandes non entrelacées donneraient une image fausse).")
    if out["sample_type"] == "UNSIGNED_INTEGER" and out["sample_bits"] == 16:
        raise ValueError("Format PDS3 non géré : SAMPLE_TYPE UNSIGNED_INTEGER en 16 bits (ordre des octets inconnu).")
    return out


def read_product(path):
    """! @brief Lit les pixels d'un fichier PCAM selon son étiquette.

    @param path  Fichier PDS3.
    @return Couple (étiquette lue par parse_label, tableau uint8 ou uint16 de forme (lignes, colonnes) ou
            (lignes, colonnes, 3)).
    @throws ValueError si l'étiquette est invalide ou si le fichier est trop court.
    """
    with open(path, "rb") as f:
        label = parse_label(f.read(LABEL_MAX_BYTES))
        f.seek(label["image_offset"])
        raw = f.read()
    dtype = np.dtype("<u2" if label["sample_bits"] == 16 else "u1")
    shape = (label["lines"], label["line_samples"]) + ((label["bands"],) if label["bands"] == 3 else ())
    count = int(np.prod(shape))
    if len(raw) < count * dtype.itemsize:
        raise ValueError(f"Fichier tronqué : {Path(path).name}.")
    return label, np.frombuffer(raw, dtype=dtype, count=count).reshape(shape)


def bayer_superpixel(mosaic):
    """! @brief Regroupe une mosaïque de Bayer RGGB en image couleur de moitié de côté.

    @param mosaic  Tableau (H, L) de H et L pairs.
    @return Tableau float64 (H / 2, L / 2, 3) : R, (G1 + G2) / 2, B.
    """
    m = np.asarray(mosaic, dtype=np.float64)
    h, w = m.shape[0] // 2 * 2, m.shape[1] // 2 * 2
    m = m[:h, :w]
    return np.stack([m[0::2, 0::2], (m[0::2, 1::2] + m[1::2, 0::2]) / 2.0, m[1::2, 1::2]], axis=-1)


def to_gray_image(mosaic):
    """! @brief Image grise 8 bits d'une mosaïque brute : superpixel puis luminance BT.601, puis to_8bit.

    @param mosaic  Tableau (H, L) uint16 (ou uint8).
    @return Image Pillow de mode L, de moitié de côté.
    """
    luma = bayer_superpixel(mosaic) @ np.array(LUMA_601)
    top = 2 ** 16 - 1
    img = Image.fromarray(np.clip(np.rint(luma), 0, top).astype(np.uint16))
    return to_8bit(img)[0]


def to_color_image(pixels):
    """! @brief Image RGB 8 bits d'un produit 2C.

    @param pixels  Tableau (H, L, 3) uint8, ou uint16 (mis à l'échelle sur sa valeur maximale).
    @return Image Pillow de mode RGB.
    """
    if pixels.dtype != np.uint8:
        top = float(pixels.max())
        pixels = np.clip(np.rint(pixels * (255.0 / top)), 0, 255).astype(np.uint8) if top > 0 \
            else np.zeros(pixels.shape, np.uint8)
    return Image.fromarray(pixels, "RGB")


def split_name(path):
    """! @brief Sépare l'identifiant de prise et le niveau d'un nom de fichier PCAM.

    @param path  Chemin d'un fichier, par exemple @c PCAML-C-001_SCI_N_20131224185403_0006_A_2C.IMG.
    @return Couple (prise, niveau), par exemple (« PCAML-C-001_SCI_N_20131224185403_0006 », « 2C »).
    @throws ValueError si le nom ne suit pas la convention PCAM.
    """
    m = _SHOT.match(Path(path).stem)
    if not m:
        raise ValueError(f"Nom de fichier PCAM inattendu : {Path(path).name}.")
    return m.group("shot"), m.group("level")


def choose_products(items):
    """! @brief Garde une seule version par prise : 2C, sinon 2B, sinon 2A.

    @param items  Liste de couples (chemin, station).
    @return Sous-liste de triplets (chemin, station, prise, niveau), dans l'ordre d'entrée.
    @throws ValueError si un nom de fichier est inattendu.
    """
    best = {}
    for path, station in items:
        shot, level = split_name(path)
        key = (station, shot)
        if key not in best or LEVEL_PRIORITY.index(level) < LEVEL_PRIORITY.index(best[key][3]):
            best[key] = (path, station, shot, level)
    return list(best.values())


def convert_product(path, level=None):
    """! @brief Convertit un fichier PCAM en image 8 bits.

    @param path   Fichier PDS3.
    @param level  Niveau annoncé par le nom (2C : couleur) ; None : celui de l'étiquette.
    @return Image Pillow : RGB pour un 2C, L (moitié de côté) pour un 2B ou 2A.
    @throws ValueError si le fichier est illisible ou si le niveau ne correspond pas au contenu.
    """
    label, pixels = read_product(path)
    level = level or label["level"]
    if level == "2C":
        if pixels.ndim != 3:
            raise ValueError(f"{Path(path).name} : un produit 2C doit avoir trois bandes.")
        return to_color_image(pixels)
    if pixels.ndim != 2:
        raise ValueError(f"{Path(path).name} : un produit {level} doit avoir une seule bande.")
    return to_gray_image(pixels)


def import_products(items, dest):
    """! @brief Convertit des fichiers PCAM en PNG rangés par station.

    Pour une même prise, seul le meilleur niveau est converti (2C avant 2B avant 2A). Le niveau d'origine reste
    dans le nom : @c dest/<station>/<prise>_2C.png ou @c _2B.png.
    @param items  Liste de couples (fichier PDS3, nom de la station).
    @param dest   Dossier du jeu (créé si besoin).
    @return Liste des PNG écrits.
    @throws ValueError si un fichier est invalide.
    """
    written = []
    for path, station, shot, level in choose_products(items):
        out = Path(dest) / station / f"{shot}_{level}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        convert_product(path, level).save(out)
        written.append(out)
    return written
