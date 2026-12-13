"""! @brief Préréglage « Preuve de compression » : campagne en un clic et tableaux de BD-rate.

Tout est en fonctions pures (sans Gradio) : choix des jeux et des codecs, campagne par jeu, et
tableau qui donne, pour chaque courbe, le taux de compression, le débit au plancher de qualité et le
BD-rate contre JPEG 2000 et contre le modèle pré-entraîné de même famille, en PSNR et en MS-SSIM.
Quand un BD-rate n'est pas calculable, la raison remplace le chiffre.
"""
import math

import numpy as np
import pandas as pd

from . import bench
from .codecs import all_codecs
from .metrics import bd_rate

## Plancher de qualité par défaut (PSNR, dB) : en dessous, l'image n'est plus jugée exploitable.
QUALITY_FLOOR_DB = 28.0
## Jeux préférés, dans l'ordre : le jeu lunaire d'abord, Kodak en second.
PROOF_DATASETS = ("lunaire", "kodak")
## Nombre maximal d'images par jeu.
PROOF_MAX_IMAGES = 24
## Niveaux par codec (au moins 4 sont nécessaires au BD-rate).
PROOF_POINTS = 8
## Codec de référence classique du BD-rate.
CLASSIC_REFERENCE = "jpeg2000"
## Codec appris pré-entraîné de référence par famille d'entropie (hyperprior ou factorisé).
BASE_MODELS = {"hyperprior": "bmshj2018-hyperprior", "factorized": "bmshj2018-factorized"}
## Qualités comparées : colonne de bench.aggregate() -> libellé.
QUALITIES = {"psnr": "PSNR", "ms_ssim_db": "MS-SSIM"}


def pick_datasets(available, preferred=PROOF_DATASETS):
    """! @brief Jeux de la preuve parmi ceux qui existent.

    Les jeux préférés présents d'abord (dans l'ordre ; un nom préféré retient aussi les jeux qui commencent
    par lui, comme les ensembles de test des splits lunaires), puis les autres jeux sauf Kodak ; Kodak est
    toujours le dernier, en second jeu de comparaison.
    @param available  Noms des jeux disponibles (clés de images.datasets()).
    @param preferred  Noms voulus, dans l'ordre.
    @return Liste de noms sans doublon, Kodak en dernier.
    """
    names = []
    for want in preferred:                     # nom exact, ou préfixe (« lunaire-gris-v1 (test) »)
        names += sorted(n for n in available if (n == want or n.startswith(want)) and n not in names)
    names += [n for n in available if n not in names and n != "kodak"]
    if "kodak" in available and "kodak" not in names:
        names.append("kodak")
    if "kodak" in names:
        names.remove("kodak")
        names.append("kodak")
    return names


def proof_codec_keys(mode, codecs=None):
    """! @brief Codecs de la preuve : tous les codecs disponibles qui acceptent le mode.

    @param mode    @c "gris" ou @c "rgb".
    @param codecs  Liste de Codec (tous ceux enregistrés si None).
    @return Identifiants, dans l'ordre d'enregistrement.
    """
    return [c.key for c in (all_codecs() if codecs is None else codecs) if mode in c.modes and c.available()[0]]


def base_model_key(key):
    """! @brief Modèle pré-entraîné de même famille qu'un codec appris, ou None.

    @param key  Identifiant de codec.
    @return Clé du pré-entraîné (hyperprior si la clé le mentionne, factorisé sinon), None pour un codec
            classique ou pour un pré-entraîné lui-même.
    """
    if key.startswith("bmshj2018") or not key.startswith("balle2017"):
        return None
    return BASE_MODELS["hyperprior" if "hyperprior" in key else "factorized"]


def raw_bpp(mode):
    """! @brief Bits par pixel de l'image brute : 8 en gris, 24 en RGB."""
    return 8 if mode == "gris" else 24


def compression_ratio(mode, bpp):
    """! @brief Taux de compression : bits bruts par pixel (8 ou 24) divisés par le débit.

    @param mode  @c "gris" ou @c "rgb".
    @param bpp   Débit en bits par pixel.
    @return Taux, NaN si le débit n'est pas strictement positif.
    """
    return raw_bpp(mode) / bpp if bpp and bpp > 0 else float("nan")


def bd_or_reason(ref, test, metric):
    """! @brief BD-rate de @p test face à @p ref, ou la raison du refus.

    @param ref     Points de la référence (colonnes @c bpp et @p metric), ou None si absente.
    @param test    Points de la courbe testée.
    @param metric  @c psnr ou @c ms_ssim_db.
    @return Couple (valeur en % ou None, raison ou chaîne vide).
    """
    if ref is None or len(ref) == 0:
        return None, "référence absente"
    for name, g in (("référence", ref), ("courbe", test)):
        g = g[np.isfinite(g[metric])].sort_values("bpp")
        if len(g) < 4:
            return None, f"{len(g)} points sur 4 ({name})"
        if not (np.diff(g["bpp"].to_numpy()) > 0).all() or not (np.diff(g[metric].to_numpy()) > 0).all():
            return None, f"{name} non monotone"
    value = bd_rate(ref["bpp"], ref[metric], test["bpp"], test[metric])
    if math.isnan(value):
        return None, "pas de plage de qualité commune"
    return value, ""


def floor_bpp(curve, floor):
    """! @brief Plus petit débit mesuré dont le PSNR atteint le plancher.

    @param curve  Points d'une courbe (colonnes @c bpp et @c psnr).
    @param floor  Plancher de qualité (dB).
    @return Débit en bpp, NaN si aucun point n'atteint le plancher.
    """
    ok = curve[curve["psnr"] >= floor]
    return float(ok["bpp"].min()) if len(ok) else float("nan")


def _cell(value, reason):
    """! @brief Texte d'une cellule de BD-rate : le pourcentage signé, ou la raison."""
    return f"{value:+.1f} %" if value is not None else f"refusé : {reason}"


def proof_table(agg, floor=QUALITY_FLOOR_DB):
    """! @brief Tableau de la preuve, une ligne par courbe et par jeu (campagne).

    @param agg    Points agrégés (bench.aggregate()), une ou plusieurs campagnes.
    @param floor  Plancher de qualité (PSNR, dB).
    @return DataFrame : jeu, courbe, taux de compression au plancher, bpp au plancher, puis BD-rate
            (PSNR et MS-SSIM) contre JPEG 2000 et contre le modèle de base ; vide si @p agg est vide.
    """
    if agg is None or agg.empty:
        return pd.DataFrame()
    rows = []
    for campagne, camp in agg.groupby("campagne", sort=False):
        by_codec = {k: g for k, g in camp.groupby("codec", sort=False)}
        for codec, g in by_codec.items():
            fb = floor_bpp(g, floor)
            mode = g["mode"].iloc[0]
            row = {"jeu": campagne, "courbe": g["codec_label"].iloc[0],
                   f"bpp à {floor:g} dB": fb if not math.isnan(fb) else "plancher non atteint",
                   f"taux à {floor:g} dB": compression_ratio(mode, fb) if not math.isnan(fb) else "-"}
            base = base_model_key(codec)
            for ref_key, ref_name in ((CLASSIC_REFERENCE, "JPEG 2000"), (base, "modèle de base")):
                for metric, q in QUALITIES.items():
                    col = f"BD-rate {q} vs {ref_name}"
                    if ref_key is None or ref_key == codec:
                        row[col] = "-"
                    else:
                        row[col] = _cell(*bd_or_reason(by_codec.get(ref_key), g, metric))
            rows.append(row)
    return pd.DataFrame(rows)


def run_proof(datasets_map, dataset_names, mode, codec_keys, floor=QUALITY_FLOOR_DB, points=PROOF_POINTS,
              backend="torch", max_images=PROOF_MAX_IMAGES, progress=None):
    """! @brief Lance une campagne en débit réel par jeu et calcule le tableau de la preuve.

    @param datasets_map    Dictionnaire nom -> chemins d'images (images.datasets()).
    @param dataset_names   Jeux à mesurer, dans l'ordre (voir pick_datasets()) ; ceux qui n'existent pas sont sautés.
    @param mode            @c "gris" ou @c "rgb".
    @param codec_keys      Identifiants des codecs (voir proof_codec_keys()).
    @param floor           Plancher de qualité (PSNR, dB).
    @param points          Niveaux par codec.
    @param backend         Moteur de l'encodeur des codecs appris.
    @param max_images      Images par jeu au plus.
    @param progress        Fonction facultative progress(fraction, texte).
    @return Triplet (noms des campagnes enregistrées, tableau de proof_table(), liste des erreurs).
    @throws ValueError si aucun jeu ou aucun codec n'est utilisable.
    """
    names = [n for n in dataset_names if datasets_map.get(n)]
    if not names:
        raise ValueError("aucun jeu d'images disponible")
    if not codec_keys:
        raise ValueError("aucun codec disponible")
    campaigns, errors, frames = [], [], []
    for i, ds in enumerate(names):
        def sub(frac, text, i=i):
            if progress:
                progress((i + frac) / len(names), text)
        df, path, errs = bench.run_benchmark(codec_keys, datasets_map[ds][:max_images], mode, points, backend,
                                             True, f"preuve_{ds}_{mode}", progress=sub)
        errors += [f"{ds} : {e}" for e in errs]
        if path is not None:
            campaigns.append(path.stem)
            frames.append(df)
    agg = bench.aggregate(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()
    return campaigns, proof_table(agg, floor), errors
