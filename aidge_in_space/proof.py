"""! @brief Préréglage « Preuve de compression » : campagne en un clic et tableaux de BD-rate.

Tout est en fonctions pures (sans Gradio) : choix des jeux et des codecs, campagne par jeu, et
tableau qui donne, pour chaque courbe, le taux de compression, le débit au plancher de qualité et le
BD-rate contre JPEG 2000 et contre le modèle pré-entraîné de même famille, en PSNR et en MS-SSIM.
Quand un BD-rate n'est pas calculable, la raison remplace le chiffre.
Les comparaisons portent sur le débit hors en-tête (bench.rate_column()) ; les CSV sans cette mesure
retombent sur le fichier complet, et le tableau le dit.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import bench
from .codecs import all_codecs
from .metrics import MS_SSIM_MIN_SIDE, bd_rate

## Plancher de qualité par défaut (PSNR, dB) : en dessous, l'image n'est plus jugée exploitable.
QUALITY_FLOOR_DB = 28.0
## Préfixe du nom des jeux lunaires (ensembles de test des splits lunaires).
MOON_PREFIX = "lunaire"
## Nombre maximal d'images par jeu (la campagne tourne de façon synchrone dans l'app).
PROOF_MAX_IMAGES = 8
## Jeu de test par défaut de la preuve, quand il est installé (tuiles 64x64 nommées @c <source>_NNN.png).
VIVERIS_TEST = "viveris-test"
## Images mesurées sur VIVERIS_TEST : une par source du jeu officiel.
VIVERIS_IMAGES = 52
## Niveaux par codec (au moins 4 sont nécessaires au BD-rate).
PROOF_POINTS = 8
## Codec de référence classique du BD-rate.
CLASSIC_REFERENCE = "jpeg2000"
## Codec appris pré-entraîné de référence par famille d'entropie (hyperprior ou factorisé).
BASE_MODELS = {"hyperprior": "bmshj2018-hyperprior", "factorized": "bmshj2018-factorized"}
## Qualités comparées : colonne de bench.aggregate() -> libellé.
QUALITIES = {"psnr": "PSNR", "ms_ssim_db": "MS-SSIM"}


def split_modes():
    """! @brief Mode (gris ou rgb) de chaque ensemble de test de split, lu dans le split.

    @return Dictionnaire « <nom du split> (test) » -> mode ; les splits illisibles sont ignorés.
    """
    from . import splits                       # import tardif : splits n'est utile qu'ici
    out = {}
    for path in splits.list_splits():
        try:
            s = splits.load_split(path)
        except (OSError, ValueError):
            continue
        out[f"{s.name} (test)"] = s.mode
    return out


def pick_datasets(available, mode=None, modes=None):
    """! @brief Jeux cochés par défaut : VIVERIS_TEST seul s'il est installé ; sinon un jeu de test lunaire
    du mode demandé puis Kodak, rien d'autre.

    @param available  Noms des jeux disponibles (clés de images.datasets()).
    @param mode       @c "gris" ou @c "rgb" ; None ne filtre pas sur le mode.
    @param modes      Mode de chaque ensemble de test de split (split_modes() si None) ; un jeu absent
                      de ce dictionnaire (jeu lunaire hors split) est accepté quel que soit le mode.
    @return Liste de 0 à 2 noms : VIVERIS_TEST, ou le jeu lunaire (le dernier par ordre alphabétique, donc
            la version la plus récente) puis Kodak. Un split de mode @c "tous" convient aux deux modes.
    """
    if VIVERIS_TEST in available:
        return [VIVERIS_TEST]
    modes = split_modes() if modes is None else modes
    moon = sorted(n for n in available
                  if n.startswith(MOON_PREFIX) and (mode is None or modes.get(n, mode) in (mode, "tous")))
    names = moon[-1:]
    if "kodak" in available:
        names.append("kodak")
    return names


def proof_images(name, paths, max_images=PROOF_MAX_IMAGES):
    """! @brief Images d'un jeu mesurées par la preuve.

    VIVERIS_TEST est trié par source : ses premières images viendraient toutes de la même. On prend la
    première tuile de chaque source, puis au plus VIVERIS_IMAGES sources réparties régulièrement.
    @param name        Nom du jeu.
    @param paths       Chemins du jeu.
    @param max_images  Images au plus pour les autres jeux (les premières).
    @return Liste de chemins.
    """
    if name != VIVERIS_TEST:
        return list(paths[:max_images])
    first = {}
    for p in sorted(paths, key=lambda p: Path(p).name):
        first.setdefault(Path(p).stem.rsplit("_", 1)[0], p)
    picked = list(first.values())
    n = min(VIVERIS_IMAGES, len(picked))
    return [picked[i * len(picked) // n] for i in range(n)]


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
    @return Clé du pré-entraîné de la famille (@c bmshj2018-<base>-ft-... a pour base @c <base> ; une série
            balle2017 : hyperprior si la clé le mentionne, factorisé sinon), None pour un codec classique
            ou pour un pré-entraîné lui-même.
    """
    for base, pretrained in BASE_MODELS.items():
        if key.startswith(f"bmshj2018-{base}-ft-"):
            return pretrained
    if not key.startswith("balle2017"):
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
    if metric.startswith("ms_ssim") and (ref[metric].isna().all() or test[metric].isna().all()):
        return None, f"MS-SSIM indisponible (images de moins de {MS_SSIM_MIN_SIDE} px de côté)"
    finite = {}
    for name, g in (("référence", ref), ("courbe", test)):
        # deux niveaux au même résultat (plancher d'un format sur une tuile) ne font qu'un point
        g = g[np.isfinite(g[metric]) & (g["bpp"] > 0)].drop_duplicates(["bpp", metric]).sort_values("bpp")
        finite[name] = g
        if len(g) < 4:
            return None, f"{len(g)} points sur 4 ({name})"
        if not (np.diff(g["bpp"].to_numpy()) > 0).all() or not (np.diff(g[metric].to_numpy()) > 0).all():
            return None, f"{name} non monotone"
    ref, test = finite["référence"], finite["courbe"]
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
    @return DataFrame : jeu, courbe, bpp au plancher (hors en-tête et fichier complet), taux de compression,
            débit utilisé, puis BD-rate (PSNR et MS-SSIM) contre JPEG 2000 et contre le modèle de base, taux
            et BD-rate calculés sur le débit nommé (bench.rate_column()) ; vide si @p agg est vide.
    """
    if agg is None or agg.empty:
        return pd.DataFrame()
    rows = []
    for campagne, camp in agg.groupby("campagne", sort=False):
        used = bench.rate_column(camp)
        by_codec = {k: g.assign(bpp=g[used], bpp_fichier=g["bpp"]) for k, g in camp.groupby("codec", sort=False)}
        for codec, g in by_codec.items():
            fb = floor_bpp(g, floor)
            mode = g["mode"].iloc[0]
            full = floor_bpp(g.assign(bpp=g["bpp_fichier"]), floor)
            missed = "plancher non atteint"
            payload = "absent" if used == "bpp" else (fb if not math.isnan(fb) else missed)
            row = {"jeu": campagne, "courbe": g["codec_label"].iloc[0],
                   f"bpp à {floor:g} dB, hors en-tête": payload,
                   f"bpp à {floor:g} dB, fichier complet": full if not math.isnan(full) else missed,
                   f"taux à {floor:g} dB": compression_ratio(mode, fb) if not math.isnan(fb) else "-",
                   "débit utilisé": bench.RATE_LABELS[used]}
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


## Métriques du plancher : colonne de bench.aggregate() -> (libellé, unité, seuil par défaut).
## MS-SSIM est stockée en linéaire [0, 1] dans les CSV (colonne @c ms_ssim) ; le plancher se règle sur
## sa version en dB (@c ms_ssim_db = -10 log10(1 - MS-SSIM)), 15 dB valant MS-SSIM = 0,968.
FLOOR_METRICS = {"psnr": ("PSNR", "dB", QUALITY_FLOOR_DB), "ms_ssim_db": ("MS-SSIM", "dB", 15.0)}
## Références classiques du gain de débit : clé de codec -> nom affiché.
GAIN_REFERENCES = {CLASSIC_REFERENCE: "JPEG 2000", "bpg": "BPG"}
## Aide affichée sous le tableau « débit minimal ».
MINIMAL_HELP = (
    "**Débit minimal** : parmi les niveaux réellement mesurés, le plus bas débit (bpp) dont la qualité atteint "
    "le plancher. Les débits, taux et gains sont **hors en-tête** (colonne « débit utilisé ») : sur une petite "
    "image, l'en-tête du fichier pèse plus que les données. « fichier complet (repli) » : la campagne n'a pas "
    "cette mesure. « fichier complet (bpp) » donne le poids réel du même niveau. « jamais atteint » : aucun niveau ne passe. **Taux** : 8 (gris) ou 24 (RGB) bits bruts par "
    "pixel divisés par le débit. **MS-SSIM** se règle en décibels, -10 log10(1 - MS-SSIM) : 15 dB équivaut à "
    "MS-SSIM = 0,968 ; les CSV stockent la valeur linéaire entre 0 et 1. Les colonnes JPEG 2000 et BPG se "
    "lisent sur la courbe de ce codec, interpolée en log du débit, **sans extrapolation** : « hors plage » "
    "veut dire que le débit ou le plancher sort des points mesurés. **Gain** : économie de débit de la série "
    "face au débit dont la référence a besoin pour le même plancher (positif = moins de bits).")


def _points(curve, metric):
    """! @brief Points finis d'une courbe, triés par débit croissant (colonnes @c bpp et @p metric)."""
    if curve is None or len(curve) == 0 or metric not in curve:
        return np.empty(0), np.empty(0)
    g = curve[np.isfinite(curve["bpp"]) & np.isfinite(curve[metric]) & (curve["bpp"] > 0)].sort_values("bpp")
    return g["bpp"].to_numpy(dtype=float), g[metric].to_numpy(dtype=float)


def min_rate_at_floor(curve, metric, floor):
    """! @brief Plus bas débit mesuré dont la qualité atteint le plancher.

    @param curve   Points d'une courbe (colonnes @c bpp et @p metric) ; les NaN sont ignorés.
    @param metric  @c psnr ou @c ms_ssim_db.
    @param floor   Seuil de qualité (dB).
    @return Couple (débit, qualité à ce débit), (NaN, NaN) si aucun niveau ne passe.
    """
    bpp, q = _points(curve, metric)
    ok = q >= floor
    if not ok.any():
        return float("nan"), float("nan")
    i = int(np.argmax(ok))                      # bpp trié : premier niveau qui passe = plus bas débit
    return float(bpp[i]), float(q[i])


def quality_at_rate(curve, metric, rate):
    """! @brief Qualité d'une courbe à un débit donné, interpolée linéairement en log du débit.

    @param curve   Points de la courbe.
    @param metric  @c psnr ou @c ms_ssim_db.
    @param rate    Débit voulu (bpp).
    @return Couple (qualité ou None, raison ou chaîne vide) ; None et « hors plage » sans extrapolation.
    """
    bpp, q = _points(curve, metric)
    if len(bpp) == 0:
        return None, "courbe absente"
    if len(bpp) == 1:
        return (float(q[0]), "") if math.isclose(bpp[0], rate, rel_tol=1e-9) else (None, "un seul niveau")
    if not (bpp[0] <= rate <= bpp[-1]):
        return None, "hors plage"
    return float(np.interp(math.log(rate), np.log(bpp), q)), ""


def rate_at_quality(curve, metric, floor):
    """! @brief Débit dont une courbe a besoin pour atteindre le plancher, interpolé en log du débit.

    Sur une courbe non monotone, c'est le premier franchissement du plancher en débit croissant.
    @param curve   Points de la courbe.
    @param metric  @c psnr ou @c ms_ssim_db.
    @param floor   Seuil de qualité (dB).
    @return Couple (débit ou None, raison ou chaîne vide) : « hors plage » si le plancher est déjà atteint
            au plus bas niveau mesuré ou jamais atteint, sans extrapolation.
    """
    bpp, q = _points(curve, metric)
    if len(bpp) == 0:
        return None, "courbe absente"
    if len(bpp) == 1:
        return (float(bpp[0]), "") if q[0] == floor else (None, "un seul niveau")
    if q[0] >= floor:
        return None, "hors plage"
    for i in range(1, len(bpp)):
        if q[i] >= floor:
            t = (floor - q[i - 1]) / (q[i] - q[i - 1])
            return float(math.exp(math.log(bpp[i - 1]) + t * (math.log(bpp[i]) - math.log(bpp[i - 1])))), ""
    return None, "hors plage"


def _fmt(value, reason, spec):
    """! @brief Cellule : le nombre formaté, ou la raison (« - » si aucune)."""
    return format(value, spec) if value is not None else (reason or "-")


def minimal_rate_table(agg, metric="psnr", floor=None):
    """! @brief Vue « débit minimal » : plus bas débit mesuré au plancher, par série et par jeu.

    Marche sur une campagne de banc rechargée depuis un CSV comme sur la preuve.
    @param agg     Points agrégés (bench.aggregate()), une ou plusieurs campagnes.
    @param metric  @c psnr ou @c ms_ssim_db (MS-SSIM en dB).
    @param floor   Seuil de qualité en dB (défaut de la métrique si None).
    @return Couple (DataFrame, phrase de verdict en Markdown). Une ligne par série, triée par débit
            croissant dans chaque jeu (séries qui n'atteignent jamais le plancher en dernier), la gagnante
            marquée ; table vide et phrase d'explication si @p agg est vide.
    @throws ValueError si @p metric est inconnue.
    """
    if metric not in FLOOR_METRICS:
        raise ValueError(f"métrique inconnue : {metric}")
    name, unit, default = FLOOR_METRICS[metric]
    floor = default if floor is None or not np.isfinite(floor) else float(floor)
    if agg is None or agg.empty:
        return pd.DataFrame(), "Aucune mesure : lancez une campagne ou rechargez-en une."
    if metric not in agg or not np.isfinite(agg[metric]).any():
        return pd.DataFrame(), (f"Aucune valeur de {name} dans ces mesures (MS-SSIM demande des images d'au moins "
                                f"{MS_SSIM_MIN_SIDE} pixels de côté).")
    rows, verdicts = [], []
    for campagne, camp in agg.groupby("campagne", sort=False):
        used = bench.rate_column(camp)
        used_label = bench.RATE_LABELS[used] + (" (repli)" if used == "bpp" else "")
        by_codec = {k: g.assign(bpp=g[used], bpp_fichier=g["bpp"]) for k, g in camp.groupby("codec", sort=False)}
        recs = []
        for codec, g in by_codec.items():
            rate, qual = min_rate_at_floor(g, metric, floor)
            mode = g["mode"].iloc[0]
            rec = {"codec": codec, "label": g["codec_label"].iloc[0], "rate": rate, "mode": mode, "gains": {}}
            full = g.loc[g["bpp"] == rate, "bpp_fichier"].min() if rate == rate else None
            row = {"jeu": campagne, "série": rec["label"],
                   "débit minimal (bpp)": round(rate, 4) if rate == rate else "jamais atteint",
                   "débit utilisé": used_label,
                   "fichier complet (bpp)": round(full, 4) if rate == rate else "-",
                   "taux": round(compression_ratio(mode, rate), 1) if rate == rate else "-",
                   f"{name} atteint ({unit})": round(qual, 2) if qual == qual else "-"}
            for ref_key, ref_name in GAIN_REFERENCES.items():
                ref = by_codec.get(ref_key)
                if ref is None:
                    continue
                if ref_key == codec:
                    row.update({f"{ref_name} au même débit ({unit})": "-", f"débit {ref_name} au plancher (bpp)": "-",
                                f"gain vs {ref_name}": "-"})
                    continue
                q_ref, why_q = quality_at_rate(ref, metric, rate) if rate == rate else (None, "jamais atteint")
                r_ref, why_r = rate_at_quality(ref, metric, floor)
                gain = (1 - rate / r_ref) * 100 if rate == rate and r_ref else None
                rec["gains"][ref_name] = gain
                row.update({f"{ref_name} au même débit ({unit})": _fmt(q_ref, why_q, ".2f"),
                            f"débit {ref_name} au plancher (bpp)": _fmt(r_ref, why_r, ".4f"),
                            f"gain vs {ref_name}": _fmt(gain, "jamais atteint" if rate != rate else why_r, "+.1f")
                            + (" %" if gain is not None else "")})
            recs.append((rec, row))
        recs.sort(key=lambda p: (p[0]["rate"] != p[0]["rate"], p[0]["rate"]))
        if recs and recs[0][0]["rate"] == recs[0][0]["rate"]:
            win = recs[0][0]
            recs[0][1]["série"] = "★ " + win["label"]
            verdicts.append(_verdict(campagne, win, name, floor, unit) + f" Débit {used_label}.")
        else:
            verdicts.append(f"**{campagne}** : aucune série n'atteint {floor:g} {unit} de {name}.")
        rows += [r for _, r in recs]
    df = pd.DataFrame(rows).fillna("-")
    return df, "\n\n".join(verdicts)


def _verdict(jeu, win, name, floor, unit):
    """! @brief Phrase de verdict en clair pour la série gagnante d'un jeu."""
    text = (f"**{jeu}** : à {floor:g} {unit} de {name}, **{win['label']}** est la plus économe, "
            f"{win['rate']:.3f} bpp (compression x{compression_ratio(win['mode'], win['rate']):.1f})")
    parts = [f"{abs(g):.0f} % de {'moins' if g > 0 else 'plus'} que {n}" for n, g in win["gains"].items()
             if g is not None]
    return text + (" : " + ", ".join(parts) + "." if parts else ".")


def estimate(datasets_map, dataset_names, codec_keys, points=PROOF_POINTS, max_images=PROOF_MAX_IMAGES):
    """! @brief Estimation de la charge d'une campagne : images mesurées, codecs et niveaux.

    @param datasets_map   Dictionnaire nom -> chemins d'images.
    @param dataset_names  Jeux à mesurer.
    @param codec_keys     Identifiants des codecs.
    @param points         Niveaux par codec.
    @param max_images     Images par jeu au plus.
    @return Couple (nombre d'images, nombre de codages = images x codecs x niveaux).
    """
    images = sum(len(proof_images(n, datasets_map.get(n) or [], max_images)) for n in dataset_names)
    return images, images * len(codec_keys) * points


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
        df, path, errs = bench.run_benchmark(codec_keys, proof_images(ds, datasets_map[ds], max_images), mode,
                                             points, backend,
                                             True, f"preuve_{ds}_{mode}", progress=sub)
        errors += [f"{ds} : {e}" for e in errs]
        if path is not None:
            campaigns.append(path.stem)
            frames.append(df)
    agg = bench.aggregate(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()
    return campaigns, proof_table(agg, floor), errors
