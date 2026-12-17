"""! @brief Interface Gradio de la plateforme : entraîner, suivre, tester, valider et optimiser un modèle.

Lancement : @c python -m aidge_in_space.app puis http://127.0.0.1:7860. Les actions principales sont aussi
exposées, avec des paramètres simples, par l'API Gradio (gradio_client) et comme outils MCP (actif par défaut,
AIDGE_UI_MCP=0 pour le désactiver) : voir ui_mcp.TOOLS. Les événements de l'interface elle-même sont privés.
Les onglets 1, 2 et 5 viennent de aidge_in_space.ui_training et aidge_in_space.ui_optim ; la bulle de
l'assistant, de aidge_in_space.ui_assistant.
"""
import argparse
import ipaddress
import os
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from . import backends, bench, config, profiling, proof, ui_assistant, ui_mcp, ui_optim, ui_style, ui_training
from .codecs import LearnedCodec, all_codecs, closest_level, discover, get
from .images import MODE_LABELS, convert, datasets, download_kodak, load_image
from .metrics import MS_SSIM_MIN_SIDE

## Choix du mode d'image : (libellé, identifiant).
MODE_CHOICES = [(label, key) for key, label in MODE_LABELS.items()]
## Côté de la zone zoomée, en pixels de l'image.
ZOOM_SIZE = 128
## Agrandissement de la zone zoomée.
ZOOM_FACTOR = 3
## Tailles d'image proposées pour le profilage : libellé -> (H, W).
PROFILE_PRESETS = {"512 x 512": (512, 512), "Kodak 768 x 512": (512, 768), "1024 x 1024": (1024, 1024),
                   "2048 x 2048": (2048, 2048)}
## Codecs cochés par défaut dans « Comparer à » : les références demandées par le cas d'usage.
REFERENCE_KEYS = ("jpeg", "jpeg2000")
## Colonnes du tableau « Mesures » de l'onglet Tester, dans l'ordre de _row().
MEASURE_COLUMNS = ["codec", "niveau", "débit", "bpp", "bpp hors en-tête", "taux", "PSNR (dB)", "MS-SSIM",
                   "encodage (ms)", "dont analyse (ms)", "décodage (ms)", "détails"]
## Largeurs de ces colonnes : toutes visibles sans défilement sur un écran d'ordinateur.
MEASURE_WIDTHS = ["15%", "15%", "5%", "6%", "8%", "5%", "6%", "7%", "8%", "8%", "8%", "9%"]


# ---------------------------------------------------------------- choix proposés

def codec_choices(mode, learned_only=False):
    """! @brief Codecs disponibles dans un mode, pour un menu Gradio.

    @param mode          @c "gris" ou @c "rgb".
    @param learned_only  True pour ne garder que les codecs appris.
    @return Liste de couples (libellé, identifiant).
    """
    out = []
    for c in all_codecs():
        if mode in c.modes and c.available()[0] and (not learned_only or isinstance(c, LearnedCodec)):
            out.append((c.label, c.key))
    return out


def model_mode(key):
    """! @brief Mode d'image d'un modèle appris, déduit de ses canaux d'entrée.

    @param key  Identifiant du codec appris.
    @return @c "rgb" pour un modèle à 3 canaux, sinon @c "gris".
    """
    return "rgb" if get(key).in_ch == 3 else "gris"


def model_choices():
    """! @brief Modèles appris de tous les modes pour un menu, ceux entraînés sur la plateforme d'abord.

    @return Liste de couples (libellé, identifiant).
    """
    learned = [c for c in all_codecs() if isinstance(c, LearnedCodec) and c.available()[0]]
    learned.sort(key=lambda c: getattr(c, "series", None) is None)        # tri stable : l'ordre du registre reste
    return [(c.label, c.key) for c in learned]


def reference_choices(key):
    """! @brief Codecs auxquels comparer un modèle : ceux de son mode, sauf lui-même.

    @param key  Identifiant du modèle.
    @return Couple (liste de (libellé, identifiant), identifiants cochés par défaut).
    """
    if not key:
        return [], []
    choices = [c for c in codec_choices(model_mode(key)) if c[1] != key]
    return choices, [v for _, v in choices if v in REFERENCE_KEYS]


def model_updates(key, level_idx=0):
    """! @brief Menus qui dépendent du modèle à tester.

    @param key        Identifiant du modèle, ou None.
    @param level_idx  Indice du niveau à sélectionner.
    @return Couple de gr.update pour (niveau, « Comparer à »).
    """
    choices, checked = reference_choices(key)
    levels = level_choices(key, model_mode(key)) if key else []
    return (gr.update(choices=levels, value=level_idx if key else None), gr.update(choices=choices, value=checked))


def _find_model(name):
    """! @brief Codec et indice de niveau du checkpoint de nom @p name, ou None s'il n'est pas enregistré."""
    for c in all_codecs():
        if isinstance(c, LearnedCodec):
            for i, level in enumerate(c.levels(model_mode(c.key))):
                if Path(str(level.value)).name == name:
                    return c.key, i
    return None


def open_model(ckpt_path):
    """! @brief Sélectionne dans l'onglet Tester le modèle issu d'un entraînement.

    Le registre est relu si le checkpoint n'y figure pas encore (entraînement en cours, autre session).
    @param ckpt_path  Chemin du checkpoint du job, ou None.
    @return Triplet de gr.update pour (modèle, niveau, « Comparer à »).
    @throws gr.Error si l'entraînement n'a pas encore produit de modèle.
    """
    name = Path(ckpt_path).name if ckpt_path else None
    found = _find_model(name) if name else None
    if name and found is None:
        discover()
        found = _find_model(name)
    if found is None:
        raise gr.Error("Cet entraînement n'a pas encore produit de modèle à tester.")
    key, level_idx = found
    return (gr.update(choices=model_choices(), value=key),) + model_updates(key, level_idx)


def backend_choices():
    """! @brief Moteurs disponibles : liste de couples (libellé, identifiant)."""
    return [(backends.BACKENDS[k], k) for k in backends.available_backends()]


def level_choices(key, mode):
    """! @brief Niveaux d'un codec : liste de couples (libellé, indice dans levels(mode))."""
    if not key:
        return []
    return [(lvl.label, i) for i, lvl in enumerate(get(key).levels(mode))]


def dataset_choices():
    """! @brief Noms des jeux d'images disponibles."""
    return list(datasets())


def image_choices(dataset):
    """! @brief Noms de fichier des images d'un jeu."""
    return [p.name for p in datasets().get(dataset, [])]


def codecs_markdown():
    """! @brief Tableau Markdown de tous les codecs enregistrés (section « Aide »)."""
    lines = ["| Codec | Famille | Modes | Description |", "| :- | :- | :- | :- |"]
    for c in all_codecs():
        ok, why = c.available()
        desc = c.description + ("" if ok else f" **Indisponible : {why}**")
        lines.append(f"| {c.label} (`{c.key}`) | {c.family} | {', '.join(c.modes)} | {desc} |")
    return "\n".join(lines)


def _image(dataset, name, upload, mode):
    """! @brief Image à traiter : l'image importée si elle existe, sinon celle choisie dans le jeu.

    @param dataset  Jeu d'images.
    @param name     Nom de fichier de l'image dans le jeu.
    @param upload   Image importée (PIL), ou None.
    @param mode     @c "gris" ou @c "rgb".
    @return Couple (image uint8, titre).
    @throws gr.Error si aucune image n'est choisie.
    """
    if upload is not None:
        return convert(upload, mode), "image importée"
    paths = {p.name: p for p in datasets().get(dataset, [])}
    if name not in paths:
        raise gr.Error("Choisissez une image (ou importez-en une).")
    return load_image(paths[name], mode), name


def _selected(key, level_idx, mode):
    """! @brief Codec et niveau choisis dans un onglet.

    @param key        Identifiant du codec.
    @param level_idx  Indice du niveau dans levels(mode) (valeur du menu, éventuellement texte).
    @param mode       @c "gris" ou @c "rgb".
    @return Couple (Codec, Level).
    @throws gr.Error si le codec ou le niveau est absent ou invalide.
    """
    if not key or level_idx is None:
        raise gr.Error("Choisissez un codec et un niveau.")
    codec = get(key)
    levels = codec.levels(mode)
    try:
        return codec, levels[int(level_idx)]
    except (ValueError, IndexError):
        raise gr.Error(f"Niveau invalide : {level_idx}.") from None


def _zoom(img, zx, zy):
    """! @brief Zone carrée agrandie ZOOM_FACTOR fois (plus proche voisin), pour comparer les détails.

    @param img  Image uint8.
    @param zx   Position horizontale de la zone, en % de la marge disponible.
    @param zy   Position verticale de la zone, en %.
    @return Image PIL.
    """
    H, W = img.shape[:2]
    s = min(ZOOM_SIZE, H, W)
    x0 = int(round((W - s) * zx / 100))
    y0 = int(round((H - s) * zy / 100))
    crop = Image.fromarray(img[y0:y0 + s, x0:x0 + s])
    return crop.resize((s * ZOOM_FACTOR, s * ZOOM_FACTOR), Image.NEAREST)


def _row(row, res):
    """! @brief Ligne de tableau affichée pour une mesure de bench.evaluate()."""
    return {
        "codec": row["codec_label"], "niveau": row["niveau_label"], "débit": row["débit"], "bpp": row["bpp"],
        "bpp hors en-tête": row["bpp_hors_entete"], "taux": row["taux"], "PSNR (dB)": row["psnr"], "MS-SSIM": row["ms_ssim"],
        "encodage (ms)": row["t_encodage_ms"], "dont analyse (ms)": row["t_analyse_ms"],
        "décodage (ms)": row["t_decodage_ms"],
        "détails": ", ".join(f"{k} : {v}" for k, v in res.info.items()),
    }


def _round(df, digits=3):
    """! @brief Arrondit un DataFrame pour l'affichage (laisse un DataFrame vide tel quel)."""
    return df.round(digits) if not df.empty else df


# ---------------------------------------------------------------- onglet Tester

def run_test(dataset, name, upload, key, level_idx, references, backend, real_rate, zx, zy, progress=gr.Progress()):
    """! @brief Onglet « Tester » : un modèle sur une image, avec sa carte d'erreur, face à d'autres codecs.

    Le mode d'image est celui du modèle. Chaque codec de @p references est pris au niveau le plus proche du débit
    obtenu par le modèle ; un codec en erreur est signalé (gr.Warning) et sauté.
    @param dataset     Jeu d'images.
    @param name        Image du jeu.
    @param upload      Image importée (PIL) ou None.
    @param key         Identifiant du modèle.
    @param level_idx   Indice du niveau du modèle.
    @param references  Identifiants des codecs auxquels le comparer.
    @param backend     Moteur de l'encodeur des codecs appris.
    @param real_rate   Débit réel ou estimé.
    @param zx          Position horizontale du zoom, en %.
    @param zy          Position verticale du zoom, en %.
    @param progress    Barre de progression Gradio.
    @return Triplet (galerie des reconstructions, galerie des zooms, tableau des mesures).
    @throws gr.Error si le modèle, le niveau ou l'image manque, ou si le modèle échoue.
    """
    mode = model_mode(key) if key else None
    codec, level = _selected(key, level_idx, mode)
    img, title = _image(dataset, name, upload, mode)
    H, W = img.shape[:2]
    n = 1 + len(references or [])
    progress(0, desc=f"{codec.label} · {level.label}")
    try:
        row, res = bench.evaluate(codec, img, level, mode, backend, real_rate)
    except Exception as e:
        raise gr.Error(f"{codec.label} : {e}") from None
    diff = np.abs(img.astype(np.int16) - res.recon.astype(np.int16))
    diff = np.clip(diff * 4, 0, 255).astype(np.uint8)            # erreur amplifiée x4
    gallery = [(Image.fromarray(img), f"Original · {title} · {W}x{H}"),
               (Image.fromarray(res.recon),
                f"{codec.label} · {level.label} · {row['bpp']:.3f} bpp · {row['psnr']:.2f} dB"),
               (Image.fromarray(diff), "Erreur du modèle x 4")]
    zooms = [(_zoom(img, zx, zy), "Original"), (_zoom(res.recon, zx, zy), f"{codec.label} · {row['bpp']:.3f} bpp")]
    rows = [_row(row, res)]
    for i, ref_key in enumerate(references or [], start=1):
        try:
            ref = get(ref_key)
            progress(i / n, desc=f"{ref.label} : recherche du niveau")
            ref_level = closest_level(ref, img, mode, row["bpp"])
            ref_row, ref_res = bench.evaluate(ref, img, ref_level, mode, backend, real_rate)
        except Exception as e:
            gr.Warning(f"{ref_key} : {e}")
            continue
        gallery.append((Image.fromarray(ref_res.recon),
                        f"{ref.label} · {ref_level.label} · {ref_row['bpp']:.3f} bpp · {ref_row['psnr']:.2f} dB"))
        zooms.append((_zoom(ref_res.recon, zx, zy), f"{ref.label} · {ref_row['bpp']:.3f} bpp"))
        rows.append(_row(ref_row, ref_res))
    return gallery, zooms, _round(pd.DataFrame(rows))


# ---------------------------------------------------------------- onglet Valider

def image_count_slider(n):
    """! @brief Bornes du curseur « Nombre d'images » pour un jeu de @p n images.

    Gradio refuse un curseur dont le minimum égale le maximum : le maximum vaut au moins 2, même pour
    un jeu vide ou d'une seule image (le benchmark prend alors les images qui existent).
    @param n  Nombre d'images du jeu.
    @return Dictionnaire @c maximum et @c value, à passer à gr.Slider ou à gr.update.
    """
    return {"maximum": max(2, n), "value": min(4, max(1, n))}


def run_benchmark(dataset, n_images, mode, keys, points, backend, real_rate, name, ref, metric,
                  progress=gr.Progress()):
    """! @brief Onglet « Valider » : lance une campagne, l'enregistre et l'affiche.

    @param dataset    Jeu d'images.
    @param n_images   Nombre d'images du jeu à utiliser.
    @param mode       @c "gris" ou @c "rgb".
    @param keys       Identifiants des codecs.
    @param points     Niveaux par codec.
    @param backend    Moteur de l'encodeur des codecs appris.
    @param real_rate  Débit réel ou estimé.
    @param name       Nom de la campagne (jamais écrasée, voir bench.campaign_name()).
    @param ref        Courbe de référence du BD-rate.
    @param metric     Qualité du BD-rate (@c psnr ou @c ms_ssim_db).
    @param progress   Barre de progression Gradio.
    @return Statut (Markdown), mise à jour de la liste des campagnes, puis les sorties de show_runs().
    @throws gr.Error si aucun codec n'est coché ou si le jeu d'images est vide.
    """
    if not keys:
        raise gr.Error("Cochez au moins un codec.")
    paths = datasets().get(dataset, [])[:int(n_images)]
    if not paths:
        raise gr.Error("Jeu d'images vide.")
    t0 = time.time()
    df, path, errors = bench.run_benchmark(keys, paths, mode, int(points), backend, real_rate, name,
                                           progress=lambda f, d: progress(f, desc=d))
    if path is None:
        status = "Aucune mesure réussie : rien n'a été enregistré."
        selected = []
    else:
        status = f"Campagne **{path.stem}** : {len(df)} mesures en {time.time() - t0:.0f} s."
        selected = [path.stem]
    if errors:
        status += f"\n\nErreurs ({len(errors)}) :\n" + "\n".join(f"- {e}" for e in errors[:10])
    return (status, gr.update(choices=bench.list_runs(), value=selected)) + show_runs(selected, ref, metric)


def proof_sets_update(mode):
    """! @brief Menu des jeux de la preuve, relu sur le disque et remis à son choix par défaut.

    @param mode  @c "gris" ou @c "rgb".
    @return gr.update (choix et sélection, voir proof.pick_datasets()).
    """
    names = list(datasets())
    return gr.update(choices=names, value=proof.pick_datasets(names, mode))


def run_proof_preset(mode, floor, ref, metric, dataset_names=None, progress=gr.Progress()):
    """! @brief Préréglage « Preuve de compression » : jeux choisis, tous les codecs, débit réel.

    @param mode      @c "gris" ou @c "rgb".
    @param floor     Plancher de qualité (PSNR, dB).
    @param ref       Courbe de référence du BD-rate.
    @param metric    Qualité du BD-rate.
    @param dataset_names  Jeux à mesurer ; vide : choix par défaut (proof.pick_datasets()).
    @param progress  Barre de progression Gradio.
    @return Statut, mise à jour de la liste des campagnes, sorties de show_runs() puis tableau de la preuve.
    @throws gr.Error si aucun jeu d'images ou aucun codec n'est disponible.
    """
    available = datasets()
    names = list(dataset_names or proof.pick_datasets(list(available), mode))
    keys = proof.proof_codec_keys(mode)
    images, codings = proof.estimate(available, names, keys)
    estimate = (f"Estimation : {images} images x {len(keys)} codecs x {proof.PROOF_POINTS} niveaux = "
                f"{codings} codages (au plus {proof.PROOF_MAX_IMAGES} images par jeu, {proof.VIVERIS_IMAGES} pour "
                f"{proof.VIVERIS_TEST}).")
    gr.Info(estimate)
    t0 = time.time()
    try:
        campaigns, table, errors = proof.run_proof(available, names, mode, keys, floor or proof.QUALITY_FLOOR_DB,
                                                   progress=lambda f, d: progress(f, desc=d))
    except ValueError as e:
        raise gr.Error(f"Preuve impossible : {e}.")
    status = (f"{estimate}\n\nPreuve de compression : {len(campaigns)} campagne(s) ({', '.join(campaigns)}), "
              f"{len(keys)} codecs, débit réel, en {time.time() - t0:.0f} s. Plancher de qualité : "
              f"{floor or proof.QUALITY_FLOOR_DB:g} dB.")
    if errors:
        status += f"\n\nErreurs ({len(errors)}) :\n" + "\n".join(f"- {e}" for e in errors[:10])
    return (status, gr.update(choices=bench.list_runs(), value=campaigns)) + show_runs(campaigns, ref, metric) \
        + (_round(table, 3),)


def minimal_view(names, floor_metric, floor):
    """! @brief Vue « débit minimal » des campagnes affichées.

    @param names         Noms des campagnes (campagne de banc ou preuve, rechargées depuis leur CSV).
    @param floor_metric  @c psnr ou @c ms_ssim_db.
    @param floor         Seuil de qualité en dB (défaut de la métrique si vide).
    @return Couple (phrase de verdict Markdown, tableau).
    """
    agg = bench.aggregate(bench.load_runs(names or []))
    table, verdict = proof.minimal_rate_table(agg, floor_metric, floor)
    return verdict, _round(table, 4)


def floor_defaults(floor_metric):
    """! @brief Seuil proposé quand on change la métrique du plancher (28 dB en PSNR, 15 dB en MS-SSIM)."""
    return proof.FLOOR_METRICS[floor_metric][2]


def show_runs(names, ref, metric):
    """! @brief Affiche une ou plusieurs campagnes enregistrées.

    @param names   Noms des campagnes.
    @param ref     Courbe de référence du BD-rate ; remplacée par JPEG (ou la première courbe) si absente.
    @param metric  Qualité du BD-rate.
    @return Figures PSNR, MS-SSIM et temps, table des BD-rates, table des points, menu de référence
            mis à jour, et chemin du CSV si une seule campagne est affichée.
    """
    df = bench.load_runs(names or [])
    agg = bench.aggregate(df)
    curves = list(dict.fromkeys(agg["courbe"])) if not agg.empty else []
    if ref not in curves:
        ref = next((c for c in curves if c.startswith("JPEG")), curves[0] if curves else None)
    bd = bench.bd_table(agg, ref, metric) if ref else pd.DataFrame()
    cols = ["courbe", "niveau_label", "images", "bpp", "bpp_hors_entete", "taux", "psnr", "ms_ssim", "t_encodage_ms", "t_analyse_ms",
            "t_decodage_ms"]
    table = agg[cols] if not agg.empty else agg
    return (bench.rd_figure(agg, "psnr"), bench.rd_figure(agg, "ms_ssim_db"), bench.time_figure(agg),
            _round(bd, 2), _round(table, 4), gr.update(choices=curves, value=ref),
            str(bench.BENCH_DIR / f"{names[0]}.csv") if names and len(names) == 1 else None)


# ---------------------------------------------------------------- coût sur la carte (onglet Valider)

def _input_shape(codec, preset):
    """! @brief Forme d'entrée (1, C, H, W) de l'encodeur d'un codec appris pour une taille prédéfinie."""
    H, W = PROFILE_PRESETS[preset]
    return 1, codec.in_ch, H, W


def profile(key, level_idx, preset):
    """! @brief Profil couche par couche de la partie embarquée d'un modèle.

    Calculé sur l'architecture non entraînée : aucun téléchargement de poids.
    @param key        Identifiant du codec appris.
    @param level_idx  Indice du niveau.
    @param preset     Clé de PROFILE_PRESETS.
    @return Triplet (résumé Markdown, tableau des couches, figure de répartition des MAC).
    """
    codec, level = _selected(key, level_idx, model_mode(key) if key else None)
    shape = _input_shape(codec, preset)
    df = profiling.profile_module(codec.onboard_module(codec.make_model(level)), shape)
    s = profiling.summarize(df)
    n_params = f"{s['paramètres']:,}".replace(",", " ")
    md = (f"**{codec.label}** ({codec.architecture(level)}), entrée {'x'.join(map(str, shape[1:]))} : "
          f"**{s['GMAC']:.2f} GMAC**, {s['sqrt+div (M)']:.1f} M racines/divisions, "
          f"{n_params} paramètres ({s['poids fp32 (Mo)']:.2f} Mo en fp32, {s['poids int8 (Mo)']:.2f} Mo en int8), "
          f"plus grande activation {s['plus grande activation fp32 (Mo)']:.1f} Mo, "
          f"pic entrée + sortie d'une couche {s['pic entrée+sortie fp32 (Mo)']:.1f} Mo (fp32).")
    fig = _mac_figure(df)
    return md, _round(df, 3), fig


def _mac_figure(df):
    """! @brief Histogramme de la part des MAC par couche (convolutions en bleu, GDN en orange)."""
    fig = Figure(figsize=(8, 3.5))
    ax = fig.subplots()
    colors = ["tab:blue" if t.startswith("Conv") else "tab:orange" for t in df["type"]]
    ax.bar(df["couche"], df["% MAC"], color=colors)
    ax.set_ylabel("% des MAC")
    ax.set_title("Répartition du calcul (bleu : convolutions, orange : GDN)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def compare_encoders(preset, mode):
    """! @brief Totaux du profil de chaque architecture de chaque codec appris (un niveau par architecture).

    @param preset  Clé de PROFILE_PRESETS.
    @param mode    @c "gris" ou @c "rgb".
    @return Tableau : codec, architecture, niveaux concernés et totaux de profiling.summarize().
    """
    rows = []
    for c in all_codecs():
        if not isinstance(c, LearnedCodec) or mode not in c.modes or not c.available()[0]:
            continue
        seen = {}
        for level in c.levels(mode):
            arch = c.architecture(level)
            seen.setdefault(arch, []).append(level)
        for arch, levels in seen.items():
            module = c.onboard_module(c.make_model(levels[0]))
            s = profiling.summarize(profiling.profile_module(module, _input_shape(c, preset)))
            rows.append({"codec": c.label, "architecture": arch,
                         "niveaux": f"{levels[0].label} → {levels[-1].label}" if len(levels) > 1 else levels[0].label,
                         **s})
    df = pd.DataFrame(rows)
    return _round(df, 2)


def check_backends(key, level_idx, preset, progress=gr.Progress()):
    """! @brief Exécute l'encodeur entraîné sur chaque moteur et compare les sorties à PyTorch.

    Entrée aléatoire (graine fixe) ; le premier passage (export ONNX, compilation) est chronométré
    à part.
    @param key        Identifiant du codec appris.
    @param level_idx  Indice du niveau.
    @param preset     Clé de PROFILE_PRESETS.
    @param progress   Barre de progression Gradio.
    @return Tableau : moteur, temps de préparation, temps d'un passage, écart max et % de latents
            arrondis identiques à PyTorch.
    """
    codec, level = _selected(key, level_idx, model_mode(key) if key else None)
    enc = codec.encoder(level)
    x = np.random.default_rng(0).random(_input_shape(codec, preset), dtype=np.float32)
    ref = None
    rows = []
    names = backends.available_backends()
    n = len(names)
    for i, b in enumerate(names):
        progress(i / n, desc=f"{backends.BACKENDS[b]} : préparation (export ONNX, compilation)")
        t0 = time.perf_counter()
        run = backends.get_runner(b, enc, x.shape)
        y = run(x)                               # premier passage (échauffement)
        t_prep = time.perf_counter() - t0
        progress((i + 0.5) / n, desc=f"{backends.BACKENDS[b]} : mesure")
        t0 = time.perf_counter()
        y = run(x)
        t_run = time.perf_counter() - t0
        if ref is None:
            ref = y
        rows.append({"moteur": backends.BACKENDS[b], "préparation + 1er passage (s)": t_prep,
                     "temps (ms)": 1e3 * t_run, "écart max vs PyTorch": float(np.abs(y - ref).max()),
                     "latents arrondis identiques (%)": 100 * float(np.mean(np.round(y) == np.round(ref)))})
    return _round(pd.DataFrame(rows), 6)


# ---------------------------------------------------------------- liens entre onglets

def mode_updates(m):
    """! @brief Mises à jour des menus de codecs.

    Les menus de modèles couvrent tous les modes : seule leur liste change, la sélection de la session reste.
    @param m  @c "gris" ou @c "rgb", mode de l'onglet Valider.
    @return Tuple de gr.update pour (modèle à tester, codecs de la campagne, modèle du coût sur la carte).
    """
    keys = codec_choices(m)
    models = model_choices()
    return (gr.update(choices=models), gr.update(choices=keys, value=[v for _, v in keys]),
            gr.update(choices=models))


def codec_menus(m):
    """! @brief Relit le registre de codecs sans le redécouvrir (session neuve ou autre session ayant rechargé).

    @param m  Mode courant.
    @return Même forme que reload_codecs() : mode_updates(), puis le tableau des codecs.
    """
    return mode_updates(m) + (codecs_markdown(),)


def reload_codecs(m):
    """! @brief Redécouvre les codecs (bouton « Recharger les codecs », ou fin d'un entraînement).

    @param m  Mode courant.
    @return Les mises à jour de mode_updates(), puis le tableau des codecs (section « Aide »).
    """
    discover()
    backends.clear_runners()
    return mode_updates(m) + (codecs_markdown(),)


# ---------------------------------------------------------------- accès

def parse_users(spec):
    """! @brief Comptes de l'interface depuis AIDGE_UI_USERS (@c login:motdepasse,login2:motdepasse2).

    Chaque entrée est coupée au premier @c :. Les virgules dans un mot de passe ne sont pas prises en charge.
    @param spec  Texte de la variable, ou None.
    @return Liste de couples (login, mot de passe) ; vide si @p spec est vide.
    @throws ValueError si une entrée est mal formée (le mot de passe n'apparaît jamais dans le message).
    """
    if spec is None or not spec.strip():
        return []
    users = []
    for k, entry in enumerate(spec.split(","), start=1):
        login, sep, password = entry.strip().partition(":")
        login, password = login.strip(), password.strip()
        if not sep or not login or not password:
            raise ValueError(f"AIDGE_UI_USERS mal formé : entrée n°{k}")
        users.append((login, password))
    return users


def is_loopback(host):
    """! @brief Indique si une adresse d'écoute n'est joignable que depuis cette machine.

    @param host  Nom ou adresse (@c localhost, 127.0.0.1, ::1…).
    @return Faux pour une adresse vide, @c 0.0.0.0, @c :: ou toute autre adresse.
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_exposure(host, users, bind, in_docker):
    """! @brief Refuse d'exposer l'interface sur le réseau sans authentification.

    N'est plus appelée par main() tant que l'authentification passe par le proxy (voir main()) ; gardée, avec
    parse_users(), pour le jour où l'interface la gère de nouveau.
    @param host       Adresse d'écoute demandée.
    @param users      Comptes (parse_users()).
    @param bind       AIDGE_UI_BIND : adresse de l'hôte où Docker publie le port.
    @param in_docker  Vrai si le programme tourne dans un conteneur (alors @p bind prime sur @p host).
    @throws ValueError si l'adresse effective n'est pas locale et qu'aucun compte n'est défini.
    """
    effective = bind if in_docker and bind else host
    if not is_loopback(effective) and not users:
        raise ValueError(f"Exposition réseau refusée : l'interface écouterait sur {effective} sans "
                         "authentification. Définissez AIDGE_UI_USERS (login:motdepasse) ou gardez 127.0.0.1.")


# ---------------------------------------------------------------- interface

## Texte de la section « Aide » (Markdown).
HELP = """
### Mesures
- **bpp** : bits par pixel du flux compressé. **Réel** : taille du fichier produit par le codeur arithmétique
  (avec en-tête), décodé et vérifié. **Estimé** : entropie prédite par le modèle (plus rapide, écart de l'ordre de 0,5 %).
- **bpp hors en-tête** : le même flux sans les en-têtes du format. La preuve, les BD-rates et les gains
  l'utilisent : sur une tuile de 64x64, l'en-tête JPEG pèse plus que l'image.
- **PSNR** et **MS-SSIM** sur l'image 8 bits reconstruite (MS-SSIM à 5 échelles, image d'au moins {MS_SSIM_MIN_SIDE} px de côté).
  MS-SSIM (dB) = -10 log10(1 - MS-SSIM).
- **BD-rate** : écart de débit moyen à qualité égale par rapport à la courbe de référence (Bjøntegaard).
  Négatif = économie de débit. Il faut au moins 4 points par courbe et une plage de qualité commune.
- **Temps** : sur un thread de ce PC, donc indicatifs. L'**encodage** est ce qui tournerait à bord
  (transformée d'analyse + codage entropique, compilé par numba), l'**analyse** la seule transformée
  (exécutée par le moteur choisi). Le backend CPU d'Aidge est une implémentation de référence, lente sur PC.

### Ajouter un algorithme ou un modèle
Créer un fichier dans `aidge_in_space/codecs/` avec une fonction `codecs()` qui renvoie des objets `Codec` :
il apparaît automatiquement ici et dans la ligne de commande (bouton « Recharger les codecs » si l'interface tourne).

```python
from .base import Codec, Level, Result

class MonCodec(Codec):
    key, label, family = "mon-codec", "Mon codec", "Classique"
    modes = ("gris", "rgb")
    def levels(self, mode):                # du plus bas au plus haut débit
        return [Level(q, f"qualité {q}") for q in (10, 50, 90)]
    def run(self, img, level, mode, backend=None, real_rate=True):
        ...                                # compresser puis décompresser img (uint8)
        # dernier argument : taille du flux SANS en-tête (bits), pour la colonne bpp_hors_entete ; None si inconnue
        # (la preuve compare alors tout le monde sur le fichier complet, et le dit)
        return Result(recon, n_bits, "réel", {"encodage": t_enc, "décodage": t_dec}, {}, payload_bits)

def codecs():
    return [MonCodec()]
```
Pour un réseau, hériter de `LearnedCodec` (voir `bmshj2018.py`) : il suffit de fournir l'architecture et
le chargement des poids ; padding, moteurs (PyTorch, ONNX Runtime, Aidge), codage entropique et profilage sont communs.
Un nouveau modèle d'entropie s'ajoute en écrivant une sous-classe de `LatentCoding` (`aidge_in_space/coding.py`),
affectée à l'attribut `coding` du codec.
Les nouveaux modèles Ballé 2017 (`outputs/checkpoints/bls2017_*.pt`, du notebook ou de l'onglet Entraîner) et les
variantes de l'onglet Optimisation Aidge sont détectés seuls.

### Ligne de commande (machine d'entraînement, sans interface)
```
python -m aidge_in_space.bench --list
python -m aidge_in_space.bench --codecs jpeg,jpeg2000,bmshj2018-hyperprior --images 24 --mode rgb --points 6
```
Les campagnes sont écrites dans `outputs/bench/*.csv` (jamais écrasées) et relues par l'onglet Valider.
""".replace("{MS_SSIM_MIN_SIDE}", str(MS_SSIM_MIN_SIDE))


def build(host=None):
    """! @brief Construit l'interface (sans la lancer).

    @param host  Adresse d'écoute, pour le garde-fou d'exposition de l'assistant ; None : AIDGE_UI_HOST.
    @return gr.Blocks.
    """
    ds = dataset_choices()
    ds0 = ds[0] if ds else None
    imgs0 = image_choices(ds0)
    bk = backend_choices()
    models = model_choices()
    model0 = models[0][1] if models else None
    refs0, checked0 = reference_choices(model0)

    with gr.Blocks(title="AIDGE IN SPACE") as demo:
        ui_mcp.mount()          # outils de l'API et du MCP, avant les onglets : ils gardent leur nom
        ui_style.header()

        with gr.Tabs() as tabs:
            # ------------------------------------------------ Entraîner, Suivre
            connect = ui_training.build_tabs(tabs=tabs)

            # ------------------------------------------------ Tester
            with gr.Tab("3. Tester", id="tester"):
                ui_style.intro("**Jugez un modèle à l'œil sur une image.** Il est comparé aux formats de référence au "
                               "débit le plus proche : à taille égale, lequel garde la meilleure image ?",
                               "si le résultat convainc, mesurez le modèle sur un jeu entier dans **4. Valider**.")
                with gr.Row():
                    with gr.Column(scale=2, min_width=340):
                        with ui_style.card("Modèle"):
                            t_model = gr.Dropdown(models, value=model0, label="Modèle à tester")
                            t_level = gr.Dropdown(level_choices(model0, model_mode(model0)) if model0 else [],
                                                  value=0 if model0 else None, label="Niveau de compression",
                                                  allow_custom_value=True)
                        with ui_style.card("Image"):
                            dataset = gr.Dropdown(ds, value=ds0, label="Jeu d'images")
                            image_name = gr.Dropdown(imgs0, value=imgs0[0] if imgs0 else None, label="Image")
                            ui_style.hint("… ou importez votre propre image :")
                            upload = gr.Image(type="pil", label="… ou importer une image", show_label=False,
                                              sources=["upload", "clipboard"], height=170)
                        t_go = gr.Button("Tester", variant="primary", elem_classes="main-action")
                        with gr.Accordion("Comparer à (JPEG et JPEG 2000 par défaut)", open=False):
                            t_refs = gr.CheckboxGroup(refs0, value=checked0, label="Codecs de référence",
                                                      info="Au débit le plus proche de celui du modèle.")
                        with gr.Accordion("Options", open=False):
                            with gr.Row():
                                zx = gr.Slider(0, 100, value=50, step=1, label="Zoom : position x (%)")
                                zy = gr.Slider(0, 100, value=50, step=1, label="Zoom : position y (%)")
                            t_backend = gr.Dropdown(bk, value="torch", label="Moteur de l'encodeur",
                                                    info="Le résultat doit rester le même ; Aidge est bien plus lent "
                                                    "sur PC.")
                            t_real = gr.Checkbox(value=True, label="Débit réel (codeur arithmétique, plus lent)")
                    with gr.Column(scale=5, min_width=340):
                        with ui_style.card("Résultat", "L'original, le modèle, son erreur puis les comparaisons. "
                                           "**Erreur x 4** : plus c'est clair, plus le modèle s'écarte de l'original."):
                            gallery = gr.Gallery(label="Original, modèle, erreur et comparaisons", show_label=False,
                                                 columns=3, height=560, object_fit="contain")
                            ui_style.hint(f"**Zoom x{ZOOM_FACTOR}** : la même zone sur chaque image (position "
                                          "réglable dans Options).")
                            zoom = gr.Gallery(label=f"Zoom x{ZOOM_FACTOR}", show_label=False, columns=6, height=210,
                                              object_fit="contain")
                with ui_style.card("Mesures", "**bpp** : bits par pixel, plus bas signifie plus compressé. "
                                   "**PSNR** et **MS-SSIM** : fidélité à l'original, plus haut est meilleur."):
                    table = gr.Dataframe(show_label=False, wrap=True, headers=MEASURE_COLUMNS,
                                         column_widths=MEASURE_WIDTHS)
                t_model.input(model_updates, t_model, [t_level, t_refs])
                t_go.click(run_test, [dataset, image_name, upload, t_model, t_level, t_refs, t_backend, t_real, zx, zy],
                           [gallery, zoom, table])

            # ------------------------------------------------ Valider
            with gr.Tab("4. Valider", id="valider"):
                ui_style.intro("**Prouvez qu'un modèle fait mieux que JPEG.** Une campagne mesure les codecs cochés sur "
                               "tout un jeu d'images, à plusieurs débits. Elle reste enregistrée et peut être "
                               "réaffichée plus tard.")
                with gr.Row():
                    with gr.Column(scale=2, min_width=340):
                        with ui_style.card("Quoi comparer"):
                            mode = gr.Radio(MODE_CHOICES, value="gris", label="Mode")
                            b_keys = gr.CheckboxGroup(codec_choices("gris"),
                                                      value=[v for _, v in codec_choices("gris")],
                                                      label="Modèles et références")
                        with ui_style.card("Sur quelles images"):
                            b_dataset = gr.Dropdown(ds, value=ds0, label="Jeu d'images")
                            b_n = gr.Slider(1, step=1, label="Nombre d'images", **image_count_slider(len(imgs0)))
                        b_go = gr.Button("Lancer la campagne", variant="primary", elem_classes="main-action")
                        b_proof = gr.Button("Preuve de compression")
                        b_proof_sets = gr.Dropdown(ds, value=proof.pick_datasets(ds, "gris"), multiselect=True,
                                                   label="Jeux de la preuve")
                        ui_style.hint("**Preuve de compression** : un clic mesure tous les codecs disponibles sur les "
                                      "jeux choisis (par défaut viveris-test s'il est installé, sinon le jeu lunaire "
                                      "et Kodak), en débit réel, et compare hors en-tête au JPEG 2000 et au modèle "
                                      "pré-entraîné de même famille.")
                        b_status = gr.Markdown()
                        with gr.Accordion("Options", open=False):
                            b_points = gr.Slider(2, 12, value=6, step=1, label="Points par courbe",
                                                 info="Il en faut au moins 4 pour calculer le BD-rate.")
                            b_name = gr.Textbox(label="Nom de la campagne (facultatif)")
                            b_backend = gr.Dropdown(bk, value="torch", label="Moteur de l'encodeur",
                                                    info="Le résultat doit rester le même ; Aidge est bien plus lent "
                                                    "sur PC.")
                            b_real = gr.Checkbox(value=True, label="Débit réel (codeur arithmétique, plus lent)",
                                                 info="Décochez pour accélérer une grosse campagne.")
                            b_fmetric = gr.Radio([("PSNR", "psnr"), ("MS-SSIM (dB)", "ms_ssim_db")], value="psnr",
                                                 label="Le plancher porte sur")
                            b_floor = gr.Number(value=proof.QUALITY_FLOOR_DB, label="Plancher de qualité (dB)",
                                                info="Débit minimal qui atteint cette qualité (28 dB en PSNR, "
                                                "15 dB en MS-SSIM par défaut).")
                    with gr.Column(scale=5, min_width=340):
                        with ui_style.card("Résultats", "Sur les courbes, le meilleur codec est le plus **en haut à "
                                           "gauche** : plus de qualité pour moins de bits."):
                            runs = gr.Dropdown(bench.list_runs(), multiselect=True, label="Campagnes affichées")
                            with gr.Row():
                                fig_psnr = gr.Plot(label="PSNR")
                                fig_ssim = gr.Plot(label="MS-SSIM")
                            bd = gr.Dataframe(label="BD-rate (négatif = moins de bits que la référence à qualité "
                                              "égale)", headers=["courbe", "BD-rate (%)"])
                            min_md = gr.Markdown()
                            min_df = gr.Dataframe(label="Débit minimal au plancher de qualité (★ = série gagnante)",
                                                  wrap=True)
                            with gr.Accordion("Comment lire ce tableau", open=False):
                                gr.Markdown(proof.MINIMAL_HELP)
                            proof_df = gr.Dataframe(label="Preuve de compression : taux au plancher et BD-rate contre "
                                                    "JPEG 2000 et contre le modèle de base (négatif = moins de bits)",
                                                    wrap=True)
                        with gr.Accordion("Détails de la campagne", open=False):
                            with gr.Row():
                                ref = gr.Dropdown([], label="Référence du BD-rate")
                                metric = gr.Radio([("PSNR", "psnr"), ("MS-SSIM (dB)", "ms_ssim_db")], value="psnr",
                                                  label="BD-rate sur")
                            fig_time = gr.Plot(label="Temps d'encodage")
                            agg_table = gr.Dataframe(label="Points des courbes (moyennes sur les images)")
                            csv_file = gr.File(label="CSV de la campagne")
                b_dataset.change(lambda d: gr.update(**image_count_slider(len(image_choices(d)))), b_dataset, b_n)
                show_outputs = [fig_psnr, fig_ssim, fig_time, bd, agg_table, ref, csv_file]
                min_inputs, min_outputs = [runs, b_fmetric, b_floor], [min_md, min_df]
                b_go.click(run_benchmark, [b_dataset, b_n, mode, b_keys, b_points, b_backend, b_real, b_name, ref,
                                           metric], [b_status, runs] + show_outputs
                           ).then(minimal_view, min_inputs, min_outputs, api_visibility="private")
                mode.input(proof_sets_update, mode, b_proof_sets, api_visibility="private")
                demo.load(proof_sets_update, mode, b_proof_sets, api_visibility="private")   # jeu installé depuis
                b_proof.click(run_proof_preset, [mode, b_floor, ref, metric, b_proof_sets],
                              [b_status, runs] + show_outputs + [proof_df],
                              ).then(minimal_view, min_inputs, min_outputs, api_visibility="private")
                b_fmetric.input(floor_defaults, b_fmetric, b_floor).then(minimal_view, min_inputs, min_outputs,
                                                                         api_visibility="private")
                b_floor.input(minimal_view, min_inputs, min_outputs, api_visibility="private")
                runs.input(minimal_view, min_inputs, min_outputs, api_visibility="private")
                for comp in (runs, ref, metric):      # .input : seulement les actions de l'utilisateur
                    comp.input(show_runs, [runs, ref, metric], show_outputs)

                with gr.Accordion("Coût sur la carte : calcul et mémoire de l'encodeur", open=False):
                    gr.Markdown("Coût de la partie qui tourne **à bord** (transformée d'analyse, et pour l'hyperprior "
                                "h_a + h_s), calculé sur l'architecture : aucun poids n'est nécessaire.")
                    with gr.Row():
                        p_codec = gr.Dropdown(models, value=model0, label="Modèle")
                        p_level = gr.Dropdown(level_choices(model0, model_mode(model0)) if model0 else [],
                                              value=0 if model0 else None, label="Niveau", allow_custom_value=True)
                        p_size = gr.Dropdown(list(PROFILE_PRESETS), value="512 x 512", label="Taille de l'image")
                    with gr.Row():
                        p_go = gr.Button("Profiler couche par couche", variant="primary")
                        p_all = gr.Button("Comparer tous les encodeurs")
                        p_check = gr.Button("Vérifier les moteurs (PyTorch / ONNX Runtime / Aidge)")
                    p_md = gr.Markdown()
                    p_fig = gr.Plot(label="Répartition du calcul")
                    p_table = gr.Dataframe(label="Couches", wrap=True)
                    p_check_table = gr.Dataframe(label="Moteurs : mêmes latents ? (entrée aléatoire, 1 thread)")
                p_codec.input(lambda k: model_updates(k)[0], p_codec, p_level)
                p_go.click(profile, [p_codec, p_level, p_size], [p_md, p_table, p_fig])
                p_all.click(compare_encoders, [p_size, mode], p_table)
                p_check.click(check_backends, [p_codec, p_level, p_size], p_check_table)

            # ------------------------------------------------ Optimisation Aidge
            ui_optim.build_tab()

        # ------------------------------------------------ Aide
        with gr.Accordion("Aide : mesures, codecs disponibles, ajout d'un algorithme", open=False):
            codecs_md = gr.Markdown(codecs_markdown())
            reload_btn = gr.Button("Recharger les codecs")
            gr.Markdown(HELP)

        # ------------------------------------------------ liens entre onglets
        dataset.change(lambda d: gr.update(choices=image_choices(d), value=(image_choices(d) or [None])[0]),
                       dataset, image_name)
        mode.input(lambda m: mode_updates(m)[1], mode, b_keys)
        menus = [t_model, b_keys, p_codec, codecs_md]
        reload_btn.click(reload_codecs, mode, menus)
        connect(mode, menus, reload_codecs, menus_fn=codec_menus, open_model_fn=open_model,
                open_model_outputs=[t_model, t_level, t_refs])

        # ------------------------------------------------ assistant RAG, flottant sur tous les onglets
        ui_assistant.mount(host)
    # API et MCP : seuls les outils de ui_mcp restent publics
    return ui_mcp.restrict_api(demo)


def main(argv=None):
    """! @brief Point d'entrée : télécharge Kodak si besoin, découvre les codecs et lance le serveur.

    @param argv  Arguments (--host, --port, --inbrowser) ; ceux de la ligne de commande si None.

    Variables d'environnement : AIDGE_UI_HOST, AIDGE_MAX_UPLOAD_MB, AIDGE_UI_MCP (voir ui_mcp.status()).
    Authentification retirée temporairement : parse_users() et check_exposure() ne sont plus appelées.
    @throws SystemExit (code 2) si la taille maximale d'envoi est invalide.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Interface du banc d'essai AIDGE IN SPACE")
    ap.add_argument("--host", default=None, help="adresse d'écoute (défaut : AIDGE_UI_HOST, sinon 127.0.0.1)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--inbrowser", action="store_true")
    args = ap.parse_args(argv)
    host = args.host or os.environ.get("AIDGE_UI_HOST") or "127.0.0.1"
    try:
        upload_mb = ui_training.max_upload_mb()
    except ValueError as e:
        print(e, file=sys.stderr)
        raise SystemExit(2) from None
    mcp_on, mcp_message = ui_mcp.status(host)
    if mcp_message:
        print(mcp_message, file=sys.stderr)
    download_kodak()
    discover()
    ui_assistant.use_mcp(ui_mcp.local_url(host, args.port) if mcp_on else None)
    # mcp_server explicite : GRADIO_MCP_SERVER ne peut pas contourner le garde-fou de ui_mcp.status()
    build(host).queue().launch(server_name=host, server_port=args.port, inbrowser=args.inbrowser,
                               max_file_size=f"{upload_mb}mb", theme=ui_style.THEME,
                               css=ui_style.CSS + ui_assistant.CSS, allowed_paths=[str(config.CKPT_DIR)],
                               mcp_server=mcp_on)


if __name__ == "__main__":
    main()
