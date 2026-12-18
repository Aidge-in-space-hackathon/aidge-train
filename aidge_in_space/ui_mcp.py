"""! @brief Serveur MCP de l'interface : les actions de la plateforme, outils d'un agent (Claude Code, Claude Desktop…).

Gradio transforme chaque endpoint public de l'API en outil MCP, servi à http://ADRESSE:7860/gradio_api/mcp/. Les
événements de l'interface ne s'y prêtent pas : leur schéma vient des composants (entiers annoncés comme du texte, champs
facultatifs rendus obligatoires, valeurs des menus figées au démarrage). mount() déclare donc, avec gr.api, des fonctions
écrites pour un agent : types simples, valeurs par défaut, et un outil list_options qui lit les valeurs permises à
l'appel. Gradio tire le schéma des annotations et la description de TOOLS (format Google). restrict_api() rend privés
tous les autres événements : l'interface les appelle toujours, l'API et le MCP ne les voient pas.

Activation : actif par défaut, avec le paquet mcp installé (requirements.txt). AIDGE_UI_MCP=0 le désactive.
Garde-fou : launch_train et launch_optim mettent des jobs dans la file, sans authentification propre à l'API. Par
défaut (AIDGE_UI_MCP_TRUSTED_AUTH=1), le MCP est pourtant servi aussi quand l'interface est joignable depuis une autre
machine : une authentification placée devant est supposée, pas vérifiée. AIDGE_UI_MCP_TRUSTED_AUTH=0 le refuse dans ce
cas. Ces variables ne coupent que /gradio_api/mcp/ : l'interface web et l'API Gradio (gradio_client) permettent toujours
de lancer des jobs à qui les atteint.
"""
import functools
import importlib.util
import inspect
import json
import os

import gradio as gr

from . import bench, ui_optim, ui_training
from .codecs import discover, get
from .images import MODE_LABELS
from .jobs import JobStore
from .training import augment as aug
from .training.config import channels, resolve_path
from .ui_assistant import exposed_locally_only

## Variable d'environnement qui active le MCP : actif par défaut (vide ou 1), 0 le désactive.
ENABLE_VAR = "AIDGE_UI_MCP"
## Variable qui atteste qu'une authentification protège une interface exposée au réseau : 1 par défaut (le MCP est servi
## sur le réseau), 0 ou autre valeur refuse le MCP quand l'interface est exposée.
TRUSTED_AUTH_VAR = "AIDGE_UI_MCP_TRUSTED_AUTH"
## Taille d'image par défaut des outils de coût à bord (clé de app.PROFILE_PRESETS).
DEFAULT_SIZE = "512 x 512"
## Nombre de noms d'images donnés en exemple par jeu dans list_options.
EXAMPLE_IMAGES = 10
## Nombre maximal de λ, donc de jobs, par appel de launch_train : autant que de cases dans l'onglet 1.
MAX_LAMBDAS = len(ui_training.LAMBDA_CHOICES)
## Parties de list_options : l'assistant coupe un résultat à rag.config.MCP_RESULT_MAX_CHARS caractères.
SECTIONS = ("mesures", "optim", "train")
## Rappel ajouté aux erreurs de valeur.
OPTIONS_HINT = "Les valeurs permises sont données par l'outil list_options."

## Description de chaque outil, lue par Gradio (format Google : Args:, Returns:). Mêmes noms que les fonctions.
## Un paramètre tient sur une seule ligne, même longue : Gradio ignore les lignes de suite.
TOOLS = {
    "list_options": """Valeurs permises des autres outils, lues à l'instant : à appeler en premier.

Args:
    section: Partie voulue, pour une réponse courte : mesures (modèles, codecs, images, campagnes), optim (optimisation Aidge) ou train (entraînement) ; absent : tout.

Returns:
    JSON : modèles appris (identifiant, mode, niveaux), codecs par mode, jeux d'images (nombre et exemples de noms),
    moteurs, tailles d'image, campagnes enregistrées ; pour l'optimisation Aidge (optim) : checkpoints, jeux de
    calibration, recettes, tuiles et écrêtages ; pour l'entraînement (train) : jeux d'images avec leur nombre
    d'images, splits, modes, bases, qualités avec leur λ par défaut, préréglages (clé et libellé), checkpoints de
    départ de la récupération, techniques d'augmentation (bornes et valeurs par défaut) et réglages par défaut.
""",
    "test_model": """Teste un modèle de compression sur une image et le compare à des codecs de référence au débit le plus proche.

Args:
    model: Identifiant du modèle appris (list_options, models).
    level: Indice du niveau de compression du modèle (list_options, levels ; 0 par défaut).
    image: Nom de l'image dans le jeu (kodim01.png par défaut).
    dataset: Jeu d'images (kodak par défaut).
    references: Identifiants des codecs de comparaison, du même mode que le modèle ; absent : JPEG et JPEG 2000.
    backend: Moteur de l'encodeur : torch (par défaut), onnxruntime ou aidge (bien plus lent).
    real_rate: Vrai (par défaut) : débit réel mesuré par le codeur arithmétique ; faux : débit estimé, plus rapide.

Returns:
    JSON : une mesure par codec (bpp, plus bas = plus compressé ; PSNR et MS-SSIM, plus haut = plus fidèle ; temps).
""",
    "benchmark": """Lance une campagne de mesures débit-distorsion de plusieurs codecs sur un jeu d'images et l'enregistre (CSV).

Peut durer plusieurs minutes. Une campagne n'en écrase jamais une autre.

Args:
    codecs: Identifiants des codecs à mesurer (list_options, codecs du mode choisi).
    dataset: Jeu d'images (kodak par défaut).
    n_images: Nombre d'images du jeu à utiliser (4 par défaut).
    mode: gris (par défaut) ou rgb.
    points: Niveaux mesurés par codec, de 2 à 12 (6 par défaut ; au moins 4 pour un BD-rate).
    backend: Moteur de l'encodeur des modèles : torch (par défaut), onnxruntime ou aidge.
    real_rate: Vrai (par défaut) : débit réel ; faux : débit estimé, plus rapide.
    name: Nom de la campagne (facultatif).
    reference: Courbe de référence du BD-rate (facultatif : JPEG, sinon la première courbe).
    metric: Qualité du BD-rate : psnr (par défaut) ou ms_ssim_db.

Returns:
    JSON : statut (nom, nombre de mesures, erreurs), BD-rate de chaque courbe (négatif = moins de bits que la
    référence à qualité égale), points moyens des courbes et chemin du CSV.
""",
    "profile": """Profil couche par couche de la partie d'un modèle qui tourne à bord (encodeur) : calcul et mémoire.

Calculé sur l'architecture, sans poids ni image.

Args:
    model: Identifiant du modèle appris (list_options, models).
    level: Indice du niveau de compression (0 par défaut).
    size: Taille de l'image (list_options, sizes ; 512 x 512 par défaut).

Returns:
    JSON : résumé (GMAC, paramètres, mémoire) et tableau par couche.
""",
    "compare_encoders": """Compare le coût à bord (calcul, poids, activations) de l'encodeur de chaque modèle appris.

Args:
    size: Taille de l'image (list_options, sizes ; 512 x 512 par défaut).
    mode: gris (par défaut) ou rgb.

Returns:
    JSON : une ligne par architecture (GMAC, opérations sqrt+div, paramètres, poids fp32 et int8, plus grande activation,
    pic mémoire entrée+sortie).
""",
    "check_backends": """Vérifie que l'encodeur d'un modèle donne les mêmes latents sur PyTorch, ONNX Runtime et Aidge.

Entrée aléatoire à graine fixe, 1 thread ; le premier passage (export ONNX, compilation) est chronométré à part.

Args:
    model: Identifiant du modèle appris (list_options, models).
    level: Indice du niveau de compression (0 par défaut).
    size: Taille de l'image (list_options, sizes ; 512 x 512 par défaut).

Returns:
    JSON : une ligne par moteur (écart des latents face à PyTorch, latents identiques en %, temps).
""",
    "analyze_optim": """Analyse, sans rien lancer ni enregistrer, l'optimisation Aidge d'un modèle entraîné : tiendra-t-il dans le FPGA ?

Quelques secondes. Seul le premier checkpoint est analysé.

Args:
    checkpoints: Checkpoints à optimiser (list_options, optim.checkpoints : fine-tunés, élagués, puis anciens Ballé 2017).
    tile: Côté des tuiles traitées, en pixels : 32, 64 (par défaut), 128 ou 256 ; plus petit = moins de mémoire.
    recipes: Recettes parmi mixte, mixte4 (INT4 simulé), fp32 ; absent : mixte (convolutions en entiers 8 bits, GDN en flottant). int8 est retirée.
    clipping: Écrêtage de la calibration : MSE (par défaut), MAX ou KL.
    per_channel: Vrai (par défaut) : une échelle de quantification par filtre au lieu d'une par couche.
    n_calibration: Nombre de tuiles de calibration, de 1 à 512 (32 par défaut).
    calibration_set: Jeu de calibration (list_options, optim.calibration_sets) ; facultatif pour l'analyse.
    n_images: Nombre d'images Kodak d'évaluation, de 1 à 24 (24 par défaut).
    ddr_budget_mb: Budget DDR de l'estimation instantanée, en Mo (256 par défaut).
    bram_kib: BRAM de l'estimation instantanée, en Kio (615 par défaut).

Returns:
    JSON : rapport Markdown (mémoire par recette face à celle du FPGA, opérateurs pris en charge) et estimation des poids et du pic par recette.
""",
    "launch_optim": """Met dans la file un job d'optimisation Aidge par checkpoint (quantification, mesures, code C pour LoCod).

Chaque job dure plusieurs minutes, en arrière-plan sur le serveur : suivre avec list_optim_jobs.

Args:
    name: Nom de la série, qui regroupe les λ en une courbe (ex. lune-mixte-n64), 60 caractères au plus.
    checkpoints: Checkpoints à optimiser (list_options, optim.checkpoints : fine-tunés, élagués, anciens) : un job chacun.
    calibration_set: Jeu de calibration (list_options, optim.calibration_sets), proche des images du rover.
    recipes: Recettes parmi mixte, mixte4 (INT4 simulé), fp32 ; absent : mixte. fp32 est toujours calculée comme référence. int8 est retirée.
    tile: Côté des tuiles traitées, en pixels : 32, 64 (par défaut), 128 ou 256.
    clipping: Écrêtage de la calibration : MSE (par défaut), MAX ou KL.
    per_channel: Vrai (par défaut) : une échelle de quantification par filtre.
    n_calibration: Nombre de tuiles de calibration, de 1 à 512 (32 par défaut).
    n_images: Nombre d'images Kodak d'évaluation, de 1 à 24 (24 par défaut).
    export: Vrai (par défaut) : générer le code C (export C++ et fichier pour LoCod).
    compile_export: Vrai (par défaut) : compiler et vérifier le code généré (si g++ est installé).
    author: Auteur (facultatif).
    indicative: Vrai : signaler la série comme indicative, si les modèles n'ont pas eu le même entraînement.
    indicative_reason: Raison affichée pour une série indicative.

Returns:
    JSON : numéros des jobs déposés, dans l'ordre des λ.
""",
    "list_optim_jobs": """Optimisations Aidge lancées, de la plus récente à la plus ancienne : statut, étape, progression.

Returns:
    JSON : une ligne par job (numéro, nom, auteur, statut, λ, N, tuile, recettes, progression, étape, dates).
""",
    "launch_train": """Met dans la file un ou plusieurs entraînements (fine-tuning de bmshj2018) : un job par λ.

Un entraînement occupe le GPU partagé de l'équipe et s'exécute en arrière-plan sur le serveur (de quelques minutes à
plusieurs heures) : à lancer avec discernement, suivre avec list_train_jobs. Il faut au moins name et dataset (ou name et
split). Sans préréglage, c'est un entraînement complet (20 000 pas) : pour un premier essai, prendre preset=test_rapide
(200 pas). Un réglage non donné prend la valeur du préréglage, sinon la valeur par défaut (list_options,
train.defaults) ; une valeur donnée l'emporte. Une combinaison incompatible est refusée avec un message.

Args:
    name: Nom du run (obligatoire), repris par les jobs et par les checkpoints.
    dataset: Jeu d'images d'entraînement (list_options, train.datasets), découpé automatiquement. Obligatoire avec le split auto ; refusé avec un autre split.
    split: auto (par défaut : découpe le jeu dataset) ou un fichier de split (list_options, train.splits). Un chemin hors de cette liste est refusé.
    mode: gris (par défaut) ou rgb ; doit être celui du split.
    base: Modèle de départ : factorized (par défaut, voie carte) ou hyperprior (référence) ; en récupération, absent : celle du checkpoint.
    preset: Clé d'un préréglage (list_options, train.presets) : test_rapide, echelle_debit_minimal (5 jobs, avec leurs propres qualités et λ) ou recuperation (demande init_from) ; absent : réglages libres.
    quality: Qualité CompressAI de départ, de 1 à 8 (fixe N, M et le λ par défaut) ; en récupération, absent : celle du checkpoint. Refusé avec echelle_debit_minimal.
    lambdas: Valeurs de λ (convention CompressAI) : un job chacun, 10 au plus ; absent : le λ de la qualité, ou celui du checkpoint en récupération. Refusé avec echelle_debit_minimal.
    steps: Nombre de pas d'entraînement.
    batch_size: Patchs par lot.
    lr: Pas d'apprentissage.
    crop: Côté des patchs, multiple de 64 ; absent : celui que le split impose, sinon celui du préréglage.
    n_patches: Nombre de patchs pré-extraits (un jeu de tuiles comme viveris garde toutes ses tuiles, même au-delà).
    seed: Graine aléatoire.
    init_from: Checkpoint de départ de la récupération (list_options, train.recovery_checkpoints) ; exige le préréglage recuperation, et refusé sans lui.
    augment: Augmentation des données, dictionnaire partiel complété par les valeurs par défaut : factor (époque = images x factor, 1 à 100) et par technique (list_options, train.augmentation) un dictionnaire on, p, strength. Exemple : {"factor": 4, "rotate": {"on": true, "strength": 10}}. Clé inconnue refusée, comme une technique activée hors de ses modes (saturation et hue en rgb seulement, gamma en gris seulement).
    author: Auteur (facultatif).

Returns:
    JSON : numéros des jobs déposés (jobs), réglages principaux de chacun (réglages), split réellement utilisé (split) et où suivre l'avancement (suivi).
""",
    "list_train_jobs": """Entraînements lancés, du plus récent au plus ancien : statut, progression, temps restant.

Returns:
    JSON : une ligne par job (numéro, nom, auteur, statut, λ, N, mode, progression, temps restant, date de création).
""",
}


def _json(obj):
    """! @brief Texte JSON lisible renvoyé à l'agent (accents gardés, objets inconnus convertis en texte)."""
    return json.dumps(obj, ensure_ascii=False, default=str)


def _records(df):
    """! @brief Lignes d'un DataFrame en dictionnaires (NaN devient null) ; liste vide pour None ou un tableau vide."""
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", force_ascii=False))


def _no_progress(*args, **kwargs):
    """! @brief Remplace la barre de progression Gradio des fonctions de l'interface : un agent ne la voit pas."""


def _codec(key):
    """! @brief Vérifie qu'un codec existe ; relit le registre une fois s'il manque (modèle entraîné depuis le démarrage).

    @param key  Identifiant du codec.
    @throws KeyError si le codec reste inconnu.
    """
    try:
        get(key)
    except KeyError:
        discover()
        get(key)


def _app():
    """! @brief Module app, importé à l'appel : app importe ce module."""
    from . import app
    return app


def _train_options():
    """! @brief Valeurs permises de launch_train, lues à l'appel (clé @c train de list_options).

    @return Dictionnaire : @c datasets, @c splits, @c modes, @c bases, @c qualities, @c presets,
            @c recovery_checkpoints, @c augmentation et @c defaults.
    """
    presets = []
    for label, key in ui_training.PRESET_CHOICES.items():
        if key is None:
            continue
        jobs, values = ui_training.PRESETS[key]["jobs"], ui_training.preset_values(label)
        for k in ("lambdas",) if len(jobs) == 1 and not ui_training.needs_init_from(label) else ("lambdas", "quality"):
            values.pop(k)                # fixés par les jobs du préréglage, ou par le checkpoint de départ
        presets.append({"preset": key, "label": label, "values": values, "jobs": len(jobs),
                        "job_settings": jobs if len(jobs) > 1 else [],
                        "needs_init_from": ui_training.needs_init_from(label)})
    return {
        "datasets": [{"name": d["name"], "images": d["n_images"]} for d in ui_training.list_datasets()],
        "splits": [{"split": value, "label": label} for label, value in ui_training.form_split_choices()],
        "modes": list(MODE_LABELS),
        "bases": [value for _, value in ui_training.BASE_CHOICES],
        "qualities": [{"quality": q, "default_lambda": ui_training.LAMBDAS[q]} for q in ui_training.QUALITY_CHOICES],
        "presets": presets,
        "recovery_checkpoints": [{"checkpoint": value, "label": label}
                                 for label, value in ui_training.finetuned_choices()],
        "augmentation": {
            "factor": {"min": aug.FACTOR_MIN, "max": aug.FACTOR_MAX, "default": aug.DEFAULT_FACTOR},
            "techniques": [{"key": t.key, "label": t.label, "help": t.help, "default": aug.default_augment()[t.key],
                            "strength_min": t.strength_min, "strength_max": t.strength_max, "unit": t.unit,
                            "modes": list(t.modes)} for t in aug.TECHNIQUES],
        },
        "defaults": {**ui_training.FORM_DEFAULTS, "mode": "gris", "split": ui_training.AUTO_SPLIT, "preset": None},
    }


def _measure_options():
    """! @brief Valeurs permises des outils de mesure, lues à l'appel (le registre des codecs est relu).

    @return Dictionnaire : @c models, @c codecs, @c datasets, @c backends, @c sizes et @c campaigns.
    """
    app = _app()
    discover()
    models = []
    for label, key in app.model_choices():
        mode = app.model_mode(key)
        models.append({"model": key, "label": label, "mode": mode,
                       "levels": [{"level": i, "label": lvl} for lvl, i in app.level_choices(key, mode)]})
    datasets = {}
    for name in app.dataset_choices():
        images = app.image_choices(name)
        datasets[name] = {"images": len(images), "examples": images[:EXAMPLE_IMAGES]}
    return {
        "models": models,
        "codecs": {m: [{"codec": key, "label": label} for label, key in app.codec_choices(m)] for m in ("gris", "rgb")},
        "datasets": datasets,
        "backends": [key for _, key in app.backend_choices()],
        "sizes": list(app.PROFILE_PRESETS),
        "campaigns": bench.list_runs(),
    }


def _optim_options():
    """! @brief Valeurs permises des outils d'optimisation Aidge, lues à l'appel (clé @c optim de list_options).

    @return Dictionnaire : @c checkpoints (chemin, libellé, série, type : fine-tunés, élagués, puis anciens),
            @c calibration_sets, @c recipes (fp32, mixte, mixte4), @c default_recipe, @c tiles, @c clippings,
            @c prune_targets, @c default_ddr_budget_mb, @c default_bram_kib.
    """
    return {
        "checkpoints": [{"checkpoint": s["checkpoint"], "label": s["label"], "group": s["group"], "kind": s["kind"]}
                        for s in ui_optim.list_sources()],
        "prune_targets": ui_optim.PRUNE_TARGETS, "default_ddr_budget_mb": ui_optim.DEFAULT_DDR_BUDGET_MB,
        "default_bram_kib": ui_optim.DEFAULT_BRAM_KIB,
        "calibration_sets": [value for _, value in ui_optim.dataset_choices()],
        "recipes": [r for _, r in ui_optim.RECIPE_CHOICES], "default_recipe": ui_optim.DEFAULT_RECIPE,
        "tiles": ui_optim.TILE_CHOICES, "clippings": [c for _, c in ui_optim.CLIPPING_CHOICES],
    }


def list_options(section: str | None = None) -> str:
    """! @brief Valeurs permises des autres outils, lues à l'appel.

    @param section  Partie voulue (SECTIONS), ou None : toutes.
    @return Texte JSON.
    @throws ValueError si la partie est inconnue.
    """
    if section is not None and section not in SECTIONS:
        raise ValueError(f"section inconnue : {section!r} (valeurs : {', '.join(SECTIONS)}).")
    out = _measure_options() if section in (None, "mesures") else {}
    if section in (None, "optim"):
        out["optim"] = _optim_options()
    if section in (None, "train"):
        out["train"] = _train_options()
    return _json(out)


def test_model(model: str, level: int = 0, image: str = "kodim01.png", dataset: str = "kodak",
               references: list[str] | None = None, backend: str = "torch", real_rate: bool = True) -> str:
    """! @brief Outil test_model : app.run_test() sur une image d'un jeu, sans galeries.

    @param model       Identifiant du modèle appris.
    @param level       Indice du niveau.
    @param image       Nom de l'image dans le jeu.
    @param dataset     Jeu d'images.
    @param references  Codecs de comparaison ; None : ceux cochés par défaut dans l'onglet (JPEG, JPEG 2000).
    @param backend     Moteur de l'encodeur.
    @param real_rate   Débit réel ou estimé.
    @return Texte JSON : @c mesures.
    """
    app = _app()
    _codec(model)
    refs = app.reference_choices(model)[1] if references is None else references
    _, _, table = app.run_test(dataset, image, None, model, level, refs, backend, real_rate, 50, 50,
                               progress=_no_progress)
    return _json({"mesures": _records(table)})


def benchmark(codecs: list[str], dataset: str = "kodak", n_images: int = 4, mode: str = "gris", points: int = 6,
              backend: str = "torch", real_rate: bool = True, name: str | None = None, reference: str | None = None,
              metric: str = "psnr") -> str:
    """! @brief Outil benchmark : app.run_benchmark(), sans figures.

    @param codecs     Identifiants des codecs.
    @param dataset    Jeu d'images.
    @param n_images   Nombre d'images.
    @param mode       @c gris ou @c rgb.
    @param points     Niveaux par codec.
    @param backend    Moteur de l'encodeur.
    @param real_rate  Débit réel ou estimé.
    @param name       Nom de la campagne, ou None.
    @param reference  Courbe de référence du BD-rate, ou None.
    @param metric     Qualité du BD-rate.
    @return Texte JSON : @c statut, @c bd_rate, @c points, @c csv.
    """
    out = _app().run_benchmark(dataset, n_images, mode, codecs, points, backend, real_rate, name or "", reference,
                               metric, progress=_no_progress)
    status, bd, table, csv = out[0], out[5], out[6], out[8]
    return _json({"statut": status, "bd_rate": _records(bd), "points": _records(table), "csv": csv})


def profile(model: str, level: int = 0, size: str = DEFAULT_SIZE) -> str:
    """! @brief Outil profile : app.profile(), sans figure.

    @param model  Identifiant du modèle appris.
    @param level  Indice du niveau.
    @param size   Clé de app.PROFILE_PRESETS.
    @return Texte JSON : @c résumé, @c couches.
    """
    _codec(model)
    summary, table, _ = _app().profile(model, level, size)
    return _json({"résumé": summary, "couches": _records(table)})


def compare_encoders(size: str = DEFAULT_SIZE, mode: str = "gris") -> str:
    """! @brief Outil compare_encoders : app.compare_encoders().

    @param size  Clé de app.PROFILE_PRESETS.
    @param mode  @c gris ou @c rgb.
    @return Texte JSON : une ligne par architecture.
    """
    app = _app()
    if size not in app.PROFILE_PRESETS:
        raise ValueError(f"Taille inconnue : {size}")
    return _json(_records(app.compare_encoders(size, mode)))


def check_backends(model: str, level: int = 0, size: str = DEFAULT_SIZE) -> str:
    """! @brief Outil check_backends : app.check_backends().

    @param model  Identifiant du modèle appris.
    @param level  Indice du niveau.
    @param size   Clé de app.PROFILE_PRESETS.
    @return Texte JSON : une ligne par moteur.
    """
    _codec(model)
    return _json(_records(_app().check_backends(model, level, size, progress=_no_progress)))


def _optim_recipes(recipes):
    """! @brief Recettes de l'agent : refuse toute valeur que list_options ne propose pas (int8, retirée, comprise).

    @param recipes  Recettes reçues, ou None.
    @return Liste (vide si None).
    @throws ValueError si une recette n'est pas proposée.
    """
    allowed = [r for _, r in ui_optim.RECIPE_CHOICES]
    for r in recipes or []:
        if r not in allowed:
            raise ValueError(f"recette : {r!r} n'est pas une valeur proposée ({', '.join(allowed)} ; list_options, optim).")
    return list(recipes or [])


def analyze_optim(checkpoints: list[str], tile: int = ui_optim.DEFAULT_TILE, recipes: list[str] | None = None,
                  clipping: str = ui_optim.DEFAULT_CLIPPING, per_channel: bool = True, n_calibration: int = 32,
                  calibration_set: str | None = None, n_images: int = 24,
                  ddr_budget_mb: float = ui_optim.DEFAULT_DDR_BUDGET_MB, bram_kib: float = ui_optim.DEFAULT_BRAM_KIB) -> str:
    """! @brief Outil analyze_optim : ui_optim.analysis_config() puis ui_optim.analyze().

    @param checkpoints      Chemins des checkpoints ; seul le premier est analysé.
    @param tile             Côté de la tuile.
    @param recipes          Recettes ; None : la recette par défaut.
    @param clipping         Écrêtage de la calibration.
    @param per_channel      Quantification par canal.
    @param n_calibration    Nombre de tuiles de calibration.
    @param calibration_set  Jeu de calibration, ou None.
    @param n_images         Nombre d'images Kodak évaluées.
    @param ddr_budget_mb    Budget DDR de l'estimation instantanée, en Mo.
    @param bram_kib         BRAM de l'estimation instantanée, en Kio.
    @return Texte JSON : @c rapport et @c estimation (poids et pic par recette face aux budgets).
    @throws ValueError si un champ est invalide ou si l'analyse échoue.
    """
    recipes = _optim_recipes(recipes)
    cfg = ui_optim.analysis_config(checkpoints, tile, recipes, clipping, per_channel, n_calibration, calibration_set,
                                   n_images)
    sources = ui_optim.list_sources()
    estimate = ui_optim.estimate_markdown("quantifier", ui_optim.source_by_branch(checkpoints[0], sources), None,
                                          recipes or [ui_optim.DEFAULT_RECIPE], 0, ddr_budget_mb, bram_kib, tile)
    return _json({"rapport": ui_optim.analysis_markdown(ui_optim.analyze(cfg), len(checkpoints)), "estimation": estimate})


def launch_optim(name: str, checkpoints: list[str], calibration_set: str, recipes: list[str] | None = None,
                 tile: int = ui_optim.DEFAULT_TILE, clipping: str = ui_optim.DEFAULT_CLIPPING, per_channel: bool = True,
                 n_calibration: int = 32, n_images: int = 24, export: bool = True, compile_export: bool = True,
                 author: str | None = None, indicative: bool = False, indicative_reason: str | None = None) -> str:
    """! @brief Outil launch_optim : ui_optim.launch_jobs() sur la file par défaut.

    @param name               Nom de la série.
    @param checkpoints        Chemins des checkpoints : un job chacun.
    @param calibration_set    Jeu de calibration.
    @param recipes            Recettes ; None : la recette par défaut.
    @param tile               Côté de la tuile.
    @param clipping           Écrêtage de la calibration.
    @param per_channel        Quantification par canal.
    @param n_calibration      Nombre de tuiles de calibration.
    @param n_images           Nombre d'images Kodak évaluées.
    @param export             Générer le code C.
    @param compile_export     Compiler et vérifier le code.
    @param author             Auteur, ou None.
    @param indicative         Série indicative.
    @param indicative_reason  Raison affichée, ou None.
    @return Texte JSON : @c jobs.
    """
    ids = ui_optim.launch_jobs(JobStore(), name, author, checkpoints, tile, _optim_recipes(recipes) or [ui_optim.DEFAULT_RECIPE],
                               clipping, per_channel, n_calibration, calibration_set, n_images, export, compile_export,
                               indicative, indicative_reason or "")
    return _json({"jobs": ids, "suivi": "outil list_optim_jobs, ou onglet 5. Optimisation Aidge de l'interface"})


def list_optim_jobs() -> str:
    """! @brief Outil list_optim_jobs : ui_optim.optim_jobs_table() sur la file par défaut.

    @return Texte JSON : une ligne par job.
    """
    return _json(_records(ui_optim.optim_jobs_table(JobStore())))


def _choice(value, allowed, what):
    """! @brief Vérifie qu'une valeur fait partie de celles que list_options propose.

    @param value    Valeur reçue de l'agent.
    @param allowed  Valeurs permises.
    @param what     Nom de la valeur, pour le message.
    @return @p value.
    @throws ValueError si @p value n'est pas permise.
    """
    if value not in allowed:
        raise ValueError(f"{what} : {value!r} n'est pas une valeur proposée (list_options, train).")
    return value


def _start_settings(init_from, mode, base, quality, lambdas):
    """! @brief Base, qualité et λ d'une récupération, lus dans le checkpoint quand l'agent ne les donne pas.

    Refuse avant le dépôt ce que le worker refuserait au démarrage (training.loop.initial_model()).
    @param init_from  Checkpoint, déjà vérifié par _choice().
    @param mode       Mode demandé.
    @param base       Base demandée, ou None.
    @param quality    Qualité demandée, ou None.
    @param lambdas    λ demandés, ou None.
    @return Triplet (base, qualité, liste de λ).
    @throws ValueError si le checkpoint n'est pas un fine-tuning, ou n'est pas compatible avec la demande.
    """
    from .training.adapt import checkpoint_arch
    from .training.loop import load_checkpoint
    ck = load_checkpoint(resolve_path(init_from))
    ck_base, in_ch, n, m = checkpoint_arch(ck)
    if base not in (None, ck_base):
        raise ValueError(f"init_from : checkpoint de base {ck_base}, base {base} demandée.")
    if in_ch == 1 and mode == "rgb":
        raise ValueError("init_from : un checkpoint gris ne peut pas servir de départ en rgb.")
    if quality is None:
        quality = int(ck["cfg"].get("quality", 1))
        if not lambdas and ck["cfg"].get("lmbda") is not None:
            lambdas = [float(ck["cfg"]["lmbda"])]
    elif quality in ui_training.LAMBDAS and not isinstance(ck.get("pruned"), dict) and channels(quality) != (n, m):
        raise ValueError(f"init_from : le checkpoint a N={n} et M={m}, la qualité {quality} en demande d'autres.")
    return ck_base, quality, lambdas


def launch_train(name: str, dataset: str | None = None, split: str = ui_training.AUTO_SPLIT, mode: str = "gris",
                 base: str | None = None, preset: str | None = None, quality: int | None = None,
                 lambdas: list[float] | None = None, steps: int | None = None, batch_size: int | None = None,
                 lr: float | None = None, crop: int | None = None, n_patches: int | None = None,
                 seed: int | None = None, init_from: str | None = None, augment: dict | None = None,
                 author: str | None = None) -> str:
    """! @brief Outil launch_train : ui_training.launch_jobs() sur la file par défaut.

    Les réglages absents prennent la valeur du préréglage, sinon celle de ui_training.FORM_DEFAULTS ; la taille des
    morceaux (@p crop) vient d'abord du split quand il en impose une. Split, jeu et checkpoint de départ doivent
    faire partie des valeurs proposées par list_options : aucun chemin donné par l'agent n'atteint le disque.
    @param name        Nom du run.
    @param dataset     Jeu d'images (split auto seulement).
    @param split       @c auto ou un fichier de split proposé.
    @param mode        @c gris ou @c rgb.
    @param base        @c factorized ou @c hyperprior ; None : celle du checkpoint de départ, sinon @c factorized.
    @param preset      Clé de ui_training.PRESET_CHOICES (@c test_rapide, @c echelle_debit_minimal, @c recuperation).
    @param quality     Qualité CompressAI de 1 à 8.
    @param lambdas     Valeurs de λ : un job chacun, MAX_LAMBDAS au plus.
    @param steps       Nombre de pas.
    @param batch_size  Patchs par lot.
    @param lr          Pas d'apprentissage.
    @param crop        Côté des patchs.
    @param n_patches   Patchs pré-extraits.
    @param seed        Graine.
    @param init_from   Checkpoint de départ de la récupération.
    @param augment     Augmentation partielle, fusionnée sur aug.default_augment().
    @param author      Auteur, ou None.
    @return Texte JSON : @c jobs, @c réglages, @c split, @c suivi.
    @throws ValueError si un argument est refusé (inconnu, hors liste, incompatible avec un autre) ou invalide.
    """
    labels = {key: label for label, key in ui_training.PRESET_CHOICES.items() if key is not None}
    if preset is not None and preset not in labels:
        raise ValueError(f"Préréglage inconnu : {preset!r} (clés : {', '.join(labels)}).")
    label = labels.get(preset)
    several = preset is not None and len(ui_training.PRESETS[preset]["jobs"]) > 1
    if several and (quality is not None or lambdas):
        raise ValueError(f"Le préréglage {preset} crée ses propres jobs, avec leurs qualités et leurs λ : "
                         "ne donnez ni quality ni lambdas.")
    if lambdas and len(set(lambdas)) > MAX_LAMBDAS:
        raise ValueError(f"lambdas : {MAX_LAMBDAS} valeurs au plus par appel ({len(set(lambdas))} reçues).")
    if init_from is not None and preset != "recuperation":
        raise ValueError("init_from n'a d'effet qu'avec le préréglage recuperation : donnez-le, ou retirez init_from.")
    if dataset is not None and split != ui_training.AUTO_SPLIT:
        raise ValueError("dataset n'a d'effet qu'avec le split auto : retirez dataset, ou choisissez split=auto.")
    _choice(split, [value for _, value in ui_training.form_split_choices()], "split")
    if split == ui_training.AUTO_SPLIT:
        if dataset is None:
            raise ValueError("Le split auto découpe un jeu d'images : donnez dataset (list_options, train.datasets).")
        _choice(dataset, [d["name"] for d in ui_training.list_datasets()], "dataset")
    if init_from is not None:
        _choice(init_from, [value for _, value in ui_training.finetuned_choices()], "init_from")
    if preset == "recuperation" and init_from is None:
        raise ValueError("Le préréglage recuperation repart d'un modèle : donnez init_from "
                         "(list_options, train.recovery_checkpoints).")
    if init_from is not None:
        base, quality, lambdas = _start_settings(init_from, mode, base, quality, lambdas)
    values = {**ui_training.FORM_DEFAULTS, **(ui_training.preset_values(label) if label else {})}
    given = {"quality": quality, "steps": steps, "batch_size": batch_size, "lr": lr, "crop": crop,
             "n_patches": n_patches, "seed": seed}
    values.update({k: v for k, v in given.items() if v is not None})
    if crop is None:
        values["crop"] = ui_training.split_crop(split, dataset) or values["crop"]
    merged = None if augment is None else aug.validate_augment(augment)
    off = [t.key for t in aug.TECHNIQUES if merged and merged[t.key]["on"] and mode in MODE_LABELS and mode not in t.modes]
    if off:
        raise ValueError(f"augment : {', '.join(off)} sans effet en mode {mode}.")
    store = JobStore()
    ids = ui_training.launch_jobs(store, name, author, split, mode, base or values["base"], values["quality"], lambdas or [],
                                  values["steps"], values["batch_size"], values["lr"], values["crop"],
                                  values["n_patches"], values["seed"], preset=label, init_from=init_from,
                                  dataset=dataset, augment=merged)
    configs = [store.get(i).config for i in ids]
    settings = [{"job": i, **{k: c[k] for k in ("mode", "base", "quality", "lmbda", "steps", "batch_size", "crop")}}
                for i, c in zip(ids, configs)]
    return _json({"jobs": ids, "réglages": settings, "split": configs[0]["split"],
                  "suivi": "outil list_train_jobs, ou onglet 2. Suivre de l'interface"})


def list_train_jobs() -> str:
    """! @brief Outil list_train_jobs : ui_training.jobs_table() sur la file par défaut.

    @return Texte JSON : une ligne par entraînement.
    """
    return _json(_records(ui_training.jobs_table(JobStore())))


def _as_tool(fn, name, doc):
    """! @brief Enveloppe @p fn sous le nom @p name avec la description @p doc, que Gradio lit pour l'outil MCP.

    Gradio nomme l'outil d'après le __name__ de la fonction et le décrit d'après sa docstring : la fonction d'origine
    garde sa docstring Doxygen. inspect.signature suit __wrapped__ : paramètres et annotations restent ceux de @p fn.
    Les erreurs de valeur (identifiant inconnu, champ invalide) deviennent des gr.Error, que l'agent reçoit avec leur
    message.
    @param fn    Fonction (ni générateur ni coroutine).
    @param name  Nom de l'outil.
    @param doc   Description au format Google.
    @return Fonction enveloppe, marquée @c _aidge_tool.
    @throws TypeError si @p fn est un générateur ou une coroutine (l'enveloppe ne le serait plus).
    """
    if inspect.isgeneratorfunction(fn) or inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
        raise TypeError(f"{name} : un générateur ou une coroutine ne peut pas être enveloppé")

    @functools.wraps(fn)
    def tool(*args, **kwargs):
        """! @brief Appelle la fonction enveloppée ; erreurs de valeur traduites en gr.Error."""
        try:
            return fn(*args, **kwargs)
        except KeyError as e:
            raise gr.Error(f"Valeur inconnue : {e}. {OPTIONS_HINT}") from None
        except ValueError as e:
            raise gr.Error(f"{e} {OPTIONS_HINT}") from None

    tool.__name__ = tool.__qualname__ = name
    tool.__doc__ = doc
    tool._aidge_tool = True
    return tool


def mount():
    """! @brief Déclare les outils de TOOLS comme endpoints d'API (gr.api), dans les Blocks de l'application.

    À appeler avant les onglets : un événement de l'interface créé ensuite avec le même nom de fonction reçoit un
    nom suffixé, et l'outil garde le sien.
    """
    for name, doc in TOOLS.items():
        gr.api(_as_tool(globals()[name], name, doc), api_name=name)


def restrict_api(demo):
    """! @brief Ne laisse publics que les outils déclarés par mount() ; rend privés tous les autres événements.

    @param demo  gr.Blocks construit, pas encore lancé.
    @return @p demo.
    @throws ValueError si un outil de TOOLS manque dans @p demo, ou n'a pas reçu son nom.
    """
    found = set()
    for block_fn in demo.fns.values():
        if getattr(block_fn.fn, "_aidge_tool", False):
            found.add(block_fn.api_name)
        else:
            block_fn.api_visibility = "private"
    missing = set(TOOLS) - found
    if missing:
        raise ValueError(f"Outils MCP introuvables dans l'interface : {', '.join(sorted(missing))}")
    return demo


def local_url(host, port):
    """! @brief Adresse du serveur MCP vue du processus de l'interface (assistant RAG).

    @param host  Adresse d'écoute ; une écoute sur toutes les interfaces se joint par la boucle locale.
    @param port  Port de l'interface.
    @return URL, barre finale comprise (sans elle, Gradio redirige).
    """
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://{f'[{host}]' if ':' in host else host}:{port}/gradio_api/mcp/"


def status(host=None, docker=None):
    """! @brief Le serveur MCP doit-il être lancé ?

    Actif par défaut : une variable absente ou vide vaut 1. Toute autre valeur que 1 (AIDGE_UI_MCP=0 par exemple)
    désactive le MCP. Si l'interface est joignable depuis le réseau, le MCP est servi par défaut, sans authentification
    propre (AIDGE_UI_MCP_TRUSTED_AUTH vaut 1 par défaut) ; une autre valeur que 1 le refuse dans ce cas. Le paquet mcp
    absent le refuse aussi.

    @param host    Adresse d'écoute de l'interface ; None : AIDGE_UI_HOST, sinon 127.0.0.1.
    @param docker  Force la détection de Docker (tests) ; None : détection automatique.
    @return (activé, message à afficher, vide si le MCP n'est pas lancé sans raison à signaler).
    """
    if (os.environ.get(ENABLE_VAR) or "1") != "1":
        return False, ""
    if importlib.util.find_spec("mcp") is None:
        return False, ("MCP non lancé : le paquet mcp manque. Installez les dépendances "
                       "(pip install -r requirements.txt).")
    if not exposed_locally_only(host, docker) and (os.environ.get(TRUSTED_AUTH_VAR) or "1") != "1":
        return False, ("MCP refusé : l'interface est joignable depuis le réseau, AIDGE_UI_MCP_TRUSTED_AUTH ne vaut pas 1 "
                       "et un agent pourrait lancer des jobs sans authentification propre. Remettez "
                       f"{TRUSTED_AUTH_VAR}=1 si une authentification protège l'accès, ou désactivez le MCP avec "
                       f"{ENABLE_VAR}=0. L'interface web, elle, reste joignable.")
    return True, ""
