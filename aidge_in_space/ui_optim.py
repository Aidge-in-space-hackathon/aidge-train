"""! @brief Onglet « 5. Optimisation Aidge » de l'interface Gradio.

L'interface ne quantifie jamais elle-même : « Lancer » dépose un job (ou élague un checkpoint, ou assemble un paquet), et
« Analyser » passe par un sous-processus court, car la capture du rapport d'Aidge agit sur tout le processus et un plantage
C++ tuerait l'interface. Toute la logique est dans des fonctions pures ; les callbacks de build_tab() n'en sont que de
minces adaptateurs. Le parcours : 1. choisir un modèle et lire l'arbre de ses branches (pré-entraîné, fine-tuné, élagués,
variantes quantifiées, optim/tree.py), 2. agir sur la branche choisie (quantifier, élaguer, exporter le paquet) avec
l'estimation instantanée, 3. suivre les jobs (ici, pas dans l'onglet Suivre, réservé aux entraînements), 4. comparer les
variantes et télécharger le code. Contrat : docs/conception_optimisation.md (§ 9).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from . import config, ui_style
from .jobs import JobStore
from .optim import budget, results, tree
from .optim import sources as optim_sources
from .optim.config import DEFAULT_BRAM_KIB, DEFAULT_DDR_BUDGET_MB, DEFAULT_RECIPE, CLIPPINGS, RECIPE_LABELS, RECIPES, OptimConfig, n_steps
from .ui_training import (REFRESH_S, cancel_job, choice_update, dataset_choices, format_date, job_action, job_choices,
                          job_progress, lmbda_text, log_tail, requeue_job, status_label, visible_jobs, worker_banner)

## Tailles de tuile proposées (côté).
TILE_CHOICES = [32, 64, 128, 256]
## Tuile par défaut (64 pixels). Le pic d'activations mesuré (768 Kio en N64) dépasse la BRAM de 615 Kio : le badge dit « non ».
DEFAULT_TILE = 64
## Choix du menu des tuiles : (libellé, côté).
TILE_LABELS = [(f"{t} x {t}" + (" (conseillée)" if t == DEFAULT_TILE else ""), t) for t in TILE_CHOICES]
## Explication de chaque recette, dans l'ordre du formulaire (int8, retirée, n'est plus proposée).
RECIPE_HELP = {"mixte": "convolutions en entiers 8 bits, GDN en virgule flottante. Conseillée",
               "mixte4": "poids des convolutions en entiers 4 bits, simulés : la qualité est mesurée, le matériel 4 bits reste à valider",
               "fp32": "rien n'est quantifié : c'est la référence, toujours calculée"}
## Choix des recettes : (libellé expliqué, recette).
RECIPE_CHOICES = [(f"{RECIPE_LABELS[r]} : {RECIPE_HELP[r]}", r) for r in ("mixte", "mixte4", "fp32")]
## Écrêtage proposé par défaut : le meilleur du spike (-0,006 dB contre -0,5 dB en MAX par tenseur).
DEFAULT_CLIPPING = "MSE"
## Explication de chaque mode d'écrêtage de la calibration.
CLIPPING_HELP = {"MAX": "garde toute la plage observée", "MSE": "coupe les valeurs rares, pour plus de précision (défaut)",
                 "KL": "réglage statistique, moins bon lors des essais"}
## Choix de l'écrêtage : (libellé expliqué, mode).
CLIPPING_CHOICES = [(f"{c} : {CLIPPING_HELP.get(c, '')}".rstrip(" :"), c) for c in CLIPPINGS]
## Actions possibles sur une branche : (libellé, clé).
ACTIONS = [("Quantifier", "quantifier"), ("Élaguer", "elaguer"), ("Exporter le paquet", "exporter")]
## Action par défaut.
DEFAULT_ACTION = "quantifier"
## Cibles d'élagage proposées (canaux cachés N').
PRUNE_TARGETS = [96, 64]
## Délai maximal de l'analyse, en secondes.
ANALYZE_TIMEOUT_S = 300
## Commande de l'analyse. Remplaçable dans les tests.
ANALYZE_CMD = [sys.executable, "-m", "aidge_in_space.optimize", "--analyze"]
## Message quand Aidge manque dans l'environnement de l'interface.
AIDGE_MISSING = ("Aidge n'est pas installé dans l'environnement de l'interface : **Analyser** ne peut pas fonctionner. "
                 "Installez les dépendances (`requirements.txt`) ou utilisez l'image Docker.")
## Colonnes du tableau des BD-rate.
BD_COLUMNS = ["série", "recette", "niveaux", "BD-rate (%)", "raison", "indicative"]
## Colonnes des écarts point par point.
POINT_COLUMNS = ["série", "recette", "λ", "Δbpp (%)", "ΔPSNR (dB)"]
## Colonnes du tableau synthétique des variantes.
SUMMARY_COLUMNS = ["origine", "série", "λ", "modèle", "recette", "verdict", "mémoire de travail / BRAM (%)",
                   "poids dans le FPGA / BRAM (%)", "Δ débit (%)", "Δ PSNR (dB)", "export C++", "fichier LoCod"]
## Alerte quand la tentative INT8 n'a rien changé.
NO_EFFECT_ALERT = ("ℹ️ **int8 : SANS EFFET.** Aidge 0.10.1 ne sait pas quantifier la GDN : le graphe n'a pas changé. "
                   "Ce n'est pas une erreur de votre part : la recette **mixte** garde la GDN en flottant et quantifie les "
                   "convolutions.")
## Colonnes du tableau des optimisations lancées.
JOBS_COLUMNS = ["n°", "nom", "auteur", "statut", "λ", "N", "tuile", "recettes", "progression (%)", "étape", "créé le",
                "terminé le"]
## Statuts d'un job qui n'est pas encore allé au bout de sa tentative.
ACTIVE_STATUSES = ("queued", "running")
## Message quand aucune optimisation n'est choisie.
NO_JOB_SELECTED = "Sélectionnez d'abord une optimisation."
## Texte du détail quand aucune optimisation n'a encore été lancée.
NO_JOB_YET = ("Aucune optimisation lancée pour l'instant. Choisissez une branche et une action à gauche, puis cliquez sur "
              "**Lancer** : le job apparaîtra ici.")
## Texte initial de la carte Analyse.
ANALYSIS_PLACEHOLDER = ("Cliquez sur **Analyser** pour savoir, en quelques secondes et sans rien lancer, si le modèle de la "
                        "branche tiendra dans la mémoire du FPGA.")
## Aide de l'onglet : le vocabulaire, pour des lecteurs qui ne connaissent ni la quantification ni Aidge.
HELP_MD = """
**Branche** : un modèle de l'arbre. La racine est le modèle pré-entraîné (CompressAI), puis viennent le modèle fine-tuné
(FP32), ses versions **élaguées** et leurs variantes **quantifiées**. Chaque noeud montre la taille de ses poids et un
badge BRAM (oui : les valeurs intermédiaires d'une tuile de 64 pixels tiennent dans la mémoire rapide du FPGA).

**Quantifier** : remplacer les nombres à virgule (32 bits, « fp32 ») d'un modèle par de petits entiers (8 bits, « INT8 »).
Le modèle prend 4 fois moins de place et calcule plus simplement, au prix d'une petite perte de qualité. Ici, la
quantification se fait après l'entraînement (on parle de **PTQ**, quantification post-entraînement) : rien n'est réentraîné.

**INT4 simulé** : les poids des convolutions sont ramenés à 16 valeurs (4 bits). Le calcul reste fait en 8 bits : on mesure
la qualité que donnerait le 4 bits et la place gagnée sur les poids, mais aucun matériel 4 bits n'est encore validé.

**Élaguer** : retirer les canaux les moins utiles du modèle (N passe de 128 à 96 ou 64). Le modèle est plus petit mais perd
en qualité : un entraînement de récupération est lancé tout de suite, à suivre dans l'onglet **2. Suivre**. Seul un
fine-tuné factorisé qui a réussi son contrôle de bout en bout peut être élagué.

**GDN** : la normalisation propre aux modèles de Ballé. Elle contient une racine carrée qu'Aidge 0.10.1 ne sait pas
quantifier, d'où la recette **mixte** : convolutions en entiers, GDN en virgule flottante, calculée par le processeur.

**Calibration** : avant de quantifier, Aidge fait passer quelques tuiles d'images dans le modèle pour mesurer la plage de
chaque valeur. Prenez des images proches de celles du rover. L'**écrêtage** (MAX, MSE, KL) dit comment fixer cette plage ;
**par canal** règle une échelle par filtre au lieu d'une seule par couche. Par défaut : par canal et écrêtage MSE, qui
perdent 0,006 dB là où le réglage par tenseur en perd 0,5.

**Tuile** : l'image est découpée en carrés de cette taille, traités un par un. Plus la tuile est petite, moins il faut de
mémoire de travail.

**Budget** : la **DDR** (mémoire de la carte, 256 Mo réservés par défaut, réglable) doit contenir les poids et le pic des
valeurs intermédiaires ; la **BRAM** (mémoire rapide du FPGA, 615 Kio) doit contenir ce pic. Les jauges de la carte de la
branche passent au rouge au-delà de 100 %.

**Δ débit** et **Δ PSNR** : écarts face à fp32, même modèle, même tuile. +2 % de débit : fichiers 2 % plus gros ;
-0,05 dB de PSNR : perte de qualité très faible. Plus proche de 0 est meilleur.

**BD-rate** : l'écart de débit à qualité égale sur toute la courbe, face à fp32. Il faut au moins 4 λ sous le même nom de
série, et des courbes régulières. **Indicative** : les modèles n'ont pas eu le même entraînement.

**Export C++** : le code d'Aidge pour le processeur. **Vérifié** : il a été compilé et exécuté, et donne les mêmes
symboles que le graphe Aidge ; en dessous de 99 % de symboles identiques, la variante passe en **ÉCHEC** et ce code ne doit
pas partir sur la carte. **Fichier LoCod** : un seul `main.c` pour la chaîne FPGA (recette mixte). **Paquet** : une archive
pour la carte (encodeur ONNX, poids quantifiés, code C, manifeste), assemblée par l'action **Exporter le paquet**.

La conception complète est dans `docs/conception_optimisation.md`, le guide de l'équipe dans `docs/guide_interface.md`.
"""


def _shown_path(path):
    """! @brief Chemin d'un checkpoint, relatif au dépôt si possible (forme stockée dans les jobs).

    @param path  Chemin.
    @return Texte avec des barres obliques.
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(config.ROOT).resolve()).as_posix()
    except ValueError:
        return str(path)


def list_sources(ckpt_dir=None):
    """! @brief Modèles que l'on peut optimiser : fine-tunés vérifiés, élagués, puis anciens Ballé 2017 (via optim/sources).

    @param ckpt_dir  Dossier des checkpoints ; None : config.CKPT_DIR lu à l'appel.
    @return Liste de dictionnaires @c id, @c label, @c group, @c checkpoint (relatif au dépôt si possible), @c codec (vide),
            @c in_ch, @c N, @c M, @c base, @c lmbda, @c kind, @c parent, @c pruned, @c quality, @c run.
    """
    out = []
    for s in optim_sources.list_sources(ckpt_dir):
        out.append({"id": s.id, "label": s.label, "group": s.group, "checkpoint": _shown_path(s.path), "codec": "",
                    "in_ch": s.in_ch, "N": s.N, "M": s.M if s.M else 192, "base": s.base, "lmbda": s.lmbda, "kind": s.kind,
                    "parent": s.parent, "pruned": s.pruned, "quality": s.quality, "run": s.run})
    return out


def source_choices(sources=None):
    """! @brief Choix du menu des modèles : couples (série : libellé, chemin), séries d'abord, anciens en fin de liste.

    @param sources  Résultat de list_sources() ; None : lu à l'appel.
    @return Liste de couples.
    """
    sources = list_sources() if sources is None else sources
    return [(f"{s['group']} : {s['label']}", s["checkpoint"]) for s in sources]


def sources_hint(sources):
    """! @brief Aide sous le menu des modèles : quoi faire s'il n'y en a pas (fonction pure).

    @param sources  Choix du menu des modèles.
    @return Texte Markdown.
    """
    if not sources:
        return ("**Aucun modèle disponible.** Fine-tunez un modèle dans **1. Fine-tuner** (il doit réussir son contrôle de "
                "bout en bout), ou copiez un ancien `.pt` Ballé 2017 dans `outputs/checkpoints/`.")
    return ("Les fine-tunés et leurs élagués sont groupés par série ; les anciens modèles Ballé 2017 sont en fin de liste. "
            "Pour une courbe de BD-rate, lancez au moins 4 λ sous le même nom de série.")


def calibration_hint(datasets):
    """! @brief Aide sous le menu des images de calibration (fonction pure).

    @param datasets  Choix du menu des jeux d'images.
    @return Texte Markdown.
    """
    if not datasets:
        return ("**Aucun jeu d'images dans `data/train/`.** Ajoutez-en un dans **1. Fine-tuner**, section « Ajouter des "
                "images » (le jeu DFKI lunaire est le plus proche du rover).")
    return "Aidge observe ces images pour régler les entiers : prenez-les proches de ce que verra le rover."


def menu_updates(selected, calibration_set):
    """! @brief Menus relus d'après l'état du serveur : un entraînement ou un jeu d'images a pu apparaître depuis le démarrage.

    @param selected         Modèle choisi ; s'il a disparu, le premier modèle prend sa place.
    @param calibration_set  Jeu de calibration choisi.
    @return Quadruplet : gr.update du modèle, aide des modèles, gr.update du jeu de calibration, aide de la calibration.
    """
    sources, datasets = source_choices(), dataset_choices()
    known = [path for _, path in sources]
    value = selected if selected in known else (known[0] if known else None)
    return (gr.update(choices=sources, value=value), sources_hint(sources),
            choice_update(datasets, calibration_set), calibration_hint(datasets))


def aidge_available():
    """! @brief Vrai si Aidge est installé dans l'environnement de l'interface, sans l'importer."""
    return importlib.util.find_spec("aidge_core") is not None


def optim_banner(store, aidge=None):
    """! @brief Bandeau de l'onglet : présence du worker et, si besoin, absence d'Aidge.

    @param store  JobStore.
    @param aidge  Aidge présent ; None : aidge_available() à l'appel.
    @return Texte Markdown.
    """
    msg = worker_banner(store, "optim")
    if not (aidge_available() if aidge is None else aidge):
        msg += f"\n\n⚠️ {AIDGE_MISSING} Les jobs tournent dans le worker, qui doit avoir Aidge lui aussi."
    return msg


def friendly_error(message):
    """! @brief Message d'erreur de l'analyse, traduit quand la cause est connue (fonction pure).

    @param message  Dernière ligne d'erreur du sous-processus.
    @return Message affichable.
    """
    if "No module named 'aidge" in message:
        return AIDGE_MISSING.replace("**", "")
    return message


def build_config(name, author, checkpoint, codec, in_ch, tile_side, recipes, clipping, per_channel, n_calibration,
                 calibration_set, n_images, export, compile_export, indicative=False, indicative_reason=""):
    """! @brief Configuration d'optimisation depuis le formulaire, pour un seul checkpoint.

    Les paramètres sont ceux de launch_jobs(), sauf ceux du checkpoint, déjà résolus par list_sources() :
    @param checkpoint  Chemin du checkpoint (relatif au dépôt si possible).
    @param codec       Identifiant du codec d'origine.
    @param in_ch       Canaux du checkpoint, qui deviennent ceux de la tuile.
    @return OptimConfig validée.
    @throws ValueError si un champ est invalide (message affichable tel quel).
    """
    if not calibration_set:
        raise ValueError("Choisissez des images de calibration à l'étape 2 (action Quantifier).")
    if not recipes:
        raise ValueError("Cochez au moins une recette à l'étape 2 : mixte est conseillée.")
    return OptimConfig.from_dict({
        "name": name or "", "author": author or "", "source": {"codec": codec or "", "checkpoint": checkpoint or ""},
        "tile": [int(in_ch), int(tile_side), int(tile_side)], "recipes": list(recipes),
        "ptq": {"clipping": clipping, "per_channel": bool(per_channel), "n_calibration": int(n_calibration),
                "calibration_set": calibration_set},
        "evaluate": {"n_images": int(n_images), "indicative_series": bool(indicative), "indicative_reason": indicative_reason or ""},
        "export": {"generate": bool(export), "compile": bool(compile_export)}})


def _checked_sources(checkpoints, sources):
    """! @brief Sources des checkpoints cochés, dans l'ordre.

    @param checkpoints  Chemins cochés.
    @param sources      Résultat de list_sources() ; None : lu à l'appel.
    @return Dictionnaires de list_sources() correspondants.
    @throws ValueError si rien n'est coché ou si un checkpoint est inconnu.
    """
    if not checkpoints:
        raise ValueError("Choisissez un modèle (checkpoint) à l'étape 1.")
    known = {s["checkpoint"]: s for s in (list_sources() if sources is None else sources)}
    unknown = [c for c in checkpoints if c not in known]
    if unknown:
        raise ValueError(f"Checkpoint inconnu : {unknown[0]}. Il a peut-être été supprimé : rouvrez l'onglet.")
    return [known[c] for c in checkpoints]


def analysis_config(checkpoints, tile_side, recipes, clipping, per_channel, n_calibration, calibration_set, n_images,
                    sources=None):
    """! @brief Configuration de l'analyse : le premier checkpoint coché, sans nom ni jeu obligatoires.

    L'analyse ne lit que le checkpoint et la tuile ; les réglages de quantification et d'évaluation sont seulement
    validés, comme pour un lancement.
    @param checkpoints      Chemins des checkpoints cochés (valeurs de list_sources()) ; seul le premier est analysé.
    @param tile_side        Côté de la tuile carrée, en pixels : multiple de 16 entre 16 et 1024 (menu : 32, 64, 128
                            ou 256) ; ses canaux sont ceux du checkpoint.
    @param recipes          Recettes cochées parmi fp32, int8, mixte ; vide : la recette par défaut (mixte).
    @param clipping         Écrêtage de la calibration : MAX, MSE ou KL.
    @param per_channel      Vrai : poids quantifiés par canal (une échelle par filtre au lieu d'une par couche).
    @param n_calibration    Nombre de tuiles de calibration, entier de 1 à 512.
    @param calibration_set  Jeu de calibration (sous-dossier de data/train) ; vide accepté, car l'analyse ne calibre pas.
    @param n_images         Nombre d'images Kodak évaluées, entier de 1 à 24.
    @param sources          Résultat de list_sources() ; None : lu à l'appel.
    @return OptimConfig.
    @throws ValueError si rien n'est coché ou si un champ est invalide.
    """
    s = _checked_sources(checkpoints, sources)[0]
    return build_config("analyse", "", s["checkpoint"], s["codec"], s["in_ch"], tile_side, recipes or [DEFAULT_RECIPE],
                        clipping, per_channel, n_calibration, calibration_set or "analyse", n_images, False, False)


def launch_jobs(store, name, author, checkpoints, tile_side, recipes, clipping, per_channel, n_calibration, calibration_set,
                n_images, export, compile_export, indicative=False, indicative_reason="", sources=None):
    """! @brief Dépose un job par checkpoint coché : toutes les configurations sont validées avant la première soumission.

    @param store              JobStore.
    @param name               Nom de la série, obligatoire, 60 caractères au plus : regroupe les λ en une courbe.
    @param author             Auteur, facultatif (None ou vide accepté), 60 caractères au plus.
    @param checkpoints        Chemins cochés (valeurs de list_sources()) : un job par checkpoint.
    @param tile_side          Côté de la tuile carrée, en pixels : multiple de 16 entre 16 et 1024 (menu : 32, 64, 128
                              ou 256) ; ses canaux sont ceux de chaque checkpoint.
    @param recipes            Recettes cochées parmi fp32, int8, mixte, au moins une ; fp32 est toujours ajoutée, car
                              elle sert de référence.
    @param clipping           Écrêtage de la calibration : MAX, MSE ou KL.
    @param per_channel        Vrai : poids quantifiés par canal (une échelle par filtre au lieu d'une par couche).
    @param n_calibration      Nombre de tuiles de calibration, entier de 1 à 512.
    @param calibration_set    Jeu de calibration, obligatoire : nom d'un sous-dossier de data/train.
    @param n_images           Nombre d'images Kodak évaluées, entier de 1 à 24.
    @param export             Vrai : génère l'export C++ d'Aidge et, pour la recette mixte, le fichier C pour LoCod.
    @param compile_export     Vrai : compile et vérifie les exports si g++ est disponible ; sans effet si @p export est
                              faux.
    @param indicative         Vrai : le BD-rate de la série est signalé comme indicatif (entraînements différents).
    @param indicative_reason  Raison affichée pour une série indicative.
    @param sources            Résultat de list_sources() ; None : lu à l'appel.
    @return Identifiants des jobs, dans l'ordre des λ.
    @throws ValueError si un champ est invalide, sans rien déposer.
    """
    if not (name or "").strip():
        raise ValueError("Donnez un nom à la série à l'étape 2 : il regroupe les λ en une courbe.")
    jobs = []
    for s in _checked_sources(checkpoints, sources):
        cfg = build_config(name, author, s["checkpoint"], s["codec"], s["in_ch"], tile_side, recipes, clipping, per_channel,
                           n_calibration, calibration_set, n_images, export, compile_export, indicative, indicative_reason)
        jobs.append((s["lmbda"], cfg.to_job(s["in_ch"], s["N"], s["lmbda"], n_steps(cfg))))
    return [store.submit(job, kind="optim") for _, job in sorted(jobs, key=lambda j: j[0])]


def launch_message(ids):
    """! @brief Retour après « Lancer » : les jobs déposés et où les suivre (fonction pure).

    @param ids  Identifiants des jobs déposés.
    @return Texte Markdown.
    """
    jobs = ", ".join(f"n°{i}" for i in ids)
    what = "Job déposé" if len(ids) == 1 else f"{len(ids)} jobs déposés"
    return (f"✅ **{what} : {jobs}.** Suivez-le dans **3. Suivre les optimisations** : le n°{ids[0]} y est "
            "sélectionné. Une fois terminé, ses résultats s'ajoutent à l'étape 4, plus bas, et une nouvelle branche "
            "quantifiée apparaît dans l'arbre.")


## Longueur maximale du nom de série composé automatiquement.
AUTO_NAME_MAX = 60


def default_series_name(source, recipes):
    """! @brief Nom de série proposé quand l'utilisateur n'en donne pas : « ft74-mixte-N128 » (fonction pure).

    @param source   Dictionnaire de list_sources().
    @param recipes  Recettes choisies.
    @return Nom d'au plus AUTO_NAME_MAX caractères, sans espace.
    """
    head = str(source.get("label", "optim")).split(" · ")[0].strip() or "optim"
    rec = "-".join(r for r in recipes if r != "fp32") or "fp32"
    return f"{head}-{rec}-N{source['N']}".replace(" ", "")[:AUTO_NAME_MAX]


def source_by_branch(branch, sources):
    """! @brief Modèle source d'une branche : le fichier du noeud, quelle que soit sa recette.

    @param branch   Identifiant de noeud (tree.node_id) ou chemin de checkpoint.
    @param sources  Résultat de list_sources().
    @return Dictionnaire de la source.
    @throws ValueError si la branche est vide, est la racine pré-entraînée ou n'est plus un modèle connu.
    """
    if not branch:
        raise ValueError("Choisissez d'abord une branche dans l'arbre.")
    name, _ = tree.split_node_id(branch)
    if name.startswith("compressai:"):
        raise ValueError("La racine pré-entraînée n'a pas de checkpoint du dépôt : choisissez un modèle fine-tuné.")
    for s in sources:
        if name in (s["id"], s["checkpoint"]):
            return s
    raise ValueError(f"Branche inconnue : {name}. Le modèle a peut-être été supprimé : rouvrez l'onglet.")


def tree_nodes(sources=None, reports=None, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Noeuds de l'arbre depuis les modèles et les rapports (fonction pure sauf lecture des valeurs par défaut).

    @param sources   Résultat de list_sources() ; None : lu à l'appel.
    @param reports   Rapports ; None : lus à l'appel.
    @param bram_kib  BRAM (Kio) du badge.
    @return Noeuds de optim/tree.build_nodes().
    """
    sources = list_sources() if sources is None else sources
    reports = results.read_reports() if reports is None else reports
    return tree.build_nodes(sources, reports, DEFAULT_TILE, bram_kib)


def node_by_id(nodes, branch):
    """! @brief Noeud d'identifiant donné, ou None.

    @param nodes   Noeuds.
    @param branch  Identifiant.
    @return Dictionnaire de noeud ou None.
    """
    return next((n for n in nodes if n["id"] == branch), None)


def branch_choices(nodes):
    """! @brief Choix du menu « branche sélectionnée » (libellés avec leur type, identifiants).

    @param nodes  Noeuds.
    @return Liste de couples.
    """
    return tree.node_choices(nodes)


def estimate_markdown(action, source, branch_node, recipes, n_target, ddr_mb, bram_kib, tile_side=DEFAULT_TILE):
    """! @brief Estimation instantanée avant le lancement : poids, pic, DDR et BRAM de ce que l'action va produire.

    Calcul de optim/budget.py, sans Aidge. Une valeur absente ou un budget invalide donne un message, jamais une exception.
    @param action       @c quantifier, @c elaguer ou @c exporter.
    @param source       Dictionnaire de list_sources() de la branche, ou None.
    @param branch_node  Noeud de la branche, ou None.
    @param recipes      Recettes cochées (action quantifier).
    @param n_target     Canaux N' visés (action élaguer).
    @param ddr_mb       Budget DDR (Mo).
    @param bram_kib     BRAM (Kio).
    @param tile_side    Côté de la tuile.
    @return Texte Markdown.
    """
    if source is None:
        return "Choisissez une branche pour voir l'estimation."
    try:
        budget.check_budgets(ddr_mb, bram_kib)
    except ValueError as e:
        return f"Budget invalide : {e}"
    if action == "exporter":
        if not branch_node or branch_node.get("kind") != tree.QUANT:
            return ("**Exporter le paquet** demande une branche **quantifiée** terminée (losange vert) : quantifiez d'abord "
                    "ce modèle, puis choisissez la variante dans le menu.")
        return (f"Le paquet contiendra l'encodeur ONNX, les poids {branch_node['tag']}, le code C et le manifeste de la "
                f"variante {branch_node['label']}. Export actuel : {tree.export_state(branch_node)}.")
    if action == "elaguer":
        cases = [(f"élagué N{n_target}", source["base"], source["in_ch"], int(n_target), source["M"], "fp32")]
    else:
        cases = [(RECIPE_LABELS.get(r, r), source["base"], source["in_ch"], source["N"], source["M"], r)
                 for r in (recipes or [DEFAULT_RECIPE])]
    lines = []
    for name, base, in_ch, N, M, recipe in cases:
        est = tree.sizes_for(base, in_ch, N, M, recipe, tile_side, bram_kib)
        if est is None:
            lines.append(f"- **{name}** : estimation impossible pour cette architecture.")
            continue
        ddr_ok = est["weights"] + est["peak"] <= ddr_mb * tree.size.MIB
        lines.append(f"- **{name}** : poids {tree.format_bytes(est['weights'])}, pic {tree.format_bytes(est['peak'])} à la "
                     f"tuile {tile_side}. DDR de {ddr_mb:g} Mo : {'tient' if ddr_ok else 'ne tient pas'}. "
                     f"BRAM de {bram_kib:g} Kio : {'oui' if est['bram_ok'] else 'non'}.")
    return "**Estimation avant lancement** (calcul instantané, sans Aidge)\n\n" + "\n".join(lines)


def check_prune(source, n_target):
    """! @brief Vérifie qu'un élagage est possible, avec un message clair sinon (fonction pure).

    @param source    Dictionnaire de list_sources().
    @param n_target  N' visé.
    @return Cible entière.
    @throws ValueError si le modèle n'est pas un fine-tuné factorisé, ou si la cible est invalide.
    """
    if source["kind"] != optim_sources.KIND_FINETUNE:
        raise ValueError("On élague un modèle fine-tuné : choisissez la branche FP32 d'un fine-tuning (pas un élagué ni un "
                         "ancien modèle).")
    if source["base"] != "factorized":
        raise ValueError("Seul le modèle factorisé s'élague : l'hyperprior reste la référence.")
    try:
        n = int(n_target)
    except (TypeError, ValueError):
        raise ValueError(f"Cible d'élagage invalide : {n_target!r}.") from None
    if n not in PRUNE_TARGETS or n >= source["N"]:
        raise ValueError(f"Cible N' = {n} impossible pour un modèle N = {source['N']} (choix : "
                         f"{', '.join(str(t) for t in PRUNE_TARGETS if t < source['N']) or 'aucun'}).")
    return n


def prune_message(pruned_path, job_id, n_target):
    """! @brief Retour après « Élaguer » : le checkpoint créé et où suivre l'entraînement de récupération (fonction pure).

    @param pruned_path  Chemin du checkpoint élagué.
    @param job_id       Numéro du job de récupération.
    @param n_target     N' choisi.
    @return Texte Markdown.
    """
    return (f"✅ **Élagage N{n_target} fait** : `{Path(pruned_path).name}` créé. L'entraînement de récupération est le job "
            f"**n°{job_id}** : suivez-le dans l'onglet **2. Suivre**. Une fois terminé, le modèle élagué récupéré "
            "apparaît dans le menu des modèles de cet onglet (rouvrez l'onglet ou cliquez sur Actualiser).")


def package_message(path):
    """! @brief Retour après « Exporter le paquet » (fonction pure).

    @param path  Chemin du zip.
    @return Texte Markdown.
    """
    return f"✅ **Paquet prêt** : `{Path(path).name}`, proposé dans « Télécharger le code »."


def launch_action(store, action, branch, sources, nodes, recipes, n_target, name, author, tile_side, clipping, per_channel,
                  n_calibration, calibration_set, n_images, export, compile_export, indicative=False,
                  indicative_reason=""):
    """! @brief Exécute l'action choisie sur la branche : quantifier (jobs), élaguer (checkpoint et job) ou exporter le paquet.

    @param store     JobStore.
    @param action    @c quantifier, @c elaguer ou @c exporter.
    @param branch    Identifiant du noeud choisi.
    @param sources   Résultat de list_sources().
    @param nodes     Noeuds de l'arbre (pour retrouver le rapport d'une variante).
    @param recipes   Recettes (quantifier).
    @param n_target  N' (élaguer).
    @param name      Nom de la série ; vide : default_series_name().
    @param author    Auteur.
    @param tile_side Côté de tuile.
    @param clipping  Écrêtage.
    @param per_channel     Quantification par canal.
    @param n_calibration   Tuiles de calibration.
    @param calibration_set Jeu de calibration.
    @param n_images        Images d'évaluation.
    @param export          Générer le code C.
    @param compile_export  Compiler et vérifier.
    @param indicative      Série indicative.
    @param indicative_reason Raison.
    @return Couple (message Markdown, fichier produit ou None).
    @throws ValueError avec un message affichable tel quel.
    """
    source = source_by_branch(branch, sources)
    if action == "quantifier":
        recipes = list(recipes or [])
        if not recipes:
            raise ValueError("Cochez au moins une recette : mixte est conseillée.")
        ids = launch_jobs(store, (name or "").strip() or default_series_name(source, recipes), author, [source["checkpoint"]],
                          tile_side, recipes, clipping, per_channel, n_calibration, calibration_set, n_images, export,
                          compile_export, indicative, indicative_reason, sources=sources)
        return launch_message(ids), None
    if action == "elaguer":
        n = check_prune(source, n_target)
        from .optim import prune
        path = prune.prune(source["checkpoint"], n)
        label = (name or "").strip() or f"{source['label'].split(' · ')[0]}-pr{n}"[:AUTO_NAME_MAX]
        job = prune.create_recovery_job(path, label, author or "", store)
        return prune_message(path, job, n), None
    if action == "exporter":
        node = node_by_id(nodes, branch)
        if node is None or node.get("kind") != tree.QUANT or node.get("report_id") is None:
            raise ValueError("Choisissez une branche quantifiée terminée (losange vert) : on n'exporte que les variantes "
                             "mesurées.")
        report = results.report_for_job(node["report_id"])
        if report is None:
            raise ValueError(f"Le rapport de l'optimisation n°{node['report_id']} est introuvable.")
        from .optim import package
        try:
            path = package.build_package(report["_dir"], node["recipe"])
        except (OSError, KeyError) as e:
            raise ValueError(f"Paquet impossible : {e}") from e
        return package_message(path), str(path)
    raise ValueError(f"Action inconnue : {action!r}.")


def chart_frame(nodes):
    """! @brief Données du graphique PSNR selon la taille des poids, une couleur par recette (fonction pure).

    @param nodes  Noeuds de l'arbre.
    @return DataFrame aux colonnes recette, poids (Kio), PSNR (dB), modèle ; vide sans mesure.
    """
    return pd.DataFrame(tree.chart_rows(nodes), columns=CHART_COLUMNS)


## Colonnes des données du graphique.
CHART_COLUMNS = ["recette", "poids (Kio)", "PSNR (dB)", "modèle"]
## Message quand le graphique n'a aucune mesure.
CHART_EMPTY = ("Aucune mesure pour l'instant : le graphique se remplit quand une optimisation est terminée (PSNR mesuré "
               "sur les images Kodak, taille des poids de la branche).")


def chart_hint(frame):
    """! @brief Phrase sous le graphique : message d'attente si vide (fonction pure).

    @param frame  DataFrame de chart_frame().
    @return Texte Markdown.
    """
    if frame.empty:
        return CHART_EMPTY
    return "Plus haut est meilleur (qualité), plus à gauche est meilleur (poids). Une couleur par recette."


def parse_analysis(stdout):
    """! @brief Résultat de l'analyse : la dernière ligne de la sortie, en JSON (fonction pure).

    @param stdout  Sortie standard du sous-processus.
    @return Dictionnaire.
    @throws ValueError si la sortie n'en contient pas.
    """
    lines = [l for l in (stdout or "").splitlines() if l.strip()]
    if not lines:
        raise ValueError("L'analyse n'a rien renvoyé.")
    try:
        return json.loads(lines[-1])
    except ValueError as e:
        raise ValueError("L'analyse a renvoyé un résultat illisible.") from e


def analyze(cfg, cmd=None):
    """! @brief Lance l'analyse dans un sous-processus court.

    @param cfg  OptimConfig.
    @param cmd  Commande, à laquelle le fichier YAML est ajouté ; None : ANALYZE_CMD.
    @return Résultat de parse_analysis().
    @throws ValueError si l'analyse échoue (message affichable).
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "analyse.yaml"
        cfg.to_yaml(path)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        try:
            r = subprocess.run([*(ANALYZE_CMD if cmd is None else cmd), str(path)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=ANALYZE_TIMEOUT_S, cwd=str(config.ROOT), env=env)
        except subprocess.TimeoutExpired as e:
            raise ValueError(f"L'analyse dépasse {ANALYZE_TIMEOUT_S} s.") from e
    if r.returncode != 0:
        lines = [l for l in r.stderr.splitlines() if l.strip()]
        raise ValueError(friendly_error(lines[-1]) if lines else f"L'analyse a échoué (code {r.returncode}).")
    return parse_analysis(r.stdout)


def _ratio(part, whole):
    """! @brief Pourcentage arrondi, pour l'affichage."""
    return f"{part / whole * 100:.0f} %"


def analysis_markdown(result, n_checked=1):
    """! @brief Compte rendu de l'analyse, pour des lecteurs qui ne connaissent pas Aidge (fonction pure).

    @param result     Résultat de analyze().
    @param n_checked  Nombre de modèles cochés : seul le premier est analysé.
    @return Texte Markdown, avec un verdict en tête.
    """
    q = result["quantizability"]
    unknown = [o["type"] for o in q["operators"] if o["state"] != "ok"]
    fp32, mixed = result["memory_fp32"], result["memory_mixte"]
    bram = fp32["bram_bytes"]
    total = mixed["peak_bytes"] + mixed["weights_bytes"]
    lines = [f"**Modèle N={result['source']['N']}, λ={result['source']['lmbda']}, tuile {result['tile'][1]} x "
             f"{result['tile'][2]}.** Aperçu : rien n'a été enregistré ni lancé.", ""]
    if n_checked > 1:
        lines += [f"Seul le premier des {n_checked} modèles cochés est analysé.", ""]
    if total <= bram:
        lines += [f"✅ **Avec la recette mixte, poids et mémoire de travail tiennent ensemble dans la BRAM** "
                  f"({_ratio(total, bram)}).", ""]
    else:
        lines += [f"❌ **Avec la recette mixte, poids et mémoire de travail dépassent la BRAM** ({_ratio(total, bram)}) : "
                  "les poids devront vivre en mémoire externe, ou il faut un modèle plus petit (N=64) ou une tuile plus "
                  "petite.", ""]
    if unknown:
        lines += [f"- **Quantification du graphe entier impossible** : Aidge ne prend pas en charge {', '.join(unknown)}. "
                  "La recette mixte contourne ce blocage.", ""]
    else:
        lines += ["- Tous les opérateurs sont pris en charge par la quantification d'Aidge.", ""]
    lines += ["| | Mémoire de travail (pic) | Poids | Total | Face à la BRAM |", "| :- | -: | -: | -: | -: |",
              f"| fp32 | {fp32['peak_bytes'] // 1024} Kio | {fp32['weights_bytes'] // 1024} Kio | "
              f"{(fp32['peak_bytes'] + fp32['weights_bytes']) // 1024} Kio | {_ratio(fp32['peak_bytes'] + fp32['weights_bytes'], bram)} |",
              f"| mixte (poids estimés) | {mixed['peak_bytes'] // 1024} Kio | {mixed['weights_bytes'] // 1024} Kio | "
              f"{total // 1024} Kio | {_ratio(total, bram)} |", "",
              f"Avec la GDN sur le processeur, seuls les poids des convolutions restent dans le FPGA : "
              f"{mixed['conv_weights_bytes'] // 1024} Kio, soit {_ratio(mixed['conv_weights_bytes'], bram)} de la BRAM "
              f"({bram // 1024} Kio).", "",
              "**Ensuite :** donnez un nom à la série et cliquez sur **Lancer** pour produire et mesurer les variantes."]
    return "\n".join(lines)


def variants_table(reports=None):
    """! @brief Tableau complet des variantes, toutes colonnes techniques comprises.

    @param reports  Rapports ; None : lus à l'appel.
    @return DataFrame aux colonnes de aidge_in_space.optim.results.TABLE_COLUMNS.
    """
    reports = results.read_reports() if reports is None else reports
    return pd.DataFrame(results.variant_rows(reports), columns=results.TABLE_COLUMNS)


def _origin(report):
    """! @brief Origine d'un rapport : « n°12 » pour un job, « ligne de commande » pour un rapport produit par --config."""
    rid = str(report.get("id", ""))
    return f"n°{rid}" if rid.isdigit() else "ligne de commande"


def _pct(part, whole):
    """! @brief Pourcentage entier, ou None."""
    return None if part is None or not whole else round(part / whole * 100)


def _rounded(v, digits):
    """! @brief Arrondi, « - » pour une valeur absente (une colonne sans NaN garde ses entiers à l'affichage)."""
    return "-" if v is None else round(v, digits)


def summary_rows(reports):
    """! @brief Lignes du tableau synthétique des variantes : verdict, mémoire, écarts et code, en clair (fonction pure).

    @param reports  Rapports de read_reports().
    @return Liste de dictionnaires aux clés SUMMARY_COLUMNS, du plus récent au plus ancien.
    """
    rows = []
    for report in reversed(reports):
        src, bram = report["source"], report.get("bram_bytes") or config.BRAM_BYTES
        for recipe, v in report["variants"].items():
            mem, rd = v.get("memory") or {}, v.get("rd") or {}
            ref = recipe == "fp32" and v.get("status") == "ok"
            rows.append({"origine": _origin(report), "série": report["name"], "λ": lmbda_text(src["lmbda"]),
                         "modèle": f"N={src['N']}, tuile {report['tile'][1]}", "recette": recipe,
                         "verdict": results.variant_verdict(v),
                         "mémoire de travail / BRAM (%)": _rounded(_pct(mem.get("peak_bytes"), bram), 0),
                         "poids dans le FPGA / BRAM (%)": _rounded(_pct(mem.get("conv_weights_bytes"), bram), 0),
                         "Δ débit (%)": "référence" if ref else _rounded(rd.get("delta_bpp_pct"), 2),
                         "Δ PSNR (dB)": "référence" if ref else _rounded(rd.get("delta_psnr_db"), 3),
                         "export C++": results.export_text(v.get("export")), "fichier LoCod": results.locod_text(v.get("locod"))})
    return rows


def summary_table(reports=None):
    """! @brief Tableau synthétique des variantes.

    @param reports  Rapports ; None : lus à l'appel.
    @return DataFrame aux colonnes SUMMARY_COLUMNS.
    """
    reports = results.read_reports() if reports is None else reports
    return pd.DataFrame(summary_rows(reports), columns=SUMMARY_COLUMNS)


def alerts_markdown(reports=None):
    """! @brief Alertes à afficher : quantification sans effet, variantes en échec.

    @param reports  Rapports ; None : lus à l'appel.
    @return Texte Markdown, vide s'il n'y a rien à signaler.
    """
    reports = results.read_reports() if reports is None else reports
    if not reports:
        return ""
    lines = []
    if any(v.get("status") == "sans_effet" for r in reports for v in r.get("variants", {}).values()):
        lines.append(NO_EFFECT_ALERT)
    failures = results.no_effect_alerts([
        {**r, "variants": {k: v for k, v in r["variants"].items() if v.get("status") == "echec"}} for r in reports])
    if failures:
        lines.append("❌ **Variantes en échec** : leur code ne doit pas partir sur la carte.\n\n"
                     + "\n".join(f"- {m}" for m in failures))
    return "\n\n".join(lines)


def results_hint(reports):
    """! @brief Phrase d'état de l'étape 5 : aucun résultat encore, ou combien de variantes (fonction pure).

    @param reports  Rapports.
    @return Texte Markdown.
    """
    if not reports:
        return ("Aucun résultat pour l'instant : les variantes s'affichent ici dès qu'une optimisation est terminée. "
                "Celles produites en ligne de commande (`python -m aidge_in_space.optimize --config`) aussi.")
    n = sum(len(r.get("variants", {})) for r in reports)
    return (f"{n} variante(s) dans {len(reports)} rapport(s), de la plus récente à la plus ancienne. Les variantes "
            "**utilisables** apparaissent aussi dans **3. Tester** et **4. Valider**, sous un nom qui commence par « Aidge ».")


def _series_levels(reports, recipe):
    """! @brief Niveaux d'une série pour le BD-rate : pour chaque job, la variante et le FP32 du même checkpoint.

    @param reports  Rapports de la série.
    @param recipe   Recette comparée au FP32.
    @return Entrée de aidge_in_space.optim.evaluate.bd_series() ; les jobs sans variante utilisable sont omis.
    """
    levels = []
    for report in reports:
        v, fp32 = report["variants"].get(recipe, {}), report["variants"].get("fp32", {})
        if v.get("status") == "ok" and v.get("rd") and fp32.get("rd"):
            levels.append({"lmbda": report["source"]["lmbda"], "variant": v["rd"], "fp32": fp32["rd"]})
    return levels


def bd_tables(reports=None):
    """! @brief BD-rate de chaque série face au FP32, et écarts point par point.

    @param reports  Rapports ; None : lus à l'appel.
    @return Couple de DataFrame : les BD-rate (colonnes BD_COLUMNS), et les écarts par niveau (POINT_COLUMNS).
    """
    from .optim.evaluate import bd_series
    reports = results.read_reports() if reports is None else reports
    groups = {}
    for report in reports:
        for recipe in report.get("variants", {}):
            if recipe != "fp32":
                groups.setdefault(results.series_key(report, recipe), (recipe, []))[1].append(report)
    rows, points = [], []
    for (name, *_), (recipe, members) in groups.items():
        levels = _series_levels(members, recipe)
        if not levels:
            continue
        s = bd_series(levels)
        indicative = any(r.get("series", {}).get("indicative") for r in members)
        rows.append({"série": name, "recette": recipe, "niveaux": s["n_levels"],
                     "BD-rate (%)": None if s["bd_rate"] is None else round(s["bd_rate"], 2), "raison": s["reason"] or "",
                     "indicative": "oui" if indicative else "non"})
        points += [{"série": name, "recette": recipe, "λ": p["lmbda"], "Δbpp (%)": round(p["delta_bpp_pct"], 2),
                    "ΔPSNR (dB)": round(p["delta_psnr_db"], 3)} for p in s["points"]]
    return pd.DataFrame(rows, columns=BD_COLUMNS), pd.DataFrame(points, columns=POINT_COLUMNS)


def bd_hint(bd):
    """! @brief Phrase sous le tableau des BD-rate : comment l'obtenir quand il manque (fonction pure).

    @param bd  DataFrame des BD-rate (bd_tables).
    @return Texte Markdown.
    """
    if bd.empty:
        return ("Pas encore de série à comparer. Lancez la même optimisation, **sous le même nom**, sur au moins 4 λ du même "
                "entraînement.")
    if bd["BD-rate (%)"].isna().all():
        return "Aucune série n'a encore de BD-rate : la colonne **raison** dit ce qui manque."
    return "BD-rate négatif : la variante demande moins de bits que fp32 à qualité égale ; positif : plus de bits."


def download_choices(reports=None):
    """! @brief Fichiers à télécharger : zip de l'export C++ et fichier C pour LoCod, de tous les rapports.

    @param reports  Rapports ; None : lus à l'appel.
    @return Liste de couples (libellé, chemin existant), du rapport le plus récent au plus ancien.
    """
    reports = results.read_reports() if reports is None else reports
    out = []
    for report in reversed(reports):
        for recipe, v in report.get("variants", {}).items():
            base = f"{_origin(report)} · {report['name']} · λ={lmbda_text(report['source']['lmbda'])} · {recipe}"
            zip_rel = (v.get("export") or {}).get("zip")
            if zip_rel and (Path(report["_dir"]) / zip_rel).is_file():
                out.append((f"{base} : export C++ (zip)", str(Path(report["_dir"]) / zip_rel)))
            c_rel = (v.get("locod") or {}).get("path")
            if c_rel and (Path(report["_dir"]) / c_rel).is_file():
                out.append((f"{base} : fichier C pour LoCod", str(Path(report["_dir"]) / c_rel)))
    return out


def files_hint(files):
    """! @brief Phrase de la zone de téléchargement (fonction pure).

    @param files  Résultat de download_choices().
    @return Texte Markdown.
    """
    if not files:
        return "Aucun code produit pour l'instant : il apparaît ici à la fin d'une optimisation qui génère le code C."
    return ("**export C++ (zip)** : le code d'Aidge, pour le processeur de la carte. **fichier C pour LoCod** : un seul "
            "`main.c`, pour la chaîne FPGA. Choisir une optimisation à l'étape 4 présélectionne son code ici.")


def current_stage(store, job):
    """! @brief Dernière étape consignée par une optimisation en cours (« mixte : export »), ou None.

    @param store  JobStore.
    @param job    Job d'optimisation.
    @return Nom de l'étape, ou None si le job ne tourne pas ou n'a encore rien consigné.
    """
    if job.status != "running":
        return None
    stages = [m["stage"] for m in store.metrics(job.id, "eval") if m.get("stage")]
    return stages[-1] if stages else None


def _tile_text(cfg):
    """! @brief Tuile d'une configuration d'optimisation, « 64 x 64 », ou « ? »."""
    tile = cfg.get("tile") or []
    return f"{tile[1]} x {tile[2]}" if len(tile) == 3 else "?"


def _finished_text(job):
    """! @brief Date de fin de la dernière tentative, « - » pour un job en attente ou en cours."""
    return "-" if job.status in ACTIVE_STATUSES else format_date(job.finished_at)


def optim_jobs_table(store):
    """! @brief Tableau des optimisations lancées, de la plus récente à la plus ancienne. Les entraînements n'y sont pas.

    @param store  JobStore.
    @return DataFrame aux colonnes JOBS_COLUMNS.
    """
    rows = []
    for job in visible_jobs(store, "optim"):
        pct, _ = job_progress(job, [], time.time())
        rows.append({"n°": job.id, "nom": job.name, "auteur": job.author, "statut": status_label(job),
                     "λ": lmbda_text(job.lmbda), "N": job.N, "tuile": _tile_text(job.config),
                     "recettes": ", ".join(job.config.get("recipes") or []), "progression (%)": pct,
                     "étape": current_stage(store, job) or "-", "créé le": format_date(job.created_at),
                     "terminé le": _finished_text(job)})
    return pd.DataFrame(rows, columns=JOBS_COLUMNS)


def optim_job_summary(job, report, stage=None):
    """! @brief Synthèse Markdown d'une optimisation : statut, étape, réglages, dates, résultat par recette, erreur (fonction pure).

    @param job     Job d'optimisation.
    @param report  Son rapport (aidge_in_space.optim.results.report_for_job), ou None.
    @param stage   Étape en cours (current_stage), ou None.
    @return Texte Markdown.
    """
    c = job.config
    source, ptq = c.get("source") or {}, c.get("ptq") or {}
    lines = [f"**n°{job.id} · {job.name}** ({job.author or 'auteur inconnu'}) : **{status_label(job)}**, "
             f"étape {job.last_step} sur {job.steps}."]
    if stage:
        lines.append(f"- Étape en cours : {stage}.")
    if job.status == "queued":
        lines.append("- En attente du worker : il traite les jobs un par un (voir le bandeau en haut de l'onglet).")
    lines += [f"- Checkpoint `{source.get('checkpoint', '?')}`, N={job.N}, λ={lmbda_text(job.lmbda)}, tuile {_tile_text(c)}, "
              f"recettes {', '.join(c.get('recipes') or []) or '?'}, calibration `{ptq.get('calibration_set', '?')}`.",
              f"- Créé le {format_date(job.created_at)}, terminé le {_finished_text(job)}.", "", "**Variantes**", ""]
    if report is None and job.status not in ACTIVE_STATUSES and job.status != "done":
        lines.append("Pas de rapport : l'optimisation n'est pas allée au bout. **Relancer** la recommence depuis le début.")
    else:
        lines.append(results.summary_markdown(report))
    if job.error:
        if "No module named 'aidge" in job.error:
            lines += ["", "**Le worker n'a pas Aidge** : installez les dépendances (`requirements.txt`) dans son "
                      "environnement, ou lancez-le avec l'image Docker, puis **Relancer**."]
        lines += ["", f"Message d'erreur :\n\n```\n{job.error}\n```"]
    return "\n".join(lines)


def optim_job_details(store, job_id, n_log_lines=50):
    """! @brief Détail d'une optimisation : synthèse, fin du journal, variantes et fichiers à télécharger de ce job.

    @param store        JobStore.
    @param job_id       Identifiant, ou None.
    @param n_log_lines  Nombre de lignes de train.log à renvoyer.
    @return Quadruplet (Markdown de synthèse, texte du journal, DataFrame synthétique des variantes de ce job, choix de
            download_choices() pour ce job) ; une invitation (NO_JOB_SELECTED, ou NO_JOB_YET s'il n'y a aucune
            optimisation) et des zones vides si @p job_id est None.
    @throws KeyError si le job est inconnu.
    @throws ValueError si le job est un entraînement (il se suit dans l'onglet 2. Suivre).
    """
    if job_id is None:
        empty = not visible_jobs(store, "optim")
        return NO_JOB_YET if empty else NO_JOB_SELECTED, "", summary_table([]), []
    job = store.get(int(job_id))
    if job.kind != "optim":
        raise ValueError(f"Le job n°{job.id} est un entraînement : suivez-le dans l'onglet 2. Suivre.")
    report = results.report_for_job(job.id)
    reports = [report] if report else []
    files = download_choices(reports)
    summary = optim_job_summary(job, report, current_stage(store, job))
    if files:
        summary += "\n\nSon code est présélectionné plus bas, dans **Télécharger le code** (étape 5)."
    return summary, log_tail(store.job_dir(job.id) / "train.log", n_log_lines), summary_table(reports), files


def done_optim_jobs(store):
    """! @brief Identifiants des optimisations terminées : leur changement signale un nouveau rapport à relire."""
    return {j.id for j in visible_jobs(store, "optim") if j.status == "done"}


def branch_views(branch, sources, reports, ddr_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Tout ce qui dépend de la branche choisie : arbre, carte, menu des branches, graphique (fonction pure).

    @param branch    Identifiant du noeud choisi ; s'il n'existe plus, le premier noeud le remplace.
    @param sources   Résultat de list_sources().
    @param reports   Rapports de results.read_reports().
    @param ddr_mb    Budget DDR (Mo).
    @param bram_kib  BRAM (Kio).
    @return Dictionnaire @c nodes, @c choices, @c branch, @c node, @c tree (HTML), @c card (HTML), @c chart (DataFrame) et
            @c chart_hint (Markdown).
    """
    nodes = tree_nodes(sources, reports, bram_kib)
    choices = branch_choices(nodes)
    ids = [v for _, v in choices]
    branch = branch if branch in ids else (ids[0] if ids else None)
    node = node_by_id(nodes, branch)
    frame = chart_frame(nodes)
    return {"nodes": nodes, "choices": choices, "branch": branch, "node": node, "tree": tree.tree_svg(nodes, branch),
            "card": tree.branch_card(node, ddr_mb, bram_kib), "chart": frame, "chart_hint": chart_hint(frame)}


def branch_of_model(model, sources):
    """! @brief Identifiant du noeud d'un modèle choisi dans le menu de l'étape 1.

    @param model    Chemin du checkpoint (valeur du menu).
    @param sources  Résultat de list_sources().
    @return Identifiant de noeud, ou None.
    """
    return next((s["id"] for s in sources if s["checkpoint"] == model), None)


def budget_view(branch, sources, ddr_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Tableau et verdict du budget mémoire du modèle de la branche, suivi de quatre modèles de référence.

    @param branch    Identifiant du noeud.
    @param sources   Résultat de list_sources().
    @param ddr_mb    Budget DDR (Mo).
    @param bram_kib  BRAM (Kio).
    @return Couple (lignes du tableau, verdict Markdown).
    @throws ValueError si un budget est invalide (message affichable).
    """
    try:
        checked = [source_by_branch(branch, sources)["checkpoint"]] if branch else []
    except ValueError:
        checked = []
    safe = [{**s, "base": s["base"] if s["base"] in budget.BASES else "factorized"} for s in sources]
    return budget.budget_for_sources(checked, safe, ddr_mb, bram_kib)


def build_tab(store=None):
    """! @brief Crée l'onglet, dans le @c with gr.Tabs() de app.build().

    @param store  JobStore ; None : la base par défaut.
    """
    store = store or JobStore()
    sources0, datasets = list_sources(), dataset_choices()
    model_choices = source_choices(sources0)
    model0 = model_choices[0][1] if model_choices else None
    jobs0 = job_choices(store, "optim")
    reports0 = results.read_reports()
    views0 = branch_views(branch_of_model(model0, sources0), sources0, reports0)
    bd0, pts0 = bd_tables(reports0)
    files0 = download_choices(reports0)
    summary0, log0, job_table0, _ = optim_job_details(store, jobs0[0][1] if jobs0 else None)
    est0 = estimate_markdown(DEFAULT_ACTION, source_by_branch(views0["branch"], sources0) if views0["branch"] else None,
                             views0["node"], [DEFAULT_RECIPE], PRUNE_TARGETS[0], DEFAULT_DDR_BUDGET_MB, DEFAULT_BRAM_KIB)
    try:
        rows0, verdict0 = budget_view(views0["branch"], sources0)
    except ValueError:
        rows0, verdict0 = [], ""
    with gr.Tab("5. Optimisation Aidge", id="optimisation") as tab:
        ui_style.intro("**Préparez un modèle entraîné pour la carte.** Choisissez un modèle, lisez l'arbre de ses branches "
                       "(pré-entraîné, fine-tuné, élagués, variantes quantifiées), puis agissez sur une branche : "
                       "quantifier (Aidge remplace les nombres à virgule par de petits entiers), élaguer ou exporter le "
                       "paquet. Le vocabulaire est expliqué dans l'aide, en bas de l'onglet.",
                       "une variante terminée apparaît dans **3. Tester** et **4. Valider**, face à l'original.")
        banner = gr.Markdown(optim_banner(store), elem_classes="status-banner")
        with gr.Row():
            with gr.Column(scale=2, min_width=340):
                with ui_style.card("1. Modèle", "Un fine-tuné, un élagué, ou un ancien Ballé 2017 (en fin de liste)."):
                    o_model = gr.Dropdown(model_choices, value=model0, label="Modèle", show_label=False)
                    o_model_hint = gr.Markdown(sources_hint(model_choices), elem_classes="hint")
                with ui_style.card("2. Action sur la branche", "Choisissez la branche dans l'arbre, puis ce qu'on lui fait."):
                    o_branch = gr.Dropdown(views0["choices"], value=views0["branch"], label="Branche sélectionnée")
                    o_action = gr.Radio(ACTIONS, value=DEFAULT_ACTION, label="Action")
                    with gr.Column(visible=True) as g_quant:
                        o_recipes = gr.CheckboxGroup(RECIPE_CHOICES, value=[DEFAULT_RECIPE], label="Recettes")
                        ui_style.hint("La référence fp32 est toujours calculée, même décochée : les écarts se mesurent face à elle.")
                        o_calib = gr.Dropdown(datasets, value=datasets[0][1] if datasets else None,
                                              label="Images de calibration")
                        o_calib_hint = gr.Markdown(calibration_hint(datasets), elem_classes="hint")
                        o_tile = gr.Dropdown(TILE_LABELS, value=DEFAULT_TILE, label="Taille de tuile",
                                             info="L'image est traitée par carrés de cette taille : plus petit, moins de mémoire.")
                    with gr.Column(visible=False) as g_prune:
                        o_ntarget = gr.Radio(PRUNE_TARGETS, value=PRUNE_TARGETS[0], label="Canaux gardés N'",
                                             info="Crée le modèle élagué puis lance son entraînement de récupération.")
                    with gr.Accordion("Réglages avancés", open=False):
                        o_ddr = gr.Number(DEFAULT_DDR_BUDGET_MB, label="DDR disponible (Mo)", minimum=1,
                                          info="Part des 512 Mo de la carte réservée au modèle.")
                        o_bram = gr.Number(DEFAULT_BRAM_KIB, label="BRAM du FPGA (Kio)", minimum=1,
                                           info="Mémoire rapide intégrée au FPGA.")
                        o_clip = gr.Dropdown(CLIPPING_CHOICES, value=DEFAULT_CLIPPING, label="Écrêtage de la calibration",
                                             info="Comment Aidge fixe la plage de chaque valeur.")
                        o_channel = gr.Checkbox(value=True, label="Quantifier par canal",
                                                info="Une échelle par filtre au lieu d'une par couche.")
                        o_ncal = gr.Slider(1, 512, value=32, step=1, label="Tuiles de calibration",
                                           info="32 suffit d'habitude ; moins, l'erreur augmente.")
                        o_nimg = gr.Slider(1, 24, value=24, step=1, label="Images d'évaluation (Kodak)",
                                           info="Moins d'images : plus rapide, mesure moins précise.")
                        o_export = gr.Checkbox(value=True, label="Générer le code C (export C++ et fichier pour LoCod)")
                        o_compile = gr.Checkbox(value=True, label="Compiler et vérifier le code (si g++ est installé)",
                                                info="Sans vérification, rien ne garantit que le code est juste.")
                        o_ind = gr.Checkbox(value=False, label="Signaler la série comme indicative",
                                            info="Si les modèles n'ont pas eu le même entraînement.")
                        o_ind_reason = gr.Textbox(label="Raison affichée", placeholder="ex. entraînements de 2 000 à 60 000 pas")
                    o_name = gr.Textbox(label="Nom de la série (facultatif)", placeholder="ex. lune-mixte-n64",
                                        info="Vide : un nom est composé. Regroupe les λ en une courbe dans Tester, Valider et le BD-rate.")
                    o_author = gr.Textbox(label="Auteur (facultatif)")
                    o_estimate = gr.Markdown(est0)
                    with gr.Row():
                        o_analyze = gr.Button("Analyser")
                        o_go = gr.Button("Lancer", variant="primary", elem_classes="main-action")
                    ui_style.hint("**Analyser** : quelques secondes, rien n'est lancé ni enregistré. **Lancer** : exécute "
                                  "l'action sur la branche ; une quantification ou un élagage part dans la file et prend "
                                  "plusieurs minutes.")
                    o_status = gr.Markdown()
            with gr.Column(scale=5, min_width=340):
                with ui_style.card("Arbre des branches", "Pré-entraîné, fine-tuné, élagués, variantes quantifiées. Forme et "
                                   "texte de chaque noeud disent son type ; BRAM oui : le pic des valeurs intermédiaires "
                                   "tient dans la mémoire rapide à la tuile 64."):
                    o_tree = gr.HTML(views0["tree"])
                with ui_style.card("Carte de la branche", "Mesures de la branche choisie, face à son parent."):
                    o_card = gr.HTML(views0["card"])
                with ui_style.card("Analyse et budget mémoire", "Le modèle tiendra-t-il dans la mémoire du FPGA ? Calcul "
                                   "instantané pour le budget ; Analyser vérifie les opérateurs avec Aidge."):
                    o_report = gr.Markdown(ANALYSIS_PLACEHOLDER)
                    o_verdict = gr.Markdown(verdict0)
                    o_budget = gr.Dataframe(rows0, headers=budget.TABLE_HEADERS, show_label=False, interactive=False, wrap=True)
                    ui_style.hint("**Pic** : mémoire des valeurs intermédiaires à la couche la plus lourde. **FP32** : "
                                  "nombres à virgule, **INT8** : petits entiers. Les modèles de référence suivent le vôtre.")
        with ui_style.card("3. Suivre les optimisations", "Elles tournent en arrière-plan : vous pouvez fermer la page. "
                           "Le tableau se met à jour tout seul."):
            o_jobs = gr.Dataframe(optim_jobs_table(store), show_label=False, interactive=False, wrap=True)
            o_pick = gr.Dropdown(jobs0, value=jobs0[0][1] if jobs0 else None, label="Optimisation à examiner")
            o_summary = gr.Markdown(summary0)
            o_job_table = gr.Dataframe(job_table0, label="Variantes de cette optimisation", wrap=True, interactive=False)
            o_requeue = gr.Button("Relancer")
            ui_style.hint("**Relancer** recommence depuis le début une optimisation échouée, annulée ou interrompue.")
            o_msg = gr.Markdown()
            with gr.Accordion("Journal", open=False):
                o_log = gr.Textbox(log0, label="Fin du journal (50 dernières lignes)", lines=12, max_lines=12,
                                   interactive=False)
            with gr.Accordion("Annuler cette optimisation", open=False):
                with gr.Row():
                    o_confirm = gr.Checkbox(label="Je confirme l'annulation")
                    o_cancel = gr.Button("Annuler", variant="stop")

        # ------------------------------------------------ résultats de toutes les optimisations
        with ui_style.card("4. Comparer les variantes", "Toutes les optimisations terminées, y compris celles lancées en "
                           "ligne de commande. **Δ débit**, **Δ PSNR** : écart face à fp32, plus proche de 0 est meilleur. "
                           "**Mémoire / BRAM** : au-delà de 100 %, cela ne tient pas dans le FPGA."):
            o_chart = gr.ScatterPlot(views0["chart"], x="poids (Kio)", y="PSNR (dB)", color="recette",
                                     title="Qualité (PSNR) selon la taille des poids", height=320)
            o_chart_hint = gr.Markdown(views0["chart_hint"], elem_classes="hint")
            o_results_hint = gr.Markdown(results_hint(reports0), elem_classes="hint")
            o_alerts = gr.Markdown(alerts_markdown(reports0))
            o_table = gr.Dataframe(summary_table(reports0), show_label=False, wrap=True, interactive=False)
            with gr.Accordion("Détails : BD-rate, écarts point par point et colonnes techniques", open=False):
                gr.Markdown("**BD-rate face à fp32** : l'écart de débit à qualité égale, sur toute la courbe d'une série.")
                o_bd = gr.Dataframe(bd0, show_label=False, interactive=False)
                o_bd_hint = gr.Markdown(bd_hint(bd0), elem_classes="hint")
                o_points = gr.Dataframe(pts0, label="Écarts point par point", interactive=False)
                o_full = gr.Dataframe(variants_table(reports0), label="Toutes les colonnes (identiques Aidge et PyTorch, "
                                      "binaire, poids)", wrap=True, interactive=False)
            o_refresh = gr.Button("Actualiser")
        with ui_style.card("Télécharger le code", "Le code C et les paquets de toutes les optimisations, jobs et ligne de commande."):
            o_files = gr.Dropdown(files0, value=None, label="Fichier")
            o_files_hint = gr.Markdown(files_hint(files0), elem_classes="hint")
            o_file = gr.File(label="Téléchargement", interactive=False)
        with gr.Accordion("Aide : vocabulaire de l'optimisation (branche, quantifier, élaguer, INT4, budget, BD-rate…)", open=False):
            gr.Markdown(HELP_MD)
        o_choices = gr.State(None)
        o_done = gr.State(None)

        def current(branch, model):
            """! @brief Branche de travail : celle du menu des branches, à défaut le modèle de l'étape 1."""
            return branch or branch_of_model(model, list_sources())

        def estimate(branch, model, action, recipes, ntarget, ddr, bram, tile):
            """! @brief Estimation instantanée sous le bouton Lancer."""
            sources = list_sources()
            try:
                source = source_by_branch(current(branch, model), sources)
            except ValueError:
                source = None
            node = node_by_id(tree_nodes(sources, results.read_reports(), bram or DEFAULT_BRAM_KIB), branch) if action == "exporter" else None
            return estimate_markdown(action, source, node, recipes, ntarget, ddr, bram, tile or DEFAULT_TILE)

        def budget_update(branch, model, ddr, bram):
            """! @brief Tableau et verdict du budget du modèle de la branche."""
            try:
                return budget_view(current(branch, model), list_sources(), ddr, bram)[::-1]
            except ValueError as e:
                raise gr.Error(str(e))

        def view_updates(branch, ddr, bram, reports=None):
            """! @brief Arbre, carte, menu des branches et graphique."""
            reports = results.read_reports() if reports is None else reports
            v = branch_views(branch, list_sources(), reports, ddr or DEFAULT_DDR_BUDGET_MB, bram or DEFAULT_BRAM_KIB)
            return (gr.update(choices=v["choices"], value=v["branch"]), v["tree"], v["card"], v["chart"], v["chart_hint"])

        def on_model(model, ddr, bram):
            """! @brief Choix d'un modèle : sa branche devient la branche de travail."""
            return view_updates(branch_of_model(model, list_sources()), ddr, bram)

        def on_branch(branch, ddr, bram):
            """! @brief Choix d'une branche : arbre et carte suivent."""
            return view_updates(branch, ddr, bram)

        def on_action(action):
            """! @brief Action choisie : seuls ses réglages sont visibles."""
            return gr.update(visible=action == "quantifier"), gr.update(visible=action == "elaguer")

        def on_analyze(branch, model, tile, recipes, clip, channel, ncal, calib, nimg):
            """! @brief Bouton Analyser : erreurs converties en message simple."""
            try:
                source = source_by_branch(current(branch, model), list_sources())
                cfg = analysis_config([source["checkpoint"]], tile, recipes, clip, channel, ncal, calib, nimg)
                return analysis_markdown(analyze(cfg), 1)
            except ValueError as e:
                raise gr.Error(str(e))

        def on_go(branch, model, action, recipes, ntarget, name, author, tile, calib, clip, channel, ncal, nimg, export,
                  compile_export, ind, reason):
            """! @brief Bouton Lancer : exécute l'action ; un job déposé est sélectionné dans le suivi."""
            sources = list_sources()
            try:
                branch = current(branch, model)
                msg, produced = launch_action(store, action, branch, sources, tree_nodes(sources), recipes, ntarget, name,
                                              author, tile, clip, channel, ncal, calib, nimg, export, compile_export, ind,
                                              reason)
            except (ValueError, KeyError, OSError) as e:
                raise gr.Error(str(e))
            gr.Info(msg.replace("**", "").replace("✅ ", ""))
            files = download_choices()
            return (msg, optim_jobs_table(store), gr.update(choices=job_choices(store, "optim")),
                    gr.update(choices=files, value=produced) if produced else gr.update(), produced)

        def report_updates(reports=None, branch=None, ddr=None, bram=None):
            """! @brief Zones qui dépendent des rapports : synthèse, alertes, BD-rate, détails, fichiers, arbre, graphique."""
            reports = results.read_reports() if reports is None else reports
            bd, points = bd_tables(reports)
            files = download_choices(reports)
            return (results_hint(reports), alerts_markdown(reports), summary_table(reports), bd, bd_hint(bd), points,
                    variants_table(reports), gr.update(choices=files), files_hint(files)) + view_updates(branch, ddr, bram, reports)

        def refresh(branch, ddr, bram):
            """! @brief Bouton Actualiser : bandeau, optimisations lancées et rapports."""
            return (optim_banner(store), optim_jobs_table(store)) + report_updates(None, branch, ddr, bram)

        def details(job_id):
            """! @brief Synthèse, journal et variantes de l'optimisation choisie."""
            try:
                summary, log, table, _ = optim_job_details(store, job_id)
            except (KeyError, ValueError):
                return "Ce job n'existe plus.", "", summary_table([])
            return summary, log, table

        def on_pick(job_id, current_file):
            """! @brief Choix d'une optimisation : son détail, et son code présélectionné dans « Télécharger le code »."""
            try:
                files = optim_job_details(store, job_id)[3]
            except (KeyError, ValueError):
                files = []
            paths = [p for _, p in files]
            if not paths or current_file in paths:
                return details(job_id) + (gr.update(), gr.update())
            return details(job_id) + (gr.update(choices=download_choices(), value=paths[0]), paths[0])

        def on_tick(job_id, last_choices, last_done, branch, ddr, bram):
            """! @brief Rafraîchissement périodique : bandeau, tableau, menu des jobs, détail, et rapports quand un job finit."""
            choices = job_choices(store, "optim")
            pick = choice_update(choices, job_id) if choices != last_choices else gr.update()
            done = done_optim_jobs(store)
            reports = (report_updates(None, branch, ddr, bram) if done != last_done
                       else tuple(gr.update() for _ in report_outputs))
            detail = details(job_id) if job_id is not None else tuple(gr.update() for _ in detail_outputs)
            return (optim_banner(store), optim_jobs_table(store), pick, choices, done) + reports + detail

        def on_tab(job_id):
            """! @brief Ouverture de l'onglet : optimisations lancées depuis une autre session."""
            return optim_jobs_table(store), choice_update(job_choices(store, "optim"), job_id)

        def on_cancel(job_id, ok):
            """! @brief Bouton Annuler : même sémantique que dans l'onglet Suivre (confirmation obligatoire)."""
            return job_action(cancel_job, store, job_id, ok, missing=NO_JOB_SELECTED), False, optim_jobs_table(store)

        def on_requeue(job_id):
            """! @brief Bouton Relancer : remet en file un job échoué, annulé ou interrompu, qui recommence au début."""
            return job_action(requeue_job, store, job_id, missing=NO_JOB_SELECTED), optim_jobs_table(store)

        view_outputs = [o_branch, o_tree, o_card, o_chart, o_chart_hint]
        report_outputs = [o_results_hint, o_alerts, o_table, o_bd, o_bd_hint, o_points, o_full, o_files, o_files_hint] + view_outputs
        detail_outputs = [o_summary, o_log, o_job_table]
        budgets = [o_ddr, o_bram]
        est_inputs = [o_branch, o_model, o_action, o_recipes, o_ntarget, o_ddr, o_bram, o_tile]
        # le modèle et la branche : sélections de l'utilisateur seulement (.input), pas de boucle de callbacks
        o_model.input(on_model, [o_model] + budgets, view_outputs, show_progress="hidden").then(
            estimate, est_inputs, o_estimate, show_progress="hidden").then(
            budget_update, [o_branch, o_model] + budgets, [o_verdict, o_budget], show_progress="hidden")
        o_branch.input(on_branch, [o_branch] + budgets, view_outputs, show_progress="hidden").then(
            estimate, est_inputs, o_estimate, show_progress="hidden").then(
            budget_update, [o_branch, o_model] + budgets, [o_verdict, o_budget], show_progress="hidden")
        o_action.input(on_action, o_action, [g_quant, g_prune], show_progress="hidden").then(
            estimate, est_inputs, o_estimate, show_progress="hidden")
        for trigger in (o_recipes.input, o_ntarget.input, o_tile.input, o_ddr.input, o_bram.input):
            trigger(estimate, est_inputs, o_estimate, show_progress="hidden")
        for trigger in (o_ddr.input, o_bram.input):
            trigger(budget_update, [o_branch, o_model] + budgets, [o_verdict, o_budget], show_progress="hidden")
            trigger(on_branch, [o_branch] + budgets, view_outputs, show_progress="hidden")
        o_analyze.click(on_analyze, [o_branch, o_model, o_tile, o_recipes, o_clip, o_channel, o_ncal, o_calib, o_nimg], o_report)
        o_go.click(on_go, [o_branch, o_model, o_action, o_recipes, o_ntarget, o_name, o_author, o_tile, o_calib, o_clip,
                           o_channel, o_ncal, o_nimg, o_export, o_compile, o_ind, o_ind_reason],
                   [o_status, o_jobs, o_pick, o_files, o_file])
        o_refresh.click(refresh, [o_branch] + budgets, [banner, o_jobs] + report_outputs)
        menus = [o_model, o_calib]
        menu_outputs = [o_model, o_model_hint, o_calib, o_calib_hint]
        o_refresh.click(menu_updates, menus, menu_outputs, show_progress="hidden")
        tab.select(menu_updates, menus, menu_outputs, show_progress="hidden")
        tab.select(on_tab, o_pick, [o_jobs, o_pick], show_progress="hidden")
        o_files.input(lambda p: p, o_files, o_file)
        o_pick.change(on_pick, [o_pick, o_files], detail_outputs + [o_files, o_file], show_progress="hidden")
        o_cancel.click(on_cancel, [o_pick, o_confirm], [o_msg, o_confirm, o_jobs])
        o_requeue.click(on_requeue, o_pick, [o_msg, o_jobs])
        gr.Timer(REFRESH_S).tick(on_tick, [o_pick, o_choices, o_done, o_branch] + budgets,
                                 [banner, o_jobs, o_pick, o_choices, o_done] + report_outputs + detail_outputs,
                                 show_progress="hidden")
