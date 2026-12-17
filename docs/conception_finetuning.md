# Conception du fine-tuning bmshj2018

Document de référence de la refonte « fine-tuning ». **Il fait foi** pour l'implémentation : configuration, convention de λ, adaptation gris, boucle, checkpoints, données, validation et élagage. Il remplace `conception_entrainement.md` pour la partie modèle ; la file SQLite, le worker, les codes de retour et la reprise restent décrits par `conception_entrainement.md`, qui garde sa valeur pour eux. L'optimisation Aidge reste décrite par `conception_optimisation.md`, complété au § 11. Tout écart se signale dans le compte rendu au lieu de changer le contrat en silence.

Statut : **validée le 13 décembre 2026** (décisions de l'utilisateur intégrées aux § 2, § 9, § 10 et § 14). Calendrier : vague 1 (P0) le 20 décembre, vague 2 (P1) le 24, vague 3 (P2) si le temps le permet ; rien de ce qui n'est pas prêt le 27 décembre n'entre dans les livrables du 31.

Branche de travail `feature/finetune` ; le code d'avant la refonte est figé sur la branche `aidge-train-V1`. Le § 15 (jeu Viveris, splits par source, augmentation, débits hors en-tête) est sur la branche `feature/viveris`.

---

## 1. Résultats du spike

Scripts dans `scripts/spike_finetune/` (lancés depuis la racine du dépôt).

| # | Question | Résultat |
| :- | :- | :- |
| 1 | λ par qualité | Confirmés par la doc du zoo CompressAI : q1 0,0018 ; q2 0,0035 ; q3 0,0067 ; q4 0,0130 ; q5 0,0250 ; q6 0,0483 ; q7 0,0932 ; q8 0,1800. Perte `λ · 255² · D + R`, D = MSE moyenne sur [0, 1], R = bpp estimé. lr 1e-4, aux lr 1e-3 (`examples/train.py`). N, M = (128, 192) pour q1 à q5, (192, 320) pour q6 à q8, déjà dans `codecs.bmshj2018.channels`. |
| 2 | Adaptation gris au pas 0 (`gris.py`, kodim01 512×768) | Écart max sur y : 7,6e-6 (factorisé q3), 6,7e-6 (hyperprior q3) ; sur z : 4,8e-6 ; sur x̂ : 1,4e-6. Toutes les mesures sont sous 1e-5. Après arrondi, 0 symbole différent en factorisé, **1 sur 294 912** en hyperprior q3 (latent à ±0,5 près) : le test compare les sorties continues, jamais les trains binaires. PSNR gris de départ sur kodim01 : 24,9 dB (q1), 27,3 dB (q3). |
| 3 | Débit GPU | **Non mesuré** : la carte de ce PC est une MX350 de 2 Go. Script prêt (`gpu.py`, poids aléatoires, mesure pas/s et pic mémoire, gris et RGB, batch 8 et 16, avec et sans AMP), commande au § 12. Vérifié sur CPU en 64×64. |
| 4 | BPG | Pas de paquet Debian. libbpg 0.9.8 compilée dans `python:3.11-slim` (Debian trixie, gcc 14, CMake 3.31) avec deux correctifs : `#include <string.h>` et `<strings.h>` dans `bpgdec.c`/`bpgenc.c` (déclarations implicites refusées par gcc 14), et assembleur x265 désactivé (le module YASM de l'x265 embarqué ne passe plus avec CMake 3.31). Archive épinglée SHA-256 `c0788e23bdf1a7d36cb4424ccb2fae4c7789ac94949563c4ad0e2569d3bf0095`. Recette multi-étapes : `bpg.Dockerfile`. Aller-retour validé : couleur kodim01 q37 0,558 bpp / 29,06 dB ; gris (PNG mode L, **pas d'option** `-f 400`, qui n'existe pas) q37 0,548 bpp / 29,70 dB, flux monochrome (format de pixel 0 dans l'en-tête), décodé en PNG RGB à reconvertir en L. |
| 5 | Chang'e 3 PCAM | Miroir CASDC : fichiers PDS3 `.IMG` (étiquette attachée) et aperçus PNG, URL relatives stables par fichier. Niveaux 2A/2B : **mosaïque de Bayer 16 bits non dématricée**, 2352×1728, petit-boutiste, en-tête de 4704 ou 9408 octets. Niveau 2C : couleur 8 bits dématricée, absent pour une partie des prises. **Aucune licence** : seulement une demande de citation (CAS, CNSA, centre GRAS). Le dépôt ne redistribue rien (catalogue = URL + SHA-256), mais l'usage reste à confirmer (§ 14). Real Chang'e Lunar Landscape Dataset : CC BY 4.0, 23,7 Go, compte IEEE DataPort requis, recherche académique seulement : import manuel uniquement. |
| 6 | Mémoire (`memoire.py`) | Tableau au § 11.1. Image entière 2352×1728 en FP32, N = 128 : 496 Mio pour la seule sortie de conv1, environ 1 Gio de pic (conv1 + GDN1). Le tuilage est obligatoire ; en tuiles de 64, les activations INT8 tiennent en BRAM pour N ≤ 128. |

Constat de code : `codecs/classical.py` utilise **déjà** OpenJPEG irréversible 9/7 avec `quality_mode="rates"` et des débits de 0,03 à 3 bpp. Rien à corriger ; la vague 1 ajoute seulement un test qui fige ces réglages.

## 2. Décisions

Décisions de la consigne (non rediscutées) : fine-tuning à la place du from scratch ; bases `bmshj2018-factorized` (voie carte) et `bmshj2018-hyperprior` (référence) ; une voie gris et une voie RGB ; débit le plus bas sous un plancher de qualité ; validation contre JPEG 2000, BPG, JPEG et le modèle de base ; élagage, récupération, PTQ mixte, QAT en P2.

Décisions prises au spike, **validées le 13 décembre 2026** :

1. **Pas de migration de schéma.** Un job de fine-tuning garde `kind = 'train'` ; il se reconnaît à la clé `base` de son `config_json`. Les anciens jobs (sans `base`) s'affichent « historique (Ballé 2017) », restent lisibles, et ne peuvent plus être relancés (`requeue` refusé avec un message). La référence « modèle de base » est une métrique `eval` au pas 0 portant `"reference": "base"`. `jobs.SCHEMA_VERSION` reste 2, donc pas de retour en arrière impossible en production.
2. **`update(force=True)` n'a pas d'équivalent à stocker.** Nos tables de codage ne sont pas dans le checkpoint : `coding.LatentCoding.tables()` les calcule depuis le modèle (médianes = quantile central appris) et les met en cache sur l'objet (`model._ais_tables`). Le contrat devient : (a) l'optimiseur auxiliaire entraîne `quantiles` ; (b) le cache `_ais_tables` est supprimé avant toute évaluation à débit réel et avant chaque sauvegarde ; (c) avant d'écrire le checkpoint final, un aller-retour de bout en bout sur une image de validation : codage arithmétique réel de l'image (train binaire complet, en-tête compris), décodage de ce train binaire seul, puis comparaison des symboles décodés à `round(y - médiane)` (égalité exacte) et de l'image décodée à `g_s(ŷ)` (égalité exacte, même modèle, même device CPU). Un écart fait échouer le job (code 1). Le test de la boucle vérifie ce contrôle sur un modèle fine-tuné quelques pas, et vérifie qu'un modèle dont les quantiles sont faussés après coup est bien refusé.
3. **Élagage sur le factorisé seulement**, pour tenir le 27 décembre. L'hyperprior reste la référence non élaguée. Le format `pruned` et le code d'élagage restent génériques (une fonction par axe, N puis M, et la liste des couches touchées par chaque axe décrite par l'architecture), pour que l'élagage des canaux M du latent arrive en vague 2 sans changer le format des checkpoints.
4. **Nombre de canaux uniforme après élagage** : toutes les couches cachées passent à N', le latent à M', avec des indices gardés propres à chaque couche. L'architecture reste `FactorizedPrior2018(N', M', in_ch)`, donc Aidge, l'export C et le banc n'ont rien de nouveau à apprendre.
5. **AMP désactivée par défaut**, à réactiver seulement si la mesure GPU (§ 12) montre un gain sans perte non finie.
6. **PCAM : 2C d'abord.** Quand une prise existe au niveau 2C (couleur 8 bits dématricée), c'est elle qu'on utilise : telle quelle en RGB, en luminance BT.601 pour le gris. Sinon, et pour le gris seulement, le niveau 2B (à défaut 2A) est converti par superpixel 2×2 : chaque bloc de la mosaïque de Bayer donne un pixel (R, (G1+G2)/2, B), puis la luminance BT.601, soit 1176×864 sur 8 bits (la résolution des images descendues en gris par le rover). L'ordre exact de la mosaïque est lu dans l'étiquette ou vérifié sur un fichier en vague 1. La voie RGB n'utilise jamais 2A/2B. Le nom de chaque image convertie garde son niveau d'origine (`..._2C.png`, `..._2B.png`).

## 3. `FinetuneConfig` (`aidge_in_space/training/config.py`)

Même contrat de module que `TrainConfig` (sans torch : `dataclasses`, `yaml`, `pathlib`), même méthodes (`validate`, `from_dict`, `from_yaml`, `to_dict`, `to_yaml`, `to_cfg_dict`, propriété `mode`). `TrainConfig` et ses préréglages sont supprimés ; un ancien YAML (clé `N` sans `base`) est refusé par `ConfigError` avec un message qui pointe vers la branche `aidge-train-V1`.

| Champ | Type, défaut | Règle |
| :- | :- | :- |
| `name`, `author` | `str`, `""` | comme aujourd'hui |
| `base` | `"factorized"` | `factorized` ou `hyperprior` |
| `quality` | `1` | 1 à 8 ; fixe `N, M = channels(quality)` sauf si `init_from` est un checkpoint élagué |
| `mode` | `"gris"` | `gris` (in_ch 1) ou `rgb` (in_ch 3) |
| `lmbda` | `None` | `None` = λ de la qualité (§ 4) ; sinon `0 < λ ≤ 1` (convention CompressAI) |
| `init_from` | `""` | `""` = poids CompressAI de `(base, quality)` ; sinon chemin d'un checkpoint du dépôt (récupération après élagage, reprise d'une échelle) |
| `split` | `""` | chemin d'un fichier `splits/<nom>.json` (§ 9) ; obligatoire pour un job |
| `lr`, `aux_lr` | `1e-4`, `1e-3` | > 0 |
| `steps` | `20_000` | ≥ 1 |
| `batch_size`, `crop` | `8`, `256` | `crop` multiple de 64 |
| `eval_every`, `log_every`, `save_every` | `1_000`, `100`, `1_000` | ≥ 1 |
| `n_patches` | `8_000` | banque de patchs (inchangée) |
| `grad_clip` | `1.0` | norme L2 (`clip_grad_norm_`, valeur de CompressAI) |
| `lr_decay_at` | `0.8` | lr × 0,1 à ce fraction de `steps` |
| `amp` | `False` | fp16 sur g_a, g_s, h_a, h_s seulement |
| `seed` | `1234` | |

Propriétés dérivées : `in_ch`, `N`, `M` (lus dans `init_from` s'il est élagué), `effective_lmbda`.

## 4. Convention de λ et préréglages

- Nouvelle convention, celle de CompressAI : `perte = λ · 255² · MSE + bpp`, images dans [0, 1], bpp = Σ −log2 p / (B·H·W), en sommant y et z pour l'hyperprior.
- Ancienne convention (Ballé 2017, notebook) : `perte = λ · MSE + bpp`, sur les mêmes images. Les deux sont équivalentes avec `λ_2017 = λ_2018 · 65 025` : le λ = 2048 des configs 2017 vaut λ ≈ 0,0315, entre q4 et q5. L'interface n'affiche plus que la nouvelle convention, et la doc rappelle la conversion.
- `PRESETS` (dans `training/config.py`) :

| Préréglage | Jobs créés | Rôle |
| :- | :- | :- |
| `test_rapide` | 1 job, q1, 200 pas, batch 4, crop 128 | vérifier la chaîne en quelques minutes, CPU compris |
| `echelle_debit_minimal` | 5 jobs dans une même série : q1 à λ ∈ {0,0018 ; 0,0009 ; 0,00045} (tous initialisés depuis q1), q2 (0,0035), q3 (0,0067) | 5 niveaux de débit, au-delà des 4 exigés par le BD-rate |
| `recuperation` | 1 job, `init_from` = checkpoint élagué, 5 000 pas, lr 5e-5 | après élagage |

## 5. Adaptation gris (`training/adapt.py`)

`to_gray(model) -> model` (nouvelle copie, poids CompressAI RGB en entrée) :

- première conv de g_a : `w_gris = w.sum(dim=1, keepdim=True)`, biais inchangé ;
- dernière conv transposée de g_s : `w_gris = w.mean(dim=1, keepdim=True)` (axe des sorties d'une `ConvTranspose2d`), `b_gris = b.mean()` ;
- `in_ch = 1`. h_a, h_s et les modèles d'entropie ne changent pas.

Propriété garantie : pour une image grise x, `g_a_gris(x) = g_a_rgb(x répliquée)` et `g_s_gris(ŷ) = moyenne des canaux de g_s_rgb(ŷ)`. Les architectures `FactorizedPrior2018` et `ScaleHyperprior2018` prennent un argument `in_ch=3` (défaut inchangé, clés de CompressAI inchangées).

Test obligatoire (`tests/test_finetune.py`, sans réseau : poids aléatoires perturbés, plus un test `slow` sur les vrais poids q1 s'ils sont présents) : écart max < 1e-5 sur y, z et x̂ au pas 0, factorisé et hyperprior.

## 6. Boucle (`training/loop.py`, réécrite)

1. **Modèle** : `init_from` vide = architecture `(base, N, M)` + poids CompressAI (`codecs.bmshj2018` les télécharge une fois, empreinte vérifiée), puis `to_gray` si `mode == "gris"`. Sinon chargement du checkpoint du dépôt (architecture et `in_ch` lus dans son `cfg` et son `pruned`).
2. **Optimiseurs** : Adam(`lr`) sur tous les paramètres sauf `*.quantiles` ; Adam(`aux_lr`) sur les `quantiles`. Perte auxiliaire de CompressAI : `Σ |logits(quantiles) − [−t, 0, t]|`, `t = log(2/1e-9 − 1)`.
3. **Pas** : bruit uniforme U(−0,5 ; 0,5) sur y (et z), perte RD (§ 4), `clip_grad_norm_(grad_clip)`, pas principal, puis pas auxiliaire. Avec `amp` : `autocast` fp16 et `GradScaler` sur les transformées, vraisemblances et perte en fp32.
4. **Évaluation** : arrondi autour des médianes, bpp estimé (et débit réel au dernier pas), PSNR et MS-SSIM sur les images `val` du split. **Pas 0 avant toute mise à jour** : métrique `eval` avec `"reference": "base"`, affichée en ligne horizontale dans Suivre.
5. **Fin** : purge de `_ais_tables`, contrôle d'aller-retour (§ 2, décision 2), sauvegarde. Arrêt propre, reprise, `should_stop`, `on_metrics` et codes de retour : inchangés (`conception_entrainement.md` § 2.3.1 et § 2.4).
6. Le worker journalise `torch.cuda.max_memory_allocated()` à chaque ligne d'entraînement.

**Écarts acceptés en vague 1** (à reprendre dans le compte rendu de chaque vague) :

- La validation est plafonnée à 24 images (`MAX_VAL_IMAGES`) pour garder l'évaluation courte sur processeur.
- Le contrôle de bout en bout (§ 2, décision 2 c) porte sur la première image de validation recadrée à 512 px (`ROUNDTRIP_MAX_SIDE`). Le décodage se fait avec un modèle reconstruit depuis le `state_dict`, et non avec l'instance entraînée, pour vérifier ce qui est réellement sauvegardé.
- `to_job()` écrit le λ effectif dans la colonne `lmbda` (celui de la qualité si `lmbda` est vide), et non `None`.

## 7. Checkpoints et banc

- Nom : `bmshj2018-{base}_c{in_ch}_N{N}_M{M}_q{quality}_lambda{λ:g}_ft{job_id}.pt` dans `config.CKPT_DIR` (en mode `--config` sans job : suffixe `_ft` seul). Écriture atomique inchangée.
- Clés : `state_dict`, `cfg` (`to_cfg_dict()`), `history`, `step`, `optimizer`, `aux_optimizer`, `run` (inchangé), plus `parent` = `{"kind": "compressai" | "checkpoint", "ref": nom du fichier de poids ou du checkpoint, "quality": q}` et `pruned` = `None` ou `{"N": N', "M": M', "kept": {nom de couche: [indices]}, "from": nom du checkpoint}`. Tout reste lisible avec `weights_only=True`. Le checkpoint **final** porte aussi `roundtrip` = `{"ok": True, "bpp": débit réel, "symbols": nombre de symboles}`, écrit seulement après un contrôle de bout en bout réussi ; les checkpoints périodiques ne l'ont pas. Le banc ne découvre que les checkpoints qui l'ont (`bmshj2018.is_verified`), lus en `mmap` et mis en cache par date et taille de fichier.
- `codecs/bmshj2018.py` découvre `bmshj2018-*_ft*.pt` : une série par (base, in_ch, N, M, nom du run), un niveau par λ, trié par débit croissant. Les séries gris n'apparaissent qu'en mode gris (plus de réplication sur 3 canaux pour elles). Les poids pré-entraînés restent proposés comme aujourd'hui.
- `codecs/balle2017.py` reste en lecture seule pour les anciens checkpoints.
- `ui_training.job_onnx_file` : l'export ONNX suit (g_a gelé, `in_ch` lu dans le checkpoint). Le correctif de la branche `feature-----téléchargement-en-ONNX` (fichier écrit sous `CKPT_DIR/onnx/`, servi par Gradio) est repris en vague 1.

## 8. Jobs, worker, interface

- `train.py` garde sa CLI (`--config`, `--job-id`, `--watch-stdin`, `--out`, `--device`) et ses codes de retour ; il ne lit plus que `FinetuneConfig`.
- Onglet 1 « Fine-tuner » : base, qualité, mode, préréglage, split, λ (avec la conversion affichée), pas ; « Ajouter des images » inchangé. Onglet 2 « Suivre » : courbes avec la ligne « modèle de base », historique 2017 en lecture seule.
- `ui_training.py` reste fait de fonctions pures testées et d'adaptateurs Gradio minces.

## 9. Données lunaires et splits

- `dataset_catalog.CATALOG` : Curiosity et l'analogue DFKI existent. Ajout en vague 1 de `change3-pcam` (téléchargement à la demande, rien dans le dépôt ; l'entrée du catalogue et l'interface affichent la source, la citation demandée par le CNSA et le NAOC, et l'absence de licence explicite) : un sous-ensemble fixe de fichiers 2B (gris) et 2C (couleur) du miroir CASDC, chaque fichier épinglé par URL et SHA-256, choisi pour couvrir plusieurs stations du rover. Conversion à l'import : lecture de l'étiquette PDS3 attachée (pointeur `^IMAGE`, `LINES`, `LINE_SAMPLES`, `SAMPLE_BITS`) plutôt que des tailles d'en-tête codées en dur ; superpixel 2×2 pour le gris (décision 6) ; `training.imaging.to_8bit` pour le 16 bits.
- **`change3-pcam`, sous-ensemble retenu** (96 prises, 1,12 Go, `dataset_catalog.PCAM_FILES`, import par `pcam.py`) : les « stations » sont les séquences d'observation du rover Yutu, quatre sites distincts (position du rover différente dans l'étiquette), rangés en `data/train/change3-pcam/station-NNNN/<prise>_2C.png` ou `_2B.png`.
  - station-0005 (21 déc. 2013) : 12 prises 2B, gris 1176 x 864 (aucun 2C n'existe pour cette séquence) ;
  - station-0006 (24 déc. 2013) : 28 prises 2C ; station-0007 (12 janv. 2014) : 28 prises 2C ; station-0008 (13 janv. 2014) : 28 prises 2C.
  - Règle : parmi les prises caméra gauche et droite pleine résolution (« C ») de la séquence, 28 prises réparties régulièrement sur les 112 2C ; pas de prises sous-échantillonnées « Q » ; 2C avant 2B avant 2A pour une même prise ; une station entière va dans un seul ensemble des splits (suggestion : 0008 en test).
  - Ordre de Bayer établi par corrélation avec le 2C : RGGB (R en haut à gauche), absent de l'étiquette.
  - **station-0005 exclue des splits** (relecture de fin de vague 1) : un 2B est une mosaïque linéaire brute, sans courbe tonale ; converti, il sort sombre (moyenne 29,6/255 contre 78 à 87 pour les 2C) et ne ressemble ni à la validation ni au test. Elle reste au catalogue ; une conversion 2B avec courbe tonale (échelle fixe 10 bits puis gamma) est une piste de vague 2.
  - Splits versionnés : `lunaire-gris-v1` et `lunaire-rgb-v1`, tous deux station-0006 en train, 0007 en val, 0008 en test.
- Real Chang'e Lunar Landscape Dataset : import manuel par « Ajouter des images », jamais de téléchargement automatique.
- **Splits** : `splits/<nom>.json`, versionné, sans aucune image :

```json
{"name": "lunaire-v1", "mode": "gris",
 "train": ["change3-pcam/station-01", "dfki-lunar/seq-a"],
 "val":   ["change3-pcam/station-02"],
 "test":  ["change3-pcam/station-05", "curiosity/sol-0100"]}
```

  Chemins relatifs à `data/train/`. Un dossier source n'apparaît que dans un seul ensemble ; au moins un site entier est réservé au test ; `validate_split()` le vérifie et refuse aussi un dossier absent. Kodak reste un second jeu de test.

**Split automatique** (ajouté le 2026-12-14) : `splits.auto_split()` découpe un jeu en 80 / 10 / 10 et écrit `data/splits/auto-<jeu>-<mode>-<empreinte>.json` (partagé entre interface et worker, jamais réécrit). Il répartit des sous-dossiers entiers quand le jeu en a au moins trois et aucune image à la racine, sinon des images : dans ce second cas, aucun site n'est réservé au test. La preuve de compression reste fondée sur les splits lunaires versionnés.

**Écarts acceptés en vague 1** : `validate_split()` exige en plus que les ensembles `train` et `val` ne soient pas vides, et refuse les dossiers imbriqués entre ensembles (un dossier ne peut pas être le parent ou l'enfant d'un dossier d'un autre ensemble).
- Gris : luminance BT.601 (`Image.convert("L")`, déjà utilisée par `images.load_image`). RGB : une image dont les trois canaux sont égaux est écartée avec un avertissement, jamais comptée comme couleur.

## 10. Validation (onglet 4 « Valider »)

- Codecs : JPEG, JPEG 2000 (inchangé, § 1), **BPG** (nouveau `codecs/bpg.py` : `bpgenc -q QP -m 9` sur un PNG temporaire, `bpgdec`, QP de 22 à 51 ; `available()` faux si `bpgenc` est absent du PATH, le codec n'est alors pas proposé), le modèle pré-entraîné de base, chaque modèle fine-tuné, élagué ou quantifié.
- Docker : l'étape de compilation de `bpg.Dockerfile` est ajoutée au `Dockerfile` (étape multi-étapes, seuls `bpgenc` et `bpgdec` sont copiés dans l'image finale).
- Mesures : débit réel du train binaire, taux de compression (8 ou 24 / bpp), PSNR, MS-SSIM, temps d'encodage sur 1 thread. BD-rate contre JPEG 2000 et contre le modèle de base (4 niveaux au moins, courbes monotones, sinon refus motivé comme aujourd'hui).
- Préréglage « Preuve de compression » : test lunaire du split + Kodak, tous les codecs, courbes débit/PSNR et débit/MS-SSIM, tableau de BD-rate, export CSV.
- Vue « débit minimal » : pour chaque série, le plus bas débit mesuré qui respecte `quality_floor` (métrique `psnr` ou `ms_ssim`, seuil réglable ; **défaut PSNR 28 dB sur le test lunaire**, validé, réglable dans l'interface et la config ; MS-SSIM et BD-rate restent affichés dans les courbes et les tableaux), puis le PSNR de JPEG 2000 au même débit (interpolation sur sa courbe). Repère : sur kodim01 en gris, le modèle q1 de base donne 24,9 dB, sous ce plancher ; les images lunaires, plus lisses, devraient faire mieux.

## 11. Optimisation (onglet 5)

### 11.1 Budget mémoire

Paramètres `ddr_budget_mb` (256 par défaut, sur les 512 Mo de DDR3 partagés de la PYNQ-Z2) et `bram_kib` (615). Calcul analytique du spike (exécution couche par couche, pic = entrée + sortie de la couche la plus lourde, activations FP32, M = 192) :

| Variante | Poids FP32 | Poids INT8 (conv) + GDN FP32 | Pic tuile 64 | Pic tuile 128 | Pic tuile 256 | Pic image entière |
| :- | -: | -: | -: | -: | -: | -: |
| factorisé gris N128 | 5,7 Mio | 1,6 Mio | 1,0 Mio | 4 Mio | 16 Mio | 992 Mio |
| factorisé gris N96 | 3,6 Mio | 1,0 Mio | 0,75 Mio | 3 Mio | 12 Mio | 744 Mio |
| factorisé gris N64 | 2,0 Mio | 0,54 Mio | 0,5 Mio | 2 Mio | 8 Mio | 496 Mio |
| hyperprior gris N128 | 13,6 Mio | 3,5 Mio | 1,0 Mio | 4 Mio | 16 Mio | 992 Mio |

Le RGB ne change que la première couche (+25 Kio de poids au plus). En INT8, les activations d'une tuile 64 tiennent en BRAM pour toutes les variantes (256 Kio en N128) ; l'image entière dépasse le budget DDR de 256 Mio même en N64 FP32. `optim/memory.py` et `optim/tiling.py` rapportent ces valeurs pour chaque variante, avec un drapeau de dépassement par budget, à côté de la mesure Aidge existante.

### 11.2 Élagage structuré (recette `elagage`, factorisé seulement)

- **Canaux N** : norme L1 des filtres de chaque conv (et de chaque conv transposée de g_s). Garder les N' meilleurs indices `K` d'une couche impose : sorties `K` de la conv, `β[K]` et `γ[K][:, K]` de la GDN qui suit, entrées `K` de la couche suivante. Même règle dans g_s.
- **Canaux M** : débit de chaque canal du latent mesuré sur le split `val` (bits réels par canal, avec les tables du modèle). On retire d'abord les canaux qui coûtent presque 0 bit et dont le retrait (latent mis à sa médiane) change le moins le PSNR. Le retrait touche la dernière conv de g_a, la première de g_s et les paramètres de l'entropy bottleneck du canal.
- Cibles N' ∈ {96, 64}. Chaque élagage écrit un checkpoint `pruned`, puis crée un job de récupération (préréglage `recuperation`).
- Test : un modèle élagué sans aucun canal retiré redonne exactement le modèle d'origine ; un modèle élagué se charge, s'exporte en ONNX et passe dans le banc.

### 11.3 Quantification

Recette `mixte` existante (conv INT8, GDN float, contrôle d'export bloquant à 99 %) sur les modèles fine-tunés et élagués. QAT en P2 seulement : fake-quant INT8 par canal sur les conv, GDN en float, puis retour par la PTQ Aidge et le même contrôle d'export.

## 12. GPU du homelab

Le worker (`docker-compose.prod.gpu.yml`) reste le seul processus qui réserve la RTX 2060 SUPER. Batch par défaut 8 tuiles 256×256, à confirmer par la mesure. Commande à lancer sur la VM, **worker au repos** (aucun job en cours). Le script est épinglé sur un commit relu, jamais sur une branche : un push ne peut pas changer ce qui s'exécute dans le conteneur de production.

```sh
curl -fsSL https://raw.githubusercontent.com/Aidge-in-space-hackathon/aidge-train/16f9ba352c19bf048766ad578c0776579120c6dc/scripts/spike_finetune/gpu.py \
  | docker exec -i "$(docker ps -qf label=com.docker.compose.project=aidge-train-prod -f label=com.docker.compose.service=worker)" python -
```

Le tableau produit (pas/s, images/s, pic mémoire, perte finie, pour factorisé et hyperprior, gris et RGB, batch 8 et 16, AMP ou non) fixe `batch_size`, `amp` et l'estimation mémoire du worker.

## 13. Répartition

| Vague | ml-architecte | dev-plateforme | evaluateur |
| :- | :- | :- | :- |
| 1 (P0) | `FinetuneConfig`, `adapt.py`, boucle, checkpoints, découverte par `bmshj2018.py` | onglet Fine-tuner, Suivre, splits, catalogue PCAM, Docker BPG | `codecs/bpg.py`, test JPEG 2000, preset « Preuve de compression » |
| 2 (P1) | RGB, hyperprior, échelle, élagage N et M | préréglages, tableau mémoire de l'onglet 5 | vue débit minimal |
| 3 (P2) | QAT | régénération de `main.c` LoCod | comparaison finale |

Fin de chaque vague : `testeur` (suite complète, `ruff`), `redacteur` (docstrings, `CLAUDE.md`, docs), `relecteur` (rapport de risques), PR vers `dev`.

## 14. Décisions de l'utilisateur (13 décembre 2026)

1. Plancher : PSNR 28 dB sur le test lunaire par défaut, réglable ; MS-SSIM et BD-rate affichés partout.
2. PCAM au catalogue, téléchargement à la demande, source et absence de licence explicite mentionnées ; 2C en priorité, 2A/2B convertis en gris sinon (décision 6).
3. Pas de migration SQLite (décision 1) ; contrôle de bout en bout du train binaire avant le checkpoint (décision 2) ; élagage du factorisé seulement, structure prête pour M en vague 2 (décision 3).
4. Mesure GPU : lancée par l'utilisateur sur le homelab (§ 12), résultat à reporter ici.

## 15. Jeu Viveris, splits par source, augmentation et débits (branche `feature/viveris`)

Complète les §§ 3, 6, 9 et 10 pour le jeu fourni par Viveris. Les choix suivent le contrat validé avec l'utilisateur ; tout écart se signale ici.

### 15.1 Données et installation

- **Source** : un dataset Hugging Face privé de l'équipe, épinglé sur une révision (commit) par `viveris.REVISION`. L'entrée `viveris` de `dataset_catalog.CATALOG` porte donc cette révision à la place de l'empreinte SHA-256. Le téléchargement vérifie le nombre de fichiers reçus : 9 632 en train, 1 248 en test.
- **Contenu** : tuiles RGB de 64 × 64 px nommées `<source>_NNN.png`, 404 sources en train et 52 en test. Les tuiles sont des **recadrages aléatoires** d'images plus grandes : aucune recomposition en image entière n'est possible. Entraînement et test se font donc en tuiles, avec des patchs de 64 px et la base factorisée.
- **Fuite** : deux sources du train sont identiques au pixel près à des sources du test. Elles ne sont jamais installées (`viveris.LEAKED_TRAIN_SOURCES`) : le train utile compte 402 sources et 9 584 tuiles. Le test officiel reste intact.
- **Jeton** : lu dans la seule variable d'environnement `HF_TOKEN`, passé au téléchargement, jamais écrit dans un journal, un message ou un fichier. Absent ou vide : message « jeton Hugging Face manquant », sans trace. Accès refusé ou révision introuvable : message dédié. `docker-compose.yml` transmet `HF_TOKEN` aux services `app` et `worker`, avec la valeur tirée du fichier `.env` ; `docs/deploiement.md` traite des secrets de production.
- **Installation** : le train est rangé par source dans `data/train/viveris/<source>/`, le test à plat dans `data/viveris-test/`, hors de `data/train`. Le téléchargement passe par `outputs/telechargements/` (`viveris.download_dir`), jamais sous `data/`, car `images.datasets()` y listerait le cache. Une coupure se reprend. L'installation est tout ou rien : train et test sont rangés dans un dossier de préparation, et le jeu n'apparaît qu'une fois les deux prêts. Un `data/train/viveris` présent sans son test est refusé avec un message. La progression compte les images reçues sur 10 880 ; la durée réelle est d'environ 15 minutes.

### 15.2 Splits par source

- `splits/viveris.json` : mode `tous` (valable en gris comme en RGB), `test` vide, `test_set` = `viveris-test`, `crop` = 64. Les listes `train` et `val` contiennent des dossiers `viveris/<source>`.
- `viveris.split_sources` : graine fixe (1234), 10 % des sources en validation (arrondi), ordre par empreinte SHA-256 de la graine et du nom, donc déterministe. Les 9 groupes de sources qui partagent des pixels (`viveris.LINKED_SOURCES`) restent d'un seul côté. Le fichier se régénère depuis une copie locale avec `python -m aidge_in_space.viveris COPIE`.
- `splits.auto_split("viveris", ...)` rend ce fichier tel quel. Un découpage aléatoire séparerait des sources liées et prendrait un test dans le train.
- Clés facultatives de `splits.py` : `test_set` (jeu de test hors `data/train` ; le `test` du split peut alors être vide) et `crop` (côté maximal des patchs, 0 ou absent = libre). Un `crop` supérieur à `split.crop` est refusé (`ConfigError` à l'entraînement, message au lancement). Le mode `tous` se lit dans le mode de la configuration : en RGB, les images grises restent écartées.
- Validation : `loop._pick_data` tire un échantillon réparti, avec au moins une tuile par source de validation (`spread_sample`). Le nombre d'images vaut le nombre de sources de validation, borné entre `MAX_VAL_IMAGES` (24) et `MAX_VAL_GROUPS` (64). Les premières tuiles d'une seule source ne sont plus prises.
- Banque : toutes les tuiles restent dans la banque quand elles tiennent (`build_patch_bank`, `keep_all_tiles`), même au-delà de `n_patches` (8 000 par défaut), dans la limite de `MAX_BANK_BYTES`.
- MS-SSIM exige 176 px de côté. Sur des tuiles de 64 px, la valeur est NaN, la moyenne n'en garde aucune, et les courbes comme la preuve l'indiquent sans erreur.

### 15.3 Augmentation (`training/augment.py`)

- Champ `augment` de `FinetuneConfig`, présent dans la configuration d'un job, dans un YAML et dans le checkpoint (types natifs, relisibles avec `weights_only=True`). Configuration neuve sans la clé : `default_augment()`. Job enregistré sans la clé (avant cette version) : `legacy_augment()`, miroirs horizontal et vertical à 50 %, facteur 1. Ce n'est pas le comportement d'avant à l'identique : les miroirs sont tirés exemple par exemple (et non plus par lot), et les lots sont tirés sans remise, époque par époque (une époque = la banque). La suite exacte des lots diffère donc de l'ancien code, mais pas la nature des transformations. Sur un jeu de tuiles, chaque tuile est gardée une fois dans la banque, même au-delà de `n_patches`. YAML en ligne de commande sans la clé : à la reprise d'un checkpoint existant, il garde l'augmentation de ce checkpoint (`legacy_augment()` pour un checkpoint antérieur) ; sans checkpoint, run neuf avec `default_augment()` (quarts de tour compris). Une clé `augment` explicite prime toujours. Le contrôle de reprise ne compare pas ce champ : une reprise avec une autre augmentation n'est pas refusée et s'applique aux pas suivants.
- Format : `{"factor": 1 à 100, "<technique>": {"on": bool, "p": 0 à 1, "strength": nombre}}`. Une clé inconnue, un type ou une valeur hors bornes lève `ConfigError` avec le nom du champ.
- Techniques, dans l'ordre d'application (probabilité par défaut 0,5 pour toutes ; chaque étape de couleur est écrêtée dans [0, 1]) :

| Technique | Défaut | Force (bornes) | Effet |
| :- | :- | :- | :- |
| `hflip`, `vflip` | activées | sans force | miroirs, exacts |
| `rot90` | activée | sans force | quart de tour de 90°, 180° ou 270°, exact ; sur un lot non carré, demi-tour seulement |
| `rotate` | désactivée | 15° (0 à 180) | rotation libre, coins remplis par réflexion, rapport d'aspect corrigé sur un lot non carré |
| `crop_resize` | désactivée | 0,2 (0 à 0,5) | fraction retirée, puis zoom |
| `brightness`, `contrast` | désactivées | 0,2 (0 à 1) | variation relative |
| `saturation` | désactivée | 0,2 (0 à 1) | RGB seulement |
| `hue` | désactivée | 0,05 (0 à 0,5) | rotation de teinte, RGB seulement |
| `gamma` | désactivée | 0,2 (0 à 1) | gris seulement, log2 du gamma |
| `blur` | désactivée | 1,0 (0 à 3) | flou gaussien, écart-type en px |
| `noise` | désactivée | 2,0 (0 à 25) | bruit gaussien, écart-type en niveaux 8 bits |

- Pas de recadrage aléatoire seul : sur une tuile de 64 px il ne change rien, et la banque de patchs fait déjà ce travail sur les grandes images. La technique « Recadrage et zoom » existe mais reste désactivée par défaut. Bruit et flou restent désactivés : ils déplacent le compromis débit / distorsion, et le modèle apprendrait à coder un bruit absent du test.
- Époque : `factor` fixe l'époque. Le facteur ne règle que la longueur d'une époque : elle compte `taille de la banque × factor` exemples, tirés par une permutation de la graine et de l'époque, sans remise. Exemple : 8 000 patchs et un facteur de 4 donnent 32 000 exemples par époque. La durée de l'entraînement reste fixée par le nombre de pas : un facteur plus haut donne moins d'époques pour le même nombre de pas. La taille de banque affichée vient de `augment.bank_size(n_images, n_patches, tile_split)` : `n_images` si toutes les images tiennent dans un patch, sinon `n_patches` (l'interface le déduit du crop du split, la boucle le vérifie sur les images). Le journal écrit au démarrage « Une époque = B patchs x F = E exemples ; l'entraînement reste de S pas x L = V exemples (X époque(s)), quel que soit le facteur » (`epoch_summary`) et avertit si la banque réelle diffère de celle annoncée (jeu mixte, images illisibles, plafond mémoire). Chaque ligne d'entraînement porte son numéro d'époque.
- Application : à chaque pas, sur le lot d'entraînement seulement (`loop.train`). La validation, le test et les fichiers ne sont jamais touchés. Les lots sont tirés sans remise, époque par époque (`loop.sample_batch`, `augment.batch_indices`) ; les transformations tirent un paramètre par exemple et par technique, à partir d'un générateur dérivé de (graine, pas). Une reprise rejoue les mêmes lots et les mêmes transformations. La boucle n'ajoute plus aucun retournement elle-même : les miroirs passent tous par `augment`, sans doublon.
- Interface (onglet 1, accordéon « Augmentation des données », fermé par défaut) : case, probabilité et force par technique, facteur à côté de la phrase d'époque, et bouton **Aperçu** (8 morceaux du jeu choisi, transformés comme à l'entraînement avec la graine du formulaire, `augment.preview`). Saturation, teinte et gamma sont masquées dans le mode qui ne les utilise pas.
- `duplicate_config` recopie `augment` (`legacy_augment()` pour un job enregistré sans la clé) : le formulaire reçoit ces valeurs.

### 15.4 Test et preuve (`codecs/entetes.py`, `bench.py`, `proof.py`)

- Chaque mesure donne deux débits : `bpp` (fichier complet, inchangé) et `bpp_hors_entete` (nouvelle colonne du CSV). Pour les classiques, `entetes.py` compte les octets de données : JPEG (ce qui suit chaque SOS), JPEG 2000 (ce qui suit chaque SOD), WebP (bloc VP8 ou VP8L sans son en-tête de trame), BPG (données HEVC).
- Pour les codecs appris, le flux commence par un en-tête de 9 octets (signature, version, dimensions, canaux) ; l'hyperprior ajoute 4 octets de longueur devant z. Le hors en-tête retire ces octets, le fichier complet les garde. `payload_bits` (contrat d'un codec, exemple de l'aide) porte cette taille. Le test `test_entete_bpg_vrai_fichier` (`tests/test_entetes.py`) fait un aller-retour réel avec `bpgenc`, sauté si l'exécutable manque : à valider dans l'image CI.
- Anciens CSV sans la colonne, ou campagne dont une ligne ne l'a pas : `bench.rate_column` prend `bpp` pour toute la campagne, sans jamais mélanger. La colonne « débit utilisé » l'écrit : « repli sur le fichier complet : <codecs> sans mesure hors en-tête » (`bench.rate_note`), ou « campagne sans la colonne hors en-tête » pour un ancien CSV. Les anciens CSV restent rechargeables.
- BD-rate et gains de la preuve se calculent sur le débit hors en-tête ; la colonne « débit utilisé » le nomme. Le tableau de la preuve montre côte à côte « bpp à 28 dB, hors en-tête » et « bpp à 28 dB, fichier complet ».
- Mesures de référence du spike (10 tuiles de test, à 30 dB) :
  - en-tête JPEG de 625 octets (tables standard) ou 303 octets (tables optimisées, `optimize=True`, celles de la plateforme) ;
  - en-tête JPEG 2000 de 157 octets (.j2k) ou 242 octets (.jp2) ;
  - en-tête BPG de 13 octets ;
  - tuiles compressées une à une : le débit dépasse celui de la même matière en mosaïque de 24 tuiles d'un facteur 2,6 pour JPEG, 1,5 pour JPEG 2000 et 1,2 pour BPG.
- Jeu par défaut de la preuve : `viveris-test` s'il est installé (`proof.pick_datasets`), sinon le comportement d'avant (jeu lunaire du mode, puis Kodak). Le menu « Jeux de la preuve » est à choix multiple, à côté du bouton « Preuve de compression » ; Kodak, Curiosity et les autres restent proposés.
- `proof_images` : pour `viveris-test`, la première tuile de chaque source, réparties régulièrement, soit 52 images (une par source). Les autres jeux gardent leurs premières images (`PROOF_MAX_IMAGES`, 8).
- JPEG 2000 quand aucune image de la campagne n'atteint 256 × 256 px : débits cibles hors en-tête (`J2K_SMALL_BPP` : 0,03 à 1,5 bpp en gris, 0,2 à 5 bpp en RGB). `Jpeg2000.prepare` (que `options` appelle) ajoute au débit cible celui de l'en-tête, mesuré par un premier codage, sur chaque image de moins de 256 × 256 px ; le niveau s'affiche « ≈ X bpp hors en-tête » (`Result.level_label`, valeur du niveau inchangée). Au-delà, rien ne change.
- Un split de mode `tous` convient aux deux modes : `proof.split_modes` et `pick_datasets` ne filtrent rien à tort.
- MS-SSIM sous 176 px : le BD-rate MS-SSIM est refusé avec la raison « MS-SSIM indisponible (images de moins de 176 px de côté) », sans erreur.

### 15.5 Points ouverts

- Le plancher par défaut de la preuve reste 28 dB : il n'a pas été recalé pour les tuiles de 64 px (mesures de référence à 30 dB). Toute modification se note dans le compte rendu, comme au § 14.
- `augment` n'entre pas dans `RESUME_KEYS` : une reprise avec un autre réglage n'est pas refusée (§ 15.3).
