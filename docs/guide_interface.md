# Guide de l'interface d'entraînement

Ce guide s'adresse à toute personne de l'équipe, même sans avoir jamais ouvert de terminal. L'interface suit cinq étapes, une par onglet : **1. Fine-tuner**, **2. Suivre**, **3. Tester**, **4. Valider** et **5. Optimisation Aidge**.

Le modèle n'est pas réentraîné depuis zéro : on part d'un modèle pré-entraîné **bmshj2018** (CompressAI) et on l'adapte à nos images. Le contrat détaillé est dans `docs/conception_finetuning.md`.

## Sommaire

1. [Démarrer la plateforme](#1-démarrer-la-plateforme)
2. [Ajouter des images](#2-ajouter-des-images)
3. [Lancer un fine-tuning (onglet 1. Fine-tuner)](#3-lancer-un-fine-tuning-onglet-1-fine-tuner)
4. [Suivre le fine-tuning (onglet 2. Suivre)](#4-suivre-le-fine-tuning-onglet-2-suivre)
5. [Annuler, relancer, dupliquer](#5-annuler-relancer-dupliquer)
6. [Tester et valider le modèle (onglets 3 et 4)](#6-tester-et-valider-le-modèle-onglets-3-et-4)
7. [Préparer le modèle pour la carte (onglet 5. Optimisation Aidge)](#7-préparer-le-modèle-pour-la-carte-onglet-5-optimisation-aidge)
8. [Quand quelque chose ne va pas](#8-quand-quelque-chose-ne-va-pas)
9. [Bon à savoir](#9-bon-à-savoir)

## 1. Démarrer la plateforme

La plateforme se compose de deux programmes qui tournent en même temps :

- l'**interface**, la page web que vous utilisez ;
- le **worker**, le programme qui fait réellement les calculs. L'interface ne calcule rien : elle dépose les demandes dans une file d'attente, et le worker les prend une par une.

### Sous Windows (cas courant)

1. Une seule fois sur votre ordinateur : si le dossier `.venv` n'existe pas à la racine du projet, faites un clic droit sur `scripts\setup_venv.ps1`, puis « Exécuter avec PowerShell », et attendez la fin. Si vous oubliez cette étape, le lanceur vous le rappellera.
2. Double-cliquez sur `scripts\lancer_plateforme.bat`.
3. Deux fenêtres noires s'ouvrent : « AIDGE - worker » et « AIDGE - interface ». **Laissez-les ouvertes** : les fermer arrête la plateforme.
4. Le lanceur attend que l'interface réponde (jusqu'à 2 minutes), puis ouvre le navigateur sur <http://127.0.0.1:7860>. Si vous voyez la page avec les onglets, c'est prêt.

Pour arrêter la plateforme, fermez les deux fenêtres noires. Un calcul en cours est alors sauvegardé puis interrompu ; vous pourrez le relancer plus tard (voir [section 5](#5-annuler-relancer-dupliquer)).

**Si la page ne s'ouvre pas, ou affiche autre chose que l'interface AIDGE.** Un autre programme occupe peut-être déjà le port 7860. Dans ce cas, la fenêtre « AIDGE - interface » affiche une erreur de port, et le navigateur peut ouvrir l'autre programme. Fermez cet autre programme, ou l'ancienne fenêtre de la plateforme restée ouverte, puis relancez `lancer_plateforme.bat`.

### Avec Docker

Demandez à la personne qui gère Docker, ou lancez dans un terminal, depuis la racine du projet :

```
docker compose up --build app worker
```

puis ouvrez <http://localhost:7860>. L'image Docker contient aussi le codec BPG (`bpgenc` et `bpgdec`). Ne mélangez pas les deux méthodes : l'interface lancée avec le `.bat` et le worker lancé avec Docker n'utilisent pas la même file d'attente, et les calculs resteraient en attente pour toujours.

### Se connecter

Par défaut, l'interface n'est accessible que depuis votre propre ordinateur. Elle ne demande aucun identifiant pour l'instant, même si l'équipe a ouvert la plateforme sur le réseau.

## 2. Ajouter des images

Les images servent d'exemples au modèle pour s'adapter à la compression. Plus elles ressemblent à ce que le rover verra, meilleur sera le modèle. Tout se passe dans l'onglet **1. Fine-tuner**, dans la section **Ajouter des images**, sous le menu « Jeu d'images ». Cette section est déjà ouverte tant qu'aucun jeu n'existe.

### Télécharger un jeu prêt à l'emploi

Pas d'images sous la main ? Choisissez un jeu dans « Télécharger un jeu prêt à l'emploi » puis cliquez sur **Télécharger**. Il est ensuite sélectionné dans le menu « Jeu d'images ».

| Jeu | Contenu | Images | Téléchargement | Licence |
| :- | :- | -: | -: | :- |
| `uc-merced` | vues aériennes proches d'images satellite, 256 px | 2 100 | 332 Mo | usage recherche, citer Yang et Newsam (2010) |
| `mars-curiosity` | sol martien vu par le rover Curiosity, environ 256 px | 6 737 | 61 Mo | CC BY-SA 4.0 |
| `lune-analogue-dfki` | terrain d'essai qui imite le sol lunaire (pas de vraies images de la Lune), 640 px | 3 198 | 72 Mo | CC BY 4.0 |
| `imagewoof` | chiens de 10 races, 320 px sur le petit côté | 12 954 | 328 Mo | conditions d'ImageNet : recherche non commerciale |
| `div2k-valid` | photos variées en haute définition, environ 2040 px | 100 | 449 Mo | recherche académique uniquement |
| `change3-pcam` | images réelles de la caméra du rover Yutu (Chang'e 3), gris et couleur, 96 prises | 96 | 1,12 Go | **aucune licence explicite** : source CASDC, citation demandée (voir ci-dessous) |
| `viveris` | jeu privé du challenge : tuiles couleur de 64 px, test officiel à part (**jeton requis**, voir ci-dessous) | 9 632 (+ 1 248 de test) | environ 15 min | réservée au challenge, ne pas redistribuer |

Ce qu'il faut savoir :

- **Durée** : de quelques minutes à plus selon la connexion. La barre de progression indique l'étape en cours. Un seul téléchargement se fait à la fois : les suivants attendent leur tour.
- **Déjà présent** : si le dossier du jeu contient déjà des images, rien n'est téléchargé.
- **`mars-curiosity`** : la plupart des images font moins de 256 px. Réglez la « Taille des morceaux » sur 128 pour ne pas les agrandir.
- **Vérification** : chaque archive ou fichier est comparé à une empreinte enregistrée. Si la source change son fichier, le téléchargement est refusé avec un message, et le catalogue devra être mis à jour (`aidge_in_space/dataset_catalog.py`).

### Chang'e 3 PCAM (`change3-pcam`) : source et licence

Ce jeu contient des images réelles prises par la caméra panoramique du rover Yutu, distribuées par le miroir du CASDC. Elles sont rangées par station (site d'observation) : `data/train/change3-pcam/station-NNNN/`.

- **Licence : aucune licence explicite.** La source demande seulement une citation (CAS, CNSA et centre GRAS). Le dépôt ne contient aucune image : elles sont téléchargées à la demande. Confirmez l'usage avant toute publication des résultats.
- **Niveaux** : les images couleur 8 bits (niveau 2C) sont utilisées telles quelles en couleur. Les images brutes en mosaïque de Bayer (niveaux 2B et 2A) ne servent qu'en gris : elles sont converties par superpixel 2×2, puis en luminance, à la moitié de leur définition (1176 × 864). Le nom de chaque image garde son niveau d'origine (`..._2C.png`, `..._2B.png`).
- **Real Chang'e Lunar Landscape Dataset** : il a une licence CC BY 4.0 mais un accès réservé à la recherche académique. Il ne se télécharge pas depuis l'interface : il s'importe à la main par « Déposer vos propres images ».

### Le jeu Viveris (jeton Hugging Face requis)

Le jeu Viveris est privé : il faut un **jeton Hugging Face** en lecture, donné par l'équipe. Ne le collez jamais dans un message, un fichier partagé ou un dépôt. Ajoutez-le une fois, selon votre mode de lancement :

- **Avec le lanceur Windows** (`lancer_plateforme.bat`) : dans PowerShell, tapez `setx HF_TOKEN "votre-jeton"` en remplaçant le texte par le vrai jeton. Fermez les fenêtres de la plateforme, redémarrez l'ordinateur, puis relancez le lanceur.
- **Avec Docker** : dans le fichier `.env` à la racine du projet (copie de `.env.example`), écrivez `HF_TOKEN=votre-jeton`, puis relancez `docker compose up --build app worker`.

Ensuite, dans l'onglet **1. Fine-tuner**, section **Ajouter des images**, choisissez **Challenge : jeu Viveris** dans « Télécharger un jeu prêt à l'emploi », puis cliquez sur **Télécharger**. Laissez la plateforme ouverte : la barre compte les images reçues, sur 10 880 au total. Comptez environ 15 minutes, c'est normal : il y a beaucoup de petits fichiers.

Vous obtenez :

- le jeu **viveris** dans le menu « Jeu d'images », avec les tuiles d'entraînement rangées par source ;
- le **test officiel** à part, dans `data/viveris-test/`. Il apparaît dans l'onglet 4 (Valider) sous le nom `viveris-test`, et il ne sert jamais à entraîner ;
- deux sources du train ne sont **pas** installées : elles sont identiques à des images du test. C'est voulu.

Le téléchargement est tout ou rien : rien n'est installé à moitié. S'il s'interrompt, relancez, il reprend là où il s'était arrêté. Les messages d'erreur sont expliqués dans la [section 8](#8-quand-quelque-chose-ne-va-pas).

### Déposer vos propres images

1. Donnez un nom au jeu, court, par exemple `lune-lro`. Si ce jeu existe déjà, vos images y sont ajoutées. Aucun fichier existant n'est remplacé : en cas de doublon, le nouveau fichier reçoit un suffixe `_2`.
2. Glissez vos fichiers dans « Images ou archive zip », ou cliquez pour les choisir.
3. Cliquez sur **Créer le jeu**.

Ce qu'il faut savoir :

- **Formats acceptés** : les images courantes (PNG, JPEG, TIFF, etc.) et les archives **zip** contenant des images. Les fichiers qui ne sont pas des images sont ignorés, avec un message.
- **Taille conseillée** : au moins 256 pixels de côté. Une image plus petite est gardée, mais elle sera agrandie pendant l'entraînement, et vous recevez un avertissement.
- **Images 16 bits** (fréquentes en imagerie spatiale) : elles sont converties en 8 bits en étirant leurs valeurs jusqu'à leur maximum, et un message vous le dit.
- **Limites** : l'envoi total est limité à 500 Mo par défaut. Un zip peut contenir au plus 50 000 fichiers, et sa taille une fois décompressé est limitée au double de la taille maximale d'envoi.
- **Tout ou rien** : si l'envoi échoue (archive illisible, trop gros, aucune image valide), rien n'est ajouté au jeu. Corrigez et recommencez.
- Les images illisibles sont écartées avec un message, et le reste de l'envoi est conservé.

Le menu « Jeu d'images » liste vos jeux avec leur nombre d'images. L'aperçu situé dessous affiche quelques images du jeu choisi, pour vérifier que le dépôt est correct.

## 3. Lancer un fine-tuning (onglet 1. Fine-tuner)

Faites toujours un test rapide avant un long entraînement : il vérifie que tout fonctionne.

1. Ouvrez l'onglet **1. Fine-tuner**.
2. Choisissez le **préréglage**. Il remplit les champs et crée un ou plusieurs jobs :
   - **test_rapide** : un seul modèle, 200 pas, en quelques minutes, même sur processeur. Il sert à vérifier la chaîne.
   - **echelle_debit_minimal** : cinq modèles dans une même série : trois valeurs de λ plus basses à la qualité 1, puis les qualités 2 et 3. Ce sont les cinq niveaux de débit utiles pour une courbe débit-qualité.
   - **recuperation** : reprend un modèle élagué, pendant 5 000 pas avec un pas d'apprentissage plus faible. Il faut alors choisir le modèle de départ dans le menu « Modèle fine-tuné de départ ».
   Vous pouvez ensuite modifier les champs.
3. Remplissez **Nom du run** (obligatoire) : tous les modèles d'un même run sont regroupés en une série. **Auteur** est facultatif et sert à retrouver vos fine-tunings.
4. Choisissez la **base** : `factorized` (la voie carte, celle qui ira sur la carte) ou `hyperprior` (la référence, plus lourde).
5. Choisissez la **qualité** (1 à 8) : elle fixe la taille du modèle et le λ par défaut. Plus la qualité est haute, plus le débit est élevé.
6. Choisissez le **mode** : gris (pour la voie carte) ou couleur (RGB).
7. Choisissez le **split** : il dit quelles images servent à l'entraînement, à la validation et au test (voir ci-dessous). Par défaut il est **Automatique** : choisissez simplement le **jeu d'images**.
8. Réglez le **λ** si besoin. Laissé vide, il prend la valeur de la qualité. L'interface affiche sa conversion vers l'ancienne échelle de 2017 : λ de 2017 = λ × 65 025 (par exemple, λ = 0,0018 correspond à environ 117). Les anciens λ (par exemple 2048) ne se lisent donc plus directement.
9. Réglez le **nombre de pas** si besoin, puis cliquez sur le bouton de lancement. L'interface passe toute seule dans l'onglet **2. Suivre**, sur le premier job créé.

### Les splits

Un split est un petit fichier JSON, sans aucune image. Il liste des dossiers ou des images (dans `data/train/`) pour trois usages :

- **train** : les images sur lesquelles le modèle apprend ;
- **val** : les images qui servent à mesurer les progrès pendant l'entraînement ;
- **test** : les images qui ne servent jamais à l'entraînement, pour juger le modèle à la fin.

Un dossier ou une image n'apparaît que dans un seul de ces ensembles.

**Split automatique** (choix par défaut du menu) : au lancement, le jeu choisi dans « Jeu d'images » est découpé en 80 % train, 10 % val et 10 % test (au moins une entrée pour val et pour test, il faut donc au moins 3 images). Si le jeu est rangé en au moins 3 sous-dossiers, sans image à la racine, des sous-dossiers entiers sont répartis ; sinon ce sont les images. Le résultat est écrit dans `data/splits/auto-<jeu>-<mode>-<empreinte>.json` et n'est plus modifié : si vous ajoutez des images, un nouveau split est créé. Des images tirées d'un même site se ressemblent : pour la preuve de compression, préférez les splits lunaires, qui réservent un site entier au test.

**Split viveris** (pour le jeu Viveris) : choisissez **viveris (gris ou couleur)** dans le menu Split, ou laissez **Automatique** avec le jeu `viveris` : le résultat est le même. Ce split découpe par **source** : toutes les tuiles d'une source vont du même côté, et la validation contient une tuile de chaque source de validation. Il fixe aussi la « Taille des morceaux » à 64 px, réglée automatiquement. Pour des tuiles de 64 px, toutes les tuiles restent en mémoire, même si le champ « Nombre de morceaux gardés en mémoire » indique 8 000. Le test officiel n'est pas dans le split : il est dans `data/viveris-test/`, comme les autres jeux de test.

Deux splits lunaires, écrits à la main et versionnés dans `splits/`, réservent au moins un site au test. Ils demandent le jeu `change3-pcam` :

- `lunaire-gris-v1` (gris) : station PCAM 0006 pour l'entraînement, 0007 pour la validation, 0008 pour le test (la station 0005, brute et sombre, est écartée pour l'instant) ;
- `lunaire-rgb-v1` (couleur) : station 0006 pour l'entraînement, 0007 pour la validation, 0008 pour le test (la station 0005 n'a que du gris).

Chaque split crée aussi un jeu de test pour les onglets 3 et 4, sous le nom « <nom du split> (test) ». Kodak reste un second jeu de test.

### Combien de temps ça prend ?

- Le **premier** fine-tuning télécharge les 24 images Kodak, qui servent à mesurer la qualité du modèle. Il faut une connexion internet.
- Un test rapide dure quelques minutes sur processeur. Un fine-tuning complet dure beaucoup plus, et un GPU est conseillé.
- Sans connexion et sans Kodak déjà téléchargé, la mesure de qualité se fait sur des images de votre jeu, avec un avertissement. Les chiffres sont alors moins comparables.

### Régler l'augmentation

L'augmentation fabrique des variantes des images d'entraînement (images retournées, tournées, plus ou moins lumineuses) pour que le modèle généralise mieux. Elle ne touche **jamais** les images de validation ni de test, et rien n'est écrit sur le disque.

Le réglage par défaut convient pour commencer : miroirs horizontal et vertical, quart de tour, chacun appliqué à la moitié des images. Pour le modifier, ouvrez l'accordéon **Augmentation des données** dans l'onglet 1 :

- **Facteur d'augmentation** : le nombre de fois qu'une image est vue par époque, chaque fois avec une variante différente. La phrase à côté indique le nombre d'exemples par époque et d'époques. Le nombre de pas ne change pas : un facteur plus haut donne simplement moins d'époques pour le même nombre de pas.
- **Case** : active ou non la technique.
- **Probabilité** : la part des images qui la reçoivent.
- **Intensité** : son ampleur, par exemple l'angle maximal d'une rotation libre. L'unité est écrite sous le curseur.
- **Bruit gaussien** et **Flou gaussien** : désactivés. Ils rendent les images plus difficiles à compresser sans que le test le soit, ce qui fausse la mesure du débit. N'activez-les que pour une raison précise.
- Il n'y a pas de recadrage aléatoire seul : sur des tuiles de 64 px il ne changerait rien. La case « Recadrage et zoom » existe, désactivée par défaut.
- **Aperçu** : affiche 8 morceaux du jeu choisi, transformés comme à l'entraînement avec la graine du formulaire. Avant de lancer, c'est le moyen le plus sûr de vérifier que les variantes restent crédibles.

Les réglages sont enregistrés avec le job. Un job enregistré avant cette version reçoit les miroirs horizontal et vertical à 50 %, facteur 1 : les transformations sont tirées image par image et les lots sont tirés sans remise, époque par époque, donc les images augmentées ne sont pas exactement les mêmes qu'avant (la nature des transformations ne change pas). **Dupliquer la configuration** recopie ces réglages.

## 4. Suivre le fine-tuning (onglet 2. Suivre)

L'onglet **2. Suivre** se rafraîchit tout seul toutes les 5 secondes. Il ne montre que les entraînements : les optimisations Aidge se suivent dans l'onglet 5 (voir [section 7](#7-préparer-le-modèle-pour-la-carte-onglet-5-optimisation-aidge)).

- **Le bandeau en haut** dit si un worker est actif. Si non, voir [section 8](#8-quand-quelque-chose-ne-va-pas).
- **Le tableau « Entraînements »** liste les jobs (un job = un modèle pour une valeur de λ), du plus récent au plus ancien, avec leur statut, leur progression en pourcentage et le temps restant estimé.
- **Le menu « Entraînement à examiner »** affiche en dessous un résumé des réglages et les courbes. La section **Journal** contient les 50 dernières lignes du journal.

### Les statuts

| Statut affiché | Signification |
| :- | :- |
| En attente | Le job attend que le worker soit libre. |
| En cours | Le worker l'exécute. |
| Annulation demandée | Vous avez demandé l'arrêt ; il s'arrête dans quelques secondes. |
| Terminé | Le fine-tuning est fini, le modèle est sauvegardé et a passé le contrôle final. |
| En échec | Une erreur est survenue ; son message est dans le résumé et le journal. |
| Annulé | Vous l'avez annulé. |
| Interrompu | Le worker s'est arrêté ou a disparu en cours de route. |

### Lire les courbes

Trois graphiques s'affichent :

- **Perte** : le score que l'entraînement cherche à réduire. Elle doit globalement baisser. Elle mélange la qualité et le débit (voir λ plus bas).
- **Débit (bpp)** : le nombre de **bits par pixel** nécessaires pour stocker l'image compressée. Plus il est bas, plus la compression est forte.
- **PSNR (dB)** : une mesure de la ressemblance entre l'image reconstruite et l'originale. Plus il est haut, plus l'image est fidèle (autour de 30 dB, la différence est déjà peu visible ; plus de 40 dB, elle est excellente). Le **MS-SSIM**, entre 0 et 1, est tracé sur un axe à part : plus il est haut, mieux c'est.

Une **ligne horizontale pointillée** indique le **modèle de base** : la qualité et le débit du modèle pré-entraîné de départ, mesurés avant toute mise à jour. Une courbe qui s'éloigne de cette ligne vers le bas en débit, ou vers le haut en qualité, montre que le fine-tuning apporte quelque chose.

Sur ces graphiques, deux courbes se côtoient :

- **entraînement (bruit)** : mesurée à chaque étape pendant l'apprentissage. Pour que le modèle puisse apprendre, on y ajoute volontairement un petit bruit à la place de l'arrondi réel. C'est une estimation, elle bouge beaucoup.
- **Kodak (arrondi)** : mesurée de temps en temps sur les images d'évaluation, avec le **vrai arrondi** utilisé à la compression. C'est la mesure qui compte pour juger le modèle. Elle porte un autre nom (« images d'évaluation » ou « jeu d'entraînement ») quand Kodak n'a pas pu être utilisé.

Les deux courbes ne coïncident pas exactement : c'est normal.

Les entraînements faits avant le fine-tuning (étiquetés « historique (Ballé 2017) ») restent consultables en lecture seule.

### Ce que fait λ

λ (lambda) règle le compromis entre qualité et poids de l'image compressée.

- **Grand λ** : on privilégie la qualité, l'image compressée contient plus de bits, le PSNR est plus haut.
- **Petit λ** : on privilégie la compression, l'image est plus petite mais plus dégradée.

C'est pourquoi un même run peut comporter plusieurs λ : chacun produit un modèle à un niveau de compression différent, et l'ensemble dessine une courbe débit-qualité comparable à celle de JPEG.

## 5. Annuler, relancer, dupliquer

Sélectionnez d'abord le job dans le menu « Entraînement à examiner ».

- **Télécharger le modèle** : sous les courbes, la zone « Modèle entraîné » propose le fichier `.pt` du job choisi dès que son premier point de sauvegarde existe. Pour un job en cours, c'est le dernier point de sauvegarde, pas le modèle final : attendez le statut Terminé pour le modèle complet.
- **Télécharger en ONNX** : le bouton « Convertir en ONNX et télécharger », sous le `.pt`, convertit l'encodeur du job choisi (la partie embarquée, GDN gelées, celle qu'Aidge importe) et lance le téléchargement. La conversion n'a lieu qu'au clic et prend quelques secondes ; le fichier est ensuite réutilisé tant que le checkpoint ne change pas. Entrée `image` (1 x C x H x W, valeurs entre 0 et 1, H et W libres, multiples de 16), sortie `latent` (avant arrondi). Le décodeur et le modèle d'entropie n'y sont pas : gardez le `.pt` pour décompresser.
- **Annuler** : ouvrez la section « Annuler cet entraînement », cochez « Je confirme l'annulation », puis cliquez sur **Annuler**. Un job en attente est annulé aussitôt. Un job en cours sauvegarde son avancement puis s'arrête dans les secondes qui suivent.
- **Relancer** : disponible pour un job En échec, Annulé ou Interrompu. Le job repart dans la file et **reprend à son dernier point de sauvegarde**, sans refaire ce qui est déjà fait. Si le job échoue de nouveau, lisez le message d'erreur dans le résumé. Les anciens jobs (« historique (Ballé 2017) ») ne peuvent pas être relancés : le bouton est refusé avec un message.
- **Dupliquer la configuration** : copie les réglages du job dans l'onglet 1. Fine-tuner (le nom reçoit « (copie) »), pour en lancer un nouveau en changeant une valeur. L'augmentation est recopiée aussi (pour un job enregistré avant cette version : les miroirs à 50 %). Si le jeu d'images ou le split d'origine n'existe plus, un avertissement vous demande d'en choisir un autre.

## 6. Tester et valider le modèle (onglets 3 et 4)

**Tester : une image, pour voir le résultat.** Dans l'onglet 2. Suivre, cliquez sur **Tester ce modèle** : l'onglet **3. Tester** s'ouvre sur le modèle et le niveau de cet entraînement. Vous pouvez aussi les choisir vous-même dans le menu. Choisissez une image ou importez la vôtre, puis cliquez sur **Tester**. Vous obtenez l'original, l'image reconstruite, l'erreur amplifiée quatre fois, un zoom et les mesures. Les codecs cochés dans la section repliable « Comparer à » (JPEG et JPEG 2000 par défaut) sont pris au débit le plus proche de celui du modèle. Le mode d'image est celui du modèle : il n'y a rien à régler.

**Valider : un jeu d'images, pour conclure.** Dans l'onglet **4. Valider**, cochez les modèles et les références, choisissez le jeu et le nombre d'images, puis cliquez sur **Lancer la campagne**. Vous obtenez les courbes débit-qualité et le BD-rate : un BD-rate négatif signifie que le modèle utilise moins de bits que la référence à qualité égale. Il faut au moins 4 points par courbe, donc au moins 4 niveaux de débit pour un modèle. La section « Détails de la campagne » contient la référence du BD-rate, les temps d'encodage et le CSV.

Les références disponibles sont JPEG, JPEG 2000, **BPG** et le modèle pré-entraîné de base. BPG n'est proposé que si l'exécutable `bpgenc` est installé (c'est le cas dans l'image Docker). Le codec BPG va de QP 51 à QP 22.

**Preuve de compression.** Dans l'onglet 4, le bouton **Preuve de compression** lance une campagne prête à l'emploi : le test lunaire du split, plus Kodak, avec tous les codecs. Il produit les courbes débit-PSNR et débit-MS-SSIM, un tableau de BD-rate et un export CSV. Le tableau de la preuve donne, pour chaque courbe, le plus bas débit qui respecte le **plancher de qualité** (PSNR, réglable dans les options, **28 dB** par défaut sur le test lunaire) et le taux de compression à ce débit. La vue **débit minimal** complète, avec le PSNR de JPEG 2000 au même débit, arrive en vague 2. Le MS-SSIM et le BD-rate restent affichés partout. Le plancher est une décision de l'équipe : changez-le seulement en le notant dans le compte rendu.

**Lire les deux débits.** Chaque mesure existe en deux versions. Le **fichier complet** est le poids réel du fichier produit, en-tête du format compris. Le **hors en-tête** ne compte que l'image. Sur une tuile de 64 px, l'en-tête JPEG (environ 600 octets) pèse plus que l'image elle-même : c'est pourquoi **le taux de compression, les gains et le BD-rate de la preuve se calculent hors en-tête**. Dans le tableau de la preuve, la colonne « débit utilisé » indique laquelle des deux versions a servi. Le hors en-tête retire aussi les 9 octets de notre flux : la comparaison reste équitable.

- Un BD-rate négatif veut toujours dire moins de bits à qualité égale.
- « repli sur le fichier complet : … sans mesure hors en-tête » : le tableau compare alors les fichiers complets, et il nomme les codecs dont la mesure hors en-tête manque (un seul suffit à faire le repli). Pour un ancien fichier de mesures, il dit « campagne sans la colonne hors en-tête ».
- « refusé : MS-SSIM indisponible » : normal sur des tuiles de 64 px, car le MS-SSIM demande 176 px de côté. Le PSNR reste valable.
- Le tableau de la preuve donne aussi le débit au plancher de qualité (28 dB de PSNR par défaut). Le jeu `viveris-test` est coché par défaut s'il est installé. Vous pouvez en cocher plusieurs, dans le menu « Jeux de la preuve » à côté du bouton.

**Le coût sur la carte.** La section « Coût sur la carte » de l'onglet 4. Valider donne le calcul et la mémoire de l'encodeur, couche par couche. Elle vérifie aussi que PyTorch, ONNX Runtime et Aidge donnent les mêmes latents.

Un modèle terminé apparaît tout seul dans les menus. Sinon, ouvrez la section « Aide » en bas de page et cliquez sur **Recharger les codecs**.

Le banc d'essai est décrit dans le [README](../README.md#banc-dessai-de-compression).

## 7. Préparer le modèle pour la carte (onglet 5. Optimisation Aidge)

Sur la carte, la mémoire et le calcul sont comptés. Un modèle entraîné utilise des nombres à virgule, coûteux et volumineux. Cet onglet demande à l'outil **Aidge** de le préparer : il remplace ces nombres par de petits entiers là où c'est possible (on dit « quantifier »), vérifie ce que cela coûte en qualité, et produit le code à mettre sur la carte.

L'onglet se lit de haut en bas, en quatre étapes numérotées. À gauche, **1. Modèle** et **2. Action sur la branche** ; à droite, l'arbre de vos modèles, la carte de la branche choisie et le budget mémoire. En dessous, **3. Suivre les optimisations**, puis **4. Comparer les variantes** et le téléchargement du code. Le vocabulaire (quantifier, calibration, BRAM, BD-rate…) est expliqué dans la section repliée **Aide** en bas de l'onglet. Le bandeau en haut dit si le worker tourne, et prévient si Aidge manque sur la machine de l'interface.

### Choisir un modèle et lire l'arbre

- Dans **1. Modèle**, choisissez un modèle **fine-tuné** (celui que vous avez entraîné dans **1. Fine-tuner**). Les modèles élagués sont dans la même liste, et les anciens modèles Ballé 2017 sont en fin de liste.
- L'**arbre des branches** montre ce qui découle de ce modèle. Chaque type a une forme et un texte, pas seulement une couleur :
  - **PRÉ-ENTRAÎNÉ** (pastille grise) : le modèle de départ, celui de CompressAI ;
  - **FP32** (cercle bleu) : votre modèle fine-tuné, sans quantification ;
  - **ÉLAGUÉ** (carré orange) : une version plus petite de votre modèle, en attente ou après sa récupération ;
  - **QUANTIFIÉ** (losange vert) : une variante quantifiée, qui se teste dans **3. Tester** et **4. Valider**.
- Un petit badge **BRAM** indique si la variante tient dans la mémoire rapide du FPGA. Attention : à la tuile 64, il vaut **« non »** pour les variantes testées, y compris en N=64. C'est normal : la quantification réduit les poids, mais pas les valeurs intermédiaires du calcul, qui restent sur 4 octets.
- Le menu **Branche sélectionnée** affiche le même arbre sous forme de liste. Choisir une branche change la carte et le budget.

### Lire la carte et les jauges

La **carte de la branche** compare la branche choisie à son parent. Deux jauges disent si elle tient sur la carte :

- **DDR** : la place du modèle dans la mémoire de la carte, à savoir ses poids plus le pic. La carte PYNQ-Z2 a 512 Mo de DDR partagée ; le budget par défaut est **256 Mo**, réglable dans les **Réglages avancés**.
- **BRAM** : la mémoire rapide intégrée au FPGA, **615 Kio** sur notre carte. Elle mesure le pic des calculs intermédiaires.

Au-delà de 100 %, cela ne tient pas. Le tableau **Analyse et budget mémoire** détaille les mêmes chiffres pour plusieurs tailles de tuile.

### Les actions

Dans **2. Action sur la branche**, choisissez ce que vous voulez faire de la branche sélectionnée. Seuls les réglages de l'action choisie s'affichent.

| Action | Ce qu'elle fait | Résultat attendu |
| :- | :- | :- |
| **Quantifier** | Calcule une variante, avec les recettes cochées | Une variante dans l'arbre, à tester dans **3. Tester** et **4. Valider** |
| **Élaguer** | Retire des canaux du modèle (96 ou 64 canaux cachés) puis lance son entraînement de récupération | Un modèle élagué dans l'arbre, et un job dans **2. Suivre** |
| **Exporter le paquet** | Écrit le fichier `paquet.zip` pour la carte | Le paquet à déposer dans le dépôt **aidge-board** |

Les recettes proposées pour **Quantifier** :

| Recette | Ce qu'elle fait | Résultat attendu |
| :- | :- | :- |
| **mixte** (conseillée, seule cochée par défaut) | Quantifie les convolutions en entiers 8 bits, et garde en nombres à virgule la partie de normalisation (la GDN) | Beaucoup moins de mémoire pour un coût de qualité faible |
| **mixte INT4 simulé** | Même principe, avec des poids sur 4 bits, simulés | Mesure la qualité avec des entiers 4 bits. Le matériel 4 bits reste à valider |
| **fp32** | Ne quantifie rien | Sert de point de comparaison : elle est **toujours calculée**, même décochée |

### Pas à pas

1. **Modèle** : choisissez le modèle fine-tuné dans le menu. Son arbre et sa carte s'affichent à droite.
2. **Action** : choisissez l'action, puis, pour **Quantifier**, gardez **mixte**. Choisissez les **images de calibration** : Aidge s'en sert pour régler les entiers, prenez des images proches de ce que verra le rover. Gardez la **taille de tuile** de 64 (conseillée) : l'image est découpée en carrés de cette taille, traités un par un, et c'est ce qui limite la mémoire. Les **Réglages avancés** (écrêtage, quantification par canal, mémoire disponible sur la carte, nombre de tuiles de calibration et d'images d'évaluation, génération et vérification du code, série indicative) ont des valeurs par défaut qui conviennent à un premier essai.
3. **Lancer** : un seul bouton pour toutes les actions. Au-dessus, une **estimation instantanée** dit, avant de lancer, le poids et le pic mémoire de chaque recette face aux budgets. Le bouton **Analyser**, à côté, vérifie en quelques secondes les opérateurs avec Aidge, sans rien lancer ni enregistrer. Donnez un **nom à la série** (il regroupe les λ en une courbe dans Tester, Valider et le BD-rate). Une quantification part dans la file, comme un entraînement : comptez plusieurs minutes, davantage avec la compilation et les 24 images d'évaluation. Le premier job est sélectionné tout de suite dans **3. Suivre les optimisations**.

Une fois le job terminé, la variante apparaît dans les onglets **3. Tester** et **4. Valider**, sous un nom qui commence par « Aidge ». Dans ces onglets, elle s'exécute toujours avec Aidge, quel que soit le moteur choisi : c'est plus lent, et c'est voulu.

### Élaguer, puis attendre la récupération

Élaguer réduit le nombre de canaux cachés du modèle, de 128 à **96** ou **64**, pour le rendre plus léger. Sans correction, la qualité chute de 13 à 16 dB : il faut donc le réentraîner.

1. Dans **2. Action**, choisissez **Élaguer**, puis la cible (96 ou 64), et cliquez sur **Lancer**.
2. Le modèle élagué apparaît dans l'arbre, en carré orange.
3. Le **job de récupération** part dans la file de l'onglet **2. Suivre**, pas dans l'onglet 5 : c'est un entraînement. Attendez qu'il soit terminé.
4. Quand la récupération est terminée, vous pouvez quantifier ce nouveau modèle, puis exporter son paquet.

Ne quantifiez pas un modèle élagué avant la fin de sa récupération : la qualité serait mauvaise.

Une fois le job terminé, la variante apparaît dans les onglets **3. Tester** et **4. Valider**, sous un nom qui commence par « Aidge ». Dans ces onglets, elle s'exécute toujours avec Aidge, quel que soit le moteur choisi : c'est plus lent, et c'est voulu.

### Suivre une optimisation (étape 3)

La carte **3. Suivre les optimisations**, sous le formulaire, se rafraîchit toute seule toutes les 5 secondes. Elle ne liste que les optimisations : les entraînements, dont la récupération d'un modèle élagué, restent dans **2. Suivre**. Comme pour un entraînement, vous pouvez fermer la page : l'optimisation continue dans le worker.

- **Le tableau** liste les optimisations, de la plus récente à la plus ancienne : statut, auteur, λ, tuile, recettes, progression, étape en cours (par exemple « mixte : export »), dates de création et de fin. Les statuts sont ceux des entraînements ([section 4](#les-statuts)).
- **Le menu « Optimisation à examiner »** affiche le résumé du job choisi : réglages, étape en cours, et le verdict de chaque recette une fois le job terminé, puis le tableau de ses variantes. Si le job a produit du code, celui-ci est présélectionné dans **Télécharger le code**, plus bas. La section **Journal** contient les 50 dernières lignes du journal.
- **Annuler** : ouvrez la section « Annuler cette optimisation », cochez « Je confirme l'annulation », puis cliquez sur **Annuler**. Un job en attente est annulé aussitôt ; un job en cours s'arrête à la fin de l'étape en cours, ce qui peut prendre quelques minutes pendant une compilation.
- **Relancer** : disponible pour une optimisation En échec, Annulée ou Interrompue. Contrairement à un entraînement, elle **recommence depuis le début**.

### Lire les résultats (étape 4)

La carte **4. Comparer les variantes** reprend toutes les optimisations terminées, y compris celles lancées en ligne de commande (origine « ligne de commande »). Le tableau donne une ligne par variante :

| Colonne | Signification |
| :- | :- |
| **verdict** | ✅ **utilisable** ; ⚠️ **SANS EFFET** (rien n'a été quantifié : ce n'est plus proposé dans l'interface) ; ❌ **ÉCHEC**, avec la raison |
| **mémoire de travail / BRAM (%)** | Mémoire nécessaire aux calculs, comparée à la mémoire rapide du FPGA (la BRAM, 615 Kio sur notre carte). Au-delà de 100 %, cela ne tient pas |
| **poids dans le FPGA / BRAM (%)** | Place des poids qui restent dans le FPGA, la GDN étant calculée par le processeur |
| **Δ débit (%)** | Écart de débit face à fp32 (« référence » sur la ligne fp32). +3 % : le fichier compressé est 3 % plus gros |
| **Δ PSNR (dB)** | Écart de qualité face à fp32. -0,05 dB : une perte très faible |
| **export C++** | « vérifié : 100 % identique à Aidge » : le code a été compilé et exécuté, et donne les mêmes résultats qu'Aidge. **En dessous de 99 %, il est marqué « faux » et la variante passe en ÉCHEC** : ce code ne doit pas partir sur la carte. « produit, non vérifié » : pas de compilateur sur la machine |
| **fichier LoCod** | État du fichier C pour la chaîne FPGA (recette mixte seulement) |

**BD-rate** : l'écart de débit à qualité égale sur toute la courbe, face à fp32. Il faut au moins 4 modèles de λ différents sous le même nom de série, et des courbes régulières, sinon la colonne **raison** dit ce qui manque. La mention **indicative** rappelle que les modèles n'ont pas eu le même entraînement. La section repliée **Détails** donne les écarts point par point et le tableau complet, avec les colonnes techniques (symboles identiques à Aidge et, pour information, à PyTorch, taille du binaire, poids).

### Récupérer le code

Une seule zone, **Télécharger le code**, sous les résultats : son menu regroupe le code de toutes les optimisations, jobs comme ligne de commande, du plus récent au plus ancien. Choisir une optimisation à l'étape 4 y présélectionne son code. On y trouve :

- **export C++ (zip)** : le code d'Aidge, à compiler pour le processeur de la carte ;
- **fichier C pour LoCod** : un seul fichier `main.c`, pour la chaîne FPGA. Les convolutions y sont des accélérateurs, et la GDN reste sur le processeur.
- **paquet (`paquet.zip`)** : ce qu'il faut pour la carte, à déposer dans le dépôt **aidge-board**. Il contient l'encodeur en FP32, les poids quantifiés (codes entiers et leurs échelles), un fichier `manifest.json` et, si elles existent, les versions C++ et LoCod. Il est produit par l'action **Exporter le paquet** de l'étape 2, sur une branche déjà calculée. La recette est choisie automatiquement : mixte INT4 si elle a réussi, sinon mixte, sinon fp32.

Pour tester une variante avant d'exporter, ouvrez **3. Tester** (mesure sur vos images) puis **4. Valider** (comparaison à l'original). La variante y apparaît sous un nom qui commence par « Aidge ».

Sans compilateur sur la machine, le code est quand même produit, mais non vérifié : la colonne **export C++** indique « produit, non vérifié (pas de g++) ».

## 8. Quand quelque chose ne va pas

| Situation | Que faire |
| :- | :- |
| Le bandeau dit « Aucun worker actif : les entraînements restent en attente » (ou « les optimisations Aidge », dans l'onglet 5) | Le worker ne tourne pas. Double-cliquez sur `scripts\lancer_plateforme.bat` (ou lancez `docker compose up worker`). Les jobs en attente démarreront alors seuls. |
| Un job reste « En attente » alors que le bandeau dit « Worker actif » | Un autre job est probablement en cours : le worker les traite un par un. Patientez. |
| Un job est « Interrompu » | Le worker s'est arrêté (fenêtre fermée, ordinateur éteint, mise à jour). Remettez la plateforme en route, sélectionnez le job, cliquez sur **Relancer**. |
| Après un redémarrage, un job reste « En cours » sans avancer | Le worker précédent s'est arrêté brutalement. Le nouveau worker s'en aperçoit au bout d'environ une minute et passe le job en « Interrompu ». Attendez cette minute, puis cliquez sur **Relancer**. |
| Un job est « En échec » | Lisez le message d'erreur dans le résumé et la fin du journal. Cause fréquente : pas d'internet au premier lancement (Kodak), split ou jeu d'images vide ou supprimé, mémoire insuffisante (diminuez le nombre de morceaux gardés en mémoire). Corrigez, puis **Relancer** ou **Dupliquer la configuration**. Un échec du contrôle final (aller-retour de l'image) signale un checkpoint non fiable : ne l'utilisez pas et transmettez le numéro du job à l'équipe. |
| Un job porte « historique (Ballé 2017) » et **Relancer** est refusé | C'est un ancien entraînement, en lecture seule. Lancez un nouveau fine-tuning. |
| Le navigateur n'affiche pas l'interface AIDGE | Voir [section 1](#1-démarrer-la-plateforme) : le port 7860 est occupé par un autre programme. |
| Un message d'erreur s'affiche dans une fenêtre | Il explique en français ce qui manque (nom du run vide, split absent, jeu d'images absent, etc.). |
| BPG n'apparaît pas dans les comparaisons | L'exécutable `bpgenc` n'est pas installé sur la machine. Avec Docker, l'image le contient. |
| Une variante affiche SANS EFFET | Une ancienne tentative `int8`, encore lisible : elle n'a rien changé, car Aidge ne sait pas quantifier la GDN. Utilisez **mixte** ou **mixte INT4 simulé**. |
| Une variante affiche ÉCHEC | Lisez la raison dans la colonne **verdict** ou au-dessus du tableau. Si le code généré diffère d'Aidge (« faux »), ne l'utilisez pas et transmettez le numéro du job à l'équipe. |
| Le message « jeton Hugging Face manquant » s'affiche au téléchargement de Viveris | Le jeton n'est pas défini pour la plateforme. Suivez « Le jeu Viveris » dans la section 2, puis relancez la plateforme. |
| Le message « Accès refusé au jeu Viveris » | Le jeton est invalide, ou son compte n'a pas le droit de lire le jeu. Demandez à l'équipe un jeton valide. |
| « Échec du téléchargement du jeu Viveris » ou « Jeu Viveris incomplet » | Vérifiez la connexion et la place disque, puis relancez : le téléchargement reprend où il s'était arrêté. |
| « existe déjà sans son jeu de test » | Un essai précédent a laissé le dossier `data/train/viveris`. Supprimez-le ou renommez-le, puis relancez le téléchargement. |
| « limite les patchs à 64 px » ou « impose des morceaux de 64 px au plus » | Le split viveris n'accepte que des tuiles de 64 px. Réglez « Taille des morceaux » à 64, ou laissez le split Automatique avec le jeu `viveris`, qui le fait seul. |
| Le bandeau de l'onglet 5 dit « Aidge n'est pas installé », ou **Analyser** le répète | L'environnement de l'interface n'a pas Aidge : installez `requirements.txt` (`scripts\setup_venv.ps1`) ou utilisez l'image Docker. Un job lancé échoue de même si le worker n'a pas Aidge : son résumé le dit, corrigez puis **Relancer**. |

Si le problème persiste, notez le numéro du job et le message d'erreur et transmettez-les à l'équipe.

## 9. Bon à savoir

- **Un calcul en cours ralentit l'ordinateur** et fausse les temps de calcul mesurés dans le banc d'essai. Ne lancez pas de campagne de mesure de temps pendant un fine-tuning : l'interface vous le rappelle dans le bandeau.
- **Un GPU est conseillé** pour les fine-tunings complets. Le PC de l'équipe a une carte NVIDIA, mais l'installation par défaut utilise le processeur seul ; voir le [README](../README.md) pour installer la version GPU de PyTorch.
- **Où sont les fichiers ?** Les modèles fine-tunés sont dans `outputs/checkpoints/`, sous un nom du type `bmshj2018-factorized_c1_N128_M192_q1_lambda0.0018_ft12.pt` (le numéro est celui du job). Les fichiers ONNX sont dans `outputs/checkpoints/onnx/`. Les journaux et la file d'attente sont dans `outputs/runs/`. Les variantes Aidge et leur code sont dans `outputs/optim/`. Ces dossiers ne sont pas versionnés.
- **Ne supprimez pas** `outputs/runs/runs.sqlite` : c'est la mémoire de la file d'attente.
- Les jeux d'images sont dans `data/train/`, un sous-dossier par jeu. Le test officiel Viveris est dans `data/viveris-test/`. Les splits versionnés sont dans `splits/` à la racine du dépôt, les splits automatiques dans `data/splits/`.
- **Piloter la plateforme depuis un agent IA** (Claude Code, Claude Desktop) : tester un modèle, lancer un entraînement, une campagne ou une optimisation Aidge se font aussi par MCP. Le serveur MCP est lancé avec l'interface, sans rien à définir ; branchez l'agent sur `http://127.0.0.1:7860/gradio_api/mcp/`. Sur une interface joignable du réseau, le MCP n'a pas d'authentification : voir le garde-fou dans la section « Accès MCP pour les agents » du [README](../README.md#accès-mcp-pour-les-agents). L'assistant 💬 de l'interface peut aussi le faire : demandez-lui par exemple « Où en sont les entraînements ? ».
