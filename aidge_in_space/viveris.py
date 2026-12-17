"""! @brief Jeu Viveris (dataset privé Hugging Face) : sources, split par source et installation.

Le jeu contient des tuiles RGB de 64 x 64 px nommées source_NNN.png. L'entraînement et la validation
sont séparés par source (jamais par tuile), le test officiel reste intact et rangé hors de data/train.
Le jeton d'accès vient de la seule variable d'environnement @c HF_TOKEN et n'apparaît dans aucun message.

Régénérer splits/viveris.json depuis une copie locale du dataset : python -m aidge_in_space.viveris COPIE
Module sans torch.
"""
import argparse
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

from . import config

## Identifiant du dataset sur Hugging Face.
REPO_ID = "Jihlrook/aidge-in-space-viveris"
## Révision épinglée du dataset (commit).
REVISION = "13839b0dda3f7e64669aa25e4bdfe28e758125ad"
## Nom du jeu d'entraînement (dossier de data/train) et du split.
TRAIN_SET = "viveris"
## Nom du jeu de test officiel (dossier de data, hors data/train).
TEST_SET = "viveris-test"
## Côté des tuiles, en pixels : taille maximale des morceaux d'entraînement.
TILE_SIZE = 64
## Nombre de fichiers attendus dans train/ (sources en fuite comprises) à la révision épinglée.
N_TRAIN_FILES = 9632
## Nombre de fichiers attendus dans test/.
N_TEST_FILES = 1248
## Sources du train identiques au pixel près à des sources de test : jamais installées.
LEAKED_TRAIN_SOURCES = frozenset({
    "behemoth-black-hole-found-in-an-unlikely-place_26209716511_o",
    "hubble-checks-out-a-home-for-old-stars_23521659649_o",
})
## Groupes de sources du train qui partagent des pixels : toujours du même côté train ou validation.
LINKED_SOURCES = (
    ("GSFC_20171208_Archive_e000282", "hubble-friday---heavy-metal-stars_26829267114_o"),
    ("GSFC_20171208_Archive_e000394", "hubble-sees-a-legion-of-galaxies_25608651281_o"),
    ("GSFC_20171208_Archive_e000438", "hubble-views-a-galactic-mega-merger_24314964401_o"),
    ("GSFC_20171208_Archive_e000539", "hubble-sees-elegant-spiral-hiding-a-hungry-monster_22037110968_o"),
    ("GSFC_20171208_Archive_e000609", "hubble-observes-galaxies-evolution-in-slow-motion_21332929580_o"),
    ("GSFC_20171208_Archive_e000635", "hubble-sees-a-youthful-cluster_20330747093_o"),
    ("GSFC_20171208_Archive_e000637", "hubble-sees-the-wings-of-a-butterfly-the-twin-jet-nebula_20283986193_o"),
    ("GSFC_20171208_Archive_e000717", "hubble-peers-into-the-most-crowded-place-in-the-milky-way_18051161100_o"),
    ("PIA17839", "PIA17842"),
)
## Graine de la répartition train / validation.
SPLIT_SEED = 1234
## Part des sources réservée à la validation.
VAL_FRACTION = 0.1
## Message affiché quand le jeton manque.
NO_TOKEN = ("jeton Hugging Face manquant : le jeu Viveris est privé. Définissez la variable d'environnement "
            "HF_TOKEN (jeton en lecture d'un compte autorisé), puis relancez l'interface.")
## Intervalle de suivi du téléchargement, en secondes.
POLL_S = 1.0


def source_of(name) -> str:
    """! @brief Source d'une tuile : son nom de fichier sans le numéro final.

    @param name  Nom ou chemin d'une tuile @c \\<source\\>_\\<NNN\\>.png.
    @return Nom de la source.
    """
    return Path(name).stem.rsplit("_", 1)[0]


def split_sources(sources) -> tuple:
    """! @brief Répartit les sources entre entraînement et validation, de façon déterministe.

    Les sources de LEAKED_TRAIN_SOURCES sont écartées. Les groupes de LINKED_SOURCES sont indivisibles. Les
    groupes sont ordonnés par l'empreinte SHA-256 de la graine et du nom, puis versés dans la validation tant
    qu'elle n'a pas atteint VAL_FRACTION des sources.
    @param sources  Noms de sources (doublons admis).
    @return Couple (train, val) de listes triées.
    """
    names = set(sources) - LEAKED_TRAIN_SOURCES
    groups, seen = [], set()
    for linked in LINKED_SOURCES:
        group = sorted(names.intersection(linked))
        if group:
            groups.append(group)
            seen.update(group)
    groups += [[n] for n in names - seen]
    groups.sort(key=lambda g: hashlib.sha256(f"{SPLIT_SEED}:{min(g)}".encode("utf-8")).hexdigest())
    target = round(VAL_FRACTION * len(names))
    val = []
    for group in groups:
        if len(val) + len(group) <= target:
            val += group
    return sorted(names - set(val)), sorted(val)


def write_split(path, sources) -> Path:
    """! @brief Écrit le split par source du jeu Viveris (format de aidge_in_space.splits).

    @param path     Fichier JSON à écrire.
    @param sources  Sources du train du dataset.
    @return Chemin écrit.
    """
    train, val = split_sources(sources)
    data = {"name": TRAIN_SET, "mode": "tous", "train": [f"{TRAIN_SET}/{s}" for s in train],
            "val": [f"{TRAIN_SET}/{s}" for s in val], "test": [], "test_set": TEST_SET, "crop": TILE_SIZE}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return path


def download_dir() -> Path:
    """! @brief Dossier de téléchargement, hors de data/ ; conservé après une coupure pour reprendre.

    @return Chemin sous config.OUT_DIR (lu à l'appel), propre à la révision.
    """
    return Path(config.OUT_DIR) / "telechargements" / f"{TRAIN_SET}-{REVISION[:8]}"


def _error_message(e) -> str:
    """! @brief Message clair d'un échec de snapshot_download, sans le texte de l'exception.

    @param e  Exception levée.
    @return Message en français.
    """
    kind = type(e).__name__
    status = getattr(getattr(e, "response", None), "status_code", None)
    if kind == "RevisionNotFoundError":
        return "Jeu Viveris : la révision épinglée est introuvable sur Hugging Face."
    if kind in ("GatedRepoError", "RepositoryNotFoundError") or status in (401, 403):
        return ("Accès refusé au jeu Viveris : vérifiez que le jeton HF_TOKEN est valide et que son compte a "
                "le droit de lire le dataset.")
    return (f"Échec du téléchargement du jeu Viveris ({kind}) : vérifiez la connexion et la place disque, puis "
            "relancez, le téléchargement reprendra où il s'est arrêté.")


def _count(folder) -> int:
    """! @brief Nombre de fichiers PNG d'un dossier (0 s'il est absent)."""
    return sum(1 for _ in Path(folder).glob("*.png"))


def download(entry, token, report) -> Path:
    """! @brief Télécharge le dataset à sa révision épinglée, avec suivi du nombre d'images reçues.

    @param entry   CatalogEntry du jeu (@c repo_id et @c revision).
    @param token   Jeton Hugging Face.
    @param report  Fonction (fraction, description) de suivi, appelée depuis le fil appelant.
    @return Dossier de téléchargement, complet.
    @throws ValueError si le téléchargement échoue ou reste incomplet.
    """
    from huggingface_hub import snapshot_download    # import tardif : inutile ailleurs, simulable en test
    target = download_dir()
    failure = []

    def run():
        """! @brief Téléchargement, dans un fil à part."""
        try:
            snapshot_download(repo_id=entry.repo_id, repo_type="dataset", revision=entry.revision,
                              local_dir=str(target), token=token, allow_patterns=["train/*.png", "test/*.png"])
        except Exception as e:
            failure.append(e)

    worker = threading.Thread(target=run, daemon=True, name="viveris-download")
    worker.start()
    total = N_TRAIN_FILES + N_TEST_FILES
    while worker.is_alive():
        worker.join(POLL_S)
        n = _count(target / "train") + _count(target / "test")
        report(0.9 * min(n / total, 1.0), f"Téléchargement de {entry.key} : {n} images sur {total}")
    if failure:
        raise ValueError(_error_message(failure[0])) from None
    # snapshot_download peut rendre un dossier partiel sans erreur (hors ligne)
    if _count(target / "train") != N_TRAIN_FILES or _count(target / "test") != N_TEST_FILES:
        raise ValueError("Jeu Viveris incomplet après le téléchargement : relancez, il reprendra où il s'est arrêté.")
    return target


def install(entry, stage, root, report) -> list:
    """! @brief Installe le jeu : train rangé par source sous @p root, test à plat à côté de data/train.

    Le test est mis en place en premier et le train en dernier : le jeu n'est « installé » que si les deux le sont.
    @param entry   CatalogEntry du jeu.
    @param stage   Dossier de préparation (vide, supprimé par l'appelant), sur le même disque que @p root.
    @param root    Dossier des jeux (data/train).
    @param report  Fonction (fraction, description) de suivi.
    @return Messages à afficher.
    @throws ValueError sans jeton, si l'accès est refusé, si le téléchargement échoue ou est incomplet, ou si
            data/train/viveris existe sans son jeu de test.
    """
    dest, test_dir = Path(root) / entry.key, Path(root).parent / TEST_SET
    if dest.is_dir() and any(dest.iterdir()):
        raise ValueError(f"Le dossier « {dest} » existe déjà sans son jeu de test : supprimez-le ou renommez-le, "
                         "puis relancez.")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise ValueError(NO_TOKEN)
    source = download(entry, token, report)
    files = [(part, f) for part in ("train", "test") for f in sorted((source / part).glob("*.png"))]
    made = set()
    for i, (part, f) in enumerate(files):
        if part == "train":
            name = source_of(f.name)
            if name in LEAKED_TRAIN_SOURCES:
                continue
            folder = stage / part / name
        else:
            folder = stage / part
        if folder not in made:
            folder.mkdir(parents=True, exist_ok=True)
            made.add(folder)
        shutil.copyfile(f, folder / f.name)
        if i % 500 == 0:
            report(0.9 + 0.1 * i / len(files), "Rangement des images par source")
    shutil.rmtree(test_dir, ignore_errors=True)    # reste d'une installation interrompue
    os.replace(stage / "test", test_dir)
    if dest.is_dir():
        dest.rmdir()
    os.replace(stage / "train", dest)
    shutil.rmtree(source, ignore_errors=True)
    return [f"{len(LEAKED_TRAIN_SOURCES)} sources du train, identiques à des sources de test, ne sont pas "
            "installées.",
            f"Test officiel rangé à part, dans data/{TEST_SET} : choisissez le split « {TRAIN_SET} »."]


def main(argv=None):
    """! @brief Régénère splits/viveris.json depuis une copie locale du dataset.

    @param argv  Arguments de la ligne de commande ; None : sys.argv.
    """
    parser = argparse.ArgumentParser(description="Écrit le split par source du jeu Viveris.")
    parser.add_argument("copie", help="copie locale du dataset (dossier contenant train/)")
    parser.add_argument("--out", default=None, help="fichier JSON (défaut : splits/viveris.json)")
    args = parser.parse_args(argv)
    sources = {source_of(f.name) for f in (Path(args.copie) / "train").glob("*.png")}
    if not sources:
        parser.error("aucune image dans le sous-dossier train/")
    print(write_split(args.out or Path(config.ROOT) / "splits" / f"{TRAIN_SET}.json", sources))


if __name__ == "__main__":
    main()
