"""! @brief Jeu Viveris : split par source, installation (snapshot_download simulé, sans réseau) et formulaire."""
import io
import json
import types
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest
from PIL import Image

from aidge_in_space import config, splits, ui_training as ui, viveris
from aidge_in_space.dataset_catalog import CATALOG
from aidge_in_space.jobs import JobStore
from aidge_in_space.training.config import ConfigError

## Faux jeton : il ne doit apparaître dans aucun message.
TOKEN = "jeton-factice-de-test"
## Sources du faux dataset : deux en fuite, deux liées, et d'autres.
TRAIN_SOURCES = (sorted(viveris.LEAKED_TRAIN_SOURCES) + list(viveris.LINKED_SOURCES[-1])
                 + [f"source-{i:02d}" for i in range(16)])
## Sources de test du faux dataset.
TEST_SOURCES = ("essai-a", "essai-b")


def tile() -> bytes:
    """! @brief Octets d'une tuile RGB aléatoire 64 x 64."""
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """! @brief Dossiers temporaires, faux dataset et snapshot_download simulé ; rend la liste des appels."""
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "data" / "train")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(viveris, "N_TRAIN_FILES", 2 * len(TRAIN_SOURCES))
    monkeypatch.setattr(viveris, "N_TEST_FILES", 2 * len(TEST_SOURCES))
    monkeypatch.setattr(viveris, "POLL_S", 0.01)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    calls, data = [], tile()

    def fake(**kw):
        """! @brief Écrit le faux dataset dans local_dir."""
        calls.append(kw)
        for part, names in (("train", TRAIN_SOURCES), ("test", TEST_SOURCES)):
            folder = Path(kw["local_dir"]) / part
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                for i in range(2):
                    (folder / f"{name}_{i:03d}.png").write_bytes(data)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return calls


def test_installation(env):
    steps = []
    dest, msgs, installed = ui.install_catalog_dataset("viveris", progress=lambda f, d: steps.append(f))
    test_dir = config.TRAIN_DIR.parent / "viveris-test"
    assert installed and dest == config.TRAIN_DIR / "viveris" and msgs and steps
    assert sorted(p.name for p in dest.iterdir()) == sorted(set(TRAIN_SOURCES) - viveris.LEAKED_TRAIN_SOURCES)
    assert all(viveris.source_of(p.name) == p.parent.name for p in dest.glob("*/*.png"))
    assert len(list(test_dir.glob("*.png"))) == 4 and not any(p.is_dir() for p in test_dir.iterdir())
    assert env[0]["revision"] == viveris.REVISION and env[0]["repo_type"] == "dataset" and env[0]["token"] == TOKEN
    assert data_free(env[0]["local_dir"]) and not Path(env[0]["local_dir"]).exists()
    assert [p.name for p in config.TRAIN_DIR.iterdir()] == ["viveris"]
    assert ui.install_catalog_dataset("viveris")[2] is False and len(env) == 1


def data_free(path) -> bool:
    """! @brief Vrai si le chemin n'est pas sous data/."""
    return config.TRAIN_DIR.parent not in Path(path).parents


@pytest.mark.parametrize("value", [None, "  "])
def test_jeton_absent(env, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("HF_TOKEN")
    else:
        monkeypatch.setenv("HF_TOKEN", value)
    with pytest.raises(ValueError, match="jeton Hugging Face manquant"):
        ui.install_catalog_dataset("viveris")
    assert env == [] and list(config.TRAIN_DIR.iterdir()) == []


@pytest.mark.parametrize("kind,match", [("GatedRepoError", "Accès refusé"), ("RepositoryNotFoundError", "Accès refusé"),
                                        ("ConnectError", "reprendra")])
def test_echec_sans_fuite_du_jeton(env, monkeypatch, kind, match):
    def fail(**kw):
        """! @brief Échec simulé dont le texte contient le jeton."""
        raise type(kind, (Exception,), {})(f"erreur avec {kw['token']}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    with pytest.raises(ValueError, match=match) as err:
        ui.install_catalog_dataset("viveris")
    assert TOKEN not in str(err.value) and err.value.__suppress_context__
    assert list(config.TRAIN_DIR.iterdir()) == []


@pytest.mark.parametrize("status,match", [(401, "Accès refusé"), (403, "Accès refusé"), (500, "reprendra")])
def test_echec_par_code_http(env, monkeypatch, status, match):
    class HttpError(Exception):
        """Erreur HTTP à la manière de huggingface_hub : une réponse avec son code."""

        def __init__(self, message):
            super().__init__(message)
            self.response = types.SimpleNamespace(status_code=status)

    def fail(**kw):
        """! @brief Échec simulé dont le texte contient le jeton."""
        raise HttpError(f"{status} pour {kw['token']}")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    with pytest.raises(ValueError, match=match) as err:
        ui.install_catalog_dataset("viveris")
    assert TOKEN not in str(err.value) and "pour" not in str(err.value)
    assert list(config.TRAIN_DIR.iterdir()) == []


def test_telechargement_partiel_puis_reprise(env, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(viveris, "N_TEST_FILES", 99)
        with pytest.raises(ValueError, match="incomplet"):
            ui.install_catalog_dataset("viveris")
    assert viveris.download_dir().is_dir() and list(config.TRAIN_DIR.iterdir()) == []
    assert not (config.TRAIN_DIR.parent / "viveris-test").exists()
    assert ui.install_catalog_dataset("viveris")[2]


def test_dossier_existant_sans_test_preserve(env):
    (config.TRAIN_DIR / "viveris").mkdir(parents=True)
    (config.TRAIN_DIR / "viveris" / "a.png").write_bytes(tile())
    with pytest.raises(ValueError, match="sans son jeu de test"):
        ui.install_catalog_dataset("viveris")
    assert (config.TRAIN_DIR / "viveris" / "a.png").is_file() and env == []
    assert CATALOG["viveris"].revision == viveris.REVISION


def test_split_sources():
    sources = [f"s{i:03d}" for i in range(384)] + [s for g in viveris.LINKED_SOURCES for s in g]
    train, val = viveris.split_sources(sources + list(viveris.LEAKED_TRAIN_SOURCES))
    assert (train, val) == viveris.split_sources(sources[::-1])
    assert len(sources) == 402 and len(val) == 40 and sorted(train + val) == sorted(sources)
    assert all(len({s in val for s in g}) == 1 for g in viveris.LINKED_SOURCES)


def test_split_versionne_coherent():
    s = splits.load_split(splits.splits_dir() / "viveris.json")
    assert (s.mode, s.test, s.test_set, s.crop) == ("tous", (), "viveris-test", 64)
    train, val = ([f.removeprefix("viveris/") for f in part] for part in (s.train, s.val))
    assert (train, val) == viveris.split_sources(train + val)
    assert len(train) + len(val) == 402 and not set(train) & set(val)
    assert not viveris.LEAKED_TRAIN_SOURCES & set(train + val)
    assert all(len({x in val for x in g}) == 1 and set(g) <= set(train + val) for g in viveris.LINKED_SOURCES)


def test_cles_facultatives(tmp_path):
    base = {"name": "x", "mode": "tous", "train": ["a"], "val": ["b"], "test": []}
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    splits.validate_split(splits.split_from_dict({**base, "test_set": "t"}), tmp_path)
    with pytest.raises(ConfigError, match="test"):
        splits.validate_split(splits.split_from_dict(base), tmp_path)
    for bad in ({"crop": -1}, {"crop": "64"}, {"test_set": "../t"}, {"test_set": 3}):
        with pytest.raises(ConfigError):
            splits.split_from_dict({**base, **bad})


def test_formulaire(env, tmp_path):
    path = splits.splits_dir() / "viveris.json"
    assert splits.auto_split("viveris", "rgb") == path == splits.auto_split("viveris", "gris")
    assert ("viveris (gris ou couleur)", "splits/viveris.json") in ui.form_split_choices()
    assert ui.split_crop("splits/viveris.json") == 64 == ui.split_crop(ui.AUTO_SPLIT, "viveris")
    assert ui.split_crop(ui.AUTO_SPLIT, "autre") == 0
    preset = next(iter(ui.PRESET_CHOICES))
    assert ui.fit_crop("splits/viveris.json", None, preset, 256, False) == (64, True)
    assert ui.fit_crop(ui.AUTO_SPLIT, "autre", preset, 64, True) == (ui.preset_values(preset)["crop"], False)
    assert ui.fit_crop(ui.AUTO_SPLIT, "autre", preset, 128, False) == (128, False)
    ui.install_catalog_dataset("viveris")
    # Le split versionné cite les vraies sources : un dossier par entrée suffit à le valider.
    s = splits.load_split(path)
    for f in s.train + s.val:
        (config.TRAIN_DIR / f).mkdir(exist_ok=True)
    store = JobStore(tmp_path / "runs.sqlite")
    args = (store, "n", "", ui.AUTO_SPLIT, "rgb", "factorized", 1, [], 10, 2, 1e-4)
    with pytest.raises(ValueError, match="64 px au plus"):
        ui.launch_jobs(*args, 256, 4, 1, dataset="viveris")
    (jid,) = ui.launch_jobs(*args, 64, 4, 1, dataset="viveris")
    assert json.loads(json.dumps(store.get(jid).config))["split"] == "splits/viveris.json"
