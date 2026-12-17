"""! @brief Section « Augmentation des données » de l'onglet Fine-tuner : fonctions pures, sans réseau."""
import numpy as np
import pytest
from PIL import Image

from aidge_in_space import config, splits, ui_training as ui
from aidge_in_space.jobs import JobStore
from aidge_in_space.training import augment as aug
from aidge_in_space.training.config import ConfigError


def flat(augment) -> list:
    """! @brief Valeurs à plat du formulaire (case, probabilité, intensité) d'un dictionnaire d'augmentation."""
    out = []
    for t in aug.TECHNIQUES:
        e = augment[t.key]
        out += [e["on"], e["p"]] + ([e["strength"]] if t.has_strength else [])
    return out


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """! @brief Jeu « lune » de 12 images de 64 x 64 en couleur, dans un data/train temporaire."""
    root = tmp_path / "data" / "train"
    monkeypatch.setattr(config, "TRAIN_DIR", root)
    (root / "lune").mkdir(parents=True)
    for i in range(12):
        arr = np.random.default_rng(i).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(root / "lune" / f"{i:02d}.png")
    return root


def test_dictionnaire_depuis_le_formulaire():
    default = aug.default_augment()
    assert ui.augment_from_form(1, flat(default)) == default
    edited = {**default, "factor": 4, "noise": {"on": True, "p": 0.25, "strength": 3.0}}
    got = ui.augment_from_form(4, flat(edited))
    assert got == edited and aug.validate_augment(got)["noise"]["strength"] == 3.0
    with pytest.raises(ValueError, match="incomplets"):
        ui.augment_from_form(1, flat(default)[:-1])
    with pytest.raises(ValueError, match="en trop"):
        ui.augment_from_form(1, flat(default) + [1])
    with pytest.raises(ValueError):
        ui.augment_from_form(None, flat(default))


def test_masquage_par_mode():
    keys = [t.key for t in aug.TECHNIQUES]
    gris = dict(zip(keys, ui.augment_visibility("gris")))
    rgb = dict(zip(keys, ui.augment_visibility("rgb")))
    assert gris["gamma"] and not rgb["gamma"]
    assert rgb["saturation"] and rgb["hue"] and not gris["saturation"] and not gris["hue"]
    assert all(gris[k] and rgb[k] for k in ("hflip", "rotate", "noise"))
    assert all(0 < ui.strength_step(t) <= 1 for t in aug.TECHNIQUES if t.has_strength)


def test_resume_d_epoque(dataset):
    assert ui.count_train_images(ui.AUTO_SPLIT, "lune") == 10          # 12 images moins validation et test
    assert ui.count_train_images(ui.AUTO_SPLIT, None) is None
    assert ui.count_train_images("splits/absent.json", "lune") is None
    path = splits.splits_dir() / "viveris.json"
    assert ui.count_train_images(str(path.relative_to(config.ROOT)), None) is None    # images absentes du disque
    text = ui.epoch_text(10, 3, 60, 5)
    assert text == aug.epoch_summary(10, 3, 60, 5)["text"] and "30 exemples" in text
    assert "inconnu" in ui.epoch_text(None, 3, 60, 5)
    assert "indisponible" in ui.epoch_text(10, 3, None, 5)


def test_apercu(dataset):
    default = aug.default_augment()
    before = sorted(p.relative_to(dataset.parent) for p in dataset.parent.rglob("*"))
    a = ui.preview_images(ui.AUTO_SPLIT, "lune", "rgb", 64, 7, {**default, "noise": {"on": True, "p": 1, "strength": 5}})
    b = ui.preview_images(ui.AUTO_SPLIT, "lune", "rgb", 64, 7, {**default, "noise": {"on": True, "p": 1, "strength": 5}})
    assert len(a) == 8 and all(im.size == (64, 64) and im.mode == "RGB" for im in a)
    assert [np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)] == [True] * 8
    assert ui.preview_images(ui.AUTO_SPLIT, "lune", "gris", 64, 7, default)[0].mode == "L"
    assert sorted(p.relative_to(dataset.parent) for p in dataset.parent.rglob("*")) == before    # rien écrit


def test_apercu_erreurs(dataset):
    default = aug.default_augment()
    with pytest.raises(ValueError, match="Choisissez d'abord un jeu"):
        ui.preview_images(ui.AUTO_SPLIT, None, "rgb", 64, 1, default)
    (dataset / "vide").mkdir()
    with pytest.raises(ValueError, match="Aucune image"):
        ui.preview_images(ui.AUTO_SPLIT, "vide", "rgb", 64, 1, default)
    with pytest.raises(ConfigError):
        ui.preview_images(ui.AUTO_SPLIT, "lune", "rgb", 64, 1, {**default, "factor": 0})


def test_lancement_avec_augmentation(dataset, tmp_path):
    store = JobStore(tmp_path / "runs.sqlite")
    args = (store, "n", "", ui.AUTO_SPLIT, "rgb", "factorized", 1, [], 10, 2, 1e-4, 64, 4, 1)
    custom = {**aug.default_augment(), "factor": 5, "blur": {"on": True, "p": 0.3, "strength": 1.5}}
    (jid,) = ui.launch_jobs(*args, dataset="lune", augment=custom)
    assert store.get(jid).config["augment"] == custom
    (other,) = ui.launch_jobs(*args, dataset="lune")
    assert store.get(other).config["augment"] == aug.default_augment()
    with pytest.raises(ConfigError):
        ui.launch_jobs(*args, dataset="lune", augment={**custom, "factor": 1000})
    assert len(store.list_jobs()) == 2
