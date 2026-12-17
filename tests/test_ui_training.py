"""Tests de l'interface d'entraînement (fonctions pures de ui_training, app.build) : python -m pytest tests/test_ui_training.py

Aucun Gradio lancé : on teste les fonctions pures et la construction de l'interface. Contrat :
docs/conception_entrainement.md (§ 2.7 et 2.8). Dossiers temporaires uniquement.
"""
import dataclasses
import hashlib
import io
import os
import re
import tarfile
import time
import types
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")
ui = pytest.importorskip("aidge_in_space.ui_training")

from aidge_in_space import config, splits   # noqa: E402
from aidge_in_space.dataset_catalog import CATALOG, CatalogEntry   # noqa: E402
from aidge_in_space.jobs import JobStore   # noqa: E402
from aidge_in_space.training import FinetuneConfig   # noqa: E402


def job_config(**kw):
    """Configuration d'un job de fine-tuning (FinetuneConfig.to_job())."""
    return FinetuneConfig(**kw).to_job()


def write_split(root, folder, mode="gris", rgb=False):
    """Trois dossiers d'une image (s1 entraînement, s2 validation, s3 test) sous root/folder, et le split JSON."""
    import json
    for i, part in enumerate(("s1", "s2", "s3")):
        arr = np.random.default_rng(i).integers(0, 256, (96, 96, 3) if rgb else (96, 96), dtype=np.uint8)
        (root / folder / part).mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(root / folder / part / f"{i}.png")
    path = root.parent / "splits" / f"{folder}-{mode}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": folder, "mode": mode, "train": [f"{folder}/s1"], "val": [f"{folder}/s2"],
                                "test": [f"{folder}/s3"]}), encoding="utf-8")
    return path


def png_bytes(size=32, seed=0):
    """Octets d'un PNG gris aléatoire."""
    arr = np.random.default_rng(seed).integers(0, 256, (size, size), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def write_png(path, size=32, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(size, seed))
    return path


def make_zip(path, members):
    """members : {nom: octets} ou {nom: ZipInfo+octets via tuple}."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            if isinstance(data, tuple):
                z.writestr(*data)
            else:
                z.writestr(name, data)
    return path


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "CKPT_DIR", tmp_path / "ckpts")
    return JobStore(tmp_path / "runs" / "runs.sqlite")


@pytest.fixture
def train_dir(tmp_path):
    return tmp_path / "train"


# --- assainissement des noms ----------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("Lune LRO (été)", "Lune_LRO_ete"), ("../../etc", "etc"), ("con", "_con"), ("COM1.txt", "_COM1.txt"),
    ("a   b", "a_b"), ("..cache..", "cache"), ("photo.PNG", "photo.PNG"), ("nul", "_nul"),
])
def test_safe_name(raw, expected):
    assert ui.safe_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "../..", "日本語", "!!!"])
def test_safe_name_vide_refuse(raw):
    with pytest.raises(ValueError):
        ui.safe_name(raw)


def test_safe_name_longueur():
    assert len(ui.safe_name("a" * 200)) <= 60
    assert not ui.safe_name("ab" + "." * 100 + "c", max_len=3).endswith(".")


def test_max_upload_mb(monkeypatch):
    monkeypatch.delenv("AIDGE_MAX_UPLOAD_MB", raising=False)
    assert ui.max_upload_mb() == ui.DEFAULT_MAX_UPLOAD_MB == 500
    monkeypatch.setenv("AIDGE_MAX_UPLOAD_MB", "12")
    assert ui.max_upload_mb() == 12
    for bad in ("abc", "0", "-3"):
        monkeypatch.setenv("AIDGE_MAX_UPLOAD_MB", bad)
        with pytest.raises(ValueError):
            ui.max_upload_mb()


# --- extraction des archives ----------------------------------------------------------------

@pytest.mark.parametrize("evil", ["../evil.png", "a/../../evil.png", "/abs.png", "\\abs.png",
                                  "C:\\x.png", "C:/x.png", "..\\evil.png", "a\\..\\..\\evil.png"])
def test_zip_slip_refuse_sans_rien_ecrire(tmp_path, evil):
    z = make_zip(tmp_path / "z.zip", {"ok.png": png_bytes(), evil: png_bytes(seed=1)})
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="archive refusée"):
        ui.extract_zip(z, dest, 10_000_000)
    assert list(dest.iterdir()) == []                      # tout est contrôlé avant toute écriture
    assert not (tmp_path / "evil.png").exists() and not (tmp_path.parent / "evil.png").exists()


def test_zip_lien_symbolique_refuse(tmp_path):
    info = zipfile.ZipInfo("lien.png")
    info.external_attr = 0o120777 << 16
    z = make_zip(tmp_path / "z.zip", {"lien.png": (info, "/etc/passwd")})
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="archive refusée"):
        ui.extract_zip(z, dest, 10_000_000)
    assert list(dest.iterdir()) == []


def test_zip_bombe_taille_decompressee(tmp_path):
    z = make_zip(tmp_path / "bombe.zip", {"gros.png": b"\0" * 5_000_000})     # se compresse en quelques Ko
    assert z.stat().st_size < 100_000
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="archive refusée"):
        ui.extract_zip(z, dest, 1_000_000)
    assert list(dest.iterdir()) == []


def test_zip_trop_de_fichiers(tmp_path):
    z = make_zip(tmp_path / "z.zip", {f"{i}.png": b"x" for i in range(10)})
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(ValueError, match="archive refusée"):
        ui.extract_zip(z, dest, 10_000_000, max_files=5)


def test_zip_illisible(tmp_path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"ce n'est pas un zip")
    with pytest.raises(ValueError, match="illisible"):
        ui.extract_zip(bad, tmp_path, 1_000_000)


def test_zip_aplatit_ignore_et_gere_les_collisions(tmp_path):
    z = make_zip(tmp_path / "z.zip", {
        "dossier/a.png": png_bytes(seed=1), "autre/a.png": png_bytes(seed=2), "notes.txt": b"hello",
        "__MACOSX/._a.png": b"junk", ".cache.png": png_bytes(), "Photo Été.JPG": png_bytes(seed=3),
        "sous/": b"",
    })
    dest = tmp_path / "dest"
    dest.mkdir()
    written, messages = ui.extract_zip(z, dest, 10_000_000)
    names = sorted(p.name for p in dest.iterdir())
    assert names == ["Photo_Ete.jpg", "a.png", "a_2.png"]
    assert sorted(p.name for p in written) == names
    assert all(p.parent == dest for p in written)
    assert messages                                        # fichiers ignorés signalés


# --- création des jeux d'images -------------------------------------------------------------

def test_create_dataset_images_et_zip(tmp_path, train_dir):
    a = write_png(tmp_path / "in" / "a.png", 300)
    z = make_zip(tmp_path / "in" / "lot.zip", {"x/b.png": png_bytes(300, 1), "c.jpg": b"pas une image"})
    notes = tmp_path / "in" / "notes.txt"
    notes.write_text("x")
    folder, messages = ui.create_dataset("Lune LRO (été)", [a, z, notes], train_dir=train_dir, max_upload_mb=5)
    assert folder == train_dir / "Lune_LRO_ete"
    assert sorted(p.name for p in folder.iterdir()) == ["a.png", "b.png"]    # c.jpg illisible supprimé, .txt ignoré
    assert messages
    assert [d["name"] for d in ui.list_datasets(train_dir)] == ["Lune_LRO_ete"]
    info = ui.list_datasets(train_dir)[0]
    assert info["n_images"] == 2 and len(info["samples"]) == 2 and info["path"] == folder
    assert ui.dataset_choices(train_dir) == [("Lune_LRO_ete (2 images)", "Lune_LRO_ete")]


def test_create_dataset_complete_sans_ecraser(tmp_path, train_dir):
    a = write_png(tmp_path / "in" / "a.png", 300, seed=1)
    ui.create_dataset("jeu", [a], train_dir=train_dir, max_upload_mb=5)
    other = write_png(tmp_path / "in2" / "a.png", 300, seed=2)
    before = (train_dir / "jeu" / "a.png").read_bytes()
    folder, _ = ui.create_dataset("jeu", [other], train_dir=train_dir, max_upload_mb=5)
    assert (train_dir / "jeu" / "a.png").read_bytes() == before
    assert len(list(folder.iterdir())) == 2


def test_create_dataset_extensions_refusees_et_dossier_supprime(tmp_path, train_dir):
    bad = [tmp_path / "x.exe", tmp_path / "y.txt", tmp_path / "z.svg"]
    for p in bad:
        p.write_bytes(b"x")
    with pytest.raises(ValueError):
        ui.create_dataset("rien", bad, train_dir=train_dir, max_upload_mb=5)
    assert not (train_dir / "rien").exists()


def test_create_dataset_image_illisible_refusee(tmp_path, train_dir):
    fake = tmp_path / "faux.png"
    fake.write_bytes(b"pas une image du tout")
    with pytest.raises(ValueError):
        ui.create_dataset("faux", [fake], train_dir=train_dir, max_upload_mb=5)
    assert not (train_dir / "faux").exists()


def test_create_dataset_erreurs_diverses(tmp_path, train_dir):
    a = write_png(tmp_path / "a.png")
    with pytest.raises(ValueError):
        ui.create_dataset("x", [], train_dir=train_dir)
    with pytest.raises(ValueError):
        ui.create_dataset("x", None, train_dir=train_dir)
    with pytest.raises(ValueError):
        ui.create_dataset("../..", [a], train_dir=train_dir)
    big = tmp_path / "big.png"
    big.write_bytes(b"\0" * (2 * 1024 * 1024))
    with pytest.raises(ValueError):
        ui.create_dataset("gros", [big], train_dir=train_dir, max_upload_mb=1)
    zip_slip = make_zip(tmp_path / "s.zip", {"../x.png": png_bytes()})
    with pytest.raises(ValueError, match="archive refusée"):
        ui.create_dataset("slip", [zip_slip], train_dir=train_dir, max_upload_mb=5)
    assert not (train_dir / "slip").exists()
    assert not (tmp_path / "x.png").exists()


def test_list_datasets_ignore_vides_et_fichiers(train_dir):
    (train_dir / "vide").mkdir(parents=True)
    (train_dir / "fichier.txt").write_text("x")
    write_png(train_dir / "b" / "1.png")
    write_png(train_dir / "a" / "1.png")
    assert [d["name"] for d in ui.list_datasets(train_dir)] == ["a", "b"]
    assert ui.list_datasets(train_dir / "absent") == []


# --- estimation BRAM ------------------------------------------------------------------------

def test_estimate_bram():
    small = ui.estimate("gris", "factorized", 1)
    big = ui.estimate("gris", "factorized", 6)
    assert small["fits_bram"] is False and 1_400_000 < small["params"] < 1_600_000   # g_a N=128, M=192
    assert big["params"] > small["params"]
    assert small["int8_bytes"] == small["params"] and small["bram_bytes"] == ui.BRAM_BYTES
    assert small["fits_bram"] == (small["int8_bytes"] <= small["bram_bytes"])
    assert small["mac_per_pixel"] > 0 and isinstance(small["markdown"], str) and "M=192" in small["markdown"]
    assert ui.estimate("rgb", "factorized", 1)["params"] > small["params"]
    assert ui.estimate("gris", "hyperprior", 1)["params"] == small["params"]          # même g_a
    for bad in (("sepia", "factorized", 1), ("gris", "autre", 1), ("gris", "factorized", 9)):
        with pytest.raises(ValueError):
            ui.estimate(*bad)


# --- préréglages et lancement ---------------------------------------------------------------

def test_preset_values():
    v = ui.preset_values("Test rapide (quelques minutes)")
    assert {"quality", "lambdas", "steps", "batch_size", "lr", "crop", "n_patches", "seed"} <= set(v)
    assert v["lambdas"] == [] and v["steps"] == 200 and v["crop"] == 128 and v["quality"] == 1
    scale = ui.preset_values("Échelle de débit minimal (5 modèles)")
    assert scale["steps"] > v["steps"]
    assert ui.preset_values("Personnalisé") == {}
    with pytest.raises(ValueError):
        ui.preset_values("inconnu")


def launch(store, train_dir, mode="gris", split_mode=None, **over):
    split_mode = split_mode or mode
    split = write_split(train_dir, "lune", split_mode, rgb=split_mode == "rgb")
    args = dict(name="lune-lro", author="Alice", split=str(split), mode=mode, base="factorized", quality=1,
                lambdas=[0.0067, 0.0009, 0.0009], steps=100, batch_size=4, lr=1e-4, crop=64, n_patches=16, seed=1,
                train_dir=train_dir)
    args.update(over)
    return ui.launch_jobs(store, **args)


def test_lancement_un_job_par_lambda(store, train_dir, monkeypatch):
    monkeypatch.setattr(config, "ROOT", train_dir.parent)           # chemin portable relatif à ROOT
    ids = launch(store, train_dir)
    assert len(ids) == 2
    jobs_ = [store.get(i) for i in ids]
    assert [j.lmbda for j in jobs_] == [0.0009, 0.0067]            # dédupliqués, ordre croissant
    assert all(j.status == "queued" and j.name == "lune-lro" and j.author == "Alice" for j in jobs_)
    c = jobs_[0].config
    assert c["N"] == 128 and c["M"] == 192 and c["crop"] == 64 and c["steps"] == 100 and c["in_ch"] == 1
    assert c["base"] == "factorized" and c["split"] == "splits/lune-gris.json"    # relatif à ROOT, POSIX
    assert c["log_every"] == min(100, max(10, 100 // 30))          # schedule_for(100)
    assert FinetuneConfig.from_job(c).effective_lmbda == 0.0009     # config relisible telle quelle


def test_lancement_sans_lambda_et_echelle(store, train_dir):
    (jid,) = launch(store, train_dir, lambdas=[], quality=3)
    assert store.get(jid).lmbda == 0.0067                           # λ de la qualité
    ids = launch(store, train_dir, preset="Échelle de débit minimal (5 modèles)", lambdas=[])
    assert [store.get(i).lmbda for i in ids] == [0.0018, 0.0009, 0.00045, 0.0035, 0.0067]


def test_lancement_mode_rgb(store, train_dir):
    (jid,) = launch(store, train_dir, mode="rgb", lambdas=[0.013])
    assert store.get(jid).config["in_ch"] == 3


@pytest.mark.parametrize("over", [
    {"name": ""}, {"name": "   "}, {"split": ""}, {"split": "absent.json"}, {"crop": 50}, {"quality": 9},
    {"steps": 0}, {"mode": "rgb"},
])
def test_lancement_refuse_et_tout_ou_rien(store, train_dir, over):
    with pytest.raises(ValueError):
        if over.get("mode") == "rgb":                               # split gris, fine-tuning RGB
            split = write_split(train_dir, "lune", "gris")
            ui.launch_jobs(store, "n", "", str(split), "rgb", "factorized", 1, [], 10, 2, 1e-4, 64, 4, 1,
                           train_dir=train_dir)
        else:
            launch(store, train_dir, **over)
    assert store.list_jobs() == []                                 # aucune soumission partielle


def test_lancement_split_invalide(store, train_dir):
    import json
    split = write_split(train_dir, "lune")
    d = json.loads(split.read_text(encoding="utf-8"))
    d["test"] = ["lune/s1"]                                        # recouvre l'entraînement
    split.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="recouvrent"):
        ui.launch_jobs(store, "n", "", str(split), "gris", "factorized", 1, [], 10, 2, 1e-4, 64, 4, 1,
                       train_dir=train_dir)
    assert store.list_jobs() == []


def test_lancement_lambda_invalide_ne_soumet_rien(store, train_dir):
    with pytest.raises(ValueError):
        launch(store, train_dir, lambdas=[0.0009, 0])
    assert store.list_jobs() == []


def test_split_choices(tmp_path):
    split = write_split(tmp_path / "train", "lune")
    (split.parent / "casse.json").write_text("{", encoding="utf-8")
    assert [lbl for lbl, _ in ui.split_choices(split.parent)] == ["casse (illisible)", "lune (gris)"]
    assert ui.split_choices(tmp_path / "absent") == []


# --- split automatique ----------------------------------------------------------------------

def fill_dataset(folder, n, seed=0):
    """n images grises distinctes dans folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.random.default_rng(seed + i).integers(0, 256, (96, 96), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"{i}.png")


def test_split_auto_par_images(store, train_dir, monkeypatch):
    from aidge_in_space.training import loop
    monkeypatch.setattr(config, "TRAIN_DIR", train_dir)
    fill_dataset(train_dir / "lune", 20)
    (jid,) = ui.launch_jobs(store, "n", "", ui.AUTO_SPLIT, "gris", "factorized", 1, [], 10, 2, 1e-4, 64, 4, 1,
                            train_dir=train_dir, dataset="lune")
    path = Path(store.get(jid).config["split"])
    s = splits.validate_split(splits.load_split(path), train_dir)
    assert path.parent == train_dir.parent / "splits" and s.mode == "gris"
    assert [len(s.folders(p)) for p in splits.PARTS] == [16, 2, 2]
    assert len(set(s.train + s.val + s.test)) == 20                                    # tout, sans doublon
    _, train_paths, val_paths = loop._pick_data(FinetuneConfig.from_job(store.get(jid).config))
    assert len(train_paths) == 16 and len(val_paths) == 2                              # ce que lit la boucle
    assert splits.auto_split("lune", "gris", train_dir) == path                        # reproductible
    before = path.read_text(encoding="utf-8")
    fill_dataset(train_dir / "lune" / "ajout", 5, seed=100)
    assert splits.auto_split("lune", "gris", train_dir) != path                        # jeu changé : autre fichier
    assert path.read_text(encoding="utf-8") == before                                  # l'ancien reste intact


def test_split_auto_par_dossiers(train_dir):
    for i, site in enumerate(("s1", "s2", "s3", "s4")):
        fill_dataset(train_dir / "pcam" / site, 2, seed=10 * i)
    s = splits.validate_split(splits.load_split(splits.auto_split("pcam", "gris", train_dir)), train_dir)
    assert (s.train, s.val, s.test) == (("pcam/s1", "pcam/s2"), ("pcam/s3",), ("pcam/s4",))


@pytest.mark.parametrize("dataset, n, mode", [(None, 0, "gris"), ("absent", 0, "gris"), ("lune", 2, "gris"),
                                              ("lune", 8, "rgb")])
def test_split_auto_refuse(store, train_dir, dataset, n, mode):
    fill_dataset(train_dir / "lune", n)
    with pytest.raises(ValueError):
        ui.launch_jobs(store, "n", "", ui.AUTO_SPLIT, mode, "factorized", 1, [], 10, 2, 1e-4, 64, 4, 1,
                       train_dir=train_dir, dataset=dataset)
    assert store.list_jobs() == []


def test_split_auto_propose_et_liste(train_dir, monkeypatch):
    monkeypatch.setattr(config, "ROOT", train_dir.parent)
    monkeypatch.setattr(config, "TRAIN_DIR", train_dir)
    fill_dataset(train_dir / "lune", 4)
    path = splits.auto_split("lune", "gris")
    choices = ui.form_split_choices()
    assert choices[0] == (ui.AUTO_SPLIT_LABEL, ui.AUTO_SPLIT)
    assert (f"{path.stem} (gris)", f"splits/{path.name}") in choices


# --- suivi ----------------------------------------------------------------------------------

def test_format_duration():
    assert ui.format_duration(None) == "-"
    assert ui.format_duration(0) == "< 1 min" and ui.format_duration(59) == "< 1 min"
    assert ui.format_duration(60) == "1 min" and ui.format_duration(3599) == "59 min"
    assert ui.format_duration(3600) == "1 h 00 min" and ui.format_duration(7500) == "2 h 05 min"


def running_job(store, steps=100, **kw):
    jid = store.submit(job_config(name="essai", author="A", steps=steps, **kw))
    store.claim_next("w")
    return jid


def test_job_progress(store):
    jid = running_job(store, steps=200)
    store.log_metrics(jid, 50, "train", {"eta_s": 100.0})
    job = store.get(jid)
    m = store.metrics(jid, "train")
    pct, remaining = ui.job_progress(job, m, m[0]["created_at"] + 30)
    assert pct == 25.0 and remaining == pytest.approx(70.0)       # eta_s - (now - date de la métrique)
    pct, remaining = ui.job_progress(job, [], time.time())
    assert pct == 25.0 and remaining is None                       # pas encore de métrique
    pct, remaining = ui.job_progress(job, m, m[0]["created_at"] + 10_000)
    assert remaining == 0                                          # jamais négatif
    store.finish(jid, "done")
    pct, remaining = ui.job_progress(store.get(jid), m, time.time())
    assert pct == 100 and remaining is None
    queued = store.submit(job_config(name="q"))
    assert ui.job_progress(store.get(queued), [], time.time()) == (0.0, None)


def test_jobs_table(store):
    a = running_job(store, steps=100)
    store.log_metrics(a, 30, "train", {"eta_s": 600.0})
    b = store.submit(job_config(name="second", lmbda=0.0067))
    df = ui.jobs_table(store)
    assert list(df.columns) == ["n°", "nom", "auteur", "statut", "λ", "N", "mode", "progression (%)",
                                "temps restant", "créé le"]
    assert list(df["n°"]) == [b, a]                                # du plus récent au plus ancien
    assert list(df["statut"]) == ["En attente", "En cours"]
    assert df["mode"].iloc[0] == "gris" and df["progression (%)"].iloc[1] == 30
    assert time.strftime("%Y-%m-%d") in df["créé le"].iloc[0]
    store.cancel(a)
    assert ui.jobs_table(store)["statut"].iloc[1] == "Annulation demandée"
    assert list(ui.jobs_table(JobStore(store.path.parent / "vide.sqlite")).columns) == list(df.columns)


def test_job_choices(store):
    a = running_job(store)
    (label, value), = ui.job_choices(store)
    assert value == a and label == f"n°{a} · essai · λ=0.0018 · En cours"


def test_job_details(store, tmp_path):
    assert ui.job_details(store, None) == (None, "", "Sélectionnez un job.")
    with pytest.raises(KeyError):
        ui.job_details(store, 999)
    jid = running_job(store)
    fig, log, md = ui.job_details(store, jid)
    assert log == "(journal vide)" and "essai" in md
    for step in (10, 20):
        store.log_metrics(jid, step, "train", {"loss": 5.0 / step, "bpp": 0.5, "psnr": 20.0 + step, "it_s": 3.0})
    store.log_metrics(jid, 20, "eval", {"bpp": 0.4, "psnr": 25.0, "source": "kodak", "n_images": 4})
    (store.job_dir(jid)).mkdir(parents=True, exist_ok=True)
    (store.job_dir(jid) / "train.log").write_text("\n".join(f"ligne {i}" for i in range(200)), encoding="utf-8")
    fig, log, md = ui.job_details(store, jid, n_log_lines=5)
    from matplotlib.figure import Figure
    assert isinstance(fig, Figure) and len(fig.axes) == 3
    assert log.splitlines() == [f"ligne {i}" for i in range(195, 200)]


def test_annuler_et_relancer(store):
    jid = store.submit(job_config(name="x"))
    with pytest.raises(ValueError, match="confirmation"):
        ui.cancel_job(store, jid, False)
    assert store.get(jid).status == "queued"
    assert ui.cancel_job(store, jid, True)
    assert store.get(jid).status == "cancelled"
    with pytest.raises(ValueError):
        ui.cancel_job(store, jid, True)                            # déjà terminé
    assert ui.requeue_job(store, jid)
    assert store.get(jid).status == "queued"
    with pytest.raises(ValueError):
        ui.requeue_job(store, jid)
    with pytest.raises(KeyError):
        ui.cancel_job(store, 999, True)


def test_annuler_un_entrainement_en_cours_et_relancer_reprend(store):
    jid = running_job(store)
    assert "quelques secondes" in ui.cancel_job(store, jid, True)
    store.finish(jid, "cancelled")
    assert "dernier point de sauvegarde" in ui.requeue_job(store, jid)


def test_suivre_ignore_les_optimisations(store):
    jid = store.submit(job_config(name="x"))
    optim = store.submit({"name": "o", "author": "", "in_ch": 3, "N": 8, "lmbda": 1, "steps": 3}, kind="optim")
    assert list(ui.jobs_table(store)["n°"]) == [jid]
    assert [v for _, v in ui.job_choices(store)] == [jid]
    assert [v for _, v in ui.job_choices(store, "optim")] == [optim]
    assert [j.id for j in ui.visible_jobs(store, "train")] == [jid]
    assert [j.id for j in ui.visible_jobs(store)] == [optim, jid]
    assert [j.id for j in store.list_jobs(kind="optim")] == [optim]
    with pytest.raises(ValueError):
        store.list_jobs(kind="autre")


def test_job_action_messages_simples(store):
    import gradio as gr
    jid = store.submit(job_config(name="x"))
    with pytest.raises(gr.Error, match="Sélectionnez"):
        ui.job_action(ui.requeue_job, store, None)
    with pytest.raises(gr.Error, match="une optimisation"):
        ui.job_action(ui.requeue_job, store, None, missing="Choisissez une optimisation.")
    with pytest.raises(gr.Error, match="confirmation"):
        ui.job_action(ui.cancel_job, store, jid, False)
    with pytest.raises(gr.Error, match="n'existe plus"):
        ui.job_action(ui.cancel_job, store, 999, True)
    assert "annulé" in ui.job_action(ui.cancel_job, store, jid, True)


def test_duplicate_config(store, train_dir):
    (jid,) = launch(store, train_dir, lambdas=[0.0035], name="lune", author="Bob", quality=2, base="hyperprior")
    d = ui.duplicate_config(store, jid)
    assert d["name"] == "lune (copie)" and d["author"] == "Bob" and d["split"].endswith("lune-gris.json")
    assert d["mode"] == "gris" and d["preset"] == "Personnalisé" and d["lambdas"] == [0.0035]
    assert d["base"] == "hyperprior" and d["quality"] == 2 and d["steps"] == 100 and d["crop"] == 64
    assert set(ui.FORM_KEYS) | {"augment"} == set(d)
    assert d["augment"] == ui.aug.default_augment()
    with pytest.raises(KeyError):
        ui.duplicate_config(store, 999)
    old = store.submit({"name": "v1", "author": "", "in_ch": 1, "N": 128, "lmbda": 2048, "steps": 10})
    with pytest.raises(ValueError, match="Ballé 2017"):
        ui.duplicate_config(store, old)


def test_job_model_file(store, tmp_path):
    ckpt = tmp_path / "modele_run1.pt"
    jid = store.submit(job_config(name="t", steps=2))
    assert ui.job_model_file(store, None) is None and ui.job_model_file(store, 9999) is None
    assert ui.job_model_file(store, jid) is None                     # pas encore de checkpoint
    store.set_ckpt_path(jid, str(ckpt))
    assert ui.job_model_file(store, jid) is None                     # chemin connu, fichier absent
    ckpt.write_bytes(b"x")
    assert ui.job_model_file(store, jid) == str(ckpt)


def test_job_onnx_file(store, tmp_path):
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from aidge_in_space.nn import Balle2017, freeze
    jid = store.submit(job_config(name="t", steps=2))
    with pytest.raises(ValueError, match="Sélectionnez"):
        ui.job_onnx_file(store, None)
    with pytest.raises(ValueError, match="n'existe plus"):
        ui.job_onnx_file(store, 9999)
    with pytest.raises(ValueError, match="premier point de sauvegarde"):
        ui.job_onnx_file(store, jid)
    ckpt = tmp_path / "modele_run1.pt"
    store.set_ckpt_path(jid, str(ckpt))
    ckpt.write_bytes(b"pas un checkpoint")
    with pytest.raises(ValueError, match="Conversion en ONNX impossible"):
        ui.job_onnx_file(store, jid)
    torch.manual_seed(0)
    model = Balle2017(1, 16, True).eval()
    torch.save({"state_dict": model.state_dict(), "cfg": {"in_ch": 1, "N": 16, "gdn_last": True}}, ckpt)
    path = ui.job_onnx_file(store, jid)
    assert Path(path) == tmp_path / "onnx" / "modele_run1_encodeur.onnx"     # sous le dossier servi par Gradio
    # Taille libre : une autre taille que celle de l'export, même résultat que PyTorch.
    x = np.random.default_rng(0).random((1, 1, 48, 80), dtype=np.float32)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": x})[0]
    with torch.no_grad():
        ref = freeze(model.g_a)(torch.from_numpy(x)).numpy()
    assert got.shape == (1, 16, 3, 5) and np.abs(got - ref).max() < 1e-4
    # Réutilisé tant que le checkpoint ne change pas, refait sinon.
    mtime = Path(path).stat().st_mtime_ns
    assert ui.job_onnx_file(store, jid) == path and Path(path).stat().st_mtime_ns == mtime
    later = time.time() + 10
    os.utime(ckpt, (later, later))
    ui.job_onnx_file(store, jid)
    assert Path(path).stat().st_mtime_ns != mtime
    assert not [p for p in (tmp_path / "onnx").iterdir() if p.name.endswith(".tmp")]


def test_worker_banner(store):
    assert "lancer_plateforme.bat" in ui.worker_banner(store) or "docker compose up worker" in ui.worker_banner(store)
    store.worker_heartbeat("w")
    assert "Worker actif" in ui.worker_banner(store)


def test_new_done_jobs(store):
    a = running_job(store)
    assert ui.new_done_jobs(store, None) == (set(), False)         # premier tick : jamais vrai
    seen, new = ui.new_done_jobs(store, set())
    assert not new
    store.finish(a, "done")
    seen, new = ui.new_done_jobs(store, seen)
    assert seen == {a} and new is True
    assert ui.new_done_jobs(store, seen) == ({a}, False)
    assert ui.new_done_jobs(store, None) == ({a}, False)


# --- application ----------------------------------------------------------------------------

def test_app_build_contient_les_onglets(store, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "train_vide")      # jamais le vrai data/train
    import gradio as gr
    from aidge_in_space import app
    demo = app.build()
    assert isinstance(demo, gr.Blocks)
    labels = {getattr(b, "label", None) for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert labels == {"1. Fine-tuner", "2. Suivre", "3. Tester", "4. Valider", "5. Optimisation Aidge"}
    ids = {getattr(b, "id", None) for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert ids == {"entrainement", "suivi", "tester", "valider", "optimisation"}
    # Gradio numérote les onglets d'après les enfants de gr.Tabs : un autre composant (gr.State…) à ce niveau décale
    # les suivants, et l'onglet ouvert remplace son voisin dans la barre (« 3. Tester » à la place de « 4. Valider »).
    tabs = next(b for b in demo.blocks.values() if isinstance(b, gr.Tabs))
    assert [getattr(c, "id", None) for c in tabs.children if isinstance(c, gr.Tab)] == [
        "entrainement", "suivi", "tester", "valider", "optimisation"]
    assert [type(c).__name__ for c in tabs.children if not isinstance(c, gr.Tab)] == []


def test_app_parse_users():
    from aidge_in_space import app
    assert app.parse_users(None) == [] and app.parse_users("") == []
    assert app.parse_users(" a : b:c , d:e ") == [("a", "b:c"), ("d", "e")]
    for bad in ("a", "a:", ":b", "a:b,,c:d", "a:b,c"):
        with pytest.raises(ValueError) as e:
            app.parse_users(bad)
        assert "AIDGE_UI_USERS mal formé" in str(e.value)
    with pytest.raises(ValueError) as e:
        app.parse_users("alice:secret,bob")
    assert "secret" not in str(e.value) and "n°2" in str(e.value)


@pytest.mark.parametrize("host,expected", [
    ("127.0.0.1", True), ("localhost", True), ("::1", True), ("127.0.0.5", True),
    ("0.0.0.0", False), ("::", False), ("", False), ("192.168.1.2", False), ("exemple.org", False),
])
def test_app_is_loopback(host, expected):
    from aidge_in_space import app
    assert app.is_loopback(host) is expected


def test_app_check_exposure():
    from aidge_in_space import app
    app.check_exposure("127.0.0.1", [], None, False)
    app.check_exposure("0.0.0.0", [("a", "b")], None, False)
    app.check_exposure("0.0.0.0", [], "127.0.0.1", True)            # Docker : l'adresse publiée compte
    with pytest.raises(ValueError, match="Exposition réseau refusée"):
        app.check_exposure("0.0.0.0", [], None, False)
    with pytest.raises(ValueError, match="AIDGE_UI_USERS"):
        app.check_exposure("0.0.0.0", [], "0.0.0.0", True)
    app.check_exposure("0.0.0.0", [("a", "b")], "0.0.0.0", True)
    with pytest.raises(ValueError):
        app.check_exposure("192.168.1.2", [], "127.0.0.1", False)    # hors Docker, bind ignoré


# --- _Names, conversion 16 bits, tout ou rien, concurrence ----------------------------------------

def test_names_dix_mille_noms_identiques_sans_ecrasement(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "A_2.PNG").write_bytes(b"x")            # la casse est ignorée (Windows)
    (tmp_path / "a_5.png").write_bytes(b"x")
    names = ui._Names(tmp_path)
    t0 = time.perf_counter()
    got = [names.free("a", ".png") for _ in range(10_000)]
    assert time.perf_counter() - t0 < 2
    low = [p.name.lower() for p in got]
    assert len(set(low)) == 10_000
    assert not {"a.png", "a_2.png", "a_5.png"} & set(low)       # aucun nom existant rendu
    assert all(p.parent == tmp_path for p in got)


def tiff_16(path, size=300, top=4000, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.tile(np.linspace(0, top, size), (size, 1)) * 0.9 + rng.uniform(0, top * 0.1, (size, size))
    arr[0, 0] = top
    Image.fromarray(np.clip(arr, 0, top).astype(np.uint16)).save(path)
    return path


def test_create_dataset_tiff_16_bits_reecrit_en_8_bits_un_seul_message(tmp_path, train_dir):
    (tmp_path / "in").mkdir()
    a = tiff_16(tmp_path / "in" / "a.tif")
    b = tiff_16(tmp_path / "in" / "b.tif", seed=1)
    assert Image.open(a).mode.startswith("I")
    folder, messages = ui.create_dataset("lune", [a, b], train_dir=train_dir, max_upload_mb=50)
    assert len([m for m in messages if "16 bits" in m]) == 1       # un message pour l'ensemble
    for f in folder.iterdir():
        with Image.open(f) as im:
            assert im.mode == "L"
            arr = np.asarray(im)
        assert arr.max() == 255 and (arr == 255).mean() < 0.01


def test_create_dataset_tout_ou_rien_sur_un_jeu_existant(tmp_path, train_dir):
    ui.create_dataset("jeu", [write_png(tmp_path / "in" / "a.png", 300)], train_dir=train_dir, max_upload_mb=5)
    avant = {p.name: p.read_bytes() for p in (train_dir / "jeu").iterdir()}
    bon = make_zip(tmp_path / "bon.zip", {"n.png": png_bytes(300, 7)})
    mauvais = make_zip(tmp_path / "mauvais.zip", {"../evil.png": png_bytes()})
    with pytest.raises(ValueError, match="archive refusée"):
        ui.create_dataset("jeu", [bon, mauvais], train_dir=train_dir, max_upload_mb=5)
    assert {p.name: p.read_bytes() for p in (train_dir / "jeu").iterdir()} == avant
    assert [p.name for p in train_dir.iterdir() if p.name.startswith(".envoi-")] == []
    assert sorted(p.name for p in train_dir.iterdir()) == ["jeu"]


def test_create_dataset_envoi_sans_image_valide_sur_un_jeu_existant(tmp_path, train_dir):
    ui.create_dataset("jeu", [write_png(tmp_path / "in" / "a.png", 300)], train_dir=train_dir, max_upload_mb=5)
    avant = {p.name: p.read_bytes() for p in (train_dir / "jeu").iterdir()}
    faux = tmp_path / "faux.png"
    faux.write_bytes(b"pas une image")
    with pytest.raises(ValueError, match="Aucune image valide"):
        ui.create_dataset("jeu", [faux], train_dir=train_dir, max_upload_mb=5)
    assert {p.name: p.read_bytes() for p in (train_dir / "jeu").iterdir()} == avant
    assert [p.name for p in train_dir.iterdir() if p.name.startswith(".envoi-")] == []


def test_list_datasets_ignore_les_dossiers_caches(train_dir):
    write_png(train_dir / "visible" / "1.png")
    write_png(train_dir / ".envoi-abc123" / "1.png")
    write_png(train_dir / ".cache" / "1.png")
    assert [d["name"] for d in ui.list_datasets(train_dir)] == ["visible"]
    assert [v for _, v in ui.dataset_choices(train_dir)] == ["visible"]


def test_create_dataset_envois_concurrents_valide_et_invalide(tmp_path, train_dir):
    import threading
    valides = [write_png(tmp_path / "ok" / f"v{i}.png", 300, seed=i) for i in range(4)]
    attendus = {p.name: p.read_bytes() for p in valides}
    faux = tmp_path / "ko" / "faux.png"
    faux.parent.mkdir()
    faux.write_bytes(b"pas une image")
    depart = threading.Barrier(2)
    resultats = {}

    def envoi(cle, fichiers):
        depart.wait()
        try:
            resultats[cle] = ui.create_dataset("commun", fichiers, train_dir=train_dir, max_upload_mb=5)
        except ValueError as e:
            resultats[cle] = e

    threads = [threading.Thread(target=envoi, args=("ok", valides)), threading.Thread(target=envoi, args=("ko", [faux]))]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not any(t.is_alive() for t in threads)
    assert isinstance(resultats["ko"], ValueError)
    folder, _ = resultats["ok"]
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == attendus          # fichiers du valide intacts
    assert sorted(p.name for p in train_dir.iterdir()) == ["commun"]               # aucun .envoi-* restant


# --- suivi avec beaucoup de jobs --------------------------------------------------------------

def beaucoup_de_jobs(store, n=250):
    import sqlite3
    ids = [store.submit(job_config(name=f"j{i}")) for i in range(n)]
    con = sqlite3.connect(str(store.path))
    con.execute("UPDATE jobs SET status = 'done'")
    con.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (ids[0],))
    con.commit()
    con.close()
    return ids


def test_suivi_le_job_en_echec_ancien_reste_visible(store):
    ids = beaucoup_de_jobs(store)
    visibles = ui.visible_jobs(store)
    assert ids[0] in [j.id for j in visibles]
    assert [j.id for j in visibles] == sorted((j.id for j in visibles), reverse=True)
    assert len(visibles) == ui.RECENT_JOBS + 1
    assert ids[0] in list(ui.jobs_table(store)["n°"])
    assert ids[0] in [v for _, v in ui.job_choices(store)]
    assert len(ui.job_choices(store)) == len(visibles) == len(ui.jobs_table(store))


# --- menus rafraîchis par session ------------------------------------------------------------

@pytest.fixture
def codecs_non_charges(monkeypatch):
    """Remet l'état partagé du registre de codecs à « jamais chargé » (restauré à la fin)."""
    monkeypatch.setattr(ui, "_codecs_loaded", None)


CHOIX = [("A", "a"), ("B", "b"), ("C", "c")]


def test_choice_update_garde_la_valeur_courante():
    u = ui.choice_update(CHOIX, "b")
    assert u["choices"] == CHOIX and u["value"] == "b"


@pytest.mark.parametrize("current", ["zzz", None])
def test_choice_update_valeur_disparue_prend_la_premiere(current):
    assert ui.choice_update(CHOIX, current)["value"] == "a"


def test_choice_update_liste_vide_donne_none():
    u = ui.choice_update([], "a")
    assert u["choices"] == [] and u["value"] is None


def test_codecs_stale():
    assert ui.codecs_stale({1}, None) is True
    assert ui.codecs_stale(set(), None) is True
    assert ui.codecs_stale({1, 2}, frozenset({1, 2})) is False
    assert ui.codecs_stale({1, 2}, frozenset({1})) is True
    assert ui.codecs_stale(set(), frozenset({1})) is True


def test_mark_codecs_loaded(codecs_non_charges):
    ui.mark_codecs_loaded([3, 1, 3])
    assert ui._codecs_loaded == frozenset({1, 3})
    assert not ui.codecs_stale({1, 3}, ui._codecs_loaded)


def test_codec_updates_un_seul_rechargement_par_changement(codecs_non_charges):
    appels = {"reload": 0, "menus": 0}

    def reload_fn(m):
        appels["reload"] += 1
        return ("R", m)

    def menus_fn(m):
        appels["menus"] += 1
        return ("M", m)

    assert ui.codec_updates({1}, "gris", reload_fn, menus_fn, 2) == ("R", "gris")
    assert appels == {"reload": 1, "menus": 0}
    assert ui.codec_updates({1}, "rgb", reload_fn, menus_fn, 2) == ("M", "rgb")      # même ensemble : relecture
    assert appels == {"reload": 1, "menus": 1}
    assert ui.codec_updates({1, 2}, "gris", reload_fn, menus_fn, 2) == ("R", "gris")  # nouveau job terminé
    assert appels == {"reload": 2, "menus": 1}


def test_codec_updates_sans_menus_fn_renvoie_des_updates_vides(codecs_non_charges):
    ui.mark_codecs_loaded({1})
    out = ui.codec_updates({1}, "gris", lambda m: pytest.fail("rechargement inattendu"), None, 4)
    assert isinstance(out, tuple) and len(out) == 4
    import gradio as gr
    assert all(o == gr.update() for o in out)


def _fonction(demo, api_name):
    fns = [f for f in demo.fns.values() if f.api_name == api_name]
    assert len(fns) == 1, f"{api_name} : {len(fns)} fonctions enregistrées"
    return fns[0].fn


def test_app_build_enregistre_load_et_select(store, tmp_path, monkeypatch, codecs_non_charges):
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "train_vide")
    from aidge_in_space import app
    demo = app.build()
    api = demo.get_api_info()
    assert "/on_load" in api["named_endpoints"] and "/on_train_tab" in api["named_endpoints"]
    assert _fonction(demo, "on_load") is not None


def test_app_codec_menus_meme_forme_que_reload_codecs(store, tmp_path, monkeypatch):
    from aidge_in_space import app
    from aidge_in_space.codecs import balle2017, discover
    vide = tmp_path / "ck_vide"
    vide.mkdir()
    monkeypatch.setattr(config, "CKPT_DIR", vide)
    monkeypatch.setattr(balle2017, "CKPT_DIR", vide)
    try:
        discover()
        for mode in ("gris", "rgb"):
            assert len(app.codec_menus(mode)) == len(app.reload_codecs(mode)) == 4
    finally:
        monkeypatch.undo()
        discover()


def test_session_neuve_voit_jeu_et_checkpoint_crees_apres_build(store, tmp_path, monkeypatch, codecs_non_charges):
    """Bout en bout sans réseau : build, puis création d'un jeu et d'une série terminée, puis callback load."""
    from aidge_in_space import app
    from aidge_in_space.codecs import balle2017, discover
    from aidge_in_space.training import loop
    train = tmp_path / "train"
    ck = store.path.parent.parent / "ckpts"
    ck.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "TRAIN_DIR", train)
    monkeypatch.setattr(config, "CKPT_DIR", ck)
    monkeypatch.setattr(balle2017, "CKPT_DIR", ck)
    try:
        discover()
        demo = app.build()
        on_load = _fonction(demo, "on_load")
        # avant : ni jeu ni série
        out = on_load("gris", None, None)
        assert out[0]["choices"] == [] and out[0]["value"] is None
        assert not any("Plage" in str(c) for c in out[6]["choices"])
        # après build : un jeu et un job terminé avec son checkpoint (init_from minuscule, aucun réseau)
        import torch
        from aidge_in_space.training import adapt
        split = write_split(train, "lune")
        init = tmp_path / "init.pt"
        small = adapt.build_model("factorized", 16, 24)
        cfg_init = FinetuneConfig(mode="rgb").to_cfg_dict()
        cfg_init.update(N=16, M=24)
        torch.save({"state_dict": small.state_dict(), "cfg": cfg_init,
                    "pruned": {"N": 16, "M": 24, "kept": {}, "from": "test"}}, init)
        cfg = FinetuneConfig(name="Plage", author="Z", split=str(split), init_from=str(init), crop=64,
                             batch_size=2, n_patches=8, steps=2, log_every=1, eval_every=2, save_every=2)
        jid = store.submit(cfg.to_job())
        job = store.claim_next("wt")
        loop.train(cfg, loop.checkpoint_path(cfg, job.id, ck), device=torch.device("cpu"),
                   run_info={"job_id": job.id, "name": "Plage", "author": "Z", "commit": ""})
        store.finish(jid, "done")
        out = on_load("gris", None, None)
        assert [v for _, v in out[0]["choices"]] == ["lune"] and out[0]["value"] == "lune"
        assert len(out[1]) == 3                                              # aperçu du jeu choisi (3 dossiers)
        assert any(v == jid for _, v in out[2]["choices"])                   # job visible dans Suivre
        assert out[2]["value"] == jid                                        # et sélectionné d'office
        assert out[5] == {jid}
        libelles = [str(c) for upd in out[6:9] for c in (upd.get("choices") or [])]
        assert any("Plage" in c for c in libelles), libelles                 # série dans les menus de codecs
        assert "Plage" in out[9]                                             # tableau Markdown des codecs
        # une seconde session, même ensemble : relecture sans nouvelle découverte
        monkeypatch.setattr(app, "reload_codecs", lambda m: pytest.fail("rechargement inattendu"), raising=True)
        out2 = on_load("gris", None, None)
        assert any("Plage" in str(c) for upd in out2[6:9] for c in (upd.get("choices") or []))
        # « Tester ce modèle » : retrouve la série et le niveau du job, en mode gris d'après le modèle
        store.set_ckpt_path(jid, str(loop.checkpoint_path(cfg, jid, ck)))
        modele, niveau, refs = app.open_model(store.get(jid).ckpt_path)
        assert "plage" in modele["value"] and app.model_mode(modele["value"]) == "gris"
        assert app.model_choices()[0][1] == modele["value"]                  # les modèles entraînés ici d'abord
        assert niveau["value"] == 0 and set(refs["value"]) == set(app.REFERENCE_KEYS)
        assert modele["value"] not in [v for _, v in refs["choices"]]
        # onglet Tester, avec une image importée : original, modèle, erreur, puis une référence
        img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8))
        galerie, zooms, mesures = app.run_test(None, None, img, modele["value"], 0, ["jpeg"], "torch", False, 50, 50,
                                               progress=lambda *a, **k: None)
        assert len(galerie) == 4 and len(zooms) == 3 and list(mesures["codec"])[1] == "JPEG"
    finally:
        monkeypatch.undo()
        discover()


def test_open_model_sans_checkpoint_refuse(codecs_non_charges):
    import gradio as gr
    from aidge_in_space import app
    for chemin in (None, "outputs/checkpoints/absent_run999.pt"):
        with pytest.raises(gr.Error):
            app.open_model(chemin)


def test_model_updates_sans_modele():
    from aidge_in_space import app
    niveau, refs = app.model_updates(None)
    assert niveau["choices"] == [] and niveau["value"] is None
    assert refs["choices"] == [] and refs["value"] == []


def test_curseur_nombre_d_images_jamais_degenere():
    from aidge_in_space.app import image_count_slider
    assert image_count_slider(0) == {"maximum": 2, "value": 1}
    assert image_count_slider(1) == {"maximum": 2, "value": 1}
    assert image_count_slider(24) == {"maximum": 24, "value": 4}


# --- catalogue de jeux téléchargeables ------------------------------------------------------

def fake_entry(tmp_path, archive, key="jeu-test", n_images=2):
    """Entrée de catalogue qui pointe sur un fichier local : aucun accès réseau."""
    data = archive.read_bytes()
    return CatalogEntry(key=key, label="Jeu de test", description="d", license="l", source="s", url=archive.as_uri(),
                        sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), unpacked_mb=1,
                        n_images=n_images)


def make_tar(path, members):
    with tarfile.open(path, "w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


def test_catalogue_coherent():
    assert len(CATALOG) >= 4
    for key, e in CATALOG.items():
        assert key == e.key == ui.safe_name(key)
        if e.repo_id:                   # dataset Hugging Face : épinglé par sa révision
            assert re.fullmatch(r"[0-9a-f]{40}", e.revision)
        for item in () if e.repo_id else e.files or (e,):    # archive unique, ou liste de fichiers (PCAM)
            assert item.url.startswith("https://")
            assert re.fullmatch(r"[0-9a-f]{64}", item.sha256)
        assert e.size_bytes > 0 and e.unpacked_mb > 0 and e.n_images > 0
        assert e.license and e.source
    assert ui.catalog_choices()[0][1] == next(iter(CATALOG))
    assert str(CATALOG["mars-curiosity"].n_images) in ui.catalog_details("mars-curiosity")
    assert "Conseil" in ui.catalog_details("mars-curiosity")
    assert ui.catalog_details("inconnu") == ""


def test_install_zip_cree_le_jeu_et_ne_retelecharge_pas(tmp_path, train_dir, monkeypatch):
    z = make_zip(tmp_path / "a.zip", {"x/a.png": png_bytes(300), "y/b.PNG": png_bytes(300, 1), "lisezmoi.txt": b"x"})
    entry = fake_entry(tmp_path, z)
    monkeypatch.setitem(CATALOG, entry.key, entry)
    steps = []
    folder, messages, installed = ui.install_catalog_dataset(entry.key, train_dir, lambda f, d: steps.append(f))
    assert installed and messages == []
    assert folder == train_dir / entry.key
    assert sorted(p.name for p in folder.iterdir()) == ["a.png", "b.png"]
    assert sorted(p.name for p in train_dir.iterdir()) == [entry.key]     # plus de dossier de préparation
    assert steps[-2] == 1 and steps[-1] is None
    z.unlink()                                                            # la source a disparu : aucun accès
    assert ui.install_catalog_dataset(entry.key, train_dir) == (folder, [], False)


def test_install_tar_et_petites_images_signalees(tmp_path, train_dir, monkeypatch):
    t = make_tar(tmp_path / "a.tgz", {"d/a.JPEG": png_bytes(300), "d/petite.png": png_bytes(32), "d/n.csv": b"x"})
    entry = fake_entry(tmp_path, t)
    monkeypatch.setitem(CATALOG, entry.key, entry)
    folder, messages, _ = ui.install_catalog_dataset(entry.key, train_dir)
    assert sorted(p.name for p in folder.iterdir()) == ["a.jpeg", "petite.png"]
    assert len(messages) == 1 and "sera agrandie" in messages[0]


def test_install_empreinte_ou_taille_fausse_refusee(tmp_path, train_dir, monkeypatch):
    z = make_zip(tmp_path / "a.zip", {"a.png": png_bytes(300)})
    good = fake_entry(tmp_path, z)
    for bad in (dataclasses.replace(good, sha256="0" * 64),
                dataclasses.replace(good, size_bytes=good.size_bytes - 1),
                dataclasses.replace(good, size_bytes=good.size_bytes + 1)):
        monkeypatch.setitem(CATALOG, bad.key, bad)
        with pytest.raises(ValueError, match="pas celui attendu"):
            ui.install_catalog_dataset(bad.key, train_dir)
        assert list(train_dir.iterdir()) == []                            # rien d'installé, rien qui traîne


def test_install_reprend_apres_arret_brutal(tmp_path, train_dir, monkeypatch):
    z = make_zip(tmp_path / "a.zip", {"a.png": png_bytes(300)})
    entry = fake_entry(tmp_path, z)
    monkeypatch.setitem(CATALOG, entry.key, entry)
    stale = train_dir / f"{ui.STAGING_PREFIX}telechargement-{entry.key}"
    stale.mkdir(parents=True)
    (stale / "archive").write_bytes(b"reste d'un essai interrompu")
    folder, _, installed = ui.install_catalog_dataset(entry.key, train_dir)
    assert installed and not stale.exists()
    assert [p.name for p in folder.iterdir()] == ["a.png"]


def test_install_erreurs_converties_en_message(tmp_path, train_dir, monkeypatch):
    with pytest.raises(ValueError, match="Choisissez"):
        ui.install_catalog_dataset(None, train_dir)
    z = make_zip(tmp_path / "a.zip", {"a.png": png_bytes(300)})
    entry = dataclasses.replace(fake_entry(tmp_path, z), url=(tmp_path / "absent.zip").as_uri())
    monkeypatch.setitem(CATALOG, entry.key, entry)
    with pytest.raises(ValueError, match="Échec du téléchargement"):
        ui.install_catalog_dataset(entry.key, train_dir)
    assert list(train_dir.iterdir()) == []


def test_install_refuse_si_disque_plein(tmp_path, train_dir, monkeypatch):
    z = make_zip(tmp_path / "a.zip", {"a.png": png_bytes(300)})
    entry = fake_entry(tmp_path, z)
    monkeypatch.setitem(CATALOG, entry.key, entry)
    monkeypatch.setattr(ui.shutil, "disk_usage", lambda _: types.SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="Pas assez de place"):
        ui.install_catalog_dataset(entry.key, train_dir)


def test_extract_tar_securise(tmp_path):
    p = tmp_path / "a.tar"
    with tarfile.open(p, "w") as t:
        for name, data in {"../../evil.png": png_bytes(), "/abs/b.png": png_bytes(seed=1)}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("lien.png")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        t.addfile(link)
    dest = tmp_path / "out"
    written, _ = ui.extract_tar(p, dest, 10_000_000)
    assert sorted(w.name for w in written) == ["b.png", "evil.png"]
    assert all(w.parent == dest for w in written)
    assert not (tmp_path.parent / "evil.png").exists()


def test_extract_tar_limites_et_archive_illisible(tmp_path):
    p = make_tar(tmp_path / "a.tgz", {f"{i}.png": png_bytes(64, i) for i in range(3)})
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="taille décompressée"):
        ui.extract_tar(p, dest, 100)
    assert list(dest.iterdir()) == []
    with pytest.raises(ValueError, match="plus de 2 fichiers"):
        ui.extract_tar(p, dest, 10_000_000, max_files=2)
    assert list(dest.iterdir()) == []
    bad = tmp_path / "bad.tgz"
    bad.write_bytes(b"pas une archive")
    with pytest.raises(ValueError, match="illisible"):
        ui.extract_tar(bad, dest, 1000)


# --- onglet Fine-tuner : récupération, ligne de base, historique ---------------------------------

def test_recuperation_demande_un_checkpoint(store, train_dir, tmp_path):
    label = ui.RECOVERY_PRESET
    assert ui.needs_init_from(label) and not ui.needs_init_from("Personnalisé") and not ui.needs_init_from(None)
    v = ui.preset_values(label)
    assert v["steps"] == 5000 and v["lr"] == 5e-5
    with pytest.raises(ValueError, match="fine-tuné de départ"):
        launch(store, train_dir, preset=label, lambdas=[])
    (jid,) = launch(store, train_dir, preset=label, lambdas=[], init_from="outputs/checkpoints/bmshj2018-x_ft1.pt")
    assert store.get(jid).config["init_from"].endswith("bmshj2018-x_ft1.pt")
    (other,) = launch(store, train_dir, init_from="ignoré", lambdas=[])          # hors récupération : ignoré
    assert not store.get(other).config.get("init_from")


def _save_ck(path, **extra):
    """! @brief Écrit un petit checkpoint lisible avec weights_only=True."""
    import torch
    torch.save({"state_dict": {"w": torch.zeros(1)}, **extra}, path)


def test_finetuned_choices(tmp_path):
    _save_ck(tmp_path / "bmshj2018-factorized_c1_N128_ft3.pt", roundtrip={"ok": True, "bpp": 0.3, "symbols": 10})
    _save_ck(tmp_path / "bmshj2018-factorized_c1_N64_ft4.pt", pruned={"N": 64, "M": 192, "kept": {}, "from": "x.pt"})
    _save_ck(tmp_path / "bmshj2018-factorized_c1_N128_ft5.pt")                              # périodique : ni l'un ni l'autre
    _save_ck(tmp_path / "bmshj2018-factorized_c1_N128_ft6.pt", pruned=None, roundtrip={"ok": False})
    _save_ck(tmp_path / "bls2017_c1_N128.pt", roundtrip={"ok": True})                       # ancien format : hors motif
    (tmp_path / "bmshj2018-hyperprior_ft1.pt").write_bytes(b"x")                           # illisible
    choices = ui.finetuned_choices(tmp_path)
    assert [Path(v).name for _, v in choices] == ["bmshj2018-factorized_c1_N128_ft3.pt", "bmshj2018-factorized_c1_N64_ft4.pt"]
    assert "vérifié" in choices[0][0] and "élagué N64 M192" in choices[1][0]
    assert ui.finetuned_choices(tmp_path / "absent") == []


def test_lancement_rgb_hyperprior(store, train_dir):
    (jid,) = launch(store, train_dir, mode="rgb", base="hyperprior", quality=3, lambdas=[])
    c = store.get(jid).config
    assert (c["mode"], c["base"], c["quality"], c["in_ch"]) == ("rgb", "hyperprior", 3, 3)
    with pytest.raises(ValueError, match="mode gris"):
        launch(store, train_dir, mode="rgb", base="hyperprior", split_mode="gris")


def test_echelle_suit_le_contrat(store, train_dir):
    ids = launch(store, train_dir, mode="rgb", base="hyperprior", preset="Échelle de débit minimal (5 modèles)", lambdas=[])
    cfgs = [store.get(i).config for i in ids]
    assert [(c["quality"], c["lmbda"]) for c in cfgs] == [(1, 0.0018), (1, 0.0009), (1, 0.00045), (2, 0.0035), (3, 0.0067)]
    assert {(c["name"], c["mode"], c["base"]) for c in cfgs} == {("lune-lro", "rgb", "hyperprior")}
    assert ui.preset_values("Échelle de débit minimal (5 modèles)")["quality"] == 1


def test_recuperation_propose_les_elagues(tmp_path):
    _save_ck(tmp_path / "bmshj2018-factorized_c1_N64_ft4.pt", pruned={"N": 64, "M": 192, "kept": {}, "from": "x.pt"})
    assert "roundtrip" not in __import__("torch").load(tmp_path / "bmshj2018-factorized_c1_N64_ft4.pt", weights_only=True)
    assert len(ui.finetuned_choices(tmp_path)) == 1


def test_echelle_de_debit_cree_une_serie(store, train_dir):
    ids = launch(store, train_dir, preset="Échelle de débit minimal (5 modèles)", lambdas=[0.5])
    assert len(ids) == 5 and {store.get(i).name for i in ids} == {"lune-lro"}


def test_ligne_du_modele_de_base():
    metrics = [{"kind": "train", "step": 1, "loss": 1.0, "bpp": 0.5, "psnr": 20.0},
               {"kind": "eval", "step": 0, "bpp": 0.4, "psnr": 25.0, "ms_ssim": 0.9, "reference": "base", "source": "val"},
               {"kind": "eval", "step": 10, "bpp": 0.3, "psnr": 27.0, "ms_ssim": 0.95, "source": "val"}]
    ev, base = ui.split_eval(metrics)
    assert [m["step"] for m in ev] == [10] and base["psnr"] == 25.0
    fig = ui._curves(metrics)
    assert len(fig.axes) == 4                                        # perte, débit, PSNR, MS-SSIM
    for ax in fig.axes[1:]:
        assert any(line.get_label() == ui.BASE_LINE_LABEL for line in ax.lines)
    assert not any(line.get_label() == ui.BASE_LINE_LABEL for line in fig.axes[0].lines)
    sans = ui._curves([m for m in metrics if m["kind"] == "train"])
    assert len(sans.axes) == 3
    no_ssim = [{**m, "ms_ssim": None} if m["kind"] == "eval" else m for m in metrics]
    assert len(ui._curves(no_ssim).axes) == 3


def legacy_job(store):
    """Job sans clé base : un ancien entraînement Ballé 2017."""
    jid = store.submit({"name": "ancien", "author": "", "in_ch": 1, "N": 8, "lmbda": 2048, "steps": 10})
    store.cancel(jid)
    return jid


def test_historique_lisible_et_non_relancable(store):
    jid = legacy_job(store)
    assert ui.LEGACY_LABEL in ui.jobs_table(store)["nom"].iloc[0]
    assert ui.LEGACY_LABEL in ui.job_choices(store)[0][0]
    fig, _, summary = ui.job_details(store, jid)
    assert fig is not None and ui.LEGACY_LABEL in summary
    with pytest.raises(ValueError, match="historique"):
        ui.requeue_job(store, jid)
    assert store.get(jid).status == "cancelled"
    new = store.submit(job_config(name="neuf"))
    assert ui.LEGACY_LABEL not in ui.job_title(store.get(new))
