"""Tests de l'augmentation et des époques du fine-tuning : python -m pytest tests/test_augment.py

Tout tourne sur CPU, sans réseau, avec des tuiles générées et des poids aléatoires (init_from local).
Contrat : docs/conception_finetuning.md et le lot « Augmentation et boucle » de la branche feature/viveris.
"""
import dataclasses
import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from aidge_in_space import config, splits
from aidge_in_space.training import ConfigError, FinetuneConfig, adapt, augment, loop

CPU = torch.device("cpu")
## Petite architecture des tests.
SMALL = (16, 24)


@dataclasses.dataclass(frozen=True)
class SplitPlus(splits.Split):
    """Split avec les champs test_set et crop (ajoutés au Split par le lot plateforme ; redéclarés ici)."""

    test_set: str = ""
    crop: int = 0


def tiles(folder, n, seed=0, rgb=True, size=64, gray=False):
    """Écrit n tuiles PNG texturées ; gray=True : trois canaux égaux (image grise en RGB)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    out = []
    for i in range(n):
        g = np.clip(xx * 2 + yy + 30 * i + rng.normal(0, 20, (size, size)), 0, 255).astype(np.uint8)
        img = np.stack([g, g, g] if gray else [g, np.roll(g, 5, axis=0), 255 - g], axis=-1) if rgb else g
        path = folder / f"{folder.name}_{i:03d}.png"
        Image.fromarray(img).save(path)
        out.append(path)
    return out


def init_checkpoint(path, base="factorized", in_ch=3):
    """Checkpoint « élagué » minuscule (poids aléatoires perturbés) utilisé comme init_from."""
    model = adapt.build_model(base, *SMALL, in_ch)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    cfg = FinetuneConfig(base=base, mode="gris" if in_ch == 1 else "rgb").to_cfg_dict()
    cfg.update(N=SMALL[0], M=SMALL[1])
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "history": {}, "step": 0,
                "run": {"job_id": None, "name": "init"}, "parent": None,
                "pruned": {"N": SMALL[0], "M": SMALL[1], "kept": {}, "from": "aléatoire"}}, path)
    return path


@pytest.fixture
def tile_split(tmp_path, monkeypatch):
    """Jeu de tuiles 64 x 64 par source et split de mode « tous » (crop 64) servi à _pick_data."""
    root = tmp_path / "train"
    monkeypatch.setattr(config, "TRAIN_DIR", root)
    for i in range(3):
        tiles(root / "jeu" / f"src{i}", 4, seed=i)
    tiles(root / "jeu" / "grise", 2, seed=7, gray=True)
    for i in range(3, 6):
        tiles(root / "jeu" / f"src{i}", 10, seed=i)
    split = SplitPlus("tuiles", "tous", ("jeu/src0", "jeu/src1", "jeu/src2", "jeu/grise"),
                      ("jeu/src3", "jeu/src4", "jeu/src5"), (), test_set="jeu-test", crop=64)
    monkeypatch.setattr(loop, "load_split", lambda path: split)
    monkeypatch.setattr(loop, "validate_split", lambda s, root=None: s)
    return split


def tiny(tmp_path, **kw):
    """Configuration minuscule sur le split de tuiles : 3 pas, crop 64."""
    base = dict(name="aug", split="splits/tuiles.json", init_from=str(init_checkpoint(tmp_path / "init.pt")),
                mode="rgb", steps=3, batch_size=2, crop=64, n_patches=4, log_every=1, eval_every=2, save_every=100)
    base.update(kw)
    return FinetuneConfig(**base)


def all_on(**over):
    """Réglage avec toutes les techniques actives, p = 1 et une force moyenne."""
    d = augment.default_augment()
    for t in augment.TECHNIQUES:
        d[t.key] = {"on": True, "p": 1.0,
                    "strength": (t.strength_min + t.strength_max) / 2 if t.has_strength else 0.0}
    d.update(over)
    return augment.validate_augment(d)


def only(key, p=1.0, strength=None):
    """Réglage où seule la technique key est active."""
    d = augment.no_augment()
    t = augment.BY_KEY[key]
    d[key] = {"on": True, "p": p, "strength": t.strength_max if strength is None and t.has_strength
              else (strength or 0.0)}
    return augment.validate_augment(d)


def batch(c=3, b=6, side=64, seed=0):
    """Lot float aléatoire dans [0, 1]."""
    return torch.rand(b, c, side, side, generator=torch.Generator().manual_seed(seed))


# --- réglage et validation ------------------------------------------------------------------

def test_reglage_par_defaut_et_normalisation():
    d = augment.default_augment()
    assert d["factor"] == 1 and list(d)[1:] == [t.key for t in augment.TECHNIQUES]
    assert {k for k in d if k != "factor" and d[k]["on"]} == {"hflip", "vflip", "rot90"}
    assert augment.validate_augment(None) == d
    part = augment.validate_augment({"factor": 4.0, "rotate": {"on": True}, "noise": {"strength": 3}})
    assert part["factor"] == 4 and isinstance(part["factor"], int)
    assert part["rotate"] == {"on": True, "p": 0.5, "strength": 15.0}
    assert part["noise"] == {"on": False, "p": 0.5, "strength": 3.0} and part["hflip"]["on"] is True
    assert augment.validate_augment(part) == part                        # idempotent
    assert all(not v["on"] for k, v in augment.no_augment().items() if k != "factor")
    leg = augment.legacy_augment()
    assert {k for k in leg if k != "factor" and leg[k]["on"]} == {"hflip", "vflip"}


@pytest.mark.parametrize("bad", [{"factor": 0}, {"factor": 101}, {"factor": 1.5}, {"factor": True},
                                 {"hflip": {"p": 1.5}}, {"hflip": {"on": 1}}, {"hflip": {"strength": 2}},
                                 {"rotate": {"strength": 181}}, {"noise": {"strength": -1}},
                                 {"blur": {"strength": float("nan")}}, {"inconnue": {}}, {"hue": {"x": 1}},
                                 {"gamma": True}, []])
def test_reglage_invalide(bad):
    with pytest.raises(ConfigError):
        augment.validate_augment(bad)


def test_bornes_et_libelles_complets():
    for t in augment.TECHNIQUES:
        assert t.label and t.help and set(t.modes) <= {"gris", "rgb"}
        if t.has_strength:
            assert t.strength_min <= t.strength <= t.strength_max and t.unit
        else:
            assert t.strength == 0.0 and t.strength_min is None
    assert augment.BY_KEY["saturation"].modes == ("rgb",) and augment.BY_KEY["gamma"].modes == ("gris",)


def test_config_aller_retour(tmp_path):
    aug = all_on(factor=3)
    cfg = FinetuneConfig(name="a", augment=aug)
    assert cfg.augment == aug
    assert FinetuneConfig.from_dict(cfg.to_dict()) == cfg
    p = tmp_path / "c.yaml"
    cfg.to_yaml(p)
    assert FinetuneConfig.from_yaml(p) == cfg
    assert FinetuneConfig.from_job(json.loads(json.dumps(cfg.to_job()))).augment == aug     # via la base (JSON)
    d = cfg.to_dict()
    d["augment"]["rotate"]["on"] = False                 # to_dict rend une copie
    assert cfg.augment["rotate"]["on"] is True
    path = tmp_path / "ck.pt"
    torch.save({"cfg": cfg.to_cfg_dict()}, path)
    assert torch.load(path, weights_only=True)["cfg"]["augment"] == aug
    assert FinetuneConfig().augment == augment.default_augment()
    with pytest.raises(ConfigError, match="augment"):
        FinetuneConfig(augment={"factor": 0})


def test_ancien_job_sans_cle_garde_les_seuls_miroirs():
    job = FinetuneConfig(name="v").to_job()
    del job["augment"]
    assert FinetuneConfig.from_job(job).augment == augment.legacy_augment()
    d = FinetuneConfig(name="v").to_dict()
    del d["augment"]
    assert FinetuneConfig.from_dict(d).augment == augment.default_augment()   # YAML nouveau : défaut


# --- transformations ------------------------------------------------------------------------

@pytest.mark.parametrize("mode, c", [("rgb", 3), ("gris", 1)])
def test_memes_transformations_a_graine_egale(mode, c):
    x, aug = batch(c), all_on()
    a = augment.augment_batch(x, aug, mode, augment.step_generator(5, 12))
    b = augment.augment_batch(x, aug, mode, augment.step_generator(5, 12))
    assert torch.equal(a, b) and not torch.equal(a, x)
    assert not torch.equal(a, augment.augment_batch(x, aug, mode, augment.step_generator(5, 13)))
    assert not torch.equal(a, augment.augment_batch(x, aug, mode, augment.step_generator(6, 12)))
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1


def test_activer_une_technique_ne_change_pas_les_tirages_des_autres():
    x = batch()
    ref = augment.augment_batch(x, only("hflip", 0.5), "rgb", augment.step_generator(1, 1))
    both = augment.validate_augment({**only("hflip", 0.5), "saturation": {"on": True, "p": 1.0, "strength": 0.0}})
    assert torch.allclose(augment.augment_batch(x, both, "rgb", augment.step_generator(1, 1)), ref, atol=1e-6)


def test_quart_de_tour_exact_et_aller_retour():
    x = (batch() * 255).round() / 255
    for k in (1, 2, 3):
        assert torch.equal(torch.rot90(torch.rot90(x, k, (-2, -1)), -k, (-2, -1)), x)
    y = augment.augment_batch(x, only("rot90"), "rgb", augment.step_generator(0, 3))
    for i in range(len(x)):
        rots = [torch.rot90(x[i], k, (-2, -1)) for k in (1, 2, 3)]
        assert any(torch.equal(y[i], r) for r in rots)                  # au pixel près, sans interpolation
    for key in ("hflip", "vflip"):
        y = augment.augment_batch(x, only(key), "rgb", augment.step_generator(0, 3))
        assert torch.equal(y, x.flip(-1 if key == "hflip" else -2))


def test_quart_de_tour_sur_lot_non_carre_reste_un_demi_tour():
    x = torch.rand(4, 1, 32, 48)
    y = augment.augment_batch(x, only("rot90"), "gris", augment.step_generator(0, 1))
    assert torch.equal(y, torch.rot90(x, 2, (-2, -1)))


def test_saturation_et_teinte_ignorees_en_gris_gamma_en_rgb():
    x = batch(1)
    for key in ("saturation", "hue"):
        assert torch.equal(augment.augment_batch(x, only(key), "gris", augment.step_generator(0, 1)), x)
        x3 = batch(3)
        assert not torch.equal(augment.augment_batch(x3, only(key), "rgb", augment.step_generator(0, 1)), x3)
    x3 = batch(3)
    assert torch.equal(augment.augment_batch(x3, only("gamma"), "rgb", augment.step_generator(0, 1)), x3)
    assert not torch.equal(augment.augment_batch(x, only("gamma"), "gris", augment.step_generator(0, 1)), x)
    assert [t.key for t in augment.active(all_on(), "gris")].count("saturation") == 0


@pytest.mark.parametrize("key", [t.key for t in augment.TECHNIQUES])
def test_chaque_technique_agit_et_p_nul_ne_fait_rien(key):
    mode = "gris" if key == "gamma" else "rgb"
    x = batch(1 if mode == "gris" else 3)
    assert not torch.equal(augment.augment_batch(x, only(key), mode, augment.step_generator(0, 2)), x)
    assert torch.equal(augment.augment_batch(x, only(key, p=0.0), mode, augment.step_generator(0, 2)), x)


def draws(seed, step, b):
    """Tirages de augment_batch pour (seed, step) : quatre vecteurs par technique, dans l'ordre de TECHNIQUES."""
    g = augment.step_generator(seed, step)
    return {t.key: [torch.rand(b, generator=g) for _ in range(4)] for t in augment.TECHNIQUES}


@pytest.mark.parametrize("h, w", [(48, 48), (32, 48), (48, 32)])
def test_rotation_libre_fait_tourner_le_contenu(h, w):
    """Dégradé linéaire : au centre, l'image tournée vaut exactement le dégradé tourné (en pixels, même non carré)."""
    b, s, a_x, a_y = 3, 40.0, 0.004, 0.006
    yc = torch.arange(h, dtype=torch.float32)[:, None] + 0.5 - h / 2
    xc = torch.arange(w, dtype=torch.float32)[None, :] + 0.5 - w / 2
    x = (0.5 + a_x * xc + a_y * yc).expand(b, 1, h, w).contiguous()
    y = augment.augment_batch(x, only("rotate", strength=s), "gris", augment.step_generator(2, 7))
    angles = (-s + 2 * s * draws(2, 7, b)["rotate"][1]) * np.pi / 180
    inside = (xc ** 2 + yc ** 2).sqrt() < min(h, w) / 2 - 2
    for i in range(b):
        cos, sin = torch.cos(angles[i]), torch.sin(angles[i])
        expected = 0.5 + a_x * (cos * xc - sin * yc) + a_y * (sin * xc + cos * yc)
        assert torch.allclose(y[i, 0][inside], expected.expand(h, w)[inside], atol=1e-5)
        assert not torch.allclose(y[i, 0][inside], x[i, 0][inside], atol=1e-3)   # le contenu a bien tourné
    flat = augment.augment_batch(torch.full((2, 1, h, w), 0.5), only("rotate", strength=45), "gris",
                                 augment.step_generator(0, 1))
    assert torch.allclose(flat, torch.full_like(flat, 0.5), atol=1e-5)          # coins par réflexion, jamais noirs


def test_couleurs_ecretees_a_chaque_etape():
    """La moyenne du contraste est prise sur l'image déjà écrêtée par la luminosité (comme torchvision)."""
    x = batch(3) * 0.5 + 0.5
    aug = augment.validate_augment({**augment.no_augment(), "brightness": {"on": True, "p": 1.0, "strength": 1.0},
                                    "contrast": {"on": True, "p": 1.0, "strength": 1.0}})
    y = augment.augment_batch(x, aug, "rgb", augment.step_generator(4, 2))
    d = draws(4, 2, len(x))
    y1 = (x * (2 * d["brightness"][1]).view(-1, 1, 1, 1)).clamp(0, 1)
    mean = (0.299 * y1[:, 0:1] + 0.587 * y1[:, 1:2] + 0.114 * y1[:, 2:3]).mean(dim=(1, 2, 3), keepdim=True)
    expected = ((y1 - mean) * (2 * d["contrast"][1]).view(-1, 1, 1, 1) + mean).clamp(0, 1)
    assert torch.allclose(y, expected, atol=1e-6)


# --- époques --------------------------------------------------------------------------------

def test_epoque_sans_remise_et_resume():
    n, factor, bs, seed = 10, 3, 4, 9
    seen = []
    for step in range(1, 16):                                   # 60 exemples = 2 époques exactement
        idx, epoch = augment.batch_indices(step, bs, n, factor, seed)
        seen.extend(idx.tolist())
        assert epoch == augment.epoch_of_step(step, bs, n, factor)
    assert np.bincount(seen[:30], minlength=n).tolist() == [factor] * n
    assert np.bincount(seen[30:], minlength=n).tolist() == [factor] * n
    assert seen[:30] != seen[30:]                               # nouvelle permutation par époque
    assert augment.batch_indices(8, bs, n, factor, seed)[1] == 2 # pas 8 : exemples 28 à 31, à cheval
    s = augment.epoch_summary(9584, 4, 20_000, 8)
    assert (s["examples_per_epoch"], s["examples_seen"]) == (38_336, 160_000)
    assert s["epochs"] == pytest.approx(160_000 / 38_336) and "9584" in s["text"]
    assert "quel que soit le facteur" in s["text"] and "20000 pas" in s["text"]
    assert augment.epoch_summary(9584, 8, 20_000, 8)["examples_seen"] == s["examples_seen"]   # même durée
    assert augment.epoch_summary(0, 1, 10, 8)["epochs"] == 0.0


def test_taille_de_banque_annoncee_egale_a_la_banque_construite(tmp_path):
    files = tiles(tmp_path / "t", 30)
    stats = {}
    bank = loop.build_patch_bank(files, 8, 64, 3, CPU, seed=0, stats=stats)
    assert stats["tiles"] is True and augment.bank_size(30, 8, stats["tiles"]) == len(bank) == 30
    assert augment.bank_size(5, 20, True) == len(loop.build_patch_bank(files[:5], 20, 64, 3, CPU, seed=0)) == 5
    big = tiles(tmp_path / "g", 3, size=96)
    stats = {}
    bank = loop.build_patch_bank(big, 7, 64, 3, CPU, seed=0, stats=stats)
    assert stats["tiles"] is False and augment.bank_size(3, 7, False) == len(bank) == 7
    assert augment.bank_size(9584, 8000, loop.all_tiles(files, 64)) == 9584


# --- données et boucle ----------------------------------------------------------------------

def test_banque_garde_toutes_les_tuiles(tmp_path):
    files = tiles(tmp_path / "t", 30)
    bank = loop.build_patch_bank(files, 8, 64, 3, CPU, seed=0)
    assert len(bank) == 30
    ref = {np.asarray(Image.open(f)).transpose(2, 0, 1).tobytes() for f in files}
    assert {b.numpy().tobytes() for b in bank} == ref            # chaque tuile exactement une fois
    assert len(loop.build_patch_bank(files[:5], 20, 64, 3, CPU, seed=0)) == 5    # pas de copies identiques
    assert len(loop.build_patch_bank(files, 8, 64, 3, CPU, seed=0, keep_all_tiles=False)) == 8


def test_split_tous_crop_et_validation_repartie(tile_split, tmp_path):
    split, train_rgb, val = loop._pick_data(tiny(tmp_path))
    assert not any("grise" in str(p) for p in train_rgb) and len(train_rgb) == 12   # grises écartées en RGB
    _, train_gray, _ = loop._pick_data(tiny(tmp_path, mode="gris", init_from=""))
    assert len(train_gray) == 14
    sources = {p.parent.name for p in val}
    assert sources == {"src3", "src4", "src5"} and len(val) == 24
    for s in sources:
        names = sorted(p.name for p in val if p.parent.name == s)
        assert names != [f"{s}_{i:03d}.png" for i in range(len(names))]                  # pas les premières
    with pytest.raises(ConfigError, match="64 px"):
        loop._pick_data(tiny(tmp_path, crop=128))


def test_validation_une_tuile_par_source_et_plafond():
    groups = [[f"s{i}_{j}" for j in range(24)] for i in range(40)]
    val = loop.spread_sample(groups, max(loop.MAX_VAL_IMAGES, 40))
    assert len(val) == 40 and {v.split("_")[0] for v in val} == {f"s{i}" for i in range(40)}
    many = [[f"s{i}_0"] for i in range(100)]
    val = loop.spread_sample(many, loop.MAX_VAL_GROUPS)
    assert len(val) == len(set(val)) == loop.MAX_VAL_GROUPS
    assert loop.spread_sample([["a", "b"], ["c"]], 10) == ["a", "b", "c"]
    one = loop.spread_sample([list(range(100))], 24)
    assert len(set(one)) == 24 and one[0] > 0 and one[-1] > 90


def test_validation_jamais_augmentee_et_ms_ssim_absent_sur_tuiles(tile_split, tmp_path, monkeypatch):
    real_aug, real_eval = loop.augment_batch, loop.evaluate
    calls, evals = [], []

    def spy_aug(x, aug, mode, gen):
        calls.append(x.shape)
        return real_aug(x, aug, mode, gen)

    def spy_eval(model, base, images, device, mode, real=False):
        evals.append([im.copy() for im in images])
        return real_eval(model, base, images, device, mode, real=real)

    monkeypatch.setattr(loop, "augment_batch", spy_aug)
    monkeypatch.setattr(loop, "evaluate", spy_eval)
    seen = []
    cfg = tiny(tmp_path, augment=all_on(noise={"on": True, "p": 1.0, "strength": 25.0}))
    res = loop.train(cfg, loop.checkpoint_path(cfg, None, tmp_path / "ck"), device=CPU,
                     on_metrics=lambda s, d: seen.append((s, d)))
    assert res.status == "done" and len(calls) == cfg.steps and all(s[0] == cfg.batch_size for s in calls)
    _, _, val_paths = loop._pick_data(cfg)
    files = [np.asarray(Image.open(p).convert("RGB")) for p in val_paths]
    assert all(len(e) == len(files) and all(np.array_equal(a, b) for a, b in zip(e, files)) for e in evals)
    assert res.final_eval["ms_ssim"] is None and res.history["eval_ms_ssim"] == [None, None, None]
    train_metrics = [d for _, d in seen if d["kind"] == "train"]
    assert train_metrics and all(d["epoch"] >= 1 for d in train_metrics)
    ck = torch.load(res.ckpt_path, weights_only=True)
    assert ck["cfg"]["augment"] == cfg.augment and ck["roundtrip"]["ok"] is True


def test_reprise_rejoue_les_memes_lots(tile_split, tmp_path, monkeypatch):
    real_forward = loop.forward_train
    seen = []
    monkeypatch.setattr(loop, "forward_train", lambda m, x, amp=False: seen.append(x.clone()) or real_forward(m, x, amp))
    cfg = tiny(tmp_path, steps=4, save_every=1, augment=all_on(factor=2))
    loop.train(cfg, tmp_path / "a.pt", device=CPU)
    full = list(seen)
    seen.clear()
    calls = iter([False, True])
    res = loop.train(cfg, tmp_path / "b.pt", device=CPU, should_stop=lambda: next(calls))
    assert res.status == "cancelled" and res.step == 2
    loop.train(cfg, tmp_path / "b.pt", device=CPU)
    assert len(seen) == 4 and all(torch.equal(a, b) for a, b in zip(full, seen))


def test_reprise_cli_d_un_yaml_sans_augment_garde_celle_du_checkpoint(tmp_path, monkeypatch):
    from aidge_in_space import jobs
    from aidge_in_space import train as train_cli
    seen = []

    def fake_train(cfg, ckpt, **kw):
        seen.append(cfg)
        return loop.TrainResult("done", cfg.steps, ckpt, {}, None)

    monkeypatch.setattr(loop, "train", fake_train)
    cfg = tiny(tmp_path)
    old_yaml = cfg.to_dict()
    del old_yaml["augment"]
    path = tmp_path / "vieux.yaml"
    path.write_text(yaml.safe_dump(old_yaml), encoding="utf-8")
    out = tmp_path / "ck"
    args = ["--config", str(path), "--out", str(out), "--device", "cpu"]
    assert train_cli.main(args) == jobs.EXIT_DONE
    assert seen[-1].augment == augment.default_augment()            # pas de checkpoint : nouveau run, défaut
    out.mkdir()
    ckpt = loop.checkpoint_path(cfg, None, out)
    old_cfg = cfg.to_cfg_dict()
    del old_cfg["augment"]
    torch.save({"cfg": old_cfg}, ckpt)                               # checkpoint d'avant l'augmentation
    assert train_cli.main(args) == jobs.EXIT_DONE and seen[-1].augment == augment.legacy_augment()
    torch.save({"cfg": {**old_cfg, "augment": all_on(factor=3)}}, ckpt)
    assert train_cli.main(args) == jobs.EXIT_DONE and seen[-1].augment == all_on(factor=3)
    path.write_text(yaml.safe_dump({**old_yaml, "augment": augment.no_augment()}), encoding="utf-8")
    assert train_cli.main(args) == jobs.EXIT_DONE and seen[-1].augment == augment.no_augment()   # clé explicite


def test_apercu_memes_transformations_que_l_entrainement(tmp_path):
    files = tiles(tmp_path / "t", 12)
    aug = all_on()
    a = augment.preview(files, aug, "rgb", 64, seed=3, n=5)
    b = augment.preview(files, aug, "rgb", 64, seed=3, n=5)
    assert len(a) == 5 and all(im.size == (64, 64) and im.mode == "RGB" for im in a)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
    orig = augment.preview(files, augment.no_augment(), "rgb", 64, seed=3, n=5)
    bank = loop.build_patch_bank(files, 5, 64, 3, CPU, seed=3, keep_all_tiles=False)
    expected = augment.augment_batch(bank.float() / 255, aug, "rgb", augment.step_generator(3, 1))
    assert np.array_equal(np.asarray(a[0]), (expected[0] * 255).round().byte().permute(1, 2, 0).numpy())
    assert np.array_equal(np.asarray(orig[0]), bank[0].permute(1, 2, 0).numpy())
    gray = augment.preview(files, aug, "gris", 64, seed=3, n=2)
    assert gray[0].mode == "L"
    with pytest.raises(ConfigError):
        augment.preview([], aug, "rgb", 64, seed=0)


def test_module_importable_sans_torch():
    import subprocess
    import sys
    code = ("import sys; import aidge_in_space.training.augment as a; a.validate_augment(None); "
            "a.epoch_summary(10, 2, 5, 4); assert 'torch' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=config.ROOT)
