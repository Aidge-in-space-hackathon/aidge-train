"""Tests du fine-tuning bmshj2018 : python -m pytest tests/test_finetune.py

Tout tourne sur CPU, dans des dossiers temporaires, avec des images générées et des poids aléatoires :
aucun réseau (les poids CompressAI sont remplacés par des poids aléatoires ou un init_from local).
Contrat : docs/conception_finetuning.md.
"""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from aidge_in_space import config, jobs, splits, train as train_cli
from aidge_in_space.codecs import bmshj2018
from aidge_in_space.training import ConfigError, FinetuneConfig, loop
from aidge_in_space.training import adapt
from aidge_in_space.training.config import (LAMBDAS, PRESETS, channels, lambda_from_2017, preset_configs,
                                            schedule_for)

CPU = torch.device("cpu")
## Petite architecture des tests (checkpoints init_from « élagués »).
SMALL = (16, 24)


def make_images(folder, n=2, size=96, seed=0, rgb=False):
    """Écrit n images PNG texturées (grises ou couleur) dans folder."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        base = xx * 1.5 + yy * 0.8 + 40 * i
        img = np.clip(base + rng.normal(0, 15, (size, size)), 0, 255).astype(np.uint8)
        if rgb:
            img = np.stack([img, np.roll(img, 7, axis=1), 255 - img], axis=-1)
        Image.fromarray(img).save(folder / f"img{i}.png")
    return folder


def perturb(model, scale=0.05, seed=0):
    """Perturbe tous les paramètres (des poids neufs ont des GDN identiques, trop faciles)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return model


def write_split(tmp_path, mode="gris", rgb_images=False):
    """Données sous tmp_path/train (a/s1 entraînement, a/s2 validation, b test) et split JSON."""
    root = tmp_path / "train"
    make_images(root / "a" / "s1", 3, rgb=rgb_images)
    make_images(root / "a" / "s2", 1, seed=5, rgb=rgb_images)
    make_images(root / "b", 1, seed=9, rgb=rgb_images)
    path = tmp_path / "splits" / "essai.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": "essai", "mode": mode, "train": ["a/s1"], "val": ["a/s2"], "test": ["b"]}),
                    encoding="utf-8")
    return path


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Split gris dans des dossiers temporaires (config.TRAIN_DIR redirigé)."""
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "train")
    return write_split(tmp_path)


def init_checkpoint(path, base="factorized", in_ch=3, N=SMALL[0], M=SMALL[1], quality=1, seed=0):
    """Checkpoint de fine-tuning « élagué » minuscule, à utiliser comme init_from (aucun réseau)."""
    model = perturb(adapt.build_model(base, N, M, in_ch), seed=seed)
    cfg = FinetuneConfig(base=base, quality=quality, mode="gris" if in_ch == 1 else "rgb").to_cfg_dict()
    cfg.update(N=N, M=M)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "history": {}, "step": 0,
                "run": {"job_id": None, "name": "init"}, "parent": None,
                "pruned": {"N": N, "M": M, "kept": {}, "from": "aléatoire"}}, path)
    return path


def tiny(data, init, **kw):
    """Configuration minuscule : 3 pas, crop 64, init_from local."""
    base = dict(name="essai", author="Alice", split=str(data), init_from=str(init), steps=3, batch_size=2, crop=64,
                n_patches=6, log_every=1, eval_every=2, save_every=100)
    base.update(kw)
    return FinetuneConfig(**base)


# --- adaptation gris ------------------------------------------------------------------------

def _gray_gaps(rgb, x):
    """Écarts max (y, z, x̂) entre le modèle RGB sur l'image répliquée et le modèle gris."""
    gray = adapt.to_gray(rgb).eval()
    rgb = rgb.eval()
    with torch.no_grad():
        y3, y1 = rgb.g_a(x.repeat(1, 3, 1, 1)), gray.g_a(x)
        dz = 0.0
        if hasattr(rgb, "h_a"):
            dz = (rgb.h_a(y3.abs()) - gray.h_a(y1.abs())).abs().max().item()
        y_hat = torch.round(y1)
        dx = (rgb.g_s(y_hat).mean(1, keepdim=True) - gray.g_s(y_hat)).abs().max().item()
    assert gray.in_ch == 1 and rgb.in_ch == 3
    return (y3 - y1).abs().max().item(), dz, dx


@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_adaptation_gris_exacte_au_pas_0(base):
    rgb = perturb(adapt.build_model(base, 32, 48))
    x = torch.rand(1, 1, 128, 128, generator=torch.Generator().manual_seed(1))
    dy, dz, dx = _gray_gaps(rgb, x)
    assert dy < 1e-5 and dz < 1e-5 and dx < 1e-5
    assert adapt.to_gray(adapt.to_gray(rgb)).in_ch == 1               # déjà gris : simple copie


@pytest.mark.slow
@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_adaptation_gris_vrais_poids_q1(base):
    key = f"bmshj2018-{base}"
    if not (config.WEIGHTS_DIR / bmshj2018.URLS[key][1]).is_file():
        pytest.skip("poids CompressAI q1 absents de outputs/weights (aucun téléchargement en test)")
    rgb, _ = adapt.pretrained_model(base, 1)
    x = torch.rand(1, 1, 256, 256, generator=torch.Generator().manual_seed(2))
    dy, dz, dx = _gray_gaps(rgb, x)
    assert dy < 1e-5 and dz < 1e-5 and dx < 1e-5


def test_architectures_in_ch_et_cles_compressai():
    m = adapt.build_model("hyperprior", 16, 24, in_ch=1)
    assert m.g_a[0].in_channels == 1 and m.g_s[-1].out_channels == 1
    keys = set(adapt.build_model("factorized", 16, 24).state_dict())
    assert {"g_a.0.weight", "g_s.6.bias", "entropy_bottleneck.quantiles", "g_a.1.beta"} <= keys


# --- configuration --------------------------------------------------------------------------

def test_config_defauts_lambda_et_roundtrip(tmp_path):
    cfg = FinetuneConfig()
    assert (cfg.base, cfg.quality, cfg.mode, cfg.in_ch, cfg.N, cfg.M) == ("factorized", 1, "gris", 1, 128, 192)
    assert cfg.lmbda is None and cfg.effective_lmbda == LAMBDAS[1] == 0.0018
    assert FinetuneConfig(quality=7).effective_lmbda == 0.0932 and FinetuneConfig(quality=7).N == 192
    assert FinetuneConfig(lmbda=0.0009).effective_lmbda == 0.0009
    assert FinetuneConfig.from_dict(cfg.to_dict()) == cfg
    p = tmp_path / "c.yaml"
    cfg.to_yaml(p)
    assert FinetuneConfig.from_yaml(p) == cfg
    job = FinetuneConfig(mode="rgb", quality=6).to_job()
    assert (job["in_ch"], job["N"], job["M"], job["lmbda"]) == (3, 192, 320, 0.0483)
    assert FinetuneConfig.from_job(job).effective_lmbda == 0.0483
    cfg_dict = FinetuneConfig().to_cfg_dict()
    assert "name" not in cfg_dict and cfg_dict["lmbda"] == 0.0018 and cfg_dict["in_ch"] == 1
    assert channels(5) == (128, 192) and channels(6) == (192, 320)
    assert abs(lambda_from_2017(2048) - 0.0315) < 1e-4


@pytest.mark.parametrize("bad", [{"base": "autre"}, {"quality": 9}, {"mode": "cmyk"}, {"lmbda": 2048},
                                 {"lmbda": 0}, {"crop": 96}, {"steps": 0}, {"amp": "oui"}, {"inconnu": 1}])
def test_config_invalide(bad):
    with pytest.raises(ConfigError):
        FinetuneConfig.from_dict(bad)


def test_ancien_yaml_2017_refuse_avec_la_branche_v1(tmp_path):
    p = tmp_path / "vieux.yaml"
    p.write_text("N: 128\nlmbda: 2048\nin_ch: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="aidge-train-V1"):
        FinetuneConfig.from_yaml(p)
    with pytest.raises(ConfigError, match="aidge-train-V1"):
        FinetuneConfig.from_job({"name": "x", "author": "", "in_ch": 1, "N": 128, "lmbda": 2048, "steps": 10})


def test_prereglages():
    assert set(PRESETS) == {"test_rapide", "echelle_debit_minimal", "recuperation"}
    (quick,) = preset_configs("test_rapide", name="t")
    assert quick.steps == 200 and quick.batch_size == 4 and quick.crop == 128 and quick.quality == 1
    scale = preset_configs("echelle_debit_minimal", name="s", mode="rgb")
    assert [(c.quality, c.effective_lmbda) for c in scale] == [(1, 0.0018), (1, 0.0009), (1, 0.00045),
                                                              (2, 0.0035), (3, 0.0067)]
    assert all(c.mode == "rgb" and not c.init_from for c in scale)
    with pytest.raises(ConfigError):
        preset_configs("recuperation")
    (rec,) = preset_configs("recuperation", init_from="x.pt")
    assert rec.steps == 5000 and rec.lr == 5e-5
    assert schedule_for(200)["eval_every"] == 50 and schedule_for(100_000)["save_every"] == 1000


def test_n_m_lus_dans_un_init_from_elague(tmp_path):
    ck = init_checkpoint(tmp_path / "elague.pt")
    cfg = FinetuneConfig(init_from=str(ck))
    assert (cfg.N, cfg.M) == SMALL and cfg.pruned["from"] == "aléatoire"
    assert FinetuneConfig(init_from=str(tmp_path / "absent.pt")).N == 128


# --- splits ---------------------------------------------------------------------------------

def test_split_valide_et_images(tmp_path, data):
    s = splits.validate_split(splits.load_split(data))
    assert (s.name, s.mode, s.train, s.val, s.test) == ("essai", "gris", ("a/s1",), ("a/s2",), ("b",))
    assert len(splits.split_images(s, "train")) == 3 and len(splits.split_images(s, "test")) == 1
    with pytest.raises(ValueError):
        s.folders("autre")


@pytest.mark.parametrize("change, motif", [
    ({"val": ["a/s1"]}, "recouvrent"), ({"test": ["a"]}, "recouvrent"), ({"test": []}, "test"),
    ({"val": ["absent"]}, "absent"), ({"train": ["../x"]}, "invalide"), ({"mode": "cmyk"}, "mode"),
    ({"extra": 1}, "inconnue")])
def test_split_invalide(tmp_path, data, change, motif):
    d = json.loads(data.read_text(encoding="utf-8"))
    d.update(change)
    data.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ConfigError, match=motif):
        splits.validate_split(splits.load_split(data), tmp_path / "train")


def test_split_rgb_ecarte_les_images_grises(tmp_path):
    root = tmp_path / "train"
    make_images(root / "c", 2, rgb=True)
    make_images(root / "c", 1, seed=3)                       # img0.png gris remplace une couleur
    Image.fromarray(np.full((32, 32, 3), 80, np.uint8)).save(root / "c" / "plat.png")
    s = splits.Split("x", "rgb", ("c",), (), ())
    msgs = []
    kept = splits.split_images(s, "train", root, warn=msgs.append)
    assert [p.name for p in kept] == ["img1.png"]
    assert msgs and "2 image(s) grise(s)" in msgs[0]


# --- boucle ---------------------------------------------------------------------------------

def test_nom_du_checkpoint(tmp_path):
    cfg = FinetuneConfig(base="hyperprior", quality=3, mode="rgb")
    assert loop.checkpoint_path(cfg, 12, tmp_path).name == "bmshj2018-hyperprior_c3_N128_M192_q3_lambda0.0067_ft12.pt"
    assert loop.checkpoint_path(FinetuneConfig(lmbda=0.00045), None, tmp_path).name == \
        "bmshj2018-factorized_c1_N128_M192_q1_lambda0.00045_ft.pt"


def test_fine_tuning_depuis_compressai_adapte_au_gris(data, tmp_path, monkeypatch):
    """Chemin principal : poids « CompressAI » (aléatoires ici, sans réseau), adaptation gris, éval au pas 0."""
    def fake_weights(key, quality):
        base = key.split("-", 1)[1]
        return perturb(adapt.build_model(base, *channels(quality)), seed=quality).state_dict()

    monkeypatch.setattr(bmshj2018, "pretrained_state_dict", fake_weights)
    cfg = FinetuneConfig(name="cai", split=str(data), steps=2, batch_size=2, crop=64, n_patches=4, log_every=1,
                         eval_every=1, save_every=100)
    seen = []
    res = loop.train(cfg, loop.checkpoint_path(cfg, 7, tmp_path), device=CPU, run_info={"job_id": 7},
                     on_metrics=lambda s, d: seen.append((s, d)))
    assert res.status == "done" and res.roundtrip["symboles"] > 0
    ck = torch.load(res.ckpt_path, weights_only=True)
    assert set(ck) == {"state_dict", "cfg", "history", "step", "optimizer", "aux_optimizer", "run", "parent",
                       "pruned", "roundtrip"}
    assert ck["roundtrip"]["ok"] is True and ck["roundtrip"]["symbols"] == res.roundtrip["symboles"]
    assert isinstance(ck["roundtrip"]["bpp"], float) and ck["roundtrip"]["bpp"] > 0
    assert ck["parent"] == {"kind": "compressai", "ref": bmshj2018.URLS["bmshj2018-factorized"][1], "quality": 1}
    assert ck["pruned"] is None and ck["cfg"]["in_ch"] == 1 and ck["state_dict"]["g_a.0.weight"].shape[1] == 1
    evals = [(s, d) for s, d in seen if d["kind"] == "eval"]
    assert evals[0][0] == 0 and evals[0][1]["reference"] == "base"
    assert all("reference" not in d for _, d in evals[1:]) and "bpp_reel" in evals[-1][1]
    assert {"psnr", "ms_ssim", "bpp", "n_images"} <= set(evals[-1][1])
    assert any(d["kind"] == "train" and "aux" in d for _, d in seen)


@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_boucle_quelques_pas_et_controle_de_bout_en_bout(data, tmp_path, base):
    init = init_checkpoint(tmp_path / f"init_{base}.pt", base)
    cfg = tiny(data, init, base=base)
    res = loop.train(cfg, loop.checkpoint_path(cfg, None, tmp_path / "ck"), device=CPU)
    assert res.status == "done" and res.step == 3
    ck = torch.load(res.ckpt_path, weights_only=True)
    assert ck["parent"]["kind"] == "checkpoint" and ck["parent"]["ref"] == init.name
    assert ck["pruned"]["N"] == SMALL[0] and ck["history"]["eval_step"] == [0, 2, 3]
    model = adapt.model_from_checkpoint(ck)
    img = np.asarray(Image.open(tmp_path / "train" / "a" / "s2" / "img0.png"))
    ok = loop.roundtrip_check(model, base, img)
    assert ok["bits"] > 0
    with torch.no_grad():
        model.entropy_bottleneck.quantiles[:, 0, 1] += 1e7          # quantiles faussés après coup
    with pytest.raises(loop.RoundtripError):
        loop.roundtrip_check(model, base, img)


def _check_model(base):
    """Petit modèle perturbé et image texturée 96 x 96 pour le contrôle de bout en bout."""
    model = perturb(adapt.build_model(base, *SMALL, 1)).eval()
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:96, 0:96]
    img = np.clip(xx * 1.5 + yy * 0.8 + rng.normal(0, 15, (96, 96)), 0, 255).astype(np.uint8)
    return model, img


@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_controle_compte_les_symboles_de_y_et_z(base):
    model, img = _check_model(base)
    ok = loop.roundtrip_check(model, base, img)
    side = -(-96 // model.pad_multiple) * model.pad_multiple // 16      # côté de y après remplissage
    n_y = SMALL[1] * side ** 2
    assert ok["symboles_z"] == (SMALL[0] * (side // 4) ** 2 if base == "hyperprior" else 0)
    assert ok["symboles"] == n_y + ok["symboles_z"]


@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_controle_detecte_un_symbole_de_y_modifie(base, monkeypatch):
    """Le décodage rend un symbole de y décalé de 1 : la comparaison des symboles doit échouer."""
    real_coding_for = loop.coding_for

    class Falsified:
        """Codage dont le décodage modifie un symbole."""

        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decode(self, model, data, shape):
            y = self.inner.decode(model, data, shape).clone()
            y.view(-1)[5] += 1
            return y

    monkeypatch.setattr(loop, "coding_for", lambda b: Falsified(real_coding_for(b)))
    model, img = _check_model(base)
    with pytest.raises(loop.RoundtripError, match=r"1 symbole\(s\) de y"):
        loop.roundtrip_check(model, base, img)


def test_controle_detecte_un_symbole_de_z_modifie(monkeypatch):
    """Hyperprior : le z relu dans le train binaire diffère d'un symbole de celui de l'encodeur."""
    real_decode = loop.factorized_decode

    def falsified(prior, tables, data, shape):
        z = real_decode(prior, tables, data, shape).clone()
        z.view(-1)[0] -= 1
        return z

    monkeypatch.setattr(loop, "factorized_decode", falsified)
    model, img = _check_model("hyperprior")
    with pytest.raises(loop.RoundtripError, match=r"1 symbole\(s\) de z"):
        loop.roundtrip_check(model, "hyperprior", img)


@pytest.mark.parametrize("base", ["factorized", "hyperprior"])
def test_controle_detecte_une_image_decodee_alteree(base, monkeypatch):
    """Symboles intacts, mais le g_s du modèle relu altère l'image : la comparaison d'images doit échouer."""
    real_build = loop.build_model

    def altered(*args, **kw):
        m = real_build(*args, **kw)
        m.g_s.register_forward_hook(lambda mod, inp, out: out + 1e-3)
        return m

    monkeypatch.setattr(loop, "build_model", altered)
    model, img = _check_model(base)
    with pytest.raises(loop.RoundtripError, match="image décodée différente"):
        loop.roundtrip_check(model, base, img)


def test_controle_recadrage_centre():
    img = np.zeros((100, 60), np.uint8)
    img[30:70, 10:50] = 7
    crop = loop.center_crop(img, 40)
    assert crop.shape == (40, 40) and (crop == 7).all()
    assert loop.center_crop(img, 512).shape == (100, 60)
    rgb = np.zeros((20, 30, 3), np.uint8)
    assert loop.center_crop(rgb, 16).shape == (16, 16, 3)


def test_controle_en_echec_code_1_sans_checkpoint_final(data, tmp_path, monkeypatch):
    init = init_checkpoint(tmp_path / "init.pt")
    real_check = loop.roundtrip_check

    def falsified(model, base, image, **kw):
        with torch.no_grad():
            model.entropy_bottleneck.quantiles[:, 0, 1] += 1e7
        return real_check(model, base, image, **kw)

    monkeypatch.setattr(loop, "roundtrip_check", falsified)
    yaml_path = tmp_path / "ft.yaml"
    tiny(data, init).to_yaml(yaml_path)
    out = tmp_path / "ck"
    assert train_cli.main(["--config", str(yaml_path), "--out", str(out), "--device", "cpu"]) == jobs.EXIT_FAILED
    assert not list(out.glob("*.pt"))
    tiny(data, init, save_every=1).to_yaml(yaml_path)          # checkpoints périodiques aux pas 1 et 2
    assert train_cli.main(["--config", str(yaml_path), "--out", str(out), "--device", "cpu"]) == jobs.EXIT_FAILED
    (left,) = out.glob("*.pt")
    ck = torch.load(left, weights_only=True)
    assert ck["step"] == 2 and "roundtrip" not in ck
    assert bmshj2018.finetuned_codecs(out) == []                 # ni banc ni preuve


def test_reprise_et_arret(data, tmp_path):
    init = init_checkpoint(tmp_path / "init.pt")
    cfg = tiny(data, init, steps=4, save_every=1)
    ckpt = loop.checkpoint_path(cfg, 5, tmp_path / "ck")
    calls = iter([False, True])
    res = loop.train(cfg, ckpt, device=CPU, run_info={"job_id": 5}, should_stop=lambda: next(calls))
    assert res.status == "cancelled" and res.step == 2
    ck = torch.load(ckpt, weights_only=True)
    assert ck["step"] == 2 and "roundtrip" not in ck             # checkpoint périodique : non vérifié
    seen = []
    res = loop.train(cfg, ckpt, device=CPU, run_info={"job_id": 5}, on_metrics=lambda s, d: seen.append((s, d)))
    assert res.status == "done" and res.step == 4
    assert torch.load(ckpt, weights_only=True)["roundtrip"]["ok"] is True
    assert min(s for s, _ in seen) == 3 and not any(d.get("reference") for _, d in seen)   # pas de nouvelle base
    assert res.history["step"] == [1, 3, 4] and res.history["eval_step"] == [0, 4]      # pas 2 : arrêt avant le journal
    assert loop.train(cfg, ckpt, device=CPU, run_info={"job_id": 5}).status == "done"     # déjà complet
    with pytest.raises(ConfigError, match="incompatible"):
        loop.train(tiny(data, init, steps=4, lmbda=0.5), ckpt, device=CPU, run_info={"job_id": 5})


def test_init_from_incompatible(data, tmp_path):
    init = init_checkpoint(tmp_path / "gris.pt", in_ch=1)
    with pytest.raises(ConfigError, match="gris"):
        loop.train(tiny(data, init, mode="rgb"), tmp_path / "x.pt", device=CPU)
    with pytest.raises(ConfigError, match="base"):
        loop.train(tiny(data, init, base="hyperprior"), tmp_path / "x.pt", device=CPU)
    with pytest.raises(ConfigError, match="split"):
        loop.train(tiny(data, init, split=""), tmp_path / "x.pt", device=CPU)


# --- banc d'essai, ONNX, jobs ---------------------------------------------------------------

def test_series_fine_tunees_decouvertes_par_le_banc(data, tmp_path, monkeypatch):
    init = init_checkpoint(tmp_path / "init.pt")
    ck_dir = tmp_path / "ck"
    for jid, lam in ((3, 0.004), (4, 0.001)):
        cfg = tiny(data, init, name="Lune", lmbda=lam, steps=1, eval_every=1)
        loop.train(cfg, loop.checkpoint_path(cfg, jid, ck_dir), device=CPU, run_info={"job_id": jid})
    # même série, mais sans contrôle de bout en bout (checkpoint périodique ou job en échec) : ignoré
    ck = torch.load(ck_dir / loop.checkpoint_path(cfg, 4, ck_dir).name, weights_only=True)
    del ck["roundtrip"]
    torch.save(ck, ck_dir / "bmshj2018-factorized_c1_N16_M24_q1_lambda0.002_ft5.pt")
    torch.save({**ck, "roundtrip": {"ok": False}}, ck_dir / "bmshj2018-factorized_c1_N16_M24_q1_lambda0.003_ft6.pt")
    monkeypatch.setattr(config, "CKPT_DIR", ck_dir)
    (codec,) = bmshj2018.finetuned_codecs()
    assert codec.modes == ("gris",) and codec.in_ch == 1 and (codec.N, codec.M) == SMALL
    levels = codec.levels("gris")
    assert [lv.label.split(" ")[0] for lv in levels] == ["λ=0.001", "λ=0.004"]
    img = np.asarray(Image.open(tmp_path / "train" / "a" / "s2" / "img0.png"))
    res = codec.run(img, levels[0], "gris")
    assert res.recon.shape == img.shape and res.info["décodage exact"] and "note" not in res.info
    assert codec.key in {c.key for c in bmshj2018.codecs()}


def test_decouverte_en_cache_par_date_de_modification(data, tmp_path, monkeypatch):
    """Un checkpoint inchangé n'est pas relu ; réécrit (date ou taille changée), il l'est."""
    init = init_checkpoint(tmp_path / "init.pt")
    ck_dir = tmp_path / "ck"
    cfg = tiny(data, init, steps=1, eval_every=1)
    path = loop.checkpoint_path(cfg, 1, ck_dir)
    loop.train(cfg, path, device=CPU, run_info={"job_id": 1})
    loads = []
    real_load = torch.load
    monkeypatch.setattr(bmshj2018.torch, "load", lambda *a, **k: loads.append(k) or real_load(*a, **k))
    assert len(bmshj2018.finetuned_codecs(ck_dir)) == 1
    assert len(bmshj2018.finetuned_codecs(ck_dir)) == 1
    assert len(loads) == 1 and loads[0].get("mmap") is True and loads[0].get("weights_only") is True
    ck = real_load(path, weights_only=True)
    del ck["roundtrip"]
    torch.save(ck, path)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    assert bmshj2018.finetuned_codecs(ck_dir) == [] and len(loads) == 2


def test_export_onnx_d_un_checkpoint_fine_tune(data, tmp_path):
    pytest.importorskip("onnx")
    from aidge_in_space import backends
    init = init_checkpoint(tmp_path / "init.pt")
    cfg = tiny(data, init, steps=1, eval_every=1)
    res = loop.train(cfg, loop.checkpoint_path(cfg, None, tmp_path / "ck"), device=CPU)
    dest = backends.export_checkpoint_encoder(res.ckpt_path, tmp_path / "enc.onnx")
    assert dest.is_file() and dest.stat().st_size > 0


def test_ancien_job_2017_historique_non_relancable(tmp_path):
    store = jobs.JobStore(tmp_path / "runs.sqlite")
    old = store.submit({"name": "v1", "author": "", "in_ch": 1, "N": 128, "lmbda": 2048, "steps": 10})
    new = store.submit(FinetuneConfig(name="ft").to_job())
    assert jobs.is_legacy(store.get(old)) and not jobs.is_legacy(store.get(new))
    for jid in (old, new):
        store.cancel(jid)
    with pytest.raises(ValueError, match="aidge-train-V1"):
        store.requeue(old)
    store.requeue(new)
    assert store.get(new).status == "queued"
