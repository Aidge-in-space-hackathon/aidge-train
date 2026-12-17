"""Tests du codec BPG (exécutables factices, aller-retour réel si bpgenc existe) et des réglages JPEG 2000."""
import shutil
import stat
import sys

import numpy as np
import pytest
from PIL import Image

from aidge_in_space.codecs import bpg, classical, get
from aidge_in_space.codecs.base import Level
from aidge_in_space.metrics import psnr

FAKE_ENC = """#!{py}
import sys
from PIL import Image
a = sys.argv[1:]
q = a[a.index("-q") + 1]
im = Image.open(a[-1])
open("modes.log", "a").write(im.mode + "\\n")
out = a[a.index("-o") + 1]
im.save(out + ".png")
open(out, "wb").write(b"X" * (1000 - 10 * int(q)))
"""
FAKE_DEC = """#!{py}
import sys
from PIL import Image
a = sys.argv[1:]
src, out = a[-1], a[a.index("-o") + 1]
Image.open(src + ".png").convert("RGB").save(out)
"""


@pytest.fixture
def fake_bpg(tmp_path, monkeypatch):
    """Place de faux bpgenc/bpgdec dans le PATH (scripts .cmd sous Windows)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("bpgenc", FAKE_ENC), ("bpgdec", FAKE_DEC)):
        script = bindir / f"{name}.py"
        script.write_text(body.format(py=sys.executable), encoding="utf-8")
        if sys.platform == "win32":
            (bindir / f"{name}.cmd").write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            exe = bindir / name
            exe.write_text(body.format(py=sys.executable), encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bindir) + ";" + __import__("os").environ["PATH"] if sys.platform == "win32"
                       else str(bindir) + ":" + __import__("os").environ["PATH"])
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _img(mode):
    rng = np.random.default_rng(1)
    g = rng.integers(0, 256, (32, 48), dtype=np.uint8)
    return g if mode == "gris" else np.stack([g, g[::-1], np.roll(g, 5, 1)], axis=-1)


def test_absent_without_binaries(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    ok, why = bpg.Bpg().available()
    assert not ok and "bpgenc" in why and "bpgdec" in why


def test_levels_from_lowest_to_highest_rate():
    qps = [lv.value for lv in bpg.Bpg().levels("rgb")]
    assert qps == sorted(qps, reverse=True) and qps[0] == 51 and qps[-1] == 22 and len(qps) >= 8


@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_wiring_with_fake_binaries(fake_bpg, mode):
    codec = bpg.Bpg()
    assert codec.available()[0]
    img = _img(mode)
    res = codec.run(img, Level(30, "QP 30"), mode)
    assert res.recon.shape == img.shape and res.recon.dtype == np.uint8
    assert res.bits == 8 * (1000 - 300) and res.rate_kind == "réel"
    assert (res.recon == img).all()
    assert (fake_bpg / "modes.log").read_text().split() == ["L" if mode == "gris" else "RGB"]
    assert res.timings["encodage"] > 0 and res.timings["décodage"] > 0
    low, high = (codec.run(img, lv, mode).bits for lv in (codec.levels(mode)[0], codec.levels(mode)[-1]))
    assert low < high


def test_failure_is_reported(fake_bpg, monkeypatch):
    monkeypatch.setattr(bpg.Bpg, "_call", staticmethod(lambda cmd: (_ for _ in ()).throw(RuntimeError("boom"))))
    with pytest.raises(RuntimeError):
        bpg.Bpg().run(_img("gris"), Level(30, "QP 30"), "gris")


@pytest.mark.skipif(shutil.which("bpgenc") is None or shutil.which("bpgdec") is None, reason="bpgenc absent")
@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_real_roundtrip(mode):
    yy, xx = np.mgrid[0:64, 0:64]
    g = ((xx + yy) * 2).astype(np.uint8)
    img = g if mode == "gris" else np.stack([g, g, g], axis=-1)
    codec = get("bpg")
    low = codec.run(img, codec.levels(mode)[0], mode)
    high = codec.run(img, codec.levels(mode)[-1], mode)
    assert low.recon.shape == img.shape and low.bits < high.bits and psnr(img, high.recon) > psnr(img, low.recon)


# ---------------------------------------------------------------- JPEG 2000 : réglages figés

@pytest.mark.parametrize("mode,raw", [("gris", 8), ("rgb", 24)])
def test_jpeg2000_settings_frozen(mode, raw):
    codec = classical.Jpeg2000()
    kw = codec.save_kwargs(Level(0.5, "≈ 0.5 bpp"), mode)
    assert kw["irreversible"] is True
    assert kw["quality_mode"] == "rates"
    assert kw["quality_layers"] == [raw / 0.5]
    assert min(lv.value for lv in codec.levels(mode)) <= 0.05
    assert codec.fmt == "JPEG2000"
