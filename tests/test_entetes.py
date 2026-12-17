"""Débit hors en-tête et preuve sur viveris-test (sans réseau, sans bpgenc)."""
import struct

import numpy as np
import pandas as pd
import pytest
import torch

from aidge_in_space import bench, proof
from aidge_in_space.codecs import LearnedCodec, Level, entetes, get
from aidge_in_space.coding import FactorizedCoding, HyperpriorCoding
from aidge_in_space.metrics import psnr
from aidge_in_space.nn import FactorizedPrior2018, ScaleHyperprior2018


def tile(mode):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    g = np.clip(xx * 2 + yy + rng.normal(0, 20, (64, 64)), 0, 255).astype(np.uint8)
    return g if mode == "gris" else np.stack([g, np.roll(g, 7, 1), 255 - g], axis=-1)


@pytest.mark.parametrize("mode", ["gris", "rgb"])
@pytest.mark.parametrize("key,low,high", [("jpeg", 100, 700), ("jpeg2000", 100, 280), ("webp", 30, 40)])
def test_entete_des_codecs_classiques(key, low, high, mode):
    codec = get(key)
    if not codec.available()[0]:
        pytest.skip("Pillow sans ce format")
    res = codec.run(tile(mode), codec.levels(mode)[-1], mode)
    assert 0 < res.payload_bits < res.bits
    assert low <= (res.bits - res.payload_bits) / 8 <= high


def synthetic_bpg(extension=b"", length=0, data=b"d" * 200):
    """Flux BPG minimal : en-tête HEVC de 3 octets ; largeur 200 pour un ue7 sur deux octets."""
    out = b"BPG\xfb" + bytes([0x20, 0x08 if extension else 0x00]) + b"\x81\x48\x40" + bytes([length])
    if extension:
        out += bytes([len(extension)]) + extension
    return out + b"\x03abc" + data


def test_entete_bpg_synthetique():
    assert entetes.bpg_payload(synthetic_bpg()) == 200
    assert len(synthetic_bpg()) - 200 == 14
    assert entetes.bpg_payload(synthetic_bpg(extension=b"x" * 5)) == 200
    assert entetes.bpg_payload(synthetic_bpg(length=54, data=b"d" * 50)) == 50      # 4 d'en-tête HEVC + 50
    for bad in (b"", b"BPG\xfb", b"X" * 30, synthetic_bpg(length=120, data=b"")):
        assert entetes.bpg_payload(bad) is None


def test_flux_non_reconnu():
    for parser in entetes.PAYLOAD_PARSERS.values():
        assert parser(b"") is None and parser(b"n'importe quoi" * 3) is None


def test_jpeg2000_nu_et_jp2_meme_charge_utile():
    main = b"\xff\x4f\xff\x51\x00\x04ab"
    part = b"\xff\x90\x00\x0a\x00\x00" + struct.pack(">I", 12 + 2 + 7) + b"\x00\x01\xff\x93" + b"p" * 7
    j2k = main + part + b"\xff\xd9"
    jp2 = struct.pack(">I4s", 12, b"jP  ") + b"\r\n\x87\n" + struct.pack(">I4s", 0, b"jp2c") + j2k
    assert entetes.jpeg2000_payload(j2k) == entetes.jpeg2000_payload(jp2) == 7


def test_hors_entete_dans_la_ligne_et_les_anciens_csv(tmp_path, monkeypatch):
    codec = get("jpeg")
    row, _ = bench.evaluate(codec, tile("gris"), codec.levels("gris")[5], "gris")
    assert 0 < row["bpp_hors_entete"] < row["bpp"]
    df = pd.DataFrame([{"campagne": "c", "image": "a.png", **row}])
    assert bench.rate_column(bench.aggregate(df)) == "bpp_hors_entete"
    df.drop(columns="bpp_hors_entete").to_csv(tmp_path / "vieux.csv", index=False)
    monkeypatch.setattr(bench, "BENCH_DIR", tmp_path)
    old = bench.aggregate(bench.load_runs(["vieux"]))
    assert bench.rate_column(old) == "bpp" and old["bpp_hors_entete"].isna().all()
    mixed = bench.aggregate(pd.concat([df, bench.load_runs(["vieux"]).assign(campagne="v")]))
    assert bench.rate_column(mixed) == "bpp"


def curve(codec, bpps, header, psnrs=(25, 28, 31, 34, 37)):
    return pd.DataFrame({"campagne": "c", "codec": codec, "codec_label": codec, "famille": "x",
                         "niveau": range(len(bpps)), "niveau_label": "n", "mode": "gris", "moteur": "-",
                         "débit": "réel", "image": "a.png", "bpp": [b + header for b in bpps], "bpp_hors_entete": bpps,
                         "psnr": psnrs, "ms_ssim": np.nan, "t_encodage_ms": 1.0, "t_analyse_ms": np.nan,
                         "t_decodage_ms": 1.0})


def test_preuve_hors_entete():
    rates = [0.2, 0.4, 0.8, 1.6, 3.2]
    agg = bench.aggregate(pd.concat([curve("jpeg2000", rates, 0.4), curve("jpeg", rates, 1.2)], ignore_index=True))
    table = proof.proof_table(agg, floor=28)
    row = table[table["courbe"] == "jpeg"].iloc[0]
    assert row["BD-rate PSNR vs JPEG 2000"] == "+0.0 %"           # mêmes données, seuls les en-têtes diffèrent
    assert row["bpp à 28 dB, hors en-tête"] == pytest.approx(0.4)
    assert row["bpp à 28 dB, fichier complet"] == pytest.approx(1.6)
    assert row["débit utilisé"] == "hors en-tête"
    assert "MS-SSIM indisponible" in row["BD-rate MS-SSIM vs JPEG 2000"]
    df, verdict = proof.minimal_rate_table(agg, "psnr", 28.0)
    jpeg = df[df["série"].str.endswith("jpeg")].iloc[0]
    assert jpeg["débit minimal (bpp)"] == 0.4 and jpeg["fichier complet (bpp)"] == 1.6
    assert jpeg["gain vs JPEG 2000"] == "+0.0 %" and "hors en-tête" in verdict
    bd = bench.bd_table(agg, "jpeg2000")
    assert set(bd["débit utilisé"]) == {"hors en-tête"}
    assert bd[bd["courbe"] == "jpeg"].iloc[0]["BD-rate vs jpeg2000 (%)"] == pytest.approx(0.0, abs=1e-6)


def test_points_identiques_ne_bloquent_pas_le_bd_rate():
    g = curve("jpeg2000", [0.1, 0.1, 0.2, 0.4, 0.8], 0.0, psnrs=(25, 25, 28, 31, 34))
    assert proof.bd_or_reason(g, g, "psnr")[1] == ""


def test_viveris_test_par_defaut_et_une_image_par_source():
    names = ["kodak", "lunaire-gris-v1 (test)", "viveris-test"]
    assert proof.pick_datasets(names, "rgb", {}) == ["viveris-test"]
    assert proof.pick_datasets(["lune (test)", "lunaire (test)"], "rgb", {"lunaire (test)": "tous"}) \
        == ["lunaire (test)"]
    paths = [f"d/src{s:02d}_{i:03d}.png" for s in range(52) for i in range(24)]
    picked = proof.proof_images("viveris-test", paths)
    assert picked == [f"d/src{s:02d}_000.png" for s in range(52)]
    assert proof.proof_images("kodak", paths) == paths[:proof.PROOF_MAX_IMAGES]
    assert proof.estimate({"viveris-test": paths}, ["viveris-test"], ["a", "b"], points=4) == (52, 416)


@pytest.mark.parametrize("coding,model,header", [(FactorizedCoding(), FactorizedPrior2018, 9),
                                                 (HyperpriorCoding(), ScaleHyperprior2018, 13)])
def test_entete_des_codecs_appris(coding, model, header):
    """Modèle non entraîné : signature et dimensions (9 octets), plus la longueur de z pour l'hyperprior."""
    class Petit(LearnedCodec):
        key = "petit"

        def make_model(self, level):
            torch.manual_seed(0)
            return model(8, 12)

        def load_weights(self, m, level):
            pass

    codec = Petit()
    codec.coding = coding
    res = codec.run(tile("gris"), Level(1, "1"), "gris", real_rate=True)
    assert res.info["décodage exact"] and res.bits - res.payload_bits == 8 * header
    est = codec.run(tile("gris"), Level(1, "1"), "gris", real_rate=False)
    assert est.payload_bits == est.bits


@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_jpeg2000_petite_image_niveaux_distincts(mode):
    """Sans la cible hors en-tête, tous les bas niveaux d'une tuile 64x64 donneraient le même fichier."""
    codec = get("jpeg2000")
    if not codec.available()[0]:
        pytest.skip("Pillow sans JPEG 2000")
    img, levels = tile(mode), codec.levels_for(mode, 64 * 64)
    results = [codec.run(img, lv, mode) for lv in levels]
    rates = [r.payload_bits / 4096 for r in results]
    quality = [psnr(img, r.recon) for r in results]
    assert len(levels) == 8 and (np.diff(rates) > 0).all() and (np.diff(quality) > 0).all()
    assert rates == pytest.approx([lv.value for lv in levels], rel=0.2, abs=0.08)
    low = [codec.run(img, lv, mode).payload_bits for lv in codec.levels(mode)[:5]]        # Tester : mêmes images
    assert len(set(low)) >= 4


def test_jpeg2000_grande_image_inchangee():
    codec = get("jpeg2000")
    big = np.zeros((256, 256), dtype=np.uint8)
    for pixels in (0, big.size, 768 * 512):
        assert codec.levels_for("gris", pixels) == codec.levels("gris")
    for lv in codec.levels("gris"):
        assert codec.options(big, lv, "gris") == codec.save_kwargs(lv, "gris")
    assert get("jpeg").levels_for("rgb", 4096) == get("jpeg").levels("rgb")
