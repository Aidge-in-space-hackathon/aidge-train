"""Débit hors en-tête et preuve sur viveris-test (sans réseau, sans bpgenc)."""
import io
import shutil
import struct
import subprocess

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, features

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


def pillow_bytes(mode, fmt, **kwargs):
    """Fichier produit par Pillow pour l'image fixe tile(mode)."""
    buf = io.BytesIO()
    Image.fromarray(tile(mode)).save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("mode,standard,optimized", [("gris", 330, None), ("rgb", 625, None)])
def test_entete_jpeg_exact(mode, standard, optimized):
    """En-tête = tout jusqu'à la fin de l'en-tête du SOS, plus EOI : compté ici avec find(), pas avec l'analyseur."""
    for opt in (False, True):
        data = pillow_bytes(mode, "JPEG", quality=30, optimize=opt)
        sos = data.find(b"\xff\xda")
        header = sos + 2 + int.from_bytes(data[sos + 2:sos + 4], "big") + 2         # + EOI final
        assert data.endswith(b"\xff\xd9")
        assert entetes.jpeg_payload(data) == len(data) - header
        if not opt:                                    # tables standard : taille connue (625 o en couleur)
            assert header == standard
        else:                                          # tables optimisées : plus courtes
            assert header < standard


@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_entete_jpeg2000_exact(mode):
    """J2K nu et JP2 : charge utile = octets entre le SOD et l'EOC final, repérés ici avec find()."""
    if not features.check("jpg_2000"):
        pytest.skip("Pillow sans JPEG 2000")
    kw = dict(quality_mode="rates", quality_layers=[24 if mode == "rgb" else 8], irreversible=True)
    j2k = pillow_bytes(mode, "JPEG2000", no_jp2=True, **kw)
    jp2 = pillow_bytes(mode, "JPEG2000", **kw)
    assert j2k[:2] == b"\xff\x4f" and jp2[4:8] == b"jP  " and j2k.endswith(b"\xff\xd9")
    for data in (j2k, jp2):             # le débit cible du JP2 compte ses boîtes : les deux flux diffèrent
        assert data.endswith(b"\xff\xd9")
        payload = len(data) - (data.find(b"\xff\x93") + 2) - 2
        assert entetes.jpeg2000_payload(data) == payload > 0
    assert jp2.find(b"\xff\x4f") > 60                           # signature, ftyp, jp2h, en-tête de jp2c


@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_entete_webp_exact(mode):
    """Conteneur RIFF (12) + en-tête du bloc (8) + trame VP8 (10), plus l'octet de bourrage éventuel."""
    data = pillow_bytes(mode, "WEBP", quality=30, method=6, lossless=False)
    assert data[:4] == b"RIFF" and data[12:16] == b"VP8 "
    size = int.from_bytes(data[16:20], "little")
    assert int.from_bytes(data[4:8], "little") + 8 == len(data)
    assert entetes.webp_payload(data) == size - 10
    assert len(data) - (size - 10) == 30 + (size & 1)


@pytest.mark.parametrize("key", ["jpeg", "jpeg2000", "webp"])
def test_codecs_classiques_renseignent_la_charge_utile(key):
    codec = get(key)
    if not codec.available()[0]:
        pytest.skip("Pillow sans ce format")
    res = codec.run(tile("rgb"), codec.levels("rgb")[-1], "rgb")
    assert 0 < res.payload_bits < res.bits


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


def ue7(value):
    """Encode un entier en ue7 (base 128, bit de poids fort = suite)."""
    out = [value & 0x7F]
    while value >> 7:
        value >>= 7
        out.insert(0, 0x80 | (value & 0x7F))
    return bytes(out)


@pytest.mark.skipif(shutil.which("bpgenc") is None, reason="bpgenc absent (présent dans l'image CI)")
@pytest.mark.parametrize("mode", ["gris", "rgb"])
def test_entete_bpg_vrai_fichier(mode, tmp_path):
    src, out = tmp_path / "in.png", tmp_path / "out.bpg"
    Image.fromarray(tile(mode)).save(src)
    subprocess.run([shutil.which("bpgenc"), "-q", "35", "-o", str(out), str(src)], check=True, capture_output=True)
    data = out.read_bytes()
    pos = 6
    for _ in range(3):                                     # largeur, hauteur, longueur des données
        while data[pos] & 0x80:
            pos += 1
        pos += 1
    assert data[:4] == b"BPG\xfb" and data[5] & 0x08 == 0       # pas d'extension
    assert data[6:pos].startswith(ue7(64) * 2)                 # 64 x 64
    size = data[pos]                                         # longueur de l'en-tête HEVC (un octet ici)
    header = pos + 1 + size
    assert 8 <= header <= 20                                 # une douzaine d'octets
    assert entetes.bpg_payload(data) == len(data) - header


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
    streams = []
    original = codec.decode_latents
    codec.decode_latents = lambda m, stream: (streams.append(stream), original(m, stream))[1]
    res = codec.run(tile("gris"), Level(1, "1"), "gris", real_rate=True)
    stream = streams[0]
    assert res.info["décodage exact"] and res.bits == 8 * len(stream)
    # structure du flux relue ici, sans passer par framing_bytes : en-tête de 9 octets...
    magic, version, H, W, channels = struct.unpack(">3sBHHB", stream[:9])
    assert (magic, H, W, channels) == (b"AIS", 64, 64, 3) and version == 1
    body = stream[9:]
    if header == 9:
        assert res.payload_bits == 8 * len(body)                        # un seul flux arithmétique
    else:                                                               # ... puis longueur de z (4 o), z, y
        n_z = struct.unpack(">I", body[:4])[0]
        assert 0 < n_z < len(body) - 4
        assert res.payload_bits == 8 * (n_z + len(body[4 + n_z:]))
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


def test_repli_nomme_les_codecs_sans_mesure():
    ok = curve("jpeg2000", [0.2, 0.4, 0.8, 1.6, 3.2], 0.4).assign(codec_label="JPEG 2000")
    sans = curve("tiers", [0.2, 0.4, 0.8, 1.6, 3.2], 0.4).assign(codec_label="Mon codec", bpp_hors_entete=np.nan)
    agg = bench.aggregate(pd.concat([ok, sans], ignore_index=True))
    assert bench.rate_column(agg) == "bpp"
    note = bench.rate_note(agg)
    assert note == "repli sur le fichier complet : Mon codec sans mesure hors en-tête"
    table = proof.proof_table(agg, floor=28)
    assert set(table["débit utilisé"]) == {note}
    assert note in proof.minimal_rate_table(agg, "psnr", 28.0)[1]
    assert set(bench.bd_table(agg, "JPEG 2000")["débit utilisé"]) == {note}
    assert bench.rate_note(bench.aggregate(ok)) == "hors en-tête"


def test_libelle_hors_entete_quand_la_compensation_s_applique():
    codec = get("jpeg2000")
    if not codec.available()[0]:
        pytest.skip("Pillow sans JPEG 2000")
    level = codec.levels("gris")[0]
    row, res = bench.evaluate(codec, tile("gris"), level, "gris")            # Tester : niveaux de levels()
    assert row["niveau"] == "0.03" and row["niveau_label"] == "≈ 0.03 bpp hors en-tête"
    assert res.level_label == row["niveau_label"] and level.label == "≈ 0.03 bpp"
    small = codec.levels_for("gris", 4096)[0]                                # déjà « hors en-tête » : pas doublé
    assert bench.evaluate(codec, tile("gris"), small, "gris")[0]["niveau_label"] == small.label
    big = np.tile(tile("gris"), (4, 4))                                      # 256x256 : rien ne change
    row, res = bench.evaluate(codec, big, level, "gris")
    assert row["niveau_label"] == "≈ 0.03 bpp" and res.level_label is None
