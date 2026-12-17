"""Tests des fonctions pures de la preuve de compression (sans réseau)."""
import math

import numpy as np
import pandas as pd

from aidge_in_space import bench, proof


def curve(codec, label, mode, bpps, psnrs, camp="c1", ssims=None):
    n = len(bpps)
    ss = ssims if ssims is not None else [0.80 + 0.19 * i / n for i in range(n)]
    return pd.DataFrame({"campagne": camp, "codec": codec, "codec_label": label, "famille": "x", "niveau": range(n),
                         "niveau_label": "n", "mode": mode, "moteur": "-", "débit": "réel", "image": "a.png",
                         "bpp": bpps, "psnr": psnrs, "ms_ssim": ss, "t_encodage_ms": 1.0, "t_analyse_ms": np.nan,
                         "t_decodage_ms": 1.0})


def agg_of(*frames):
    return bench.aggregate(pd.concat(frames, ignore_index=True))


Q = [25, 28, 31, 34, 37]


def test_pick_datasets_one_moon_set_of_the_mode_and_kodak():
    modes = {"lunaire-gris-v1 (test)": "gris", "lunaire-rgb-v1 (test)": "rgb"}
    avail = ["kodak", "autre", "lunaire-gris-v1 (test)", "lunaire-rgb-v1 (test)"]
    assert proof.pick_datasets(avail, "gris", modes) == ["lunaire-gris-v1 (test)", "kodak"]
    assert proof.pick_datasets(avail, "rgb", modes) == ["lunaire-rgb-v1 (test)", "kodak"]
    assert proof.pick_datasets(["kodak"], "rgb", modes) == ["kodak"]
    assert proof.pick_datasets([], "rgb", modes) == []


def test_base_model_key():
    assert proof.base_model_key("jpeg") is None
    assert proof.base_model_key("bmshj2018-hyperprior") is None
    assert proof.base_model_key("bmshj2018-factorized") is None
    assert proof.base_model_key("bmshj2018-factorized-ft-c1-n128-m192-lune") == "bmshj2018-factorized"
    assert proof.base_model_key("bmshj2018-hyperprior-ft-c3-n128-m192-lune") == "bmshj2018-hyperprior"
    assert proof.base_model_key("balle2017-c3-n128") == "bmshj2018-factorized"
    assert proof.base_model_key("balle2017-c3-n128-hyperprior-x") == "bmshj2018-hyperprior"


def test_bd_refusal_uses_finite_points():
    a = agg_of(curve("jpeg2000", "JPEG 2000", "rgb", [0.2, 0.4, 0.8, 1.6, 3.2], Q))
    ref = a[a["codec"] == "jpeg2000"]
    nan = ref.copy()
    nan["ms_ssim_db"] = [np.nan, 10, 12, 14, 16]
    assert proof.bd_or_reason(ref, nan, "ms_ssim_db")[0] is not None
    assert proof.estimate({"a": ["x"] * 20, "b": ["y"]}, ["a", "b"], ["c1", "c2"], points=4, max_images=8) == (9, 72)


def test_compression_ratio():
    assert proof.compression_ratio("gris", 0.5) == 16
    assert proof.compression_ratio("rgb", 1.0) == 24
    assert np.isnan(proof.compression_ratio("rgb", 0))


def test_aggregate_has_ratio_column():
    a = agg_of(curve("jpeg", "JPEG", "rgb", [0.5, 1, 2, 3, 4], Q))
    assert list(a["taux"]) == [48, 24, 12, 8, 6]


def test_bd_reasons():
    a = agg_of(curve("jpeg2000", "JPEG 2000", "rgb", [0.2, 0.4, 0.8, 1.6, 3.2], Q))
    ref = a[a["codec"] == "jpeg2000"]
    assert proof.bd_or_reason(None, ref, "psnr")[1] == "référence absente"
    assert "points" in proof.bd_or_reason(ref, ref.head(3), "psnr")[1]
    bad = ref.copy()
    bad["psnr"] = [30, 29, 31, 32, 33]
    assert "non monotone" in proof.bd_or_reason(ref, bad, "psnr")[1]
    val, why = proof.bd_or_reason(ref, ref, "psnr")
    assert why == "" and abs(val) < 1e-6


def test_proof_table_vs_j2k_and_base():
    j2k = curve("jpeg2000", "JPEG 2000", "rgb", [0.2, 0.4, 0.8, 1.6, 3.2], Q)
    base = curve("bmshj2018-factorized", "Base", "rgb", [0.15, 0.3, 0.6, 1.2, 2.4], Q)
    ft = curve("balle2017-c3-n128", "Fine-tuné", "rgb", [0.1, 0.2, 0.4, 0.8, 1.6], Q)
    t = proof.proof_table(agg_of(j2k, base, ft), floor=28)
    row = t[t["courbe"] == "Fine-tuné"].iloc[0]
    assert row["BD-rate PSNR vs JPEG 2000"].startswith("-")
    assert row["BD-rate MS-SSIM vs modèle de base"].startswith("-")
    # courbes sans la colonne hors en-tête (ancien CSV) : repli sur le fichier complet, signalé
    assert row["bpp à 28 dB, fichier complet"] == 0.2 and row["taux à 28 dB"] == 120
    assert row["bpp à 28 dB, hors en-tête"] == "absent" and row["débit utilisé"].startswith("repli sur le fichier complet")
    jrow = t[t["courbe"] == "JPEG 2000"].iloc[0]
    assert jrow["BD-rate PSNR vs JPEG 2000"] == "-"
    brow = t[t["courbe"] == "Base"].iloc[0]
    assert brow["BD-rate PSNR vs modèle de base"] == "-"


def test_proof_table_refusal_and_floor_not_reached():
    j2k = curve("jpeg2000", "JPEG 2000", "gris", [0.2, 0.4, 0.8, 1.6, 3.2], Q)
    ft = curve("balle2017-c1-n128", "Court", "gris", [0.1, 0.2], [20, 22])
    t = proof.proof_table(agg_of(j2k, ft), floor=28)
    row = t[t["courbe"] == "Court"].iloc[0]
    assert row["BD-rate PSNR vs JPEG 2000"].startswith("refusé")
    assert row["BD-rate PSNR vs modèle de base"].startswith("refusé : référence absente")
    assert row["bpp à 28 dB, fichier complet"] == "plancher non atteint"
    assert proof.proof_table(pd.DataFrame()).empty


def test_run_proof_one_campaign_per_dataset(monkeypatch, tmp_path):
    seen = []

    def fake(keys, paths, mode, points, backend, real, name, progress=None):
        seen.append((name, real, len(paths)))
        df = curve("jpeg2000", "JPEG 2000", mode, [0.2, 0.4, 0.8, 1.6, 3.2], Q, camp=name)
        return df, tmp_path / f"{name}.csv", ["boum"]
    monkeypatch.setattr(bench, "run_benchmark", fake)
    camps, table, errors = proof.run_proof({"lunaire": ["a"] * 30, "kodak": ["b"]}, ["lunaire", "absent", "kodak"],
                                           "rgb", ["jpeg2000"], max_images=24)
    assert camps == ["preuve_lunaire_rgb", "preuve_kodak_rgb"]
    assert seen == [("preuve_lunaire_rgb", True, 24), ("preuve_kodak_rgb", True, 1)]
    assert len(table) == 2 and errors == ["lunaire : boum", "kodak : boum"]


def test_split_test_sets_become_bench_datasets(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from aidge_in_space import config, images
    for d in ("a", "b", "c"):
        (tmp_path / "data" / "train" / "site" / d).mkdir(parents=True)
    Image.new("L", (32, 32), 128).save(tmp_path / "data" / "train" / "site" / "c" / "x.png")
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits" / "lunaire-t.json").write_text(json.dumps(
        {"name": "lunaire-t", "mode": "gris", "train": ["site/a"], "val": ["site/b"], "test": ["site/c"]}))
    (tmp_path / "splits" / "casse.json").write_text("{pas du json")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "data" / "train")
    sets = images.split_test_sets()
    assert list(sets) == ["lunaire-t (test)"] and [p.name for p in sets["lunaire-t (test)"]] == ["x.png"]


# ---------------------------------------------------------------- vue « débit minimal »

J2K = curve("jpeg2000", "JPEG 2000", "gris", [0.2, 0.4, 0.8, 1.6], [24, 27, 30, 33])
MODEL = curve("bmshj2018-factorized", "Modèle", "gris", [0.1, 0.2, 0.4, 0.8], [26, 29, 32, 35])


def test_min_rate_at_floor_and_never():
    c = pd.DataFrame({"bpp": [0.8, 0.2, 0.4], "psnr": [30.0, 26.0, 28.5]})
    assert proof.min_rate_at_floor(c, "psnr", 28.0) == (0.4, 28.5)
    assert np.isnan(proof.min_rate_at_floor(c, "psnr", 40.0)[0])


def test_rate_and_quality_interpolation_without_extrapolation():
    c = pd.DataFrame({"bpp": [0.2, 0.4, 0.8], "psnr": [24.0, 27.0, 30.0]})
    assert proof.quality_at_rate(c, "psnr", 0.4) == (27.0, "")
    assert abs(proof.quality_at_rate(c, "psnr", math.sqrt(0.2 * 0.4))[0] - 25.5) < 1e-9
    assert proof.quality_at_rate(c, "psnr", 0.1) == (None, "hors plage")
    assert proof.quality_at_rate(c, "psnr", 1.0) == (None, "hors plage")
    assert abs(proof.rate_at_quality(c, "psnr", 28.5)[0] - math.sqrt(0.4 * 0.8)) < 1e-9
    assert proof.rate_at_quality(c, "psnr", 31)[1] == "hors plage"
    assert proof.rate_at_quality(c, "psnr", 20)[1] == "hors plage"


def test_minimal_rate_table_sorted_winner_and_gain():
    df, verdict = proof.minimal_rate_table(agg_of(J2K, MODEL), "psnr", 28.0)
    assert list(df["série"]) == ["★ Modèle", "JPEG 2000"]
    assert df.iloc[0]["débit minimal (bpp)"] == 0.2          # PSNR 29 dès 0,2 bpp
    assert df.iloc[0]["taux"] == 40.0
    assert df.iloc[0]["gain vs JPEG 2000"].endswith("%")
    assert "Modèle" in verdict and "moins que JPEG 2000" in verdict
    assert "BPG" not in " ".join(df.columns)                 # BPG absent : pas de colonne


def test_minimal_rate_never_reached_goes_last():
    df, verdict = proof.minimal_rate_table(agg_of(J2K, MODEL), "psnr", 34.0)
    assert df.iloc[0]["série"] == "★ Modèle" and df.iloc[1]["débit minimal (bpp)"] == "jamais atteint"
    _, v = proof.minimal_rate_table(agg_of(J2K, MODEL), "psnr", 60.0)
    assert "aucune série" in v


def test_minimal_rate_without_j2k_single_level_and_non_monotone():
    odd = curve("m", "Zigzag", "rgb", [0.1, 0.2, 0.4, 0.8], [30, 25, 29, 33])
    one = curve("u", "Un seul", "rgb", [0.5], [31])
    df, verdict = proof.minimal_rate_table(agg_of(odd, one), "psnr", 28.0)
    assert "gain vs JPEG 2000" not in df.columns
    assert df.iloc[0]["série"] == "★ Zigzag" and df.iloc[0]["débit minimal (bpp)"] == 0.1
    assert df.iloc[0]["taux"] == 240.0 and "x240.0" in verdict
    df, _ = proof.minimal_rate_table(agg_of(J2K, one), "psnr", 28.0)
    row = df[df["série"] == "★ Un seul"].iloc[0]
    assert row["débit minimal (bpp)"] == 0.5


def test_minimal_rate_ms_ssim_nan_and_unit():
    nan = curve("a", "Petit", "gris", [0.2, 0.4, 0.8], [30, 32, 34], ssims=[np.nan] * 3)
    df, text = proof.minimal_rate_table(agg_of(nan), "ms_ssim_db")
    assert df.empty and "176" in text
    ok = curve("a", "Grand", "gris", [0.2, 0.4, 0.8], [30, 32, 34], ssims=[0.95, 0.97, 0.99])
    df, _ = proof.minimal_rate_table(agg_of(ok), "ms_ssim_db")           # 15 dB = 0,968 : atteint à 0,4 bpp
    assert df.iloc[0]["débit minimal (bpp)"] == 0.4
    assert "15 dB" in proof.MINIMAL_HELP


def test_minimal_rate_empty_and_bad_metric():
    assert proof.minimal_rate_table(pd.DataFrame())[0].empty
    import pytest
    with pytest.raises(ValueError):
        proof.minimal_rate_table(agg_of(J2K), "ssim")
