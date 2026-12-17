"""! @brief Tests de optim/sources.py : liste des modèles sources, libellés, groupes et lignée (checkpoints synthétiques)."""
import pytest

torch = pytest.importorskip("torch")

from aidge_in_space.optim import sources  # noqa: E402


def _ck(tmp_path, name, base="factorized", in_ch=3, N=128, lmbda=0.0067, quality=1, job=1, run="lune",
        parent=None, roundtrip=True, pruned=None):
    """! @brief Écrit un checkpoint de fine-tuning minuscule dans tmp_path.

    @return Chemin du fichier.
    """
    cfg = {"base": base, "in_ch": in_ch, "quality": quality, "lmbda": lmbda, "N": N, "M": 192, "steps": 10}
    data = {"state_dict": {}, "cfg": cfg, "step": 10, "run": {"job_id": job, "name": run},
            "parent": parent if parent is not None else {"kind": "compressai", "ref": "w.pth.tar", "quality": quality},
            "pruned": pruned}
    if roundtrip:
        data["roundtrip"] = {"ok": True, "bpp": 1.0, "symbols": 3}
    torch.save(data, tmp_path / name)
    return tmp_path / name


def _legacy(tmp_path, name="bls2017_c1_N128_lambda0.01.pt", lmbda=0.01):
    """! @brief Écrit un ancien checkpoint Ballé 2017 minuscule."""
    torch.save({"state_dict": {}, "cfg": {"in_ch": 1, "N": 128, "lmbda": lmbda}, "step": 5}, tmp_path / name)


def _tree(tmp_path):
    """! @brief Jeu de checkpoints : deux fine-tunés, un élagué du premier, un ancien."""
    _ck(tmp_path, "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0067_ft74.pt", job=74)
    _ck(tmp_path, "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0018_ft73.pt", job=73, lmbda=0.0018)
    _ck(tmp_path, "peu_importe.pt", job=80, roundtrip=False, N=128,
        pruned={"N": 64, "M": 96, "kept": 0.5, "from": "x"},
        parent={"kind": "checkpoint", "ref": "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0067_ft74.pt", "quality": 1})
    _legacy(tmp_path)


def test_order_groups_and_labels(tmp_path):
    """! @brief Série triée par λ, élagué sous son parent, ancien à la fin ; λ avec virgule."""
    _tree(tmp_path)
    out = sources.list_sources(tmp_path)
    assert [s.kind for s in out] == ["finetune", "finetune", "pruned", "legacy"]
    assert [s.job for s in out[:3]] == [73, 74, 80]
    assert out[1].label == "ft74 · factorisé RGB N128 · λ 0,0067"
    assert out[2].label.startswith("pr80 · factorisé RGB N64 · λ 0,0067")
    assert out[2].group == out[1].group and out[3].group == sources.LEGACY_GROUP
    assert out[2].pruned["N"] == 64 and out[2].M == 96
    assert out[3].label == "ancien · Ballé 2017 gris N128 · λ 0,01"
    choices = sources.group_choices(out)
    assert [c[1] for c in choices] == [s.id for s in out] and choices[0][0].startswith(out[0].group)


def test_unverified_finetune_excluded_and_unreadable_ignored(tmp_path):
    """! @brief Sans roundtrip : exclu ; fichier illisible : ignoré sans exception."""
    _ck(tmp_path, "a_ft1.pt", roundtrip=False)
    _ck(tmp_path, "b_ft2.pt", job=2)
    (tmp_path / "c_ft3.pt").write_bytes(b"pas un checkpoint")
    assert [s.id for s in sources.list_sources(tmp_path)] == ["b_ft2.pt"]
    assert sources.list_sources(tmp_path / "absent") == []


def test_lineage_full_and_missing_parent(tmp_path):
    """! @brief Lignée pré-entraîné, fine-tuné, élagué ; parent absent marqué sans erreur."""
    _tree(tmp_path)
    out = {s.id: s for s in sources.list_sources(tmp_path)}
    chain = sources.lineage(out["peu_importe.pt"], tmp_path)
    assert [n["kind"] for n in chain] == ["compressai", "finetune", "pruned"]
    assert chain[0]["ref"] == "w.pth.tar" and chain[1]["job"] == 74 and chain[2]["job"] == 80
    (tmp_path / "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0067_ft74.pt").unlink()
    chain = sources.lineage(tmp_path / "peu_importe.pt")
    assert [n["kind"] for n in chain] == ["checkpoint", "pruned"] and chain[0]["absent"] is True
    assert sources.lineage(tmp_path / "rien.pt", tmp_path) == [{"kind": "checkpoint", "ref": "rien.pt", "absent": True}]


def test_pruned_label_uses_parent_job(tmp_path):
    """! @brief Un élagué sans job propre prend le numéro de job de son parent : « pr74 · ... N64 », jamais « pr · »."""
    parent = "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0067_ft74.pt"
    _ck(tmp_path, parent, job=74)
    _ck(tmp_path, "bmshj2018-factorized_c3_N64_M192_q1_lambda0.0067_pr74-N128.pt", job=None, roundtrip=False, N=64,
        pruned={"N": 64, "M": 192, "kept": 0.5, "from": parent},
        parent={"kind": "checkpoint", "ref": parent, "quality": 1})
    out = {s.kind: s for s in sources.list_sources(tmp_path)}
    assert out["pruned"].label.startswith("pr74 · ") and "N64" in out["pruned"].label
    assert "pr · " not in out["pruned"].label
