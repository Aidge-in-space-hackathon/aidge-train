"""Élagage structuré du factorisé (aidge_in_space.optim.prune) : modèles minuscules, sans réseau ni entraînement."""
import numpy as np
import pytest
import torch

from aidge_in_space.codecs import bmshj2018
from aidge_in_space.jobs import JobStore
from aidge_in_space.optim import prune as P
from aidge_in_space.training import adapt
from aidge_in_space.training.config import PRESETS, FinetuneConfig
from aidge_in_space.training.loop import roundtrip_check

N, M = 16, 24


def perturb(model, scale=0.05, seed=0):
    """Perturbe tous les paramètres (des poids neufs ont des GDN identiques, trop faciles)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return model


def write_parent(folder, base="factorized", verified=True, lmbda=0.0009, job_id=7, model=None, split="split.json"):
    """Checkpoint final minuscule (gris, N=16, M=24) au format de training.loop.save_checkpoint."""
    model = model if model is not None else perturb(adapt.build_model(base, N, M, 1))
    (folder / split).write_text('{"name": "essai", "mode": "gris", "train": ["a"], "val": ["b"], "test": ["c"]}',
                                encoding="utf-8")
    cfg = FinetuneConfig(base=base, quality=1, mode="gris", lmbda=lmbda, split=str(folder / split), crop=64,
                         batch_size=4, seed=99).to_cfg_dict()
    cfg.update(N=N, M=M)
    ck = {"state_dict": model.state_dict(), "cfg": cfg, "history": {"step": [1]}, "step": 100,
          "optimizer": {"state": {}}, "aux_optimizer": {"state": {}},
          "run": {"job_id": job_id, "name": "essai", "author": "Alice", "commit": "", "date": ""},
          "parent": {"kind": "compressai", "ref": "poids.pth.tar", "quality": 1}, "pruned": None}
    if verified:
        ck["roundtrip"] = {"ok": True, "bpp": 0.1, "symbols": 10}
    path = folder / f"bmshj2018-{base}_c1_N{N}_M{M}_q1_lambda{lmbda:g}_ft{job_id}.pt"
    torch.save(ck, path)
    return path


def test_no_channel_removed_is_bit_identical():
    model = perturb(adapt.build_model("factorized", N, M, 1))
    sd, kept = P._prune_state(model, N)
    ref = model.state_dict()
    assert sd.keys() == ref.keys()
    assert all(torch.equal(sd[k], v) and sd[k].dtype == v.dtype for k, v in ref.items())
    assert set(kept) == {"g_a.0", "g_a.2", "g_a.4", "g_s.0", "g_s.2", "g_s.4"}
    assert all(v == list(range(N)) for v in kept.values())


def test_kept_channels_follow_l1_and_preserve_outputs(tmp_path):
    # Canaux hors de K mis à zéro dans chaque couche productrice : leur norme L1 est nulle (ils sont retirés) et
    # leur sortie est nulle, donc le modèle élagué doit calculer exactement les mêmes y et x̂ (à l'arrondi près).
    model = perturb(adapt.build_model("factorized", N, M, 1), seed=3)
    g = torch.Generator().manual_seed(5)
    wanted = {}
    with torch.no_grad():
        for cut in P.hidden_cuts(model):
            seq, i = cut.layer.split(".")
            conv = getattr(model, seq)[int(i)]
            k = sorted(torch.randperm(N, generator=g)[:8].tolist())
            drop = [c for c in range(N) if c not in k]
            conv.weight.index_fill_(cut.score_axis, torch.tensor(drop), 0.0)
            conv.bias[drop] = 0.0
            wanted[cut.layer] = k
    parent = write_parent(tmp_path, model=model)
    path = P.prune(parent, 8, out_dir=tmp_path)
    pm, ck = adapt.load_checkpoint_model(path)
    assert ck["pruned"]["kept"] == wanted
    x = torch.rand(1, 1, 64, 64, generator=g)
    with torch.no_grad():
        y_ref, y = model.g_a(x), pm.g_a(x)
        assert torch.allclose(y, y_ref, atol=1e-5)
        assert torch.allclose(pm.g_s(y_ref), model.g_s(y_ref), atol=1e-5)


def test_pruned_checkpoint_format_load_and_roundtrip(tmp_path):
    parent = write_parent(tmp_path)
    path = P.prune(parent, 8, out_dir=tmp_path)
    assert path.name == "bmshj2018-factorized_c1_N8_M24_q1_lambda0.0009_pr7-N16.pt"
    assert "_ft" not in path.name
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert "roundtrip" not in ck and not bmshj2018.is_verified(ck)
    assert ck["optimizer"] is None and ck["aux_optimizer"] is None and ck["step"] == 0 and ck["history"] == {}
    assert ck["parent"] == {"kind": "checkpoint", "ref": parent.name, "quality": 1}
    assert ck["cfg"]["N"] == 8 and ck["cfg"]["M"] == M and ck["cfg"]["lmbda"] == pytest.approx(0.0009)
    assert ck["run"]["job_id"] is None and ck["run"]["author"] == "Alice"
    pr = ck["pruned"]
    assert (pr["N"], pr["M"], pr["from"]) == (8, M, parent.name)
    assert len(pr["kept"]) == 6
    for k in pr["kept"].values():
        assert len(k) == 8 and k == sorted(set(k)) and all(0 <= i < N for i in k)
    model, _ = adapt.load_checkpoint_model(path)
    assert (model.N, model.M, model.in_ch) == (8, M, 1)
    assert tuple(model.g_a[2].weight.shape) == (8, 8, 5, 5) and tuple(model.g_s[0].weight.shape) == (M, 8, 5, 5)
    assert tuple(model.g_a[1].gamma.shape) == (8, 8) and tuple(model.g_s[5].beta.shape) == (8,)
    image = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    rt = roundtrip_check(model, "factorized", image)
    assert rt["symboles"] == M * 4 * 4


def test_never_overwrites_and_not_discovered_by_bench(tmp_path):
    parent = write_parent(tmp_path)
    first = P.prune(parent, 8, out_dir=tmp_path)
    before = first.read_bytes()
    second = P.prune(parent, 8, out_dir=tmp_path)
    assert second != first and second.name.endswith("-N16_2.pt")
    assert first.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp-*"))
    found = [e["path"] for c in bmshj2018.finetuned_codecs(tmp_path) for e in c.entries]
    assert found == [parent]


@pytest.mark.parametrize("n_cible", [16, 32, 4, 12, 0, 8.0, True])
def test_refuses_invalid_target(tmp_path, n_cible):
    parent = write_parent(tmp_path)
    with pytest.raises(ValueError):
        P.prune(parent, n_cible, out_dir=tmp_path)
    assert not list(tmp_path.glob("*_pr*"))


def test_refuses_hyperprior_and_unverified(tmp_path):
    hyper = write_parent(tmp_path, base="hyperprior")
    with pytest.raises(ValueError, match="factorisé"):
        P.prune(hyper, 8, out_dir=tmp_path)
    unverified = write_parent(tmp_path, verified=False, job_id=8)
    with pytest.raises(ValueError, match="roundtrip"):
        P.prune(unverified, 8, out_dir=tmp_path)
    with pytest.raises(ValueError, match="vague 2"):
        P._prune_state(adapt.build_model("factorized", N, M, 1), 8, "M")


def test_recovery_job_keeps_quality_and_lambda(tmp_path):
    parent = write_parent(tmp_path, lmbda=0.0009)
    path = P.prune(parent, 8, out_dir=tmp_path)
    store = JobStore(tmp_path / "jobs.db")
    job_id = P.create_recovery_job(path, "recup", "Bob", store=store)
    job = store.get(job_id)
    c = job.config
    assert c["init_from"] == str(path)
    assert (c["base"], c["quality"], c["mode"]) == ("factorized", 1, "gris")
    assert c["lmbda"] == pytest.approx(0.0009)                  # pas le λ de la qualité 1 (0,0018)
    assert (c["N"], c["M"], c["in_ch"]) == (8, M, 1)
    assert c["steps"] == PRESETS["recuperation"]["fields"]["steps"]
    assert c["lr"] == pytest.approx(PRESETS["recuperation"]["fields"]["lr"])
    assert (c["split"], c["crop"], c["batch_size"], c["seed"]) == (str(tmp_path / "split.json"), 64, 4, 99)
    assert (c["name"], c["author"]) == ("recup", "Bob")
    assert FinetuneConfig.from_job(c).N == 8
    with pytest.raises(ValueError, match="quality"):
        P.create_recovery_job(path, "recup", store=store, quality=3)
    with pytest.raises(ValueError, match="pruned"):
        P.create_recovery_job(parent, "recup", store=store)
    with pytest.raises(ValueError, match="split"):
        P.create_recovery_job(path, "recup", store=store, split=str(tmp_path / "absent.json"))
    assert store.get(P.create_recovery_job(path, "court", store=store, steps=500)).config["steps"] == 500
