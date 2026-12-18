"""! @brief Outils communs du spike optim-v2 (jetable) : chemins, modèle, recette mixte généralisée, mesures.

Rien n'est écrit hors de outputs/spike_optim_v2/. Les données viennent du dépôt principal si le script tourne dans un
worktree (data/ et outputs/ n'y existent pas), ou de AIDGE_SPIKE_REPO.
"""
import os
import struct
import sys
import tempfile
from pathlib import Path

## Racine du code exécuté.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
## Dépôt qui contient data/ et outputs/checkpoints.
REPO = Path(os.environ.get("AIDGE_SPIKE_REPO") or (ROOT.parents[2] if ROOT.parent.name == "worktrees" else ROOT))
## Dossier de sortie du spike.
OUT = ROOT / "outputs" / "spike_optim_v2"
OUT.mkdir(parents=True, exist_ok=True)

import aidge_core  # noqa: E402
import aidge_backend_cpu  # noqa: E402,F401
import aidge_quantization as aq  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from aidge_in_space import backends, metrics  # noqa: E402
from aidge_in_space.codecs.base import HEADER  # noqa: E402
from aidge_in_space.coding import FactorizedCoding  # noqa: E402
from aidge_in_space.images import from_tensor, list_images, load_image, to_tensor  # noqa: E402
from aidge_in_space.nn import freeze  # noqa: E402
from aidge_in_space.optim import graph as G, ptq  # noqa: E402
from aidge_in_space.training.adapt import load_checkpoint_model, purge_caches  # noqa: E402

try:
    aidge_core.Log.set_console_level(aidge_core.Level.Fatal)
except AttributeError:
    pass
backends.ONNX_DIR = OUT / "onnx"
torch.set_num_threads(2)
## Checkpoint étudié.
CKPT = REPO / "outputs/checkpoints/bmshj2018-factorized_c1_N128_M192_q1_lambda0.0018_ft1.pt"
## Tuile (C, H, W).
TILE = (1, 64, 64)
## Types Aidge par nombre de bits.
DT = {4: aidge_core.dtype.int4, 8: aidge_core.dtype.int8, 16: aidge_core.dtype.int16, 32: aidge_core.dtype.int32}


def log(*a):
    """! @brief Affiche une ligne de résultat, sans tampon."""
    print(*a, flush=True)


def load(path=CKPT):
    """! @brief Modèle, encodeur gelé et checkpoint."""
    model, ck = load_checkpoint_model(path)
    purge_caches(model)
    with torch.no_grad():
        return model, freeze(model.g_a).requires_grad_(False), ck


def eval_tiles(n=8, per_source=1):
    """! @brief Tuiles de test, de sources différentes réparties régulièrement : liste de (nom, image uint8)."""
    by_source = {}
    for p in list_images(REPO / "data/viveris-test"):
        by_source.setdefault(p.stem.rsplit("_", 1)[0], []).append(p)
    names = sorted(by_source)
    chosen = [names[i] for i in np.linspace(0, len(names) - 1, n).round().astype(int)]
    return [(p.stem, load_image(p, "gris")) for s in chosen
            for p in [by_source[s][i] for i in np.linspace(0, len(by_source[s]) - 1, per_source + 2).astype(int)[1:-1]]]


def calibration(n=32, seed=0):
    """! @brief Tuiles de calibration, tirées dans data/train/viveris."""
    return ptq.calibration_tiles(REPO / "data/train/viveris", n, TILE, seed)


def convs(encoder):
    """! @brief Convolutions 5x5 de l'encodeur, dans l'ordre, repérées par type : liste (nom, module)."""
    return [(n, m) for n, m in encoder.named_children() if isinstance(m, torch.nn.Conv2d)]


def conv_inputs(encoder, calib):
    """! @brief Activations à l'entrée de chaque convolution."""
    store = {n: [] for n, _ in convs(encoder)}
    hooks = [m.register_forward_hook(lambda _m, i, _o, n=n: store[n].append(i[0].numpy().copy())) for n, m in convs(encoder)]
    with torch.no_grad():
        for t in calib:
            encoder(torch.from_numpy(t[None]))
    for h in hooks:
        h.remove()
    return store


def segment_graph(module, shape, folder, name):
    """! @brief Convolution seule importée dans Aidge."""
    path = Path(folder) / f"{name}.onnx"
    torch.onnx.export(module.eval(), (torch.zeros(shape),), str(path), input_names=["image"], output_names=["latent"],
                      opset_version=backends.ONNX_OPSET, do_constant_folding=True, dynamo=False)
    return G.import_graph(path, shape)


def producers(graph):
    """! @brief Constantes d'un graphe : nom -> (type, tableau)."""
    out = {}
    for n in graph.get_nodes():
        if n.type() == "Producer":
            t = n.get_operator().get_output(0)
            out[n.name()] = (str(t.dtype).split(".")[-1], t)
    return out


def quantize_segment(module, name, inputs, bits, clipping, per_channel, folder, explicit=True, **kw):
    """! @brief Quantifie une convolution seule, aux bits (activations, poids, biais) demandés."""
    seg = segment_graph(module, inputs[0].shape, folder, name)
    aidge_core.SequentialScheduler(seg).generate_scheduling()
    before = G.count_nodes(seg)
    aq.auto_assign_node_precision(seg, *[DT[b] for b in bits])
    aq.quantize_network(seg, calibration_set=[aidge_core.Tensor(t) for t in inputs], clipping_mode=getattr(aq.Clipping, clipping),
                        channel_wise=per_channel, equalize=False, rescale_inputs=True, dequantize=True, **kw)
    if G.count_nodes(seg) == before:
        raise RuntimeError("quantification sans effet")
    if explicit:
        ptq._explicit_dequantizer(seg, name)
        for n in seg.get_nodes():
            if not n.name().startswith(f"{name}_dq_"):
                n.set_name(f"{name}_{n.name()}")
    return seg


def graph_convs(graph):
    """! @brief Nœuds de convolution 5x5 du graphe importé, dans l'ordre d'exécution (les conv 1x1 sont les GDN)."""
    sch = aidge_core.SequentialScheduler(graph)
    sch.generate_scheduling()
    return [n for n in sch.get_sequential_static_scheduling() if "Conv" in n.type()
            and np.array(n.get_parents()[1].get_operator().get_output(0)).shape[-1] == 5]


def build_mixed(encoder, calib, bits=(8, 8, 32), clipping="MAX", per_channel=False, inputs=None, **kw):
    """! @brief Recette mixte sur g_a de bmshj2018 : chaque conv quantifiée seule, GDN en flottant."""
    inputs = inputs or conv_inputs(encoder, calib)
    graph = G.import_encoder(encoder, TILE)
    nodes = graph_convs(graph)
    assert len(nodes) == len(convs(encoder))
    with tempfile.TemporaryDirectory() as folder:
        for (n, module), node in zip(convs(encoder), nodes):
            name = f"conv{n}"
            old = aidge_core.GraphView()
            old.add(node)
            for parent in node.get_parents():
                if parent is not None and parent.type() == "Producer":
                    old.add(parent)
            seg = quantize_segment(module, name, inputs[n], bits, clipping, per_channel, folder, **kw)
            if not aidge_core.GraphView.replace(old, seg):
                raise RuntimeError(f"remplacement impossible : {name}")
    graph.forward_dims([[1, *TILE]], True)
    return graph


def torch_runner(encoder):
    """! @brief Encodeur PyTorch : tableau vers tableau."""
    def run(x):
        with torch.no_grad():
            return encoder(torch.from_numpy(np.ascontiguousarray(x))).numpy()
    return run


def measure(model, run, tiles, ref=None, decode=None):
    """! @brief Débit réel (avec et sans en-tête), PSNR et symboles identiques à @p ref, tuile par tuile.

    Symboles = round(y - médiane), ceux que le codeur arithmétique reçoit vraiment.
    @param decode  Modèle qui fournit g_s et le prior ; None : @p model.
    """
    purge_caches(model)
    coding, rows = FactorizedCoding(), []
    med = model.prior.medians().detach().numpy().reshape(1, -1, 1, 1)
    for _name, img in tiles:
        x = to_tensor(img, channels=1)
        y = run(x.numpy())
        with torch.no_grad():
            enc = coding.encode(model, torch.from_numpy(y), True)
            dec = coding.decode(model, enc["data"], y.shape)
            assert torch.equal(dec, enc["y_hat"]), "aller-retour faux"
            rec = from_tensor(model.g_s(enc["y_hat"]), "gris")
        s = np.round(y - med)
        row = {"bpp": 8 * (len(enc["data"]) + struct.calcsize(HEADER)) / img.size, "bpp_he": 8 * len(enc["data"]) / img.size,
               "psnr": metrics.psnr(img, rec), "nz": float(np.mean(s != 0)) * 100, "esc": enc["n_esc"]}
        if ref is not None:
            yr = ref(x.numpy())
            r = np.round(yr - med)
            row.update(id=float(np.mean(r == s)) * 100, id_nz=float(np.mean(r[r != 0] == s[r != 0])) * 100,
                       id_raw=float(np.mean(np.round(yr) == np.round(y))) * 100, err=float(np.abs(yr - y).max()))
        rows.append(row)
    return {k: float(np.max([r[k] for r in rows]) if k in ("err", "esc") else np.mean([r[k] for r in rows])) for k in rows[0]}, rows


def line(label, m, base=None):
    """! @brief Ligne de résultat lisible, avec écarts à @p base."""
    d = f" | dPSNR {m['psnr'] - base['psnr']:+.3f} dB, dbpp {m['bpp'] - base['bpp']:+.4f}" if base else ""
    i = f" | id {m['id']:.2f}% (non nuls {m['id_nz']:.2f}%, round(y) {m['id_raw']:.2f}%), err max {m['err']:.2e}" if "id" in m else ""
    log(f"{label:34s} bpp {m['bpp']:.4f} (hors ent. {m['bpp_he']:.4f}) PSNR {m['psnr']:.3f} nz {m['nz']:.2f}%{d}{i}")
