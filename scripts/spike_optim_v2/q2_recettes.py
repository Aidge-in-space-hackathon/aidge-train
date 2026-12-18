"""! @brief Q2 : recette mixte 8 bits puis 4 bits sur g_a, mesurée sur 8 tuiles de viveris-test (et 52 en contrôle)."""
import copy
import sys
import time

import numpy as np
import torch

import commun as C
from aidge_in_space.optim.export_c import _quantizer_params


def prequant(encoder, per_channel=True, search=False, bits=4, keep=()):
    """! @brief Copie de l'encodeur dont les poids des conv 5x5 sont arrondis sur 2^(bits-1)-1 niveaux symétriques.

    @param search  Échelle choisie par minimisation de l'erreur quadratique (alpha de 0,5 à 1 x max) au lieu du max.
    """
    e = copy.deepcopy(encoder)
    q = 2 ** (bits - 1) - 1
    for _n, m in C.convs(e):
        if _n in keep:
            continue
        w = m.weight.data
        dims = tuple(range(1, w.dim())) if per_channel else tuple(range(w.dim()))
        amax = w.abs().amax(dim=dims, keepdim=True)
        best, err = None, None
        for a in (np.linspace(0.5, 1.0, 26) if search else [1.0]):
            s = amax * float(a) / q
            wq = torch.clamp(torch.round(w / s), -q, q) * s
            e2 = ((wq - w) ** 2).sum(dim=dims, keepdim=True)
            if best is None:
                best, err = wq, e2
            else:
                better = e2 < err
                best, err = torch.where(better, wq, best), torch.minimum(e2, err)
        m.weight.data = best
    return e


def describe(graph):
    """! @brief Preuve que la quantification a eu lieu : types et niveaux des poids, biais et bornes des activations."""
    out = []
    for n in graph.get_nodes():
        if n.type() == "Producer" and "_dq_" not in n.name():
            a = np.array(n.get_operator().get_output(0))
            if a.ndim == 4 and a.shape[-1] == 5:
                lv = max(len(np.unique(a[o])) for o in range(a.shape[0]))
                out.append(f"W {n.get_operator().get_output(0).dtype} [{a.min()},{a.max()}] niv/canal<={lv}")
            elif a.ndim == 1 and "bias" in n.name():
                out.append(f"b {n.get_operator().get_output(0).dtype} [{a.min()},{a.max()}]")
        elif n.type() == "Quantizer" and "InputRescaling" in n.name():
            out.append(f"A [{_quantizer_params(n)[1]}]")
    return sorted(set(out))


def cast_int4(graph):
    """! @brief Constantes int4 recopiées en int8 (valeurs inchangées) : il n'y a pas de noyau CPU int4."""
    for n in graph.get_nodes():
        if n.type() == "Producer" and n.get_operator().get_output(0).dtype == C.aidge_core.dtype.int4:
            n.get_operator().set_datatype(C.aidge_core.dtype.int8)


model, enc, _ = C.load()
tiles8 = C.eval_tiles(8)
tiles52 = C.eval_tiles(52)
calib = C.calibration(32)
ref = C.torch_runner(enc)
base8, _ = C.measure(model, ref, tiles8)
base52, _ = C.measure(model, ref, tiles52)
C.log("calibration : 32 tuiles 64x64 de data/train/viveris ; test : 8 tuiles de sources différentes")
C.line("fp32 PyTorch (8 tuiles)", base8)
C.line("fp32 PyTorch (52 tuiles)", base52)

inputs = C.conv_inputs(enc, calib)
RECIPES = [
    # nom, encodeur source, bits (act, poids, biais), clipping, par canal, options
    ("Aidge fp32", None, None, None, None, {}),
    ("mixte W8A8 tenseur MAX", enc, (8, 8, 32), "MAX", False, {}),
    ("mixte W8A8 canal MAX", enc, (8, 8, 32), "MAX", True, {}),
    ("mixte W8A8 canal MSE", enc, (8, 8, 32), "MSE", True, {}),
    ("Aidge natif W4A8 canal (int4->int8)", enc, (8, 4, 32), "MAX", True, {"cast": True}),
    ("Aidge natif W4A4 canal fake_quant", enc, (4, 4, 32), "MAX", True, {"fake": True}),
    ("W4 canal max (torch) + mixte W8A8 canal", prequant(enc), (8, 8, 32), "MAX", True, {}),
    ("W4 canal MSE (torch) + mixte W8A8 canal", prequant(enc, search=True), (8, 8, 32), "MAX", True, {}),
    ("W4 canal MSE (torch) + mixte W8A8 canal MSE", prequant(enc, search=True), (8, 8, 32), "MSE", True, {}),
    ("conv0 W8, autres W4 canal MSE (torch) + mixte canal MSE", prequant(enc, search=True, keep=("0",)), (8, 8, 32), "MSE", True, {}),
    ("W4 tenseur (torch) + mixte W8A8 tenseur", prequant(enc, per_channel=False), (8, 8, 32), "MAX", False, {}),
]
only = sys.argv[1:]
for name, e, bits, clip, pc, opt in RECIPES:
    if only and not any(o in name for o in only):
        continue
    t0 = time.time()
    try:
        if e is None:
            g = C.G.import_encoder(enc, C.TILE)
        else:
            ins = C.conv_inputs(e, calib) if e is not enc else inputs
            kw = {"explicit": False, "fake_quantize": True} if opt.get("fake") else {}
            g = C.build_mixed(e, calib, bits, clip, pc, inputs=ins, **kw)
            if opt.get("cast"):
                cast_int4(g)
            C.log("   ", name, "noeuds", C.G.count_nodes(g))
            C.log("   ", "; ".join(describe(g)))
        run = C.G.Runner(g)
        m8, _ = C.measure(model, run, tiles8, ref)
        m52, _ = C.measure(model, run, tiles52, ref)
        C.line(name + " [8]", m8, base8)
        C.line(name + " [52]", m52, base52)
    except Exception as ex:
        C.log(name, "ERREUR", type(ex).__name__, str(ex).replace("\n", " ")[:200])
    if e is not None and e is not enc and "torch" in name:
        m, _ = C.measure(model, C.torch_runner(e), tiles8, ref)
        C.line("  (même poids 4 bits, activations fp32, PyTorch) [8]", m, base8)
    C.log(f"    {time.time() - t0:.0f} s")
