"""! @brief Q1 : export ONNX de g_a, import Aidge, écart aux sorties PyTorch ; nature des segments 4 bits."""
import tempfile

import numpy as np

import commun as C

model, enc, ck = C.load()
tiles = C.eval_tiles()
C.log([n for n, _ in tiles])
C.log({k: ck[k] for k in ("pruned", "parent", "roundtrip", "step")})
g = C.G.import_encoder(enc, C.TILE)
C.log("noeuds", C.G.count_nodes(g))
ref = C.torch_runner(enc)
base, _ = C.measure(model, C.torch_runner(model.g_a), tiles)
C.line("fp32 torch (g_a)", base)
C.line("fp32 torch gelé", C.measure(model, ref, tiles, ref)[0], base)
C.line("fp32 Aidge", C.measure(model, C.G.Runner(g), tiles, ref)[0], base)

calib = C.calibration(4)
inputs = C.conv_inputs(enc, calib)
name, module = C.convs(enc)[1]
with tempfile.TemporaryDirectory() as d:
    for bits in ((8, 8, 32), (8, 4, 32), (8, 8, 8)):
        for pc in (False, True):
            try:
                seg = C.quantize_segment(module, "c", inputs[name], bits, "MAX", pc, d)
                C.log(bits, "canal" if pc else "tenseur", C.G.count_nodes(seg))
                for k, (t, v) in sorted(C.producers(seg).items()):
                    a = np.array(v)
                    if a.size > 1000 or "uant" not in k:
                        C.log("   ", k, t, a.dtype, a.shape, "niveaux", len(np.unique(a)), a.min(), a.max(), a.nbytes)
                for n in seg.get_nodes():
                    if n.type() != "Producer":
                        C.log("      ", n.name(), n.type(), n.get_operator().get_output(0).dtype)
                out = C.G.Runner(seg)(inputs[name][0])
                want = module(C.torch.from_numpy(inputs[name][0])).numpy()
                C.log("    SNR sortie dB", round(10 * np.log10(np.mean(want**2) / np.mean((want - out)**2)), 2), out.dtype)
            except Exception as e:
                C.log(bits, pc, "ERREUR", type(e).__name__, str(e)[:300])
