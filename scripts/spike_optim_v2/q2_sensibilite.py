"""! @brief Q2 (complément, PyTorch seul) : sensibilité de chaque conv aux poids 4 bits par canal (échelle MSE), activations fp32."""
import copy

import numpy as np
import torch

import commun as C


def quant_layer(m, bits, search=True):
    """! @brief Arrondit en place les poids d'une conv sur 2^(bits-1)-1 niveaux symétriques par canal de sortie."""
    q = 2 ** (bits - 1) - 1
    w = m.weight.data
    amax = w.abs().amax(dim=(1, 2, 3), keepdim=True)
    best, err = None, None
    for a in (np.linspace(0.3, 1.0, 36) if search else [1.0]):
        s = amax * float(a) / q
        wq = torch.clamp(torch.round(w / s), -q, q) * s
        e2 = ((wq - w) ** 2).sum(dim=(1, 2, 3), keepdim=True)
        best, err = (wq, e2) if best is None else (torch.where(e2 < err, wq, best), torch.minimum(e2, err))
    m.weight.data = best


model, enc, _ = C.load()
tiles = C.eval_tiles(52)
tiles8 = C.eval_tiles(8)
ref = C.torch_runner(enc)
base, _ = C.measure(model, ref, tiles)
base8, _ = C.measure(model, ref, tiles8)
C.line("fp32 [52]", base)
CASES = [("conv0 seule en 4 bits", {"0": 4}), ("conv2 seule", {"2": 4}), ("conv4 seule", {"4": 4}), ("conv6 seule", {"6": 4}),
         ("toutes 4 bits", {"0": 4, "2": 4, "4": 4, "6": 4}), ("toutes 5 bits", {"0": 5, "2": 5, "4": 5, "6": 5}),
         ("toutes 6 bits", {"0": 6, "2": 6, "4": 6, "6": 6}), ("0 et 6 en 8, 2 et 4 en 4", {"0": 8, "2": 4, "4": 4, "6": 8}),
         ("0 en 8, 2-4-6 en 4", {"0": 8, "2": 4, "4": 4, "6": 4})]
for label, spec in CASES:
    e = copy.deepcopy(enc)
    for n, m in C.convs(e):
        if n in spec:
            quant_layer(m, spec[n])
    m52, _ = C.measure(model, C.torch_runner(e), tiles, ref)
    m8, _ = C.measure(model, C.torch_runner(e), tiles8, ref)
    nbytes = sum(m.weight.numel() * spec.get(n, 32) / 8 for n, m in C.convs(e))
    C.line(f"{label} [52]", m52, base)
    C.log(f"    [8] dPSNR {m8['psnr'] - base8['psnr']:+.3f} dB, dbpp {m8['bpp'] - base8['bpp']:+.4f} ; poids conv {nbytes / 1024:.0f} Kio")
