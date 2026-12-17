"""! @brief Q3 (contrôle) : élagage = masquage des canaux retirés ; part de g_a et de g_s dans la perte de PSNR."""
import copy

import numpy as np
import torch

import commun as C
from q3_elagage import CHAIN, prune_state
from aidge_in_space.training.adapt import build_model

model, _, ck = C.load()
tiles = C.eval_tiles(52)
base, _ = C.measure(model, C.torch_runner(model.g_a), tiles)
for tr in ("g_a", "g_s"):
    for ci, _gi in CHAIN[tr][:3]:
        conv = getattr(model, tr)[int(ci)]
        ax = (0, 2, 3) if isinstance(conv, torch.nn.ConvTranspose2d) else (1, 2, 3)
        n = conv.weight.detach().abs().sum(dim=ax).sort().values.numpy()
        C.log(f"{tr}.{ci} normes L1 triées : min {n[0]:.3g}, q25 {n[len(n)//4]:.3g}, médiane {n[len(n)//2]:.3g}, max {n[-1]:.3g}")


def masked(n_keep, parts):
    """! @brief Modèle d'origine dont les canaux non gardés sont mis à zéro dans les transformées @p parts."""
    m = copy.deepcopy(model)
    _sd, kept = prune_state(model, n_keep)
    with torch.no_grad():
        for name, k in kept.items():
            tr, ci = name.split(".")
            if tr not in parts:
                continue
            conv = getattr(m, tr)[int(ci)]
            drop = torch.tensor(sorted(set(range(model.N)) - set(k)))
            if isinstance(conv, torch.nn.ConvTranspose2d):
                conv.weight[:, drop] = 0
            else:
                conv.weight[drop] = 0
            conv.bias[drop] = 0
    return m


def hybrid(n_keep, parts):
    """! @brief Modèle N128 dont seules les transformées @p parts viennent de l'élagué (comparaison par masquage)."""
    return masked(n_keep, parts)


for n_keep in (96, 64):
    sd, _ = prune_state(model, n_keep)
    pm = build_model("factorized", n_keep, model.M, 1)
    pm.load_state_dict(sd)
    pm.eval()
    mk = masked(n_keep, ("g_a", "g_s"))
    x = C.to_tensor(tiles[3][1], channels=1)
    with torch.no_grad():
        ya, yb = pm.g_a(x), mk.g_a(x)
        C.log(f"N{n_keep} : élagué vs masqué, écart max g_a {float((ya - yb).abs().max()):.2e}, "
              f"g_s {float((pm.g_s(ya) - mk.g_s(ya)).abs().max()):.2e}")
    for parts in (("g_a",), ("g_s",)):
        m, _ = C.measure(masked(n_keep, parts), C.torch_runner(masked(n_keep, parts).g_a), tiles)
        C.line(f"N{n_keep} élagage de {parts[0]} seul [52]", m, base)
