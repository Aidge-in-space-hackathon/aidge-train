"""! @brief Q4 : octets des poids par type et pic d'activations Aidge (plan mémoire et export C++), face à optim/budget.py."""
import re

import numpy as np

import commun as C
from aidge_in_space.optim import budget, export, memory

KIB = 1024


def weight_bytes(graph):
    """! @brief Octets des constantes du graphe par rôle et type réel : conv 5x5 (poids, biais), GDN, autres."""
    out, seen = {}, set()
    for n in graph.get_nodes():
        if n.type() not in ("Conv2D", "PaddedConv2D"):
            continue
        parents = n.get_parents()
        w = np.array(parents[1].get_operator().get_output(0))
        role = "conv" if w.shape[-1] == 5 else "gdn"
        for p, part in zip(parents[1:3], ("poids", "biais")):
            if p is None:
                continue
            t = p.get_operator().get_output(0)
            key = f"{role} {part} {str(t.dtype).split('.')[-1]}"
            out[key] = out.get(key, 0) + int(np.array(t).nbytes)
            seen.add(p.name())
    rest = sum(int(np.array(n.get_operator().get_output(0)).nbytes) for n in graph.get_nodes()
               if n.type() == "Producer" and n.name() not in seen)
    out["autres constantes (échelles)"] = rest
    return out


def pool_bytes(folder):
    """! @brief Taille du tableau mem_0 de l'export C++ (pool d'activations)."""
    text = (folder / "dnn/src/forward.cpp").read_text(encoding="utf-8")
    return [int(v) for v in re.findall(r"static unsigned char mem_\d+\[(\d+)\]", text)]


for N, path in ((128, C.CKPT), (64, C.OUT / "bmshj2018-factorized_c1_N64_M192_q1_lambda0.0018_ft1_elague.pt")):
    model, enc, _ = C.load(path)
    calib = C.calibration(32)
    b = budget.variant_budget("factorized", 1, N, 192)
    row = next(r for r in b["rows"] if r["name"] == "tuile 64")
    n_conv = sum(m.weight.numel() for _n, m in C.convs(enc))
    n_bias = sum(m.bias.numel() for _n, m in C.convs(enc))
    n_gdn = sum(p.numel() for k, p in model.g_a.state_dict().items() if k.split(".")[0] in ("1", "3", "5"))
    C.log(f"=== N{N} : {n_conv} poids conv, {n_bias} biais conv, {n_gdn} paramètres GDN")
    C.log(f"  analytique : fp32 {4 * (n_conv + n_bias + n_gdn) / KIB:.1f} Kio ; int8 (W int8, biais int32, GDN fp32) "
          f"{(n_conv + 4 * n_bias + 4 * n_gdn) / KIB:.1f} Kio ; int4 rangé 2/octet (biais int32, GDN fp32) "
          f"{(n_conv / 2 + 4 * n_bias + 4 * n_gdn) / KIB:.1f} Kio, dont GDN {4 * n_gdn / KIB:.1f} Kio")
    C.log(f"  budget.py : poids fp32 {b['weights_fp32'] / KIB:.1f} Kio, int8 {b['weights_int8'] / KIB:.1f} Kio ; "
          f"pic tuile 64 fp32 {row['fp32'] / KIB:.0f} Kio, int8 {row['int8'] / KIB:.0f} Kio")
    for recipe in ("fp32", "mixte"):
        build = (lambda: C.G.import_encoder(enc, C.TILE)) if recipe == "fp32" else \
            (lambda: C.build_mixed(enc, calib, (8, 8, 32), "MAX", True))
        g = build()
        rep = memory.memory_report(g, calib[:1])
        wb = weight_bytes(g)
        folder = C.OUT / f"export_{recipe}_N{N}"
        export.generate(build(), folder, calib[:1])
        C.log(f"  {recipe} : plan Aidge pic {rep['peak_bytes'] / KIB:.0f} Kio, pool export mem_0 {[p / KIB for p in pool_bytes(folder)]} Kio ; "
              f"memory.weights {rep['weights_bytes'] / KIB:.1f} Kio")
        C.log("     poids par type (Kio) :", {k: round(v / KIB, 1) for k, v in sorted(wb.items())})
