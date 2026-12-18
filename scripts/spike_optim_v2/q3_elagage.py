"""! @brief Q3 : élagage structuré N 128 -> N' en norme L1 (g_a et g_s, M inchangé), checkpoint pruned, contrôles."""
import copy
import sys

import numpy as np
import torch

import commun as C
from aidge_in_space.codecs.bmshj2018 import is_verified
from aidge_in_space.images import load_image, list_images
from aidge_in_space.training.adapt import load_checkpoint_model, model_from_checkpoint
from aidge_in_space.training.loop import roundtrip_check

## Couples (conv, GDN qui suit) de g_a et g_s ; la dernière conv de chaque transformée garde ses sorties.
CHAIN = {"g_a": [("0", "1"), ("2", "3"), ("4", "5"), ("6", None)], "g_s": [("0", "1"), ("2", "3"), ("4", "5"), ("6", None)]}


def l1_kept(conv, n_keep):
    """! @brief Indices gardés d'une conv : les n_keep sorties de plus forte norme L1, triés par indice."""
    w = conv.weight.detach()
    norms = w.abs().sum(dim=(1, 2, 3)) if isinstance(conv, torch.nn.Conv2d) and not isinstance(conv, torch.nn.ConvTranspose2d) \
        else w.abs().sum(dim=(0, 2, 3))
    return sorted(torch.topk(norms, n_keep).indices.tolist())


def prune_state(model, n_keep):
    """! @brief state_dict élagué et indices gardés par couche (noms de clés CompressAI)."""
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    kept = {}
    for tr, chain in CHAIN.items():
        seq = getattr(model, tr)
        prev = None
        for ci, gi in chain:
            conv = seq[int(ci)]
            transposed = isinstance(conv, torch.nn.ConvTranspose2d)
            in_ax, out_ax = (0, 1) if transposed else (1, 0)
            w = sd[f"{tr}.{ci}.weight"]
            if prev is not None:
                w = w.index_select(in_ax, torch.tensor(prev))
            if gi is not None:
                k = l1_kept(conv, n_keep)
                kept[f"{tr}.{ci}"] = k
                idx = torch.tensor(k)
                w = w.index_select(out_ax, idx)
                sd[f"{tr}.{ci}.bias"] = sd[f"{tr}.{ci}.bias"][idx]
                sd[f"{tr}.{gi}.beta"] = sd[f"{tr}.{gi}.beta"][idx]
                sd[f"{tr}.{gi}.gamma"] = sd[f"{tr}.{gi}.gamma"][idx][:, idx]
                prev = k
            sd[f"{tr}.{ci}.weight"] = w.contiguous()
    return sd, kept


def pruned_checkpoint(ck, model, n_keep, source_name):
    """! @brief Checkpoint élagué : state_dict réduit, clé pruned, sans optimiseurs ni roundtrip."""
    sd, kept = prune_state(model, n_keep)
    out = {k: v for k, v in ck.items() if k not in ("state_dict", "optimizer", "aux_optimizer", "roundtrip")}
    out.update(state_dict=sd, optimizer=None, aux_optimizer=None, step=0,
               pruned={"N": n_keep, "M": model.M, "kept": kept, "from": source_name})
    return out


model, _, ck = C.load()
# (a) élagage sans canal retiré = modèle d'origine bit à bit
sd, kept = prune_state(model, model.N)
same = all(torch.equal(sd[k], v) for k, v in model.state_dict().items()) and sd.keys() == model.state_dict().keys()
C.log("(a) N'=N : state_dict identique bit à bit :", same, "| indices = range(N) :", all(v == list(range(model.N)) for v in kept.values()))
ident = model_from_checkpoint(pruned_checkpoint(ck, model, model.N, C.CKPT.name))
x = C.to_tensor(C.eval_tiles(1)[0][1], channels=1)
with torch.no_grad():
    C.log("    sorties g_a et g_s identiques :", torch.equal(ident.g_a(x), model.g_a(x)),
          torch.equal(ident.g_s(model.g_a(x)), model.g_s(model.g_a(x))))

tiles8 = C.eval_tiles(8)
tiles52 = C.eval_tiles(52)
base8, _ = C.measure(model, C.torch_runner(model.g_a), tiles8)
base52, _ = C.measure(model, C.torch_runner(model.g_a), tiles52)
C.line("N128 d'origine [8]", base8)
C.line("N128 d'origine [52]", base52)
for n_keep in [int(a) for a in sys.argv[1:]] or [96, 64]:
    pck = pruned_checkpoint(ck, model, n_keep, C.CKPT.name)
    path = C.OUT / f"bmshj2018-factorized_c1_N{n_keep}_M192_q1_lambda0.0018_ft1_elague.pt"
    torch.save(pck, path)
    # (b) relu par weights_only et model_from_checkpoint
    pm, pck2 = load_checkpoint_model(path)
    C.log(f"(b) N{n_keep} : chargé, g_a.0 {tuple(pm.g_a[0].weight.shape)}, g_s.6 {tuple(pm.g_s[6].weight.shape)}, N={pm.N} M={pm.M}, "
          f"is_verified={is_verified(pck2)}, taille {path.stat().st_size / 2**20:.2f} Mio")
    # (c) aller-retour complet (le même que celui du checkpoint final)
    img = load_image(list_images(C.REPO / "data/kodak")[0], "gris") if list_images(C.REPO / "data/kodak") else tiles52[0][1]
    rt = roundtrip_check(pm, "factorized", img)
    C.log(f"(c) N{n_keep} : roundtrip_check ok, {rt['symboles']} symboles, {rt['bpp']:.4f} bpp, échappements {rt['echappements']}")
    # (d) PSNR et débit avant récupération (measure() vérifie aussi l'aller-retour des symboles de chaque tuile)
    m8, _ = C.measure(pm, C.torch_runner(pm.g_a), tiles8)
    m52, _ = C.measure(pm, C.torch_runner(pm.g_a), tiles52)
    C.line(f"N{n_keep} élagué non récupéré [8]", m8, base8)
    C.line(f"N{n_keep} élagué non récupéré [52]", m52, base52)
    # ONNX + Aidge : l'élagué passe par le même chemin que l'original
    enc = C.freeze(pm.g_a).requires_grad_(False)
    g = C.G.import_encoder(enc, C.TILE)
    m, _ = C.measure(pm, C.G.Runner(g), tiles8, C.torch_runner(enc))
    C.line(f"N{n_keep} élagué, Aidge fp32 [8]", m, m8)
