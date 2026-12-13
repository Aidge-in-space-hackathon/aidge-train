"""Spike : adaptation gris exacte au pas 0 des modèles bmshj2018 (somme sur conv1 de g_a, moyenne sur la dernière deconv de g_s)."""
import sys, copy, torch, numpy as np
sys.path.insert(0, ".")  # lancer depuis la racine du dépôt
from aidge_in_space import nn as m
from aidge_in_space.codecs import bmshj2018 as b
from aidge_in_space import config, images
torch.manual_seed(0)

def to_gray(model):
    g = copy.deepcopy(model)
    c0 = g.g_a[0]; new = torch.nn.Conv2d(1, c0.out_channels, c0.kernel_size, c0.stride, c0.padding)
    new.weight.data = c0.weight.data.sum(1, keepdim=True); new.bias.data = c0.bias.data.clone(); g.g_a[0] = new
    d = g.g_s[-1]; nd = torch.nn.ConvTranspose2d(d.in_channels, 1, d.kernel_size, d.stride, d.padding, d.output_padding)
    nd.weight.data = d.weight.data.mean(1, keepdim=True); nd.bias.data = d.bias.data.mean().reshape(1); g.g_s[-1] = nd
    g.in_ch = 1
    return g

def load(key, arch, q):
    model = arch(*b.channels(q))
    sd = torch.hub.load_state_dict_from_url(f"{b.ROOT_URL}/{b.URLS[key][q]}", model_dir=str(b.WEIGHTS_DIR), map_location="cpu", check_hash=True, progress=False)
    return m.load_compatible(model, sd)

paths = images.list_images(config.KODAK_DIR) if config.KODAK_DIR.exists() else []
if paths:
    x = images.to_tensor(images.load_image(paths[0], "gris"))[:, :, :512, :768]
    src = paths[0].name
else:
    x = torch.rand(1, 1, 256, 256); src = "aléatoire"
print("image", src, tuple(x.shape))
for key, arch in [("bmshj2018-factorized", m.FactorizedPrior2018), ("bmshj2018-hyperprior", m.ScaleHyperprior2018)]:
    for q in (1, 3):
        rgb = load(key, arch, q); gray = to_gray(rgb).eval()
        with torch.no_grad():
            x3 = x.repeat(1, 3, 1, 1)
            y3, y1 = rgb.g_a(x3), gray.g_a(x)
            dy = (y3 - y1).abs().max().item()
            yh = torch.round(y1)
            xr = rgb.g_s(yh).mean(1, keepdim=True); xg = gray.g_s(yh)
            dx = (xr - xg).abs().max().item()
            dz = float("nan")
            if hasattr(rgb, "h_a"):
                dz = (rgb.h_a(y3.abs()) - gray.h_a(y1.abs())).abs().max().item()
            diff_round = (torch.round(y3) != yh).sum().item()
            mse = ((xg.clamp(0, 1) - x) ** 2).mean().item()
        print(f"{key} q{q}: max|Δy|={dy:.2e} max|Δz|={dz:.2e} max|Δx̂|={dx:.2e} symboles arrondis différents={diff_round}/{yh.numel()} PSNR gris={10*np.log10(1/mse):.2f} dB")
