"""Spike GPU du fine-tuning bmshj2018 : pas/s et pic mémoire, batch x crop, avec et sans AMP.
Autonome : n'importe que torch et aidge_in_space.nn (présents dans l'image du worker). Poids aléatoires (le débit n'en dépend pas).
Usage : python - < spike_gpu.py   (variables SPIKE_STEPS, SPIKE_CROP facultatives)"""
import math, os, time, torch, torch.nn.functional as F
from aidge_in_space import nn as m
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STEPS = int(os.environ.get("SPIKE_STEPS", 30)); CROP = int(os.environ.get("SPIKE_CROP", 256))
torch.backends.cudnn.benchmark = True
TAIL = math.log(2 / 1e-9 - 1)

def aux_loss(eb):
    target = torch.tensor([-TAIL, 0.0, TAIL], device=eb.quantiles.device)
    return (eb._logits(eb.quantiles.squeeze(1)) - target).abs().sum()

def step(model, x, amp):
    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
        y = model.g_a(x)
        if hasattr(model, "h_a"):
            z = model.h_a(y.abs())
    y = y.float()
    y_t = y + torch.empty_like(y).uniform_(-0.5, 0.5)
    if hasattr(model, "h_a"):
        z = z.float(); z_t = z + torch.empty_like(z).uniform_(-0.5, 0.5)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            scales = model.h_s(z_t)
        liks = [m.gaussian_likelihood(y_t, scales.float()), model.entropy_bottleneck.likelihood(z_t)]
    else:
        liks = [model.entropy_bottleneck.likelihood(y_t)]
    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
        x_hat = model.g_s(y_t)
    n = x.shape[0] * x.shape[2] * x.shape[3]
    bpp = sum(-torch.log2(l.clamp_min(1e-9)).sum() for l in liks) / n
    return 0.0067 * 255 ** 2 * F.mse_loss(x_hat.float(), x) + bpp

def bench(arch, in_ch, batch, amp):
    model = arch(128, 192).to(dev)
    if in_ch == 1:
        c = model.g_a[0]; model.g_a[0] = torch.nn.Conv2d(1, c.out_channels, 5, 2, 2).to(dev)
        d = model.g_s[-1]; model.g_s[-1] = torch.nn.ConvTranspose2d(d.in_channels, 1, 5, 2, 2, 1).to(dev)
    aux = [p for n_, p in model.named_parameters() if n_.endswith("quantiles")]
    main = [p for n_, p in model.named_parameters() if not n_.endswith("quantiles")]
    opt, aopt = torch.optim.Adam(main, 1e-4), torch.optim.Adam(aux, 1e-3)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    x = torch.rand(batch, in_ch, CROP, CROP, device=dev)
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    for i in range(STEPS + 5):
        if i == 5:
            if dev.type == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
        opt.zero_grad(set_to_none=True); aopt.zero_grad(set_to_none=True)
        loss = step(model, x, amp)
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(main, 1.0)
        scaler.step(opt); scaler.update()
        a = aux_loss(model.entropy_bottleneck); a.backward(); aopt.step()
    if dev.type == "cuda": torch.cuda.synchronize()
    it = STEPS / (time.perf_counter() - t)
    mem = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else float("nan")
    ok = torch.isfinite(loss).item()
    del model, opt, aopt, x
    if dev.type == "cuda": torch.cuda.empty_cache()
    return it, mem, ok

print(f"device={dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} torch={torch.__version__} crop={CROP} steps={STEPS}")
print("| modèle | canaux | batch | AMP | pas/s | images/s | pic mémoire (Mio) | perte finie |")
for arch in (m.FactorizedPrior2018, m.ScaleHyperprior2018):
    for in_ch in (1, 3):
        for batch in (8, 16):
            for amp in (False, True):
                if amp and dev.type != "cuda": continue
                try:
                    it, mem, ok = bench(arch, in_ch, batch, amp)
                    print(f"| {arch.__name__} | {in_ch} | {batch} | {amp} | {it:.2f} | {it*batch:.1f} | {mem:.0f} | {ok} |", flush=True)
                except torch.OutOfMemoryError:
                    print(f"| {arch.__name__} | {in_ch} | {batch} | {amp} | OOM | | | |", flush=True); torch.cuda.empty_cache()
