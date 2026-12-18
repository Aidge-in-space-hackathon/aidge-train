"""! @brief Tailles mesurées d'une variante : octets des poids par type, pic d'activations, binaire, verdicts DDR et BRAM.

Fonctions pures (seul inventory_from_encoder lit un module torch). Les poids sont comptés dans leur vrai type : poids de
convolution en FP32, INT8 ou INT4 rangé (2 par octet), biais INT32 et paramètres de GDN FP32 dans les recettes entières.
Les échelles de quantification ne sont pas comptées, comme dans optim/memory.py. Le pic d'activations vient de la formule
de optim/budget.py (GDN à trois tampons FP32), sauf si le plan mémoire d'Aidge est fourni.
"""
from pathlib import Path

from ..training.config import ConfigError
from . import budget
from .config import DEFAULT_BRAM_KIB, DEFAULT_DDR_BUDGET_MB, RECIPE_BITS

## Octets par Kio et par Mio.
KIB, MIB = 1024, 1024 * 1024
## Noms possibles de l'exécutable d'un export.
BINARY_NAMES = ("main", "main.exe", "bin/main", "bin/main.exe")


def inventory_from_layers(L):
    """! @brief Inventaire des tenseurs depuis les couches de budget.layers() (sans torch).

    @param L  Résultat de budget.layers().
    @return Dictionnaire @c convs (liste de couples (poids, biais), dans l'ordre) et @c float_params (paramètres de GDN).
    """
    convs = [(ci * co * k * k, co) for _n, ci, co, k, _s in L if k != 0]
    return {"convs": convs, "float_params": sum(co * co + co for _n, _ci, co, k, _s in L if k == 0)}


def inventory_from_encoder(encoder):
    """! @brief Inventaire des tenseurs d'un encodeur gelé : convolutions à noyau > 1 et reste en flottant.

    @param encoder  Encodeur gelé (Ballé 2017 ou bmshj2018).
    @return Même forme que inventory_from_layers().
    """
    import torch
    convs, conv_params = [], 0
    for _n, m in encoder.named_children():
        if isinstance(m, torch.nn.Conv2d) and max(m.kernel_size) > 1:
            nb = m.bias.numel() if m.bias is not None else 0
            convs.append((m.weight.numel(), nb))
            conv_params += m.weight.numel() + nb
    total = sum(p.numel() for p in encoder.parameters())
    return {"convs": convs, "float_params": total - conv_params}


def _bits(recipe):
    """! @brief Bits des poids d'une recette, ou ConfigError."""
    if recipe not in RECIPE_BITS:
        raise ConfigError(f"recette inconnue : {recipe!r}")
    return RECIPE_BITS[recipe]


def weight_bytes(inventory, recipe):
    """! @brief Octets des poids par type pour une recette.

    @param inventory  Résultat de inventory_from_layers() ou inventory_from_encoder().
    @param recipe     @c fp32, @c int8, @c mixte ou @c mixte4 (la première convolution reste en 8 bits).
    @return Dictionnaire @c conv, @c bias, @c float, @c total (octets) et @c conv_weights (poids de convolution seuls).
    @throws ConfigError si la recette est inconnue.
    """
    bits = _bits(recipe)
    conv = bias = 0
    for i, (w, b) in enumerate(inventory["convs"]):
        if bits == 32:
            conv, bias = conv + 4 * w, bias + 4 * b
        else:
            per = 4 if (bits == 4 and i > 0) else 8
            conv, bias = conv + (-(-w * per // 8)), bias + 4 * b
    flt = 4 * inventory["float_params"]
    return {"conv": conv, "bias": bias, "float": flt, "total": conv + bias + flt, "conv_weights": conv + bias}


def peak_bytes(base, in_ch, N, M, tile, aidge_peak_bytes=None):
    """! @brief Pic d'activations en octets : plan mémoire Aidge si fourni, sinon formule de budget.py.

    @param tile              Tuile (C, H, W).
    @param aidge_peak_bytes  Pic mesuré par optim/memory.py, ou None.
    @return Octets.
    """
    if aidge_peak_bytes:
        return int(aidge_peak_bytes)
    return 4 * budget.peak_activations(budget.layers(in_ch, N, M, base), tile[1], tile[2])


def verdict(needed_bytes, budget_bytes):
    """! @brief Verdict d'une mémoire : besoin face à budget.

    @return Dictionnaire @c needed, @c budget, @c fits, @c overflow (octets au-dessus du budget, 0 sinon), @c margin
            (octets restants, 0 si dépassé) et @c ratio (besoin / budget).
    @throws ConfigError si le budget n'est pas strictement positif.
    """
    if not budget_bytes > 0:
        raise ConfigError(f"budget : nombre strictement positif attendu (reçu {budget_bytes!r})")
    needed, cap = int(needed_bytes), int(budget_bytes)
    return {"needed": needed, "budget": cap, "fits": needed <= cap, "overflow": max(0, needed - cap),
            "margin": max(0, cap - needed), "ratio": round(needed / cap, 3)}


def binary_size(export_dir):
    """! @brief Taille du binaire d'un export et de tous ses fichiers, si le dossier existe.

    @param export_dir  Dossier d'export, ou None.
    @return Dictionnaire @c binary_bytes (None sans exécutable) et @c export_bytes (None sans dossier).
    """
    out = {"binary_bytes": None, "export_bytes": None}
    if export_dir is None or not Path(export_dir).is_dir():
        return out
    root = Path(export_dir)
    out["export_bytes"] = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    for name in BINARY_NAMES:
        if (root / name).is_file():
            out["binary_bytes"] = (root / name).stat().st_size
            break
    return out


def sizes_report(inventory, recipe, base, in_ch, N, M, tile, ddr_budget_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB,
                 aidge_peak_bytes=None, export_dir=None):
    """! @brief Clé @c sizes d'une variante : poids par type, pic, binaire, verdicts DDR et BRAM.

    La DDR doit contenir poids + pic d'activations ; la BRAM, le pic (les poids vivent en DDR). Les activations sont en
    FP32 pour toutes les recettes.
    @param ddr_budget_mb  Budget DDR réglable (Mo).
    @param bram_kib       BRAM (Kio).
    @return Dictionnaire @c recipe, @c bits, @c weights, @c peak_bytes, @c peak_source, @c binary, @c ddr, @c bram.
    @throws ConfigError si un budget ou la recette est invalide.
    """
    ddr, bram = budget.check_budgets(ddr_budget_mb, bram_kib)
    w = weight_bytes(inventory, recipe)
    peak = peak_bytes(base, in_ch, N, M, tile, aidge_peak_bytes)
    return {"recipe": recipe, "bits": _bits(recipe), "weights": w, "peak_bytes": peak,
            "peak_source": "aidge" if aidge_peak_bytes else "formule", "binary": binary_size(export_dir),
            "ddr": verdict(w["total"] + peak, ddr * MIB), "bram": verdict(peak, bram * KIB)}
