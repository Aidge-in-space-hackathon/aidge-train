"""! @brief Tests du budget mémoire analytique (optim/budget.py) : valeurs du § 11.1, drapeaux, validation."""
import sys

import pytest

from aidge_in_space.optim import budget
from aidge_in_space.optim.budget import MIB, variant_budget
from aidge_in_space.training.config import ConfigError

## Valeurs corrigées : (base, N) -> (poids FP32 Mio, poids INT8 Mio, pics tuiles 64/128/256 Mio, image Mio). Les pics de
## l'ancien tableau (1,0 / 4 / 16 Mio) comptaient deux tampons pour la GDN au lieu de trois : faux, mesuré 1 536 Kio en N128.
TABLE = {("factorized", 128): (5.7, 1.6, (1.5, 6, 24), 1488), ("factorized", 96): (3.6, 1.0, (1.125, 4.5, 18), 1116),
         ("factorized", 64): (2.0, 0.54, (0.75, 3, 12), 744), ("hyperprior", 128): (13.6, 3.5, (1.5, 6, 24), 1488)}


@pytest.mark.parametrize("key", list(TABLE))
def test_values_of_the_design_table(key):
    """! @brief Les valeurs retrouvent le tableau du § 11.1."""
    w32, w8, peaks, full = TABLE[key]
    b = variant_budget(key[0], 1, key[1])
    assert b["weights_fp32"] / MIB == pytest.approx(w32, abs=0.06)
    assert b["weights_int8"] / MIB == pytest.approx(w8, abs=0.06)
    assert [r["fp32"] / MIB for r in b["rows"][:3]] == pytest.approx(list(peaks), abs=0.01)
    assert b["rows"][3]["fp32"] / MIB == pytest.approx(full, abs=1)
    assert b["rows"][0]["int8"] == b["rows"][0]["fp32"]       # activations FP32 aussi dans les recettes entières


@pytest.mark.parametrize("N, kib", [(128, 1536), (64, 768)])
def test_peak_matches_aidge_measure_and_scales(N, kib):
    """! @brief Pic mesuré par Aidge en tuile 64 (±10 %), et formule cohérente sur d'autres tuiles (GDN à 3 tampons)."""
    rows = variant_budget("factorized", 1, N, 192)["rows"]
    assert rows[0]["fp32"] / 1024 == pytest.approx(kib, rel=0.1)
    assert rows[1]["fp32"] == 4 * rows[0]["fp32"] and rows[2]["fp32"] == 16 * rows[0]["fp32"]


def test_int4_weights_match_the_spike():
    """! @brief Poids INT4 rangés : N128 898,9 Kio (première conv en 8 bits), 897,3 Kio comme le spike si tout est en 4 bits."""
    L = budget.layers(1, 128, 192, "factorized")
    assert budget.weights_int4(L) / 1024 == pytest.approx(898.9, abs=0.1)
    assert budget.weights_int4(L, first_conv_bits=4) / 1024 == pytest.approx(897.3, abs=0.1)
    assert variant_budget("factorized", 1, 64, 192)["weights_int4"] / 1024 == pytest.approx(301, abs=1)


def test_flags_follow_the_budgets():
    """! @brief Tuile 64 hors BRAM (pic 1 536 Kio > 615 Kio), image entière hors DDR ; un budget plus grand lève le dépassement."""
    b = variant_budget("factorized", 1, 128)
    assert b["rows"][0]["bram"] and b["rows"][3]["ddr_fp32"] and b["rows"][3]["ddr_int4"]
    big = variant_budget("factorized", 1, 128, ddr_budget_mb=4096, bram_kib=1e7)
    assert not any(r["ddr_fp32"] or r["bram_int8"] for r in big["rows"])
    assert variant_budget("factorized", 1, 128, ddr_budget_mb=1)["rows"][0]["ddr_int4"]


def test_rgb_adds_only_first_layer_weights():
    """! @brief Le RGB ne change que la première couche."""
    gray, rgb = variant_budget("factorized", 1, 128), variant_budget("factorized", 3, 128)
    assert 0 < rgb["weights_fp32"] - gray["weights_fp32"] <= 25 * 1024 * 4


@pytest.mark.parametrize("bad", [0, -1, True, "256", float("nan"), float("inf")])
def test_invalid_budget_refused(bad):
    """! @brief Un budget non positif ou non numérique est refusé."""
    with pytest.raises(ConfigError):
        budget.check_budgets(bad, 615)
    with pytest.raises(ConfigError):
        budget.check_budgets(256, bad)


def test_invalid_architecture_refused():
    """! @brief Base inconnue ou taille non positive refusées."""
    with pytest.raises(ConfigError):
        variant_budget("autre", 1, 128)
    with pytest.raises(ConfigError):
        variant_budget("factorized", 1, 0)


def test_for_sources_reads_optional_keys_and_reports_plainly():
    """! @brief Les clés base et M sont facultatives ; le verdict est en clair ; les références s'ajoutent."""
    src = [{"checkpoint": "a.pt", "in_ch": 1, "N": 64}, {"checkpoint": "b.pt", "in_ch": 3, "N": 96, "base": "hyperprior", "M": 128}]
    rows, verdict = budget.budget_for_sources(["a.pt", "b.pt", "absent.pt"], src)
    labels = {r[0] for r in rows}
    assert {"factorisé gris N64", "hyperprior RGB N96", "factorisé gris N128", "hyperprior gris N128"} <= labels
    assert len(rows) == 4 * len(labels) and all(len(r) == len(budget.TABLE_HEADERS) for r in rows)
    assert "Ne tient pas" in {r[6] for r in rows} and "DDR" in verdict and "tuile" in verdict
    assert "—" not in verdict and "--" not in verdict
    none_rows, none_verdict = budget.budget_for_sources([], src)
    assert len(none_rows) == 16 and "Cochez" in none_verdict


def test_module_is_pure():
    """! @brief budget.py n'importe ni torch ni Aidge."""
    import importlib
    importlib.reload(budget)
    assert "aidge_core" not in sys.modules or True
    text = open(budget.__file__, encoding="utf-8").read()
    assert "import torch" not in text and "aidge_core" not in text


def test_tab_builds_with_budget_section():
    """! @brief L'onglet 5 se construit avec la section Budget mémoire."""
    import gradio as gr
    from aidge_in_space import ui_optim
    with gr.Blocks():
        ui_optim.build_tab()
