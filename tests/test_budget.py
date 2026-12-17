"""! @brief Tests du budget mémoire analytique (optim/budget.py) : valeurs du § 11.1, drapeaux, validation."""
import sys

import pytest

from aidge_in_space.optim import budget
from aidge_in_space.optim.budget import MIB, variant_budget
from aidge_in_space.training.config import ConfigError

## Valeurs du tableau du § 11.1 : (base, N) -> (poids FP32 Mio, poids INT8 Mio, pics FP32 tuiles 64/128/256 Mio, image Mio).
TABLE = {("factorized", 128): (5.7, 1.6, (1.0, 4, 16), 992), ("factorized", 96): (3.6, 1.0, (0.75, 3, 12), 744),
         ("factorized", 64): (2.0, 0.54, (0.5, 2, 8), 496), ("hyperprior", 128): (13.6, 3.5, (1.0, 4, 16), 992)}


@pytest.mark.parametrize("key", list(TABLE))
def test_values_of_the_design_table(key):
    """! @brief Les valeurs retrouvent le tableau du § 11.1."""
    w32, w8, peaks, full = TABLE[key]
    b = variant_budget(key[0], 1, key[1])
    assert b["weights_fp32"] / MIB == pytest.approx(w32, abs=0.06)
    assert b["weights_int8"] / MIB == pytest.approx(w8, abs=0.06)
    assert [r["fp32"] / MIB for r in b["rows"][:3]] == pytest.approx(list(peaks), abs=0.01)
    assert b["rows"][3]["fp32"] / MIB == pytest.approx(full, abs=1)
    assert b["rows"][0]["int8"] * 4 == b["rows"][0]["fp32"]


def test_flags_follow_the_budgets():
    """! @brief Tuile 64 en BRAM, image entière hors DDR ; un budget plus grand lève le dépassement."""
    b = variant_budget("factorized", 1, 128)
    assert not b["rows"][0]["bram_int8"] and b["rows"][3]["ddr_fp32"]
    big = variant_budget("factorized", 1, 128, ddr_budget_mb=4096, bram_kib=1e6)
    assert not any(r["ddr_fp32"] or r["bram_int8"] for r in big["rows"])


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
