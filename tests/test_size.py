"""! @brief Tests des tailles mesurées (optim/size.py) : poids par type, pic, verdicts DDR et BRAM, binaire."""
import pytest

from aidge_in_space.optim import budget, size
from aidge_in_space.training.config import ConfigError


def _inv(N=128):
    """! @brief Inventaire d'un g_a factorisé gris."""
    return size.inventory_from_layers(budget.layers(1, N, 192, "factorized"))


@pytest.mark.parametrize("recipe, kib", [("fp32", 5808.25), ("mixte", 1598.875), ("mixte4", 898.875)])
def test_weight_bytes_per_type_match_the_spike(recipe, kib):
    """! @brief N128 : poids exacts par recette (GDN FP32 et biais INT32 comptés dans leur type)."""
    w = size.weight_bytes(_inv(), recipe)
    assert w["total"] / 1024 == pytest.approx(kib, abs=0.01)
    assert w["total"] == w["conv"] + w["bias"] + w["float"]
    if recipe != "fp32":
        assert w["float"] / 1024 == pytest.approx(193.5) and w["bias"] == 4 * (3 * 128 + 192)


def test_unknown_recipe_refused():
    """! @brief Une recette inconnue lève ConfigError."""
    with pytest.raises(ConfigError):
        size.weight_bytes(_inv(), "int5")


def test_peak_uses_formula_unless_aidge_is_given():
    """! @brief Formule corrigée par défaut (1 536 Kio), plan mémoire Aidge s'il est fourni."""
    assert size.peak_bytes("factorized", 1, 128, 192, (1, 64, 64)) == 1536 * 1024
    assert size.peak_bytes("factorized", 1, 128, 192, (1, 64, 64), aidge_peak_bytes=1000) == 1000


def test_verdict_overflow_margin_ratio():
    """! @brief Dépassement, marge et ratio ; un budget nul est refusé."""
    v = size.verdict(150, 100)
    assert (v["fits"], v["overflow"], v["margin"], v["ratio"]) == (False, 50, 0, 1.5)
    v = size.verdict(40, 100)
    assert (v["fits"], v["overflow"], v["margin"]) == (True, 0, 60)
    with pytest.raises(ConfigError):
        size.verdict(1, 0)


def test_sizes_report_ddr_budget_is_a_parameter():
    """! @brief Le budget DDR est réglable ; la BRAM est dépassée en tuile 64 (attendu)."""
    args = (_inv(), "mixte4", "factorized", 1, 128, 192, (1, 64, 64))
    big, small = size.sizes_report(*args), size.sizes_report(*args, ddr_budget_mb=1)
    assert big["ddr"]["fits"] and not small["ddr"]["fits"] and small["ddr"]["budget"] == 1024 * 1024
    assert not big["bram"]["fits"] and big["bram"]["ratio"] == pytest.approx(1536 / 615, abs=0.001)
    assert big["bits"] == 4 and big["peak_source"] == "formule" and big["binary"] == {"binary_bytes": None, "export_bytes": None}


def test_binary_size(tmp_path):
    """! @brief Taille du binaire et de l'export ; None sans dossier."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "main").write_bytes(b"x" * 10)
    (tmp_path / "a.c").write_bytes(b"y" * 5)
    assert size.binary_size(tmp_path) == {"binary_bytes": 10, "export_bytes": 15}
    assert size.binary_size(tmp_path / "absent")["export_bytes"] is None
