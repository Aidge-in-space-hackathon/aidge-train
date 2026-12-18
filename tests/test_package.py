"""! @brief Tests du paquet aidge-board (optim/package.py) : rangement 4 bits, manifeste, zip atomique, ancien rapport."""
import json
import zipfile

import numpy as np
import pytest

from aidge_in_space.optim import package, results
from aidge_in_space.training.config import ConfigError

## Rapport minimal au format d'avant la refonte : ni lignée, ni bits, ni tailles.
OLD_REPORT = {"schema": 1, "id": "7", "name": "ancien", "source": {"in_ch": 1, "N": 64, "lmbda": 0.01}, "tile": [1, 64, 64],
              "config": {"source": {"checkpoint": "a.pt"}},
              "variants": {"fp32": {"status": "ok"}, "mixte": {"status": "ok", "rd": {"psnr": 30.0}}}}


@pytest.mark.parametrize("shape", [(0,), (1,), (7,), (8,), (3, 5), (2, 3, 5, 5)])
def test_int4_roundtrip_exact(shape):
    """! @brief Aller-retour exact sur toute la plage [-8, 7], nombre impair compris."""
    n = int(np.prod(shape))
    arr = (np.arange(n) % 16 - 8).astype(np.int8).reshape(shape)
    packed = package.pack_int4(arr)
    assert packed.dtype == np.uint8 and packed.size == (n + 1) // 2
    assert np.array_equal(package.unpack_int4(packed, shape), arr)


def test_int4_symmetric_range_and_errors():
    """! @brief Plage [-7, 7] de la recette ; une valeur hors plage ou un tampon trop court est refusé."""
    arr = np.array([-7, 7, 0, -1, 1], dtype=np.int32)
    assert np.array_equal(package.unpack_int4(package.pack_int4(arr), arr.shape), arr)
    with pytest.raises(ValueError):
        package.pack_int4(np.array([8]))
    with pytest.raises(ValueError):
        package.unpack_int4(np.zeros(1, np.uint8), (5,))


def test_manifest_from_old_report_has_defaults():
    """! @brief Un ancien rapport donne un manifeste complet : bits par défaut, lignée et tailles vides."""
    m = package.make_manifest(OLD_REPORT, "mixte", ["encodeur.onnx"])
    assert m["bits"] == 8 and m["lineage"] == [] and m["sizes"] == {} and m["N"] == 64 and m["files"] == ["encodeur.onnx"]
    assert m["metrics"]["rd"] == {"psnr": 30.0}
    with pytest.raises(ConfigError):
        package.make_manifest(OLD_REPORT, "mixte4")


def test_manifest_uses_new_keys_and_pick_recipe():
    """! @brief Les clés lineage, bits et sizes du rapport sont reprises ; mixte4 est choisie quand elle a réussi."""
    rep = {**OLD_REPORT, "lineage": [{"kind": "compressai"}], "bits": {"mixte4": 4}, "sizes": {"mixte4": {"peak_bytes": 1}}}
    rep["variants"] = {**rep["variants"], "mixte4": {"status": "ok"}}
    assert package.pick_recipe(rep) == "mixte4" and package.pick_recipe(OLD_REPORT) == "mixte"
    m = package.make_manifest(rep, "mixte4")
    assert m["bits"] == 4 and m["lineage"] == [{"kind": "compressai"}] and m["sizes"] == {"peak_bytes": 1}
    with pytest.raises(ConfigError):
        package.pick_recipe({"variants": {"fp32": {"status": "echec"}}})


def test_write_zip_is_atomic_and_complete(tmp_path):
    """! @brief Le zip contient les fichiers factices et ne laisse aucun temporaire."""
    out = package.write_zip(tmp_path / package.PACKAGE_NAME, {"manifest.json": json.dumps({"a": 1}).encode(), "main.c": b"int main(){}"})
    assert sorted(zipfile.ZipFile(out).namelist()) == ["main.c", "manifest.json"]
    assert [p.name for p in tmp_path.iterdir()] == [package.PACKAGE_NAME]


def test_results_defaults_for_old_report():
    """! @brief Les lecteurs de results rendent des valeurs par défaut pour un ancien rapport."""
    assert results.report_lineage(OLD_REPORT) == [] and results.report_sizes(OLD_REPORT) == {}
    assert results.report_bits(OLD_REPORT) == {"fp32": 32, "mixte": 8}
    assert results.report_sizes({"sizes": {"mixte": {"x": 1}}}, "mixte") == {"x": 1}
    assert results.variant_rows([{**OLD_REPORT, "source": {**OLD_REPORT["source"]}}])      # le tableau se lit toujours
