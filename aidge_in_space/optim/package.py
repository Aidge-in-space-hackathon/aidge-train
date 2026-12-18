"""! @brief Paquet pour la plateforme aidge-board : un zip par optimisation, écrit de façon atomique.

Contenu de @c paquet.zip : @c encodeur.onnx (FP32, axes dynamiques), @c poids_quantifies.npz (codes entiers par
convolution, INT8 ou INT4 rangé à 2 par octet, avec leurs échelles ; biais et GDN en FP32), @c manifest.json et, s'ils
existent, l'export C++ (@c export_cpp/) et le fichier @c main.c pour LoCod. Les codes sont recalculés depuis le checkpoint
avec le quantificateur des poids de la recette (ptq.round_weights), pas relus dans le graphe Aidge.
"""
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

from ..training.config import ConfigError
from . import results

## Nom du paquet dans le dossier d'un job.
PACKAGE_NAME = "paquet.zip"
## Plus petite et plus grande valeur d'un code INT4.
INT4_MIN, INT4_MAX = -8, 7


def pack_int4(array):
    """! @brief Range des entiers de [-8, 7] à deux par octet (le premier dans les 4 bits de poids faible).

    Un nombre impair de valeurs est complété par un zéro, ignoré à la lecture.
    @param array  Tableau d'entiers de toute forme.
    @return Tableau uint8 à une dimension, de ceil(n / 2) octets.
    @throws ValueError si une valeur sort de [-8, 7].
    """
    flat = np.asarray(array).ravel().astype(np.int64)
    if flat.size and (flat.min() < INT4_MIN or flat.max() > INT4_MAX):
        raise ValueError(f"codes INT4 hors de [{INT4_MIN}, {INT4_MAX}] : [{flat.min()}, {flat.max()}]")
    nib = (flat + 8).astype(np.uint8)
    if nib.size % 2:
        nib = np.append(nib, np.uint8(8))
    return (nib[0::2] | (nib[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed, shape):
    """! @brief Inverse exact de pack_int4().

    @param packed  Tableau uint8.
    @param shape   Forme d'origine.
    @return Tableau int8 de forme @p shape.
    @throws ValueError si @p packed est trop court pour @p shape.
    """
    packed = np.asarray(packed, dtype=np.uint8).ravel()
    n = int(np.prod(shape))
    if packed.size * 2 < n:
        raise ValueError(f"{packed.size} octets ne contiennent pas {n} valeurs")
    nib = np.empty(packed.size * 2, dtype=np.int16)
    nib[0::2], nib[1::2] = packed & 0x0F, packed >> 4
    return (nib[:n] - 8).astype(np.int8).reshape(shape)


def pick_recipe(report):
    """! @brief Recette empaquetée par défaut : mixte4, sinon mixte, sinon fp32, parmi celles qui ont réussi (fonction pure).

    @throws ConfigError si aucune recette n'a réussi.
    """
    variants = report.get("variants") or {}
    for recipe in ("mixte4", "mixte", "fp32"):
        if (variants.get(recipe) or {}).get("status") == "ok":
            return recipe
    raise ConfigError("aucune recette réussie à empaqueter")


def make_manifest(report, recipe, files=()):
    """! @brief Manifeste du paquet depuis un rapport (fonction pure ; un ancien rapport reçoit des valeurs par défaut).

    @param report  Rapport (report.json).
    @param recipe  Recette empaquetée.
    @param files   Noms des fichiers du paquet.
    @return Dictionnaire sérialisable en JSON.
    @throws ConfigError si la recette est absente du rapport.
    """
    variant = (report.get("variants") or {}).get(recipe)
    if variant is None:
        raise ConfigError(f"recette absente du rapport : {recipe}")
    src = report.get("source") or {}
    cfg = (report.get("config") or {}).get("source") or {}
    return {"format": 1, "job": report.get("id"), "name": report.get("name"), "base": src.get("base", "balle2017"),
            "in_ch": src.get("in_ch"), "N": src.get("N"), "M": src.get("M"), "lmbda": src.get("lmbda"),
            "recipe": recipe, "bits": results.report_bits(report).get(recipe), "tile": report.get("tile"),
            "sizes": results.report_sizes(report, recipe), "metrics": {"rd": variant.get("rd"), "fidelity": variant.get("fidelity")},
            "lineage": results.report_lineage(report), "checkpoint": cfg.get("checkpoint"), "files": sorted(files)}


def quantized_arrays(encoder, recipe):
    """! @brief Codes entiers des convolutions d'un encodeur et paramètres en flottant, pour poids_quantifies.npz.

    @param encoder  Encodeur gelé.
    @param recipe   @c fp32 (flottants seuls), @c mixte ou @c mixte4.
    @return Dictionnaire nom -> tableau : @c <conv>.codes (int8, ou uint8 rangé), @c .scale, @c .shape, @c .bits, @c .bias,
            et @c float.<clé> pour tout le reste.
    """
    from . import ptq
    from .graph import conv_modules
    out, taken = {}, set()
    modules = conv_modules(encoder)
    for i, (name, m) in enumerate(modules):
        bits = 4 if (recipe == "mixte4" and i > 0) else 8
        if recipe != "fp32":
            codes, scale = ptq.round_weights(m.weight.data, bits, ptq.INT4_SEARCH if bits == 4 else (1.0,))
            codes = codes.numpy()
            out[f"{name}.codes"] = pack_int4(codes) if bits == 4 else codes.astype(np.int8)
            out[f"{name}.scale"] = scale.reshape(-1).numpy().astype(np.float32)
            out[f"{name}.shape"] = np.array(codes.shape, dtype=np.int64)
            out[f"{name}.bits"] = np.array(bits, dtype=np.int64)
            if m.bias is not None:
                out[f"{name}.bias"] = m.bias.detach().numpy().astype(np.float32)
            taken.update(id(p) for p in (m.weight, m.bias) if p is not None)
    for key, tensor in [*encoder.named_parameters(), *encoder.named_buffers()]:
        if id(tensor) not in taken:
            out[f"float.{key}"] = tensor.detach().numpy().astype(np.float32)
    return out


def _npz_bytes(arrays):
    """! @brief Archive npz compressée, en mémoire."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def build_package(job_dir, recipe=None):
    """! @brief Écrit `<job_dir>/paquet.zip` pour aidge-board (tmp puis renommage).

    @param job_dir  Dossier de résultats d'un job terminé (report.json présent).
    @param recipe   Recette à empaqueter ; None : pick_recipe().
    @return Chemin du zip.
    @throws ConfigError si le rapport, le checkpoint ou la recette manque.
    """
    from .. import backends
    from ..nn import freeze
    from ..training.config import resolve_path
    from . import graph
    job = Path(job_dir)
    try:
        report = json.loads((job / results.REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ConfigError(f"rapport illisible dans {job} : {e}") from e
    recipe = recipe or pick_recipe(report)
    checkpoint = resolve_path(report["config"]["source"]["checkpoint"])
    if not checkpoint.is_file():
        raise ConfigError(f"checkpoint introuvable : {checkpoint}")
    model, _ck = graph.load_model(checkpoint)
    encoder = freeze(model.g_a).eval()
    tmp_onnx = job / "encodeur.onnx.tmp"
    try:
        backends.export_checkpoint_encoder(checkpoint, tmp_onnx)
        entries = {"encodeur.onnx": tmp_onnx.read_bytes(), "poids_quantifies.npz": _npz_bytes(quantized_arrays(encoder, recipe))}
    finally:
        tmp_onnx.unlink(missing_ok=True)
    export_dir, main_c = job / recipe / "export", job / recipe / "locod" / "main.c"
    if export_dir.is_dir():
        for p in sorted(export_dir.rglob("*")):
            if p.is_file():
                entries[f"export_cpp/{p.relative_to(export_dir).as_posix()}"] = p.read_bytes()
    if main_c.is_file():
        entries["main.c"] = main_c.read_bytes()
    entries["manifest.json"] = json.dumps(make_manifest(report, recipe, entries), ensure_ascii=False, indent=2).encode("utf-8")
    return write_zip(job / PACKAGE_NAME, entries)


def write_zip(path, entries):
    """! @brief Écrit un zip de façon atomique (fichier temporaire propre au processus, puis renommage).

    @param path     Zip final.
    @param entries  Dictionnaire nom dans le zip -> octets.
    @return @p path.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in entries.items():
                z.writestr(name, data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
