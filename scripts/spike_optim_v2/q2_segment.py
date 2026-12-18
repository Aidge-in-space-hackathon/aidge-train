"""! @brief Q2 (a) : une conv seule, échelles choisies par Aidge selon les bits, natif, fake_quantize et int4 rangé en int8."""
import tempfile

import numpy as np

import commun as C
from aidge_in_space.optim.export_c import _quantizer_params

model, enc, _ = C.load()
calib = C.calibration(8)
inputs = C.conv_inputs(enc, calib)


def snr(want, out):
    """! @brief Rapport signal à bruit, en dB."""
    return round(10 * np.log10(np.mean(want**2) / np.mean((want - out)**2)), 2)


def to_int8(seg):
    """! @brief Constantes int4 d'un segment recopiées en int8 (mêmes valeurs entières)."""
    for n in seg.get_nodes():
        if n.type() == "Producer":
            t = n.get_operator().get_output(0)
            if t.dtype == C.aidge_core.dtype.int4:
                n.get_operator().set_datatype(C.aidge_core.dtype.int8)
                assert n.get_operator().get_output(0).dtype == C.aidge_core.dtype.int8


for idx in (1, 3):
    name, module = C.convs(enc)[idx]
    x = inputs[name]
    want = np.concatenate([module(C.torch.from_numpy(a)).numpy() for a in x[:8]])
    C.log(f"== conv {name} : max|x| {max(np.abs(a).max() for a in x):.4g}, max|w| {module.weight.abs().max():.4g}, max|b| {module.bias.abs().max():.4g}, max|y| {np.abs(want).max():.4g}")
    with tempfile.TemporaryDirectory() as d:
        for bits in ((8, 8, 32), (8, 4, 32), (4, 8, 32), (4, 4, 32)):
            for mode in ("range_int8", "fake"):
                for pc in (False, True):
                    try:
                        seg = C.quantize_segment(module, "c", x, bits, "MAX", pc, d, explicit=mode != "fake", fake_quantize=mode == "fake")
                        if mode == "range_int8":
                            to_int8(seg)
                        if True:
                            for n in seg.get_nodes():
                                if n.type() == "Quantizer" or n.type() == "Producer":
                                    if n.type() == "Quantizer":
                                        s, (lo, hi) = _quantizer_params(n)
                                        C.log("     ", bits, mode, pc, n.name(), "échelle", s, "bornes", lo, hi)
                                    else:
                                        a = np.array(n.get_operator().get_output(0))
                                        if a.size > 1: C.log("     ", n.name(), a.dtype, a.size, a.min(), a.max(), len(np.unique(a)))
                        run = C.G.Runner(seg)
                        out = np.concatenate([run(a) for a in x[:8]])
                        C.log("  ", bits, mode, "canal" if pc else "tenseur", "SNR dB", snr(want, out), "niveaux de sortie", len(np.unique(out)))
                    except Exception as e:
                        C.log("  ", bits, mode, "canal" if pc else "tenseur", "ERREUR", str(e).replace("\n", " ")[:150])
