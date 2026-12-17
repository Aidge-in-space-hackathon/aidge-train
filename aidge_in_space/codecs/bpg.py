"""! @brief Codec BPG (Better Portable Graphics, intra HEVC) via les exécutables @c bpgenc et @c bpgdec.

Référence classique forte pour la compression d'image à très bas débit. Le codec n'est proposé que si
les deux exécutables sont dans le PATH (@c shutil.which) ; sinon il est simplement absent de la liste.
"""
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from ..images import convert
from .base import Codec, Level, Result
from .entetes import bpg_payload

## Paramètres de quantification proposés (0 à 51), du plus bas au plus haut débit (QP élevé = peu de bits).
BPG_QPS = [51, 47, 43, 39, 35, 32, 29, 26, 24, 22]
## Niveau d'effort de l'encodeur (option -m de bpgenc, 1 à 9).
BPG_EFFORT = 9
## Délai maximal d'un sous-processus, en secondes.
TIMEOUT_S = 300


class Bpg(Codec):
    """! @brief BPG : bpgenc puis bpgdec, débit = taille réelle du fichier .bpg."""

    ## Identifiant, nom affiché et famille.
    key, label, family = "bpg", "BPG", "Classique"
    ## Description affichée.
    description = ("BPG (intra HEVC, libbpg), effort maximal (-m 9). En gris, le flux est monochrome : "
                   "on encode un PNG en niveaux de gris.")

    def available(self):
        """! @copydoc aidge_in_space.codecs.base.Codec.available"""
        missing = [n for n in ("bpgenc", "bpgdec") if shutil.which(n) is None]
        if missing:
            return False, f"{' et '.join(missing)} absent du PATH"
        return True, ""

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels"""
        return [Level(q, f"QP {q}") for q in BPG_QPS]

    @staticmethod
    def _call(cmd):
        """! @brief Lance un sous-processus et renvoie sa durée en secondes.

        @param cmd  Liste d'arguments.
        @return Durée mesurée autour du sous-processus seul.
        @throws RuntimeError si le code de retour n'est pas nul.
        """
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"{Path(cmd[0]).name} a échoué : {proc.stderr.decode(errors='replace').strip()[:200]}")
        return dt

    def run(self, img, level, mode, backend=None, real_rate=True):
        """! @copydoc aidge_in_space.codecs.base.Codec.run

        @p backend et @p real_rate sont ignorés (pas de moteur, débit toujours réel).
        """
        with tempfile.TemporaryDirectory(prefix="aidge_bpg_") as tmp:
            tmp = Path(tmp)
            src, bpg, out = tmp / "in.png", tmp / "out.bpg", tmp / "out.png"
            Image.fromarray(img).save(src)          # mode L en gris, RGB en couleur
            t_enc = self._call([shutil.which("bpgenc"), "-q", str(level.value), "-m", str(BPG_EFFORT),
                                "-o", str(bpg), str(src)])
            t_dec = self._call([shutil.which("bpgdec"), "-o", str(out), str(bpg)])
            data = bpg.read_bytes()
            bits, payload = 8 * len(data), bpg_payload(data)
            with Image.open(out) as rec:
                rec.load()
                recon = convert(rec, mode)          # bpgdec rend du RGB : retour en L pour le mode gris
        return Result(recon, bits, "réel", {"encodage": t_enc, "décodage": t_dec}, {},
                      None if payload is None else 8 * payload)


def codecs():
    """! @brief Le codec BPG (indisponible, donc masqué, sans bpgenc et bpgdec)."""
    return [Bpg()]
