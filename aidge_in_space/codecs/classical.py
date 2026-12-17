"""! @brief Codecs classiques de référence, via Pillow : JPEG, JPEG 2000, WebP."""
import io
import time

from PIL import Image, features

from ..images import convert
from .base import Codec, Level, Result
from .entetes import PAYLOAD_PARSERS

## Qualités JPEG proposées (1 à 95).
JPEG_QUALITIES = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]
## Qualités WebP proposées (0 à 100).
WEBP_QUALITIES = [0, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
## Débits cibles JPEG 2000 proposés, en bits par pixel.
J2K_BPP = [0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
## En dessous de ce nombre de pixels, l'en-tête pèse trop : le débit cible JPEG 2000 est pris hors en-tête.
SMALL_IMAGE_PIXELS = 256 * 256
## Fin du libellé d'un niveau JPEG 2000 dont la cible ne compte pas l'en-tête.
HORS_ENTETE = "hors en-tête"
## Débits cibles hors en-tête des campagnes sur petites images : environ 25 à 40 dB, par pas réguliers.
J2K_SMALL_BPP = {"gris": [0.03, 0.075, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5],
                 "rgb": [0.2, 0.4, 0.75, 1.5, 2.0, 3.0, 4.0, 5.0]}


class PillowCodec(Codec):
    """! @brief Codec qui passe par Image.save() de Pillow ; le débit est toujours réel."""

    ## Famille des codecs de référence.
    family = "Classique"
    ## Format Pillow (argument de Image.save()).
    fmt = ""
    ## Fonctionnalité Pillow requise (features.check()), ou None.
    feature = None

    def available(self):
        """! @copydoc aidge_in_space.codecs.base.Codec.available"""
        if self.feature and not features.check(self.feature):
            return False, f"Pillow compilé sans {self.feature}"
        return True, ""

    def save_kwargs(self, level, mode):
        """! @brief Options de Image.save() pour ce niveau.

        @param level  Level du codec.
        @param mode   @c "gris" ou @c "rgb".
        @return Dictionnaire d'options.
        """
        raise NotImplementedError

    def options(self, img, level, mode):
        """! @brief Options de Image.save() pour cette image (préparées hors chronométrage).

        @param img    Image uint8.
        @param level  Level du codec.
        @param mode   @c "gris" ou @c "rgb".
        @return Par défaut save_kwargs(level, mode).
        """
        return self.prepare(img, level, mode)[0]

    def prepare(self, img, level, mode):
        """! @brief Options de Image.save() et libellé du niveau s'il change pour cette image.

        @param img    Image uint8.
        @param level  Level du codec.
        @param mode   @c "gris" ou @c "rgb".
        @return Couple (options, libellé ou None) ; par défaut (save_kwargs(level, mode), None).
        """
        return self.save_kwargs(level, mode), None

    def run(self, img, level, mode, backend=None, real_rate=True):
        """! @copydoc aidge_in_space.codecs.base.Codec.run

        @p backend et @p real_rate sont ignorés (pas de moteur, débit toujours réel).
        """
        pil = Image.fromarray(img)
        kwargs, label = self.prepare(img, level, mode)
        buf = io.BytesIO()
        t0 = time.perf_counter()
        pil.save(buf, self.fmt, **kwargs)
        t_enc = time.perf_counter() - t0
        data = buf.getvalue()
        t0 = time.perf_counter()
        rec = Image.open(io.BytesIO(data))
        rec.load()
        t_dec = time.perf_counter() - t0
        payload = PAYLOAD_PARSERS[self.fmt](data)
        return Result(convert(rec, mode), 8 * len(data), "réel", {"encodage": t_enc, "décodage": t_dec}, {},
                      None if payload is None else 8 * payload, label)


class Jpeg(PillowCodec):
    """! @brief JPEG (libjpeg)."""

    ## Identifiant, nom affiché et format Pillow.
    key, label, fmt = "jpeg", "JPEG", "JPEG"
    ## Description affichée.
    description = "libjpeg, tables de Huffman optimisées, sous-échantillonnage 4:2:0 en couleur."

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels"""
        return [Level(q, f"qualité {q}") for q in JPEG_QUALITIES]

    def save_kwargs(self, level, mode):
        """! @copydoc aidge_in_space.codecs.classical.PillowCodec.save_kwargs"""
        return {"quality": level.value, "optimize": True}


class Jpeg2000(PillowCodec):
    """! @brief JPEG 2000 (OpenJPEG), à débit cible."""

    ## Identifiant, nom affiché, format Pillow et fonctionnalité requise.
    key, label, fmt, feature = "jpeg2000", "JPEG 2000", "JPEG2000", "jpg_2000"
    ## Description affichée.
    description = ("OpenJPEG, ondelette 9/7 irréversible, une couche à débit cible. "
                    "Proche de CCSDS 122, le standard spatial de compression d'image. Sur une image de moins "
                    "de 256x256 pixels, le débit cible est hors en-tête.")

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels"""
        return [Level(b, f"≈ {b} bpp") for b in J2K_BPP]

    def levels_for(self, mode, pixels):
        """! @brief J2K_SMALL_BPP (débits hors en-tête) si toutes les images sont petites, sinon levels()."""
        if not 0 < pixels < SMALL_IMAGE_PIXELS:
            return self.levels(mode)
        return [Level(b, f"≈ {b} bpp {HORS_ENTETE}") for b in J2K_SMALL_BPP[mode]]

    def prepare(self, img, level, mode):
        """! @brief Sur une petite image, ajoute au débit cible celui de l'en-tête, mesuré par un premier codage.

        Sans cela, toute cible inférieure au poids de l'en-tête (environ 0,46 bpp en 64x64) donne le même fichier.
        Quand la compensation s'applique, le libellé du niveau dit « hors en-tête » (valeur du niveau inchangée).
        """
        kwargs = self.save_kwargs(level, mode)
        pixels = img.shape[0] * img.shape[1]
        if pixels >= SMALL_IMAGE_PIXELS:
            return kwargs, None
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, self.fmt, **kwargs)
        data = buf.getvalue()
        payload = PAYLOAD_PARSERS[self.fmt](data)
        if payload is None:
            return kwargs, None
        raw_bpp = 8 if mode == "gris" else 24
        kwargs["quality_layers"] = [raw_bpp / (level.value + 8 * (len(data) - payload) / pixels)]
        return kwargs, level.label if level.label.endswith(HORS_ENTETE) else f"{level.label} {HORS_ENTETE}"

    def save_kwargs(self, level, mode):
        """! @brief Le débit cible est converti en taux de compression (8 ou 24 bpp bruts / débit)."""
        raw_bpp = 8 if mode == "gris" else 24
        return {"quality_mode": "rates", "quality_layers": [raw_bpp / level.value], "irreversible": True}


class WebP(PillowCodec):
    """! @brief WebP avec pertes (libwebp)."""

    ## Identifiant, nom affiché, format Pillow et fonctionnalité requise.
    key, label, fmt, feature = "webp", "WebP", "WEBP", "webp"
    ## Description affichée.
    description = "libwebp avec pertes (prédiction intra de VP8), effort maximal (method=6)."

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels"""
        return [Level(q, f"qualité {q}") for q in WEBP_QUALITIES]

    def save_kwargs(self, level, mode):
        """! @copydoc aidge_in_space.codecs.classical.PillowCodec.save_kwargs"""
        return {"quality": level.value, "method": 6, "lossless": False}


def codecs():
    """! @brief JPEG, JPEG 2000 et WebP."""
    return [Jpeg(), Jpeg2000(), WebP()]
