"""! @brief Taille d'un flux JPEG, JPEG 2000, WebP ou BPG sans ses en-têtes.

Sur une tuile de 64x64, l'en-tête pèse souvent plus que les données : un débit « fichier complet » compare
alors surtout des conteneurs. Chaque fonction renvoie le nombre d'octets qui codent réellement l'image, ou
None si le flux n'est pas reconnu. Ce module ne définit aucun codec.
"""
import struct


def jpeg_payload(data):
    """! @brief Octets des segments de données d'un JPEG : ce qui suit chaque SOS, marqueurs exclus.

    Les tables (quantification et Huffman, même optimisées pour l'image), SOI, APPn, SOF, SOS et EOI
    comptent comme en-tête.
    @param data  Fichier JPEG complet.
    @return Nombre d'octets, ou None.
    """
    if data[:2] != b"\xff\xd8":
        return None
    pos, total = 2, 0
    while pos + 2 <= len(data) and data[pos] == 0xFF:
        marker = data[pos + 1]
        if marker == 0xD9:                                       # EOI
            return total if total else None
        size = int.from_bytes(data[pos + 2:pos + 4], "big")
        pos += 2 + size
        if marker == 0xDA:                                       # SOS : données jusqu'au marqueur suivant
            start = pos
            while pos + 1 < len(data) and not (data[pos] == 0xFF and data[pos + 1] != 0
                                               and not 0xD0 <= data[pos + 1] <= 0xD7):
                pos += 1
            total += pos - start
    return None


def _codestream_start(data):
    """! @brief Début du flux de code JPEG 2000 : 0 pour un J2K nu, la boîte @c jp2c pour un JP2 ; None sinon."""
    if data[:2] == b"\xff\x4f":
        return 0
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos:pos + 8])
        header = 8
        if size == 1:                                            # longueur étendue sur 8 octets
            size, header = int.from_bytes(data[pos + 8:pos + 16], "big"), 16
        if kind == b"jp2c":
            return pos + header
        if size < header:
            return None
        pos += size
    return None


def jpeg2000_payload(data):
    """! @brief Octets de données des parties de tuile d'un JPEG 2000 (ce qui suit chaque marqueur SOD).

    Boîtes JP2, en-tête principal, segments SOT et SOD et marqueur de fin comptent comme en-tête.
    @param data  Fichier JP2 ou J2K complet.
    @return Nombre d'octets, ou None.
    """
    start = _codestream_start(data)
    if start is None or data[start:start + 2] != b"\xff\x4f":
        return None
    pos = start + 2
    while pos + 4 <= len(data) and data[pos:pos + 2] != b"\xff\x90":      # en-tête principal jusqu'au SOT
        pos += 2 + int.from_bytes(data[pos + 2:pos + 4], "big")
    total, found = 0, False
    while pos + 12 <= len(data) and data[pos:pos + 2] == b"\xff\x90":
        length = int.from_bytes(data[pos + 6:pos + 10], "big")             # Psot ; 0 : jusqu'au marqueur EOC
        end = pos + length if length else len(data) - 2
        p = pos + 12
        while p + 2 <= end and data[p:p + 2] != b"\xff\x93":              # en-tête de tuile jusqu'au SOD
            p += 2 + int.from_bytes(data[p + 2:p + 4], "big")
        if p + 2 > end or end > len(data):
            return None
        total, found, pos = total + end - (p + 2), True, end
    return total if found else None


def webp_payload(data):
    """! @brief Octets de l'image d'un WebP : le bloc @c VP8 ou @c VP8L sans son en-tête de trame.

    Le conteneur RIFF, les en-têtes de bloc, l'octet de bourrage et l'en-tête de trame (10 octets en VP8,
    5 en VP8L) comptent comme en-tête ; la première partition VP8 (modes et probabilités) reste comptée.
    @param data  Fichier WebP complet.
    @return Nombre d'octets, ou None.
    """
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    pos = 12
    while pos + 8 <= len(data):
        kind, size = struct.unpack("<4sI", data[pos:pos + 8])
        frame_header = {b"VP8 ": 10, b"VP8L": 5}.get(kind)
        if frame_header is not None:
            return size - frame_header if size >= frame_header else None
        pos += 8 + size + (size & 1)
    return None


def _ue7(data, pos):
    """! @brief Entier @c ue7 de BPG (base 128, bit de poids fort : un octet suit) : couple (valeur, suite)."""
    value = 0
    while True:
        byte = data[pos]
        value, pos = (value << 7) | (byte & 0x7F), pos + 1
        if not byte & 0x80:
            return value, pos


def bpg_payload(data):
    """! @brief Octets des données HEVC d'un BPG : tout ce qui suit l'en-tête HEVC.

    Signature, champs de l'image, données d'extension et en-têtes HEVC (alpha compris) comptent comme
    en-tête, une douzaine d'octets sans métadonnées.
    @param data  Fichier BPG complet.
    @return Nombre d'octets, ou None.
    """
    if data[:4] != b"BPG\xfb":
        return None
    try:
        alpha = bool(data[4] & 0x10) or bool(data[5] & 0x04)     # alpha1_flag, alpha2_flag
        extension = bool(data[5] & 0x08)
        pos = 6
        _, pos = _ue7(data, pos)                                 # largeur
        _, pos = _ue7(data, pos)                                 # hauteur
        length, pos = _ue7(data, pos)                            # données d'image ; 0 : jusqu'à la fin
        if extension:
            size, pos = _ue7(data, pos)
            pos += size
        end = pos + length if length else len(data)
        for _ in range(2 if alpha else 1):
            size, pos = _ue7(data, pos)
            pos += size
    except IndexError:
        return None
    return end - pos if pos <= end <= len(data) else None


## Analyseur de chaque format Pillow (PillowCodec.fmt).
PAYLOAD_PARSERS = {"JPEG": jpeg_payload, "JPEG2000": jpeg2000_payload, "WEBP": webp_payload}
