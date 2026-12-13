"""Tests de l'import PCAM (Chang'e 3) : fichiers PDS3 synthétiques fabriqués dans tmp_path, aucun accès réseau."""
import hashlib
import os

import numpy as np
import pytest
from PIL import Image

from aidge_in_space import pcam


def make_pds(path, level, pixels, record=96, label_records=5, msb=False, extra=(), sample_type=None, bits=None):
    """Écrit un fichier PDS3 : étiquette ASCII complétée jusqu'à label_records enregistrements, puis les pixels."""
    bits = bits or pixels.dtype.itemsize * 8
    bands = pixels.shape[2] if pixels.ndim == 3 else 1
    sample_type = sample_type or ("MSB_UNSIGNED_INTEGER" if msb else "LSB_UNSIGNED_INTEGER")
    label = "\r\n".join([
        "PDS_VERSION_ID = PDS3", "RECORD_TYPE = FIXED_LENGTH", f"RECORD_BYTES = {record}",
        f"LABEL_RECORDS = {label_records}", f"^IMAGE = {label_records + 1}", f"PRODUCT_LEVEL = {level}",
        'GROUP = PCAM_PARM', '  BANDS = "360-780nm"', "END_GROUP = PCAM_PARM",
        "OBJECT = IMAGE", f"  BANDS = {bands}", f"  LINES = {pixels.shape[0]}", f"  LINE_SAMPLES = {pixels.shape[1]}",
        f"  SAMPLE_TYPE = {sample_type}", f"  SAMPLE_BITS = {bits}", *extra, "END_OBJECT = IMAGE", "END", ""]).encode("ascii")
    assert len(label) <= label_records * record
    data = pixels.astype(pixels.dtype.newbyteorder(">" if msb else "<")).tobytes()
    path.write_bytes(label.ljust(label_records * record, b" ") + data)
    return path


def mosaic(cells):
    """Mosaïque RGGB 4 x 8 : la moitié gauche porte (R, G1, G2, B) = cells[0], la moitié droite cells[1]."""
    m = np.zeros((4, 8), np.uint16)
    for half, (r, g1, g2, b) in enumerate(cells):
        sl = np.s_[:, 4 * half:4 * half + 4]
        block = np.zeros((4, 4), np.uint16)
        block[0::2, 0::2], block[0::2, 1::2], block[1::2, 0::2], block[1::2, 1::2] = r, g1, g2, b
        m[sl] = block
    return m


def test_couleur_2c_taille_mode_valeurs(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (6, 10, 3), dtype=np.uint8)
    img = pcam.convert_product(make_pds(tmp_path / "PCAML-C-001_SCI_N_20131224185403_0006_A_2C.IMG", "2C", rgb))
    assert img.mode == "RGB" and img.size == (10, 6)
    assert np.array_equal(np.asarray(img), rgb)


def test_etiquette_sans_taille_d_entete_codee_en_dur(tmp_path):
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    for record, label_records in ((170, 2), (200, 7)):
        path = make_pds(tmp_path / f"a{record}.IMG", "2C", rgb, record=record, label_records=label_records)
        label, pixels = pcam.read_product(path)
        assert label["image_offset"] == label_records * record and label["bands"] == 3
        assert np.array_equal(pixels, rgb)


@pytest.mark.parametrize("kw,message", [
    (dict(msb=True), "MSB"),
    (dict(sample_type="UNSIGNED_INTEGER"), "ordre des octets"),
    (dict(sample_type="IEEE_REAL"), "SAMPLE_TYPE IEEE_REAL"),
    (dict(bits=12), "12 bits"),
    (dict(bits=32), "32 bits"),
])
def test_formats_non_geres_refuses(tmp_path, kw, message):
    raw = np.array([[1, 2], [3, 1000]], np.uint16)
    with pytest.raises(ValueError, match=message) as e:
        pcam.read_product(make_pds(tmp_path / "x.IMG", "2B", raw, **kw))
    assert "non géré" in str(e.value)


def test_bandes_non_entrelacees_refusees(tmp_path):
    rgb = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
    for storage in ("BAND_SEQUENTIAL", "LINE_INTERLEAVED"):
        with pytest.raises(ValueError, match=storage):
            pcam.read_product(make_pds(tmp_path / "x.IMG", "2C", rgb, extra=[f"  BAND_STORAGE_TYPE = {storage}"]))
    for storage in pcam.BAND_STORAGE:              # SAMPLE_INTERLEAVED : valeur réelle des 2C du miroir CASDC
        _, pixels = pcam.read_product(make_pds(tmp_path / f"{storage}.IMG", "2C", rgb,
                                               extra=[f"  BAND_STORAGE_TYPE = {storage}"]))
        assert np.array_equal(pixels, rgb)
    two = np.zeros((2, 2, 2), np.uint8)
    with pytest.raises(ValueError, match="2 bandes"):
        pcam.read_product(make_pds(tmp_path / "deux.IMG", "2C", two))


def test_convert_product_ne_produit_pas_d_image_fausse(tmp_path):
    raw = np.zeros((4, 8), np.uint16)
    with pytest.raises(ValueError, match="MSB"):
        pcam.convert_product(make_pds(tmp_path / "m.IMG", "2B", raw, msb=True))


def test_superpixel_rggb():
    sp = pcam.bayer_superpixel(mosaic([(400, 200, 300, 100), (40, 10, 30, 20)]))
    assert sp.shape == (2, 4, 3)
    assert np.allclose(sp[:, :2], [400, 250, 100]) and np.allclose(sp[:, 2:], [40, 20, 20])


def test_gris_2b_superpixel_puis_luminance_bt601(tmp_path):
    cells = [(400, 200, 300, 100), (200, 100, 150, 50)]     # la moitié droite vaut exactement la moitié de la gauche
    path = make_pds(tmp_path / "PCAML-C-001_SCI_N_20131221194504_0005_A_2B.IMG", "2B", mosaic(cells))
    img = pcam.convert_product(path)
    assert img.mode == "L" and img.size == (4, 2)                       # moitié de côté
    luma = 0.299 * 400 + 0.587 * 250 + 0.114 * 100
    arr = np.asarray(img)
    assert (arr[:, :2] == 255).all()                                    # to_8bit : maximum de l'image -> 255
    assert (arr[:, 2:] == round(255 * (luma / 2) / luma)).all()         # moitié du signal -> 128
    assert pcam.to_gray_image(mosaic(cells)).size == (4, 2)


def test_priorite_2c_puis_2b_puis_2a(tmp_path):
    shot = "PCAML-C-001_SCI_N_20131224185403_0006"
    other = "PCAML-C-002_SCI_N_20131224185505_0006"
    rgb = np.full((4, 6, 3), 7, np.uint8)
    files = []
    for name, level, pix in ((shot, "2A", mosaic([(9, 9, 9, 9)] * 2)), (shot, "2B", mosaic([(8, 8, 8, 8)] * 2)),
                             (shot, "2C", rgb), (other, "2A", mosaic([(9, 9, 9, 9)] * 2)),
                             (other, "2B", mosaic([(8, 8, 8, 8)] * 2))):
        files.append((make_pds(tmp_path / f"{name}_A_{level}.IMG", level, pix), "station-0006"))
    chosen = {(s, lvl) for _, _, s, lvl in pcam.choose_products(files)}
    assert chosen == {(shot, "2C"), (other, "2B")}
    written = pcam.import_products(files, tmp_path / "jeu")
    names = sorted(p.relative_to(tmp_path / "jeu").as_posix() for p in written)
    assert names == [f"station-0006/{shot}_2C.png", f"station-0006/{other}_2B.png"]
    assert Image.open(tmp_path / "jeu" / names[0]).mode == "RGB" and Image.open(tmp_path / "jeu" / names[1]).mode == "L"


def test_fichier_invalide_refuse(tmp_path):
    (tmp_path / "x.IMG").write_bytes(b"pas du PDS" * 100)
    with pytest.raises(ValueError, match="PDS3"):
        pcam.read_product(tmp_path / "x.IMG")
    ok = make_pds(tmp_path / "y.IMG", "2B", mosaic([(1, 1, 1, 1)] * 2))
    ok.write_bytes(ok.read_bytes()[:-10])
    with pytest.raises(ValueError, match="tronqué"):
        pcam.read_product(ok)
    with pytest.raises(ValueError, match="inattendu"):
        pcam.split_name("image.IMG")


# --- entrée de catalogue en liste de fichiers (file://, sans réseau) --------------------------------------

@pytest.fixture
def catalog_env(tmp_path, monkeypatch):
    """Deux fichiers PDS3 locaux (2C et 2B de stations différentes) et leur entrée de catalogue."""
    ui = pytest.importorskip("aidge_in_space.ui_training")
    from aidge_in_space.dataset_catalog import CATALOG, CatalogEntry, CatalogFile
    src = tmp_path / "src"
    src.mkdir()
    specs = (("PCAML-C-001_SCI_N_20131224185403_0006_A_2C", "2C", np.full((4, 6, 3), 50, np.uint8), "station-0006"),
             ("PCAMR-C-001_SCI_N_20131221194448_0005_A_2B", "2B", mosaic([(400, 200, 300, 100)] * 2), "station-0005"))
    files = []
    for name, level, pix, station in specs:
        p = make_pds(src / f"{name}.IMG", level, pix)
        data = p.read_bytes()
        files.append(CatalogFile(p.as_uri(), hashlib.sha256(data).hexdigest(), len(data), station))

    def entry(**kw):
        """Entrée PCAM de test."""
        return CatalogEntry(key="pcam-test", label="PCAM test", description="d", license="Aucune licence explicite",
                            source="https://example.org", url="", sha256="", size_bytes=sum(f.size_bytes for f in files),
                            unpacked_mb=1, n_images=2, files=tuple(kw.get("files", files)),
                            credit="Académie chinoise des sciences / CNSA / centre GRAS")
    return ui, CATALOG, entry, files, monkeypatch


def test_catalogue_pcam_installe_par_station(tmp_path, catalog_env):
    ui, catalog, entry, _, mp = catalog_env
    e = entry()
    mp.setitem(catalog, e.key, e)
    folder, messages, installed = ui.install_catalog_dataset(e.key, tmp_path / "train")
    assert installed and folder == tmp_path / "train" / "pcam-test"
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.png")) == [
        "station-0005/PCAMR-C-001_SCI_N_20131221194448_0005_2B.png",
        "station-0006/PCAML-C-001_SCI_N_20131224185403_0006_2C.png"]
    assert sorted(p.name for p in (tmp_path / "train").iterdir()) == ["pcam-test"]     # plus de dossier de préparation
    assert ui.install_catalog_dataset(e.key, tmp_path / "train")[2] is False
    assert "CNSA" in ui.catalog_details(e.key)


def test_catalogue_pcam_refuse_une_empreinte_fausse(tmp_path, catalog_env):
    import dataclasses
    ui, catalog, entry, files, mp = catalog_env
    bad = dataclasses.replace(files[1], sha256="0" * 64)
    e = entry(files=[files[0], bad])
    mp.setitem(catalog, e.key, e)
    with pytest.raises(ValueError, match="pas celui attendu"):
        ui.install_catalog_dataset(e.key, tmp_path / "train")
    assert os.listdir(tmp_path / "train") == []          # rien d'installé, rien de laissé


def test_catalogue_reel_pcam_est_coherent():
    from aidge_in_space.dataset_catalog import CATALOG
    e = CATALOG["change3-pcam"]
    assert e.files and not e.url and e.n_images == len({f.url for f in e.files})
    assert len({f.folder for f in e.files}) >= 3
    assert all(f.url.startswith("https://casdc.china-vo.org/") and len(f.sha256) == 64 for f in e.files)
    assert "licence" in e.license.lower() and "China National Space Administration" in e.credit and "GRAS" in e.credit
    assert e.size_bytes == sum(f.size_bytes for f in e.files) < 1.5e9
