"""! @brief Catalogue de jeux d'images publics, téléchargeables depuis l'onglet Entraîner.

Chaque archive est identifiée par son empreinte SHA-256 : un fichier modifié à la source est refusé au lieu d'être
installé. Un jeu Hugging Face (repo_id) est épinglé par sa révision et installé par aidge_in_space.viveris. Les images ne sont pas redistribuées par ce dépôt : chaque jeu garde la licence de sa source.
"""
import hashlib
import urllib.request
from dataclasses import dataclass

from . import viveris


@dataclass(frozen=True)
class CatalogFile:
    """! @brief Un fichier d'un jeu fourni en liste de fichiers (et non en archive)."""

    ## Adresse du fichier.
    url: str
    ## Empreinte SHA-256 du fichier.
    sha256: str
    ## Taille du fichier, en octets.
    size_bytes: int
    ## Sous-dossier du jeu où ses images sont rangées (par exemple une station du rover).
    folder: str


@dataclass(frozen=True)
class CatalogEntry:
    """! @brief Un jeu d'images téléchargeable."""

    ## Identifiant, qui sert aussi de nom de dossier dans data/train/.
    key: str
    ## Libellé affiché dans le menu.
    label: str
    ## Contenu du jeu, en une phrase.
    description: str
    ## Conditions d'utilisation de la source.
    license: str
    ## Page de présentation de la source.
    source: str
    ## Adresse de l'archive (zip ou tar compressé) ; vide si le jeu est une liste de fichiers (files).
    url: str
    ## Empreinte SHA-256 de l'archive.
    sha256: str
    ## Taille de l'archive, en octets.
    size_bytes: int
    ## Taille une fois décompressée, en Mio (arrondie au supérieur).
    unpacked_mb: int
    ## Nombre d'images de l'archive.
    n_images: int
    ## Conseil d'utilisation (vide si aucun).
    advice: str = ""
    ## Fichiers d'un jeu en liste (url et sha256 de l'entrée vides) ; vide pour une archive unique.
    files: tuple = ()
    ## Mention de source et de citation demandée, affichée sous la fiche (vide si aucune).
    credit: str = ""
    ## Dataset Hugging Face (url, sha256 et files de l'entrée vides) ; vide pour les autres jeux.
    repo_id: str = ""
    ## Révision épinglée du dataset Hugging Face (tient lieu d'empreinte).
    revision: str = ""


## Prises PCAM retenues (Chang'e 3, rover Yutu) : (station, nom du fichier sans extension, SHA-256, taille en octets).
## Station = numéro de séquence d'observation, un site du rover : 0005 (21 décembre 2013, 2B seul, 12 prises pleine
## résolution), puis 0006, 0007 et 0008 (2C, 28 prises chacune, réparties régulièrement parmi les 112 de la séquence).
_PCAM_SHOTS = (
    ("0005", "PCAML-C-001_SCI_N_20131221194504_0005_A_2B", "f02838dd842d87b8906816b70ffb1a069a15d52b12fbf1235f48673c68f42e96", 8137920),
    ("0006", "PCAML-C-001_SCI_N_20131224185403_0006_A_2C", "6323aeb2860befd44d41c1e6dfe3725e831d07634bfd41cc9ffe297f5656d265", 12199824),
    ("0007", "PCAML-C-001_SCI_N_20140112131151_0007_A_2C", "7c19372570db68c9320ec8324c720646304f84b19575b1fb6c0d558d361fb56b", 12199824),
    ("0008", "PCAML-C-001_SCI_N_20140113190040_0008_A_2C", "bdbce833558e80e63807bd4b64760d5330249405e6e994d7d5c4d2a8bf94a615", 12199824),
    ("0005", "PCAML-C-002_SCI_N_20131221195107_0005_A_2B", "bd0804f0e07b951effc4660a95f2693699c0b5e6dcd04f6b1228ddfcb038d832", 8137920),
    ("0005", "PCAML-C-004_SCI_N_20131221224059_0005_A_2B", "270c933aa5f2051d594df85b188d36a4e4f0f9fc61145aa380b77296a740e6ca", 8137920),
    ("0005", "PCAML-C-005_SCI_N_20131221224350_0005_A_2B", "8c882e677511f6a761f87f68eb24927de9aac535e9f8ca23e7076b6597ab7aec", 8137920),
    ("0006", "PCAML-C-005_SCI_N_20131224185813_0006_A_2C", "d2486600eddeee6451e4fc9dbe029ca6bbd1a2ea3f11b6fbbbe050a6a0395c32", 12199824),
    ("0007", "PCAML-C-005_SCI_N_20140112131601_0007_A_2C", "3fa31c5ad0826a828f91fc51434122e503bfb203f98583d8331f3614fbbb7640", 12199824),
    ("0008", "PCAML-C-005_SCI_N_20140113190450_0008_A_2C", "07bb6fae629a1894da8c0d656c27aa088e485d0a53cf909ab9d9fda352474496", 12199824),
    ("0005", "PCAML-C-007_SCI_N_20131221225019_0005_A_2B", "d7451fa502e36676f12cb787c4480b473499db5be855d853a27df081030d2613", 8137920),
    ("0005", "PCAML-C-008_SCI_N_20131221225319_0005_A_2B", "2476dd0c7009bbc6074db0392535d1c7b2e91f84fa379ae08b9ec75686df118d", 8137920),
    ("0006", "PCAML-C-009_SCI_N_20131224190222_0006_A_2C", "028d054be076f19fa83a0190b24626fba5a9f42de790c92fbcb9a77993683d41", 12199824),
    ("0007", "PCAML-C-009_SCI_N_20140112132010_0007_A_2C", "753d416b94dbb1b74c8a8c9867d41bc9e22dc6eb5569e3ddcd0332dda3edad79", 12199824),
    ("0008", "PCAML-C-009_SCI_N_20140113190859_0008_A_2C", "a6f07ebb7a705ba4d64b8950a31a8e1be33d2ddffb6ff8bdaa36c1d985f41591", 12199824),
    ("0006", "PCAML-C-013_SCI_N_20131224190632_0006_A_2C", "dbee9a4e9fbeed75208fac71bbd60ee99c95411a5b4fec036617478eb757c9af", 12199824),
    ("0007", "PCAML-C-013_SCI_N_20140112132420_0007_A_2C", "1659f0c7d7bca88d377aea571591ca02c281a67a75938456da7cfbd366004fd0", 12199824),
    ("0008", "PCAML-C-013_SCI_N_20140113191309_0008_A_2C", "2e2a9421c61089f4b2356e3c0b0618fb26cb0d5fe6c337b0468777e6e885ae49", 12199824),
    ("0006", "PCAML-C-017_SCI_N_20131224191042_0006_A_2C", "5767663759adcce52a0ceb4a50e4c9c0562110a4d7f028e404c12ee7f9e82de5", 12199824),
    ("0007", "PCAML-C-017_SCI_N_20140112132830_0007_A_2C", "79ce7213b5478d625006af2436e74e315652fd19a4cae2998572274aa19dd3ab", 12199824),
    ("0008", "PCAML-C-017_SCI_N_20140113191718_0008_A_2C", "61072008a7b3d71e1fb35a14999b080dda1e4c3aa02cc162dcd8f17d05ffb08d", 12199824),
    ("0006", "PCAML-C-021_SCI_N_20131224191451_0006_A_2C", "a175a99593e83a4967127123a42a7abdeeb6bcbcf142d7f0fd751eb338cfa100", 12199824),
    ("0007", "PCAML-C-021_SCI_N_20140112133239_0007_A_2C", "405825da5787015573225151f0c846e22819e8e044a36ca8f72d1fd3952136ff", 12199824),
    ("0008", "PCAML-C-021_SCI_N_20140113192128_0008_A_2C", "b272ba41c9dea8e89aff4b9365c832110102f799fcd85212db48e53522ee21cb", 12199824),
    ("0006", "PCAML-C-025_SCI_N_20131224191901_0006_A_2C", "ace0728cff139d6e4ee6607892a73a438b152d4d37a492a8f97db076d08e4efb", 12199824),
    ("0007", "PCAML-C-025_SCI_N_20140112133649_0007_A_2C", "984bdaba3e29e353fe194b453725c1164642c409fb12096e6714c027860ac20b", 12199824),
    ("0008", "PCAML-C-025_SCI_N_20140113192538_0008_A_2C", "705f2a324c92d87a0a81c8095b5d1ac0905d462c3b62bd60b4b672bc0add29dd", 12199824),
    ("0006", "PCAML-C-029_SCI_N_20131224193130_0006_A_2C", "7a467279cbaed440dfdc0cd9a2e8b3a195be9e7a7da6ffc394b7cd91d279eaef", 12199824),
    ("0007", "PCAML-C-029_SCI_N_20140112134309_0007_A_2C", "f56c6e178af393609d249d7966561197e140f571e4fcde2eb780019c6fbba035", 12199824),
    ("0008", "PCAML-C-029_SCI_N_20140113193157_0008_A_2C", "96cc6a88ea10410706f27e77a125aac837853a63b67c6472bfb60efdfcd46ecb", 12199824),
    ("0006", "PCAML-C-033_SCI_N_20131224193539_0006_A_2C", "fac371e21f4ccfd974eae884135126afaddca27e1814c4da2de22fc1adda8a85", 12199824),
    ("0007", "PCAML-C-033_SCI_N_20140112134719_0007_A_2C", "3e10fb3f0f200150cb0dc73769db136257878cb0057300b50f7fd403d22048f7", 12199824),
    ("0008", "PCAML-C-033_SCI_N_20140113193606_0008_A_2C", "3c3d0c7f43baf5e62c9862fe641c4e691a07fdd037321bbdc40ac7057db77dad", 12199824),
    ("0006", "PCAML-C-037_SCI_N_20131224193949_0006_A_2C", "568fea1de6ee0018c4df4fb908cc85314ab8442e9c362ee66b6a62071b383c31", 12199824),
    ("0007", "PCAML-C-037_SCI_N_20140112135128_0007_A_2C", "b8a398bc21397d39bb002decf3b48d8c2d4375afdfc5fe4180864b1022ab7e89", 12199824),
    ("0008", "PCAML-C-037_SCI_N_20140113194016_0008_A_2C", "f4f16697e34547169ac8150603a2e94a1524efe19f0ae88cbaa4589ea0fb5968", 12199824),
    ("0006", "PCAML-C-041_SCI_N_20131224194359_0006_A_2C", "bbe5caf1ffbdaad74fe57b34d16d942faa6bbd61a62156e82039e6f633a27a5e", 12199824),
    ("0007", "PCAML-C-041_SCI_N_20140112135538_0007_A_2C", "f3faf25573704eebfbdc9b33f08b97988dc3c752a6b8d5ed1cbdafd5e352efd6", 12199824),
    ("0008", "PCAML-C-041_SCI_N_20140113194426_0008_A_2C", "876b49fdc2e33857ea5a3bd7c070c34a146b3c369dc8890cf1cab95bb2f042c0", 12199824),
    ("0006", "PCAML-C-045_SCI_N_20131224194808_0006_A_2C", "3fb8916600ea3a6f93b59a60a701cfc110083ca4617b8fad337bd4314cd1dd19", 12199824),
    ("0007", "PCAML-C-045_SCI_N_20140112135948_0007_A_2C", "8cd7dcd52e2aedf09a882c0d5f424732bf5c81a1c6297ab4ede0c725de318f2f", 12199824),
    ("0008", "PCAML-C-045_SCI_N_20140113194835_0008_A_2C", "78d15cee9850a566c87df2beae0db337768ab7ce7819598c1f601d743ae4881e", 12199824),
    ("0006", "PCAML-C-049_SCI_N_20131224195218_0006_A_2C", "513547b7196051c72aae4f4c6ec589bb63c636708c4e7c0b3ba9e3d0defae8ba", 12199824),
    ("0007", "PCAML-C-049_SCI_N_20140112140357_0007_A_2C", "1aafec520425d4799ce3bf51e9e773507b53fbcaa56d6917397f70d3c69367cc", 12199824),
    ("0008", "PCAML-C-049_SCI_N_20140113195245_0008_A_2C", "0acfe74f5f6939e18dd0d6f3ddfaf28f14cbab134e0e00cdf3b5ffd839ded0fe", 12199824),
    ("0006", "PCAML-C-053_SCI_N_20131224195627_0006_A_2C", "aa97f0bdf210a780ee8fc4c6cfa53c1709d0781329601a96dff58c9305ac9ac1", 12199824),
    ("0007", "PCAML-C-053_SCI_N_20140112140807_0007_A_2C", "174d6bfb61eaa83a89407c86776c280c1ce6a94c8f3c170f15738c64ed1fcaf7", 12199824),
    ("0008", "PCAML-C-053_SCI_N_20140113195655_0008_A_2C", "3fca1c0cff20a3cbe7d879fb42f436a683359191f60dab2fa577367d00630420", 12199824),
    ("0005", "PCAMR-C-001_SCI_N_20131221194448_0005_A_2B", "c835962013401f31703a467184e8488d60a8d4f8433559e88d33f7f11f57fe65", 8137920),
    ("0006", "PCAMR-C-001_SCI_N_20131224185347_0006_A_2C", "7c773525fc091f5839f4a1033bd1d7eccc382f39191a6ae5b8dc138ebc4f2386", 12199824),
    ("0007", "PCAMR-C-001_SCI_N_20140112131135_0007_A_2C", "ee370283cbead80ab3bd8e198fcaf1f50c28bdd51ce9d12f7b6f42df01ea4ed9", 12199824),
    ("0008", "PCAMR-C-001_SCI_N_20140113190024_0008_A_2C", "7042eb18473af7ff2d64cb97396bcc260b150df96d99e7556b787c4cdce2af11", 12199824),
    ("0005", "PCAMR-C-002_SCI_N_20131221195052_0005_A_2B", "fd3288a9792ebf4551dfdfe77f8dcdd776d80b9c9a97c3536c1e861e70496588", 8137920),
    ("0005", "PCAMR-C-004_SCI_N_20131221224043_0005_A_2B", "adf1f2cc44004d3ba4520922adcafd236f3131be5a29aa497f60f4c0365f0ecf", 8137920),
    ("0005", "PCAMR-C-005_SCI_N_20131221224335_0005_A_2B", "ff4b88f5781505246a64536765f47f49d5ebe247db9b01667424f3a7e75ab5ca", 8137920),
    ("0006", "PCAMR-C-005_SCI_N_20131224185757_0006_A_2C", "9bfaec3c2891712219d7adfb15e7c9c848e78cb7fa80b05c333ec82cabddba22", 12199824),
    ("0007", "PCAMR-C-005_SCI_N_20140112131545_0007_A_2C", "7f27fdc0c99e907029f9a679693154ba67f21f628e5452e2429c0be444f533a4", 12199824),
    ("0008", "PCAMR-C-005_SCI_N_20140113190434_0008_A_2C", "4b45740815cad7df51d88b325d95a56dccd4fd0b0398bc441ec309bb97b9ab89", 12199824),
    ("0005", "PCAMR-C-007_SCI_N_20131221225003_0005_A_2B", "7db88afd47d0916181c0e2ecf19b0fc94874787c8a96dd6d29f29c0961c7f951", 8137920),
    ("0005", "PCAMR-C-008_SCI_N_20131221225303_0005_A_2B", "ed2a1ae9d084d82251a6d3383c52616d0e5374778a3d173a8b40a156c3b369fd", 8137920),
    ("0006", "PCAMR-C-009_SCI_N_20131224190207_0006_A_2C", "e627d573d76f291c4c5032d61c6062ea2d022dcc16de92514f43ed4955604b00", 12199824),
    ("0007", "PCAMR-C-009_SCI_N_20140112131955_0007_A_2C", "54d72a240818496d912eae05f0d545910e589ed6c6f1249e994cb407906ace8d", 12199824),
    ("0008", "PCAMR-C-009_SCI_N_20140113190843_0008_A_2C", "d15914be5bbc6170d14a00464942934e923c0db342c8a5301dc8cf1b2dbaa520", 12199824),
    ("0006", "PCAMR-C-013_SCI_N_20131224190616_0006_A_2C", "6288db2596a68002c118067d28c334078495d6e424312c5d2bf357f501e2b64b", 12199824),
    ("0007", "PCAMR-C-013_SCI_N_20140112132404_0007_A_2C", "bf8317d0767736573433f7387d37cc919535356958b81fdd676c6f107a51c0e9", 12199824),
    ("0008", "PCAMR-C-013_SCI_N_20140113191253_0008_A_2C", "af04185e56e842b39cdac3e918477b98946b4d1216fb6535ea86800ad37abec1", 12199824),
    ("0006", "PCAMR-C-017_SCI_N_20131224191026_0006_A_2C", "5adad9de6614c83b1328fcb2de94bc4575829945b507038f8e32cc53cd7fe34f", 12199824),
    ("0007", "PCAMR-C-017_SCI_N_20140112132814_0007_A_2C", "20ee20da14c4f97be136a11f7c5e76a24681e182aaf8663f4136b9956a6a73ab", 12199824),
    ("0008", "PCAMR-C-017_SCI_N_20140113191703_0008_A_2C", "e7a03e1c58a0b4f209a3adc3736ba4d19d4e579418f3812d35c40b48554149ba", 12199824),
    ("0006", "PCAMR-C-021_SCI_N_20131224191436_0006_A_2C", "334f8d59499e1643dc13f4e652d807236f7ee264a815bc0a8eda4113db26d263", 12199824),
    ("0007", "PCAMR-C-021_SCI_N_20140112133224_0007_A_2C", "614886921d0bcbc19a7192a4d7099550b67c2acbc51c1ace8a2133c4e678dbf6", 12199824),
    ("0008", "PCAMR-C-021_SCI_N_20140113192112_0008_A_2C", "6778925da27fd3ac82f1fae4558770849e09570851fed240377049bc482672c7", 12199824),
    ("0006", "PCAMR-C-025_SCI_N_20131224191845_0006_A_2C", "d86a38e20e8f6b00cf7dd4625be1e76b31c95e4b414bf231160832c473dec2cf", 12199824),
    ("0007", "PCAMR-C-025_SCI_N_20140112133633_0007_A_2C", "9d2eec76b70f10209471fd3194601def8b65b0d4388297e64f3c350531258f16", 12199824),
    ("0008", "PCAMR-C-025_SCI_N_20140113192522_0008_A_2C", "7bd5278a3d199d147e0b5f3d4f73bb9483be2a922187208969644ee87b300d49", 12199824),
    ("0006", "PCAMR-C-029_SCI_N_20131224193114_0006_A_2C", "8eb30dec7ddc6b8ebcfea5d7753644d140bba9f081497ddf7084dee20d98f28d", 12199824),
    ("0007", "PCAMR-C-029_SCI_N_20140112134253_0007_A_2C", "3b433900e6dffe690e08291082a97a55b53010ea2c73a4950a6af2a12076b284", 12199824),
    ("0008", "PCAMR-C-029_SCI_N_20140113193141_0008_A_2C", "ecb1217c839c608245c17977e2e82f98cadc5391db518be29a1dc37c474ee5f1", 12199824),
    ("0006", "PCAMR-C-033_SCI_N_20131224193523_0006_A_2C", "e485b7e05a22dac6415983449eb1917c8e601dec38a39ddae7d9dbde36ae0dfb", 12199824),
    ("0007", "PCAMR-C-033_SCI_N_20140112134703_0007_A_2C", "c8019654cf24c8c10ebcbc51b9b517ffe86a0e5514c87e5bcb95487a2fb36345", 12199824),
    ("0008", "PCAMR-C-033_SCI_N_20140113193551_0008_A_2C", "3a0120fa9db74be3478873c9af928b3dd02b3c06cb2b3a2125647e1fe42f086e", 12199824),
    ("0006", "PCAMR-C-037_SCI_N_20131224193933_0006_A_2C", "e00c4000714bcb362c9dee6bc5fd64527bca238fcbdef22859d6601925f77d15", 12199824),
    ("0007", "PCAMR-C-037_SCI_N_20140112135113_0007_A_2C", "53463fc8baeb38ee46e71ceafd11a5a9113863e1508a57069246953bd34cade1", 12199824),
    ("0008", "PCAMR-C-037_SCI_N_20140113194000_0008_A_2C", "8edf74b6b710d5515d32930d3f193e87476f8146e9921c765f0fb9df71767a21", 12199824),
    ("0006", "PCAMR-C-041_SCI_N_20131224194343_0006_A_2C", "341cf20037f2b23a539fdbdfa4f19d57c8ff7847e72cbe9ca05ad911a6434c05", 12199824),
    ("0007", "PCAMR-C-041_SCI_N_20140112135522_0007_A_2C", "83a8354c4fc570d9f2285cfa9f57ba4abe14dc1fc219dfc7a8c2e10879ec1a99", 12199824),
    ("0008", "PCAMR-C-041_SCI_N_20140113194410_0008_A_2C", "dc47896db5569fc3cb3c95086b8d3e17c24afdeb64d95a5fc03a1034b29b2ef8", 12199824),
    ("0006", "PCAMR-C-045_SCI_N_20131224194752_0006_A_2C", "6387a961db0c5ee9ee9b1dbb364d390eeccc8f47af62de5e5cccab3c0cbddeb2", 12199824),
    ("0007", "PCAMR-C-045_SCI_N_20140112135932_0007_A_2C", "a3927affbac51c131a48a49fe7b708bd3a8108b0ea9ab41f0d89641d9182d0b1", 12199824),
    ("0008", "PCAMR-C-045_SCI_N_20140113194820_0008_A_2C", "122dda3a680baac3d7f9152b87aab31d0caae46bb73f8eacc754c8e76ebb6320", 12199824),
    ("0006", "PCAMR-C-049_SCI_N_20131224195202_0006_A_2C", "b6159a2ee209afd493fef3d2e113d43ba1589ad212da7726243f9c13ff40e571", 12199824),
    ("0007", "PCAMR-C-049_SCI_N_20140112140342_0007_A_2C", "e61d323ceb36f8414c4c216492720c33b16b2539d1c6036e60c36bf68c06013a", 12199824),
    ("0008", "PCAMR-C-049_SCI_N_20140113195229_0008_A_2C", "48ab325e3da17788bc0a262a731d740562fc6818384af84cf2f91eae9b8b4fde", 12199824),
    ("0006", "PCAMR-C-053_SCI_N_20131224195612_0006_A_2C", "d06a772e9c06883efcf82f82a74de13c1a5d40f2383104ced7162f7ae8b94259", 12199824),
    ("0007", "PCAMR-C-053_SCI_N_20140112140751_0007_A_2C", "bc829c9ea626317c05465b7231d719c6435d209c27615c73f21bc1d2d3b37f6b", 12199824),
    ("0008", "PCAMR-C-053_SCI_N_20140113195639_0008_A_2C", "9a371844a63608b0029e91ffdd5e1ab160c3e43fecce53c05c54a18117e97e11", 12199824),
)
## Dossier des fichiers PCAM sur le miroir du CASDC.
_PCAM_BASE = "https://casdc.china-vo.org/archive/change3/pcam/img/"
PCAM_FILES = tuple(CatalogFile(f"{_PCAM_BASE}{name}.IMG", sha, size, f"station-{st}")
                   for st, name, sha, size in _PCAM_SHOTS)

## Jeux proposés, par identifiant. Tailles et nombres d'images relevés sur les archives elles-mêmes.
CATALOG = {e.key: e for e in (
    CatalogEntry(
        key="uc-merced",
        label="Vues aériennes : UC Merced Land Use",
        description="Orthophotos aériennes de l'USGS, proches d'images satellite : 21 types de terrain "
                    "(champs, forêts, ports, quartiers…), en couleur, 256 x 256 px.",
        license="Usage recherche, citer Yang et Newsam (2010)",
        source="http://weegee.vision.ucmerced.edu/datasets/landuse.html",
        url="https://huggingface.co/datasets/torchgeo/ucmerced/resolve/main/UCMerced_LandUse.zip",
        sha256="06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb",
        size_bytes=332_468_434, unpacked_mb=420, n_images=2100,
        advice="Quelques images font un peu moins de 256 px : elles seront légèrement agrandies."),
    CatalogEntry(
        key="mars-curiosity",
        label="Sol martien : rover Curiosity",
        description="Vues du rover Curiosity (Mastcam, MAHLI), en version allégée de la NASA, d'environ 256 px de "
                    "côté : le plus proche du sujet parmi les vraies images planétaires.",
        license="CC BY-SA 4.0",
        source="https://zenodo.org/records/1049137",
        url="https://zenodo.org/api/records/1049137/files/msl-images.zip/content",
        sha256="53dde067668ed5d0e751bf28adf55d62dee0170090cd77a5e7002942a71f146e",
        size_bytes=60_635_475, unpacked_mb=59, n_images=6737,
        advice="La plupart des images font moins de 256 px : réglez la « Taille des morceaux » sur 128 pour "
               "éviter de les agrandir."),
    CatalogEntry(
        key="lune-analogue-dfki",
        label="Terrain lunaire analogue : roches et cratères (DFKI)",
        description="Terrain d'essai du DFKI qui imite le sol lunaire : ce ne sont pas de vraies images de la "
                    "Lune. En couleur, 640 x 640 px.",
        license="CC BY 4.0",
        source="https://zenodo.org/records/14673237",
        url="https://zenodo.org/api/records/14673237/files/Dataset_coco.zip/content",
        sha256="d3581f6c7b0118cad9e70307cf8778d3a62923c4c82c10d90e69b4c2dcf13678",
        size_bytes=72_191_694, unpacked_mb=75, n_images=3198),
    CatalogEntry(
        key="imagewoof",
        label="Animaux : Imagewoof (10 races de chiens)",
        description="Photos de chiens extraites d'ImageNet, en couleur, 320 px sur le petit côté.",
        license="Conditions d'ImageNet : recherche non commerciale",
        source="https://github.com/fastai/imagenette",
        url="https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz",
        sha256="7db6120fdb9ae079e26346f89e7b00d7f184f8137791609b97fd0405d3f92305",
        size_bytes=328_387_740, unpacked_mb=321, n_images=12954),
    CatalogEntry(
        key="div2k-valid",
        label="Photos variées, haute définition : DIV2K (validation)",
        description="Photos de scènes très diverses, en couleur, environ 2040 x 1400 px : une base généraliste de "
                    "référence, utile pour comparer les modèles.",
        license="Recherche académique uniquement",
        source="https://data.vision.ee.ethz.ch/cvl/DIV2K/",
        url="https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
        sha256="20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc",
        size_bytes=448_993_893, unpacked_mb=429, n_images=100),
    CatalogEntry(
        key="change3-pcam",
        label="Surface lunaire : rover Chang'e 3 (caméra PCAM)",
        description="Vraies images de la Lune prises par le rover Yutu (mission Chang'e 3, 2013-2014) : 84 prises "
                    "couleur (2C, 2352 x 1728 px) de trois sites, plus 12 prises brutes du premier site converties "
                    "en gris (1176 x 864 px). Rangées par station : un site entier peut servir au test.",
        license="Aucune licence explicite : usage de recherche, citer la source",
        source="https://casdc.china-vo.org/archive/change3/p.html",
        url="", sha256="", size_bytes=sum(f.size_bytes for f in PCAM_FILES), unpacked_mb=sum(f.size_bytes for f in PCAM_FILES) // 2 ** 20 // 3 + 1, n_images=len(PCAM_FILES),
        files=PCAM_FILES,
        credit="miroir du CASDC (données CLEP/NAOC, téléchargées à la demande, rien n'est redistribué par ce dépôt). "
               "Citation demandée : Chinese Academy of Sciences / China National Space Administration / "
               "The Science and Application Center for Moon and Deepspace Exploration (centre GRAS). "
               "Aucune licence explicite n'accompagne ces données."),
    CatalogEntry(
        key=viveris.TRAIN_SET,
        label="Challenge : jeu Viveris (privé, jeton Hugging Face)",
        description="Images fournies par Viveris / CNES pour le challenge : tuiles en couleur de 64 x 64 px. "
                    "Entraînement et validation par source, test officiel rangé à part.",
        license="Usage réservé au challenge, ne pas redistribuer",
        source=f"https://huggingface.co/datasets/{viveris.REPO_ID}",
        url="", sha256="", size_bytes=80_811_265, unpacked_mb=78,
        n_images=viveris.N_TRAIN_FILES + viveris.N_TEST_FILES,
        advice="La variable d'environnement HF_TOKEN est nécessaire. Le téléchargement de milliers de petits "
               "fichiers prend environ 15 minutes et reprend après une coupure.",
        repo_id=viveris.REPO_ID, revision=viveris.REVISION),
)}
## En-tête User-Agent des téléchargements : Zenodo répond 403 à un « Mozilla/5.0 » seul.
USER_AGENT = "aidge-train/1.0 (+https://github.com/Aidge-in-space-hackathon/aidge-train)"
## Délai d'attente réseau par opération, en secondes.
TIMEOUT_S = 60
## Téléchargement par blocs de cette taille (octets).
_CHUNK = 1 << 20


def download_archive(entry, dest, progress=None):
    """! @brief Télécharge l'archive d'un jeu (ou un fichier d'une liste) et vérifie sa taille et son empreinte.

    @param entry     CatalogEntry ou CatalogFile à télécharger (champs url, sha256 et size_bytes).
    @param dest      Fichier de destination, laissé à l'appelant en cas d'échec.
    @param progress  Fonction appelée avec la fraction déjà reçue (entre 0 et 1), ou None.
    @throws ValueError si le fichier reçu n'est pas celui attendu.
    @throws OSError si le réseau ou le disque échoue.
    """
    digest, received = hashlib.sha256(), 0
    req = urllib.request.Request(entry.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as src, open(dest, "wb") as out:
        while True:
            block = src.read(_CHUNK)
            if not block:
                break
            received += len(block)
            if received > entry.size_bytes:
                break
            digest.update(block)
            out.write(block)
            if progress is not None:
                progress(received / entry.size_bytes)
    if received != entry.size_bytes or digest.hexdigest() != entry.sha256:
        name = getattr(entry, "key", None) or entry.url.rsplit("/", 1)[-1]
        raise ValueError(f"Le fichier reçu pour « {name} » n'est pas celui attendu : "
                         "téléchargement interrompu ou archive modifiée à la source.")
