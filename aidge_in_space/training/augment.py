"""! @brief Augmentation des lots d'entraînement du fine-tuning, et époques définies par un facteur.

Le réglage est un dictionnaire de types natifs (JSON, YAML, checkpoint relu avec weights_only=True) :

    {"factor": 4, "hflip": {"on": True, "p": 0.5, "strength": 0.0}, "rotate": {"on": False, ...}, ...}

@c factor fixe l'époque : chaque patch de la banque est vu @c factor fois par époque, chaque fois avec un tirage
d'augmentation différent (époque = n_images x factor exemples, permutation tirée par époque, sans remise).
Chaque technique de TECHNIQUES a un interrupteur @c on, une probabilité @c p (tirée par exemple du lot) et une
force @c strength dont le sens dépend de la technique (voir Technique.help). L'augmentation ne touche que les lots
d'entraînement, en mémoire : jamais la validation, le test ni les fichiers.

Tous les tirages viennent de générateurs dérivés de (graine, pas) ou (graine, époque) : une reprise rejoue les
mêmes lots et les mêmes transformations. Module importable sans torch (torch est importé par les fonctions qui
calculent). Contrat : docs/conception_finetuning.md et le contrat de la branche feature/viveris.
"""
import functools
import math
from dataclasses import dataclass

import numpy as np

from .config import ConfigError

## Facteur d'époque minimal et maximal.
FACTOR_MIN, FACTOR_MAX = 1, 100
## Facteur d'époque par défaut (une passe sur la banque par époque).
DEFAULT_FACTOR = 1
## Sel des générateurs : lots d'une époque, transformations d'un pas.
_SALT_EPOCH, _SALT_STEP = 0x45504F43, 0x41554748


@dataclass(frozen=True)
class Technique:
    """! @brief Description d'une technique d'augmentation (ce que l'interface affiche et ce que valide validate_augment)."""

    ## Clé dans le dictionnaire d'augmentation.
    key: str
    ## Libellé court en français (case à cocher de l'interface).
    label: str
    ## Phrase d'aide : ce que fait la technique et le sens de la force.
    help: str
    ## Activée par défaut.
    on: bool
    ## Probabilité par défaut d'appliquer la technique à un exemple.
    p: float
    ## Force par défaut (0.0 pour une technique sans force).
    strength: float
    ## Force minimale (None : technique sans force, @c strength vaut toujours 0.0).
    strength_min: float | None
    ## Force maximale (None : technique sans force).
    strength_max: float | None
    ## Unité de la force affichée (texte vide sans force).
    unit: str
    ## Modes d'image où la technique s'applique (ignorée ailleurs, sans erreur).
    modes: tuple = ("gris", "rgb")

    @property
    def has_strength(self) -> bool:
        """! @brief Vrai si la technique a une force réglable."""
        return self.strength_max is not None


## Techniques, dans l'ordre d'application : géométrie exacte, géométrie interpolée, photométrie, flou, bruit.
TECHNIQUES = (
    Technique("hflip", "Miroir horizontal", "Retourne l'image gauche-droite (exact).", True, 0.5, 0.0, None, None, ""),
    Technique("vflip", "Miroir vertical", "Retourne l'image haut-bas (exact).", True, 0.5, 0.0, None, None, ""),
    Technique("rot90", "Quart de tour", "Rotation de 90°, 180° ou 270° tirée au hasard (exacte, sans interpolation).",
              True, 0.5, 0.0, None, None, ""),
    Technique("rotate", "Rotation libre", "Rotation d'un angle tiré entre -force et +force degrés ; les coins sont "
              "remplis par réflexion (interpolation bilinéaire).", False, 0.5, 15.0, 0.0, 180.0, "degrés max"),
    Technique("crop_resize", "Recadrage et zoom", "Garde un carré dont le côté perd une fraction tirée entre 0 et la "
              "force, puis le remet à la taille du patch (zoom).", False, 0.5, 0.2, 0.0, 0.5, "fraction max retirée"),
    Technique("brightness", "Luminosité", "Multiplie l'image par un facteur tiré entre 1 - force et 1 + force.",
              False, 0.5, 0.2, 0.0, 1.0, "variation relative max"),
    Technique("contrast", "Contraste", "Écarte ou rapproche les pixels de leur moyenne d'un facteur tiré entre "
              "1 - force et 1 + force.", False, 0.5, 0.2, 0.0, 1.0, "variation relative max"),
    Technique("saturation", "Saturation", "Renforce ou atténue les couleurs d'un facteur tiré entre 1 - force et "
              "1 + force (RGB seulement).", False, 0.5, 0.2, 0.0, 1.0, "variation relative max", ("rgb",)),
    Technique("hue", "Teinte", "Fait tourner les teintes d'une fraction de tour tirée entre -force et +force "
              "(RGB seulement).", False, 0.5, 0.05, 0.0, 0.5, "fraction de tour max", ("rgb",)),
    Technique("gamma", "Gamma", "Applique x^g avec g = 2^u, u tiré entre -force et +force (gris seulement).",
              False, 0.5, 0.2, 0.0, 1.0, "log2 du gamma max", ("gris",)),
    Technique("blur", "Flou gaussien", "Floute avec un écart-type tiré entre 0 et la force, en pixels.",
              False, 0.5, 1.0, 0.0, 3.0, "sigma max en px"),
    Technique("noise", "Bruit gaussien", "Ajoute un bruit gaussien d'écart-type égal à la force, en niveaux 8 bits.",
              False, 0.5, 2.0, 0.0, 25.0, "sigma en niveaux 8 bits"),
)
## Techniques par clé.
BY_KEY = {t.key: t for t in TECHNIQUES}
## Clés acceptées dans le réglage d'une technique.
TECHNIQUE_KEYS = ("on", "p", "strength")


def _entry(t: Technique, on=None) -> dict:
    """! @brief Réglage par défaut d'une technique, interrupteur éventuellement forcé.

    @param t   Technique.
    @param on  None : valeur par défaut de la technique ; sinon l'interrupteur imposé.
    @return Dictionnaire @c on, @c p, @c strength.
    """
    return {"on": t.on if on is None else bool(on), "p": float(t.p), "strength": float(t.strength)}


def default_augment() -> dict:
    """! @brief Réglage par défaut : facteur 1, miroirs et quarts de tour activés, le reste désactivé.

    @return Nouveau dictionnaire normalisé (modifiable par l'appelant).
    """
    return {"factor": DEFAULT_FACTOR, **{t.key: _entry(t) for t in TECHNIQUES}}


def no_augment() -> dict:
    """! @brief Réglage sans aucune transformation (facteur 1, toutes les techniques désactivées).

    Avec la même graine, preview() rend alors les patchs d'origine : utile pour montrer « avant / après ».
    @return Nouveau dictionnaire normalisé.
    """
    return {"factor": DEFAULT_FACTOR, **{t.key: _entry(t, on=False) for t in TECHNIQUES}}


def legacy_augment() -> dict:
    """! @brief Réglage équivalent à l'ancienne boucle (avant ce module) : miroirs horizontal et vertical à 50 %.

    Donné aux jobs enregistrés sans clé @c augment, pour qu'une reprise ou une duplication garde leur comportement.
    @return Nouveau dictionnaire normalisé.
    """
    d = no_augment()
    d["hflip"]["on"] = d["vflip"]["on"] = True
    return d


def _number(where, v) -> float:
    """! @brief Nombre fini (jamais un booléen), ou ConfigError."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"augment.{where} : nombre fini attendu (reçu {v!r})")
    return float(v)


def validate_augment(d) -> dict:
    """! @brief Vérifie et normalise un réglage d'augmentation.

    Une clé absente prend sa valeur par défaut (default_augment()), technique par technique et champ par champ.
    Les techniques propres à un mode (saturation, teinte, gamma) sont acceptées dans les deux modes : elles sont
    ignorées à l'application dans l'autre mode.
    @param d  Dictionnaire (ou None : réglage par défaut).
    @return Nouveau dictionnaire normalisé : @c factor (int) puis chaque technique dans l'ordre de TECHNIQUES,
            avec @c on (bool), @c p (float) et @c strength (float, 0.0 pour une technique sans force).
    @throws ConfigError si une clé est inconnue, un type ou une valeur hors bornes.
    """
    if d is None:
        return default_augment()
    if not isinstance(d, dict):
        raise ConfigError(f"augment : dictionnaire attendu (reçu {type(d).__name__})")
    for k in d:
        if k != "factor" and k not in BY_KEY:
            raise ConfigError(f"augment : technique inconnue : {k!r}")
    out = default_augment()
    if "factor" in d:
        f = d["factor"]
        if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f) or f != int(f):
            raise ConfigError(f"augment.factor : entier attendu (reçu {f!r})")
        if not FACTOR_MIN <= int(f) <= FACTOR_MAX:
            raise ConfigError(f"augment.factor : entre {FACTOR_MIN} et {FACTOR_MAX} attendu (reçu {f!r})")
        out["factor"] = int(f)
    for t in TECHNIQUES:
        if t.key not in d:
            continue
        v = d[t.key]
        if not isinstance(v, dict):
            raise ConfigError(f"augment.{t.key} : dictionnaire on, p, strength attendu (reçu {v!r})")
        for k in v:
            if k not in TECHNIQUE_KEYS:
                raise ConfigError(f"augment.{t.key} : clé inconnue : {k!r}")
        e = out[t.key]
        if "on" in v:
            if not isinstance(v["on"], bool):
                raise ConfigError(f"augment.{t.key}.on : booléen attendu (reçu {v['on']!r})")
            e["on"] = v["on"]
        if "p" in v:
            p = _number(f"{t.key}.p", v["p"])
            if not 0 <= p <= 1:
                raise ConfigError(f"augment.{t.key}.p : entre 0 et 1 attendu (reçu {v['p']!r})")
            e["p"] = p
        if "strength" in v:
            s = _number(f"{t.key}.strength", v["strength"])
            if not t.has_strength:
                if s != 0:
                    raise ConfigError(f"augment.{t.key}.strength : technique sans force, 0 attendu (reçu {s!r})")
            elif not t.strength_min <= s <= t.strength_max:
                raise ConfigError(f"augment.{t.key}.strength : entre {t.strength_min:g} et {t.strength_max:g} "
                                  f"attendu (reçu {v['strength']!r})")
            e["strength"] = s if t.has_strength else 0.0
    return out


def active(augment: dict, mode: str) -> list:
    """! @brief Techniques qui agissent vraiment dans un mode (activées, probabilité non nulle, mode compatible).

    @param augment  Réglage normalisé.
    @param mode     @c "gris" ou @c "rgb".
    @return Liste de Technique, dans l'ordre d'application.
    """
    return [t for t in TECHNIQUES if augment[t.key]["on"] and augment[t.key]["p"] > 0 and mode in t.modes]


def describe(augment: dict, mode: str) -> str:
    """! @brief Résumé en une ligne des techniques actives, pour le journal d'entraînement.

    @param augment  Réglage normalisé.
    @param mode     @c "gris" ou @c "rgb".
    @return Texte, par exemple « Miroir horizontal (p 0.5), Rotation libre (p 0.5, 15 degrés max) ».
    """
    parts = []
    for t in active(augment, mode):
        e = augment[t.key]
        parts.append(f"{t.label} (p {e['p']:g}" + (f", {e['strength']:g} {t.unit})" if t.has_strength else ")"))
    return ", ".join(parts) if parts else "aucune transformation"


def bank_size(n_images: int, n_patches: int, tile_split: bool) -> int:
    """! @brief Taille de la banque de patchs que construit la boucle (loop.build_patch_bank).

    Des tuiles (images dont les deux côtés sont au plus le crop, par exemple 64 x 64 avec un crop de 64) donnent
    chacune exactement un patch, toutes gardées même au-delà de @p n_patches : la banque compte @p n_images
    patchs. Sinon elle compte @p n_patches patchs, répartis entre les images. Ne tient compte ni des images
    illisibles, écartées à l'extraction, ni du plafond mémoire config.MAX_BANK_BYTES (2 Gio, environ 174 000
    tuiles RGB de 64 px), au-delà duquel les tuiles sont à leur tour tirées au hasard.
    @param n_images    Images d'entraînement du split.
    @param n_patches   Champ @c n_patches de la configuration.
    @param tile_split  Vrai si toutes les images d'entraînement sont des tuiles (loop.all_tiles).
    @return Nombre de patchs de la banque, premier argument de epoch_summary().
    """
    return max(0, int(n_images)) if tile_split else max(0, int(n_patches))


def epoch_summary(n_images: int, factor: int, steps: int, batch_size: int) -> dict:
    """! @brief Taille d'une époque et nombre d'époques d'un entraînement.

    Le facteur ne change que la longueur d'une époque : la durée de l'entraînement est fixée par les pas.
    @param n_images    Taille de la banque de patchs (bank_size(), ou len(banque) dans la boucle), pas le
                       nombre d'images du split : les deux ne coïncident que pour un jeu de tuiles.
    @param factor      Facteur d'époque (augment["factor"]).
    @param steps       Nombre de pas.
    @param batch_size  Exemples par pas.
    @return Dictionnaire @c examples_per_epoch (n_images x factor), @c examples_seen (steps x batch_size),
            @c epochs (flottant, exemples vus / exemples par époque, 0.0 si l'époque est vide) et @c text
            (phrase en français pour l'interface et le journal).
    """
    per_epoch = max(0, int(n_images)) * max(1, int(factor))
    seen = max(0, int(steps)) * max(0, int(batch_size))
    epochs = seen / per_epoch if per_epoch else 0.0
    text = (f"Une époque = {n_images} patchs x {factor} = {per_epoch} exemples ; l'entraînement reste de "
            f"{steps} pas x {batch_size} = {seen} exemples ({epochs:.2f} époque(s)), quel que soit le facteur.")
    return {"examples_per_epoch": per_epoch, "examples_seen": seen, "epochs": epochs, "text": text}


def derive_seed(seed: int, *keys: int) -> int:
    """! @brief Graine 63 bits dérivée de façon déterministe d'une graine et de clés (numpy.random.SeedSequence).

    @param seed  Graine de la configuration.
    @param keys  Clés entières (sel, pas, époque...).
    @return Entier positif utilisable par torch.Generator.manual_seed.
    """
    state = np.random.SeedSequence([int(seed), *(int(k) for k in keys)]).generate_state(2, np.uint32)
    return (int(state[0]) << 31 ^ int(state[1])) & (2 ** 63 - 1)


def step_generator(seed: int, step: int):
    """! @brief Générateur torch (CPU) des transformations d'un pas : même graine et même pas, mêmes tirages.

    @param seed  Graine de la configuration.
    @param step  Numéro du pas (à partir de 1).
    @return torch.Generator sur CPU.
    """
    import torch
    return torch.Generator().manual_seed(derive_seed(seed, _SALT_STEP, step))


@functools.lru_cache(maxsize=4)
def epoch_permutation(n: int, factor: int, seed: int, epoch: int) -> np.ndarray:
    """! @brief Ordre des exemples d'une époque : chaque index de 0 à n-1 exactement @p factor fois, mélangés.

    @param n       Patchs de la banque.
    @param factor  Facteur d'époque.
    @param seed    Graine de la configuration.
    @param epoch   Numéro d'époque (à partir de 0).
    @return Tableau int64 en lecture seule de n x factor indices.
    """
    rng = np.random.default_rng(derive_seed(seed, _SALT_EPOCH, epoch))
    perm = rng.permutation(n * factor) % n
    perm.setflags(write=False)
    return perm


def batch_indices(step: int, batch_size: int, n: int, factor: int, seed: int) -> tuple:
    """! @brief Indices de la banque du lot d'un pas, tirés sans remise époque par époque.

    Les exemples sont numérotés à la suite d'un pas à l'autre : le lot du pas @p step couvre les positions
    (step-1) x batch_size à step x batch_size - 1, qui peuvent chevaucher deux époques.
    @param step        Numéro du pas (à partir de 1).
    @param batch_size  Taille du lot.
    @param n           Patchs de la banque.
    @param factor      Facteur d'époque.
    @param seed        Graine de la configuration.
    @return Couple (tableau int64 des indices, numéro d'époque du dernier exemple, à partir de 1).
    """
    per_epoch = n * factor
    pos = np.arange((step - 1) * batch_size, step * batch_size, dtype=np.int64)
    epochs = pos // per_epoch
    idx = np.empty(batch_size, dtype=np.int64)
    for e in np.unique(epochs):
        sel = epochs == e
        idx[sel] = epoch_permutation(n, factor, seed, int(e))[pos[sel] % per_epoch]
    return idx, int(epochs[-1]) + 1


def epoch_of_step(step: int, batch_size: int, n: int, factor: int) -> int:
    """! @brief Époque (à partir de 1) du dernier exemple vu au pas @p step.

    @param step        Numéro du pas (à partir de 1).
    @param batch_size  Taille du lot.
    @param n           Patchs de la banque.
    @param factor      Facteur d'époque.
    @return Numéro d'époque.
    """
    return (step * batch_size - 1) // (n * factor) + 1


# ---------------------------------------------------------------- transformations (torch importé à l'appel)

def _gaussian_blur(x, sigma: float):
    """! @brief Flou gaussien séparable d'une image C x H x W (bords par réflexion).

    @param x      Tenseur C x H x W.
    @param sigma  Écart-type en pixels (> 0).
    @return Tenseur flouté de même forme.
    """
    import torch
    import torch.nn.functional as F
    radius = max(1, int(math.ceil(3 * sigma)))
    radius = min(radius, x.shape[-1] - 1, x.shape[-2] - 1)
    if radius < 1:
        return x
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[0]
    y = F.pad(x[None], (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return y[0]


def _luma(x):
    """! @brief Luminance BT.601 d'un lot B x 3 x H x W, de forme B x 1 x H x W."""
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def augment_batch(x, augment: dict, mode: str, generator):
    """! @brief Applique l'augmentation à un lot d'entraînement (et seulement à lui).

    Pour chaque technique, dans l'ordre de TECHNIQUES, le générateur fournit toujours le même nombre de tirages
    (décision par exemple et paramètres), que la technique soit active ou non : activer une technique ne change
    pas les tirages des autres. Seul le bruit gaussien tire ensuite un tenseur entier, s'il est actif. Les tirages
    se font sur CPU puis sont copiés sur le device du lot : le résultat ne dépend pas du device.
    Miroirs et quarts de tour sont exacts (permutation de pixels). Sur un lot non carré, un quart de tour devient
    un demi-tour (la forme du lot ne peut pas changer) ; la rotation libre tient compte du rapport H / W.
    Chaque étape de couleur (luminosité, contraste, saturation, teinte) est écrêtée dans [0, 1], comme dans
    torchvision, ainsi que le résultat final.
    @param x          Lot float B x C x H x W dans [0, 1] (non modifié).
    @param augment    Réglage normalisé (validate_augment()).
    @param mode       @c "gris" ou @c "rgb" : saturation et teinte sont ignorées en gris, gamma en RGB.
    @param generator  torch.Generator CPU (step_generator()).
    @return Nouveau lot de même forme, sur le même device.
    """
    import torch
    import torch.nn.functional as F
    B, C, H, W = x.shape
    dev = x.device
    on = {t.key for t in active(augment, mode)}
    draws = {}
    for t in TECHNIQUES:                    # tirages fixes par technique, qu'elle soit active ou non
        draws[t.key] = (torch.rand(B, generator=generator), torch.rand(B, generator=generator),
                        torch.rand(B, generator=generator), torch.rand(B, generator=generator))
    x = x.clone()

    def chosen(key):
        """! @brief Masque booléen (CPU) des exemples transformés par une technique."""
        return draws[key][0] < augment[key]["p"]

    def u(key, i, lo, hi):
        """! @brief Paramètre uniforme entre @p lo et @p hi par exemple, sur le device du lot."""
        return (lo + (hi - lo) * draws[key][i]).to(dev)

    def bcast(v):
        """! @brief Vecteur B mis en forme B x 1 x 1 x 1."""
        return v.view(-1, 1, 1, 1)

    if "hflip" in on:
        m = bcast(chosen("hflip").to(dev))
        x = torch.where(m, x.flip(-1), x)
    if "vflip" in on:
        m = bcast(chosen("vflip").to(dev))
        x = torch.where(m, x.flip(-2), x)
    if "rot90" in on:
        m = chosen("rot90")
        k = 1 + (draws["rot90"][1] * 3).long().clamp(max=2)          # 1, 2 ou 3 quarts de tour
        if H != W:
            k = torch.full_like(k, 2)
        for q in (1, 2, 3):
            sel = (m & (k == q)).nonzero().flatten().to(dev)
            if len(sel):
                x[sel] = torch.rot90(x[sel], q, dims=(-2, -1))
    if "rotate" in on or "crop_resize" in on:
        for key in ("rotate", "crop_resize"):
            if key not in on:
                continue
            sel_cpu = chosen(key).nonzero().flatten()
            if not len(sel_cpu):
                continue
            s = augment[key]["strength"]
            n = len(sel_cpu)
            theta = torch.zeros(n, 2, 3)
            if key == "rotate":
                a = (-s + 2 * s * draws[key][1][sel_cpu]) * math.pi / 180
                cos, sin = torch.cos(a), torch.sin(a)
                # coordonnées normalisées par W en x et par H en y : rotation en pixels, donc sans
                # déformation sur un lot non carré
                theta[:, 0, 0], theta[:, 0, 1] = cos, -sin * H / W
                theta[:, 1, 0], theta[:, 1, 1] = sin * W / H, cos
            else:
                scale = 1 - s * draws[key][1][sel_cpu]                 # côté gardé, en fraction
                theta[:, 0, 0] = theta[:, 1, 1] = scale
                theta[:, 0, 2] = (1 - scale) * (2 * draws[key][2][sel_cpu] - 1)
                theta[:, 1, 2] = (1 - scale) * (2 * draws[key][3][sel_cpu] - 1)
            sel = sel_cpu.to(dev)
            grid = F.affine_grid(theta.to(dev, x.dtype), [n, C, H, W], align_corners=False)
            x[sel] = F.grid_sample(x[sel], grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if "brightness" in on:
        s = augment["brightness"]["strength"]
        f = torch.where(chosen("brightness").to(dev), u("brightness", 1, 1 - s, 1 + s), torch.ones(B, device=dev))
        x = (x * bcast(f)).clamp_(0, 1)          # écrêtage après chaque étape de couleur, comme torchvision
    if "contrast" in on:
        s = augment["contrast"]["strength"]
        f = torch.where(chosen("contrast").to(dev), u("contrast", 1, 1 - s, 1 + s), torch.ones(B, device=dev))
        gray = _luma(x) if C == 3 else x
        mean = gray.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * bcast(f) + mean).clamp_(0, 1)
    if "saturation" in on and C == 3:
        s = augment["saturation"]["strength"]
        f = torch.where(chosen("saturation").to(dev), u("saturation", 1, 1 - s, 1 + s), torch.ones(B, device=dev))
        gray = _luma(x)
        x = ((x - gray) * bcast(f) + gray).clamp_(0, 1)
    if "hue" in on and C == 3:
        s = augment["hue"]["strength"]
        h = torch.where(chosen("hue").to(dev), u("hue", 1, -s, s), torch.zeros(B, device=dev))
        a = 2 * math.pi * h
        rgb2yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
                               device=dev, dtype=x.dtype)
        yiq2rgb = torch.linalg.inv(rgb2yiq)
        yiq = torch.einsum("ij,bjhw->bihw", rgb2yiq, x)
        cos, sin = bcast(torch.cos(a)), bcast(torch.sin(a))
        i, q = yiq[:, 1:2], yiq[:, 2:3]
        yiq = torch.cat([yiq[:, 0:1], i * cos - q * sin, i * sin + q * cos], dim=1)
        x = torch.einsum("ij,bjhw->bihw", yiq2rgb, yiq).clamp_(0, 1)
    if "gamma" in on and C == 1:
        s = augment["gamma"]["strength"]
        g = torch.where(chosen("gamma").to(dev), 2 ** u("gamma", 1, -s, s), torch.ones(B, device=dev))
        x = x.clamp(0, 1) ** bcast(g)
    if "blur" in on:
        s = augment["blur"]["strength"]
        m = chosen("blur")
        for b in m.nonzero().flatten().tolist():
            sigma = float(s * draws["blur"][1][b])
            if sigma > 1e-3:
                x[b] = _gaussian_blur(x[b], sigma)
    if "noise" in on:
        sigma = augment["noise"]["strength"] / 255
        m = bcast(chosen("noise").to(dev, x.dtype))
        noise = torch.randn(x.shape, generator=generator).to(dev, x.dtype)
        x = x + m * sigma * noise
    return x.clamp_(0, 1)


def preview(paths, augment: dict, mode: str, crop: int, seed: int, n: int = 8) -> list:
    """! @brief Aperçu de l'augmentation : quelques patchs transformés exactement comme à l'entraînement.

    Les patchs viennent de la même extraction que la banque d'entraînement (loop.build_patch_bank, graine
    @p seed : jusqu'à @p n images tirées), puis augment_batch() avec le générateur du pas 1. Avec no_augment()
    et la même graine, on obtient les patchs d'origine.
    @param paths    Chemins des images (par exemple les images d'entraînement d'un split).
    @param augment  Réglage (validé ici).
    @param mode     @c "gris" ou @c "rgb".
    @param crop     Côté des patchs.
    @param seed     Graine (celle de la configuration pour voir ce que verra l'entraînement).
    @param n        Nombre d'images rendues.
    @return Liste d'au plus @p n images PIL (mode L en gris, RGB en couleur), de côté @p crop.
    @throws ConfigError si le réglage est invalide, si @p mode est inconnu ou si aucune image n'est lisible.
    """
    import torch
    from PIL import Image

    from .config import MODES
    from .loop import build_patch_bank
    if mode not in MODES:
        raise ConfigError(f"mode : gris ou rgb attendu (reçu {mode!r})")
    augment = validate_augment(augment)
    n = max(1, int(n))
    bank = build_patch_bank(list(paths), n, int(crop), MODES[mode], torch.device("cpu"), seed=seed,
                            keep_all_tiles=False, quiet=True)[:n]
    x = augment_batch(bank.float().div(255), augment, mode, step_generator(seed, 1))
    arr = (x * 255).round().clamp(0, 255).to(torch.uint8).numpy()
    out = []
    for a in arr:
        out.append(Image.fromarray(a[0], "L") if a.shape[0] == 1 else Image.fromarray(a.transpose(1, 2, 0), "RGB"))
    return out
