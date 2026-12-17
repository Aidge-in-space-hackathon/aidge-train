"""! @brief Configuration du fine-tuning bmshj2018 : champs, validation, lecture et écriture YAML, préréglages.

Module sans dépendance à torch à l'import (seulement dataclasses, yaml et pathlib) : il est importable à
faible coût par l'interface et par la file d'attente. Seules les propriétés @c N et @c M d'une configuration
dont @c init_from désigne un checkpoint élagué lisent ce checkpoint (torch importé à ce moment).
Le contrat est dans docs/conception_finetuning.md (§ 3 et § 4).
"""
import copy
import dataclasses
import functools
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from .. import config as project_config


class ConfigError(ValueError):
    """! @brief Configuration invalide (code de retour 2 des CLI train et optimize)."""


## Bases de fine-tuning : modèle CompressAI de départ.
BASES = ("factorized", "hyperprior")
## Modes d'image et canaux correspondants.
MODES = {"gris": 1, "rgb": 3}
## λ de chaque qualité CompressAI (convention perte = λ·255²·MSE + bpp, images dans [0, 1]).
LAMBDAS = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130, 5: 0.0250, 6: 0.0483, 7: 0.0932, 8: 0.1800}
## Facteur entre l'ancienne convention (Ballé 2017 : λ·MSE + bpp) et la nouvelle : λ_2017 = λ_2018 · 255².
LAMBDA_2017_FACTOR = 255 ** 2
## Champs entiers de FinetuneConfig.
INT_FIELDS = ("quality", "steps", "batch_size", "crop", "eval_every", "log_every", "save_every", "n_patches",
              "seed")
## Champs flottants de FinetuneConfig (lmbda à part : il peut valoir None).
FLOAT_FIELDS = ("lr", "aux_lr", "grad_clip", "lr_decay_at")
## Champs textuels de FinetuneConfig.
STR_FIELDS = ("name", "author", "base", "mode", "init_from", "split")
## Clés ajoutées par to_job() pour les colonnes de la base, retirées par from_job().
JOB_KEYS = ("in_ch", "N", "M")
## Clés d'une configuration Ballé 2017 (from scratch) : sans clé @c base, elles signalent un ancien fichier.
LEGACY_KEYS = ("N", "in_ch", "gdn_last", "train_dir", "eval_dir", "n_eval_images")
## Message d'un ancien fichier de configuration (Ballé 2017).
LEGACY_MESSAGE = ("configuration Ballé 2017 (entraînement depuis zéro) : ce format n'est plus accepté. "
                  "Pour la relancer, utilisez la branche aidge-train-V1 du dépôt ; sinon, écrivez une "
                  "configuration de fine-tuning (clé « base »).")
## Nombre maximal de caractères du nom et de l'auteur.
MAX_LABEL_LEN = 60
## Taille maximale de la banque de patchs en octets (uint8) : 2 Gio.
MAX_BANK_BYTES = 2 ** 31


def channels(quality: int) -> tuple:
    """! @brief Canaux (N, M) des modèles CompressAI : plus de canaux pour les hauts débits.

    @param quality  Qualité CompressAI, de 1 à 8.
    @return Couple (N, M).
    """
    return (128, 192) if quality <= 5 else (192, 320)


def lambda_from_2017(lmbda_2017: float) -> float:
    """! @brief Convertit un λ de l'ancienne convention (Ballé 2017, λ·MSE + bpp) dans la nouvelle.

    @param lmbda_2017  λ de l'ancienne convention, par exemple 2048.
    @return λ équivalent de la convention CompressAI (2048 donne environ 0,0315).
    """
    return float(lmbda_2017) / LAMBDA_2017_FACTOR


def _int(field, v):
    """! @brief Entier d'un champ, ou ConfigError (un flottant de valeur entière est accepté, jamais un booléen)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{field} : entier attendu (reçu {v!r})")
    if isinstance(v, float):
        if not math.isfinite(v) or v != int(v):
            raise ConfigError(f"{field} : entier attendu (reçu {v!r})")
        return int(v)
    return v


def _float(field, v):
    """! @brief Flottant fini d'un champ, ou ConfigError (jamais un booléen)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{field} : nombre attendu (reçu {v!r})")
    if not math.isfinite(v):
        raise ConfigError(f"{field} : nombre fini attendu (reçu {v!r})")
    return float(v)


def _str(field, v):
    """! @brief Chaîne d'un champ, ou ConfigError."""
    if not isinstance(v, str):
        raise ConfigError(f"{field} : texte attendu (reçu {v!r})")
    return v


def _check(cond, field, problem, value):
    """! @brief Lève ConfigError(« champ : problème (reçu valeur) ») si la condition est fausse."""
    if not cond:
        raise ConfigError(f"{field} : {problem} (reçu {value!r})")


@functools.lru_cache(maxsize=32)
def _pruned_of(path: str, mtime: float):
    """! @brief Clé @c pruned d'un checkpoint (mise en cache par chemin et date de modification).

    @param path   Chemin absolu du checkpoint.
    @param mtime  Date de modification (clé du cache seulement).
    @return Le dictionnaire @c pruned, ou None si le checkpoint n'est pas élagué ou est illisible.
    """
    import torch                                  # seulement pour un init_from : l'import du module reste léger
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return None
    pruned = ck.get("pruned") if isinstance(ck, dict) else None
    return pruned if isinstance(pruned, dict) else None


def checkpoint_pruned(path):
    """! @brief Élagage d'un checkpoint du dépôt (clé @c pruned), lu sans charger le modèle.

    @param path  Chemin du checkpoint, absolu ou relatif à config.ROOT.
    @return Dictionnaire @c N, @c M, @c kept, @c from ; None si le fichier est absent, illisible ou non élagué.
    """
    p = resolve_path(path)
    if not p.is_file():
        return None
    return _pruned_of(str(p.resolve()), p.stat().st_mtime)


@dataclass
class FinetuneConfig:
    """! @brief Réglages d'un fine-tuning bmshj2018 (docs/conception_finetuning.md, § 3)."""

    ## Nom du run (facultatif ici ; obligatoire pour un job) : regroupe les checkpoints en série dans le banc.
    name: str = ""
    ## Auteur (facultatif).
    author: str = ""
    ## Modèle de départ : @c "factorized" (voie carte) ou @c "hyperprior" (référence).
    base: str = "factorized"
    ## Qualité CompressAI de départ (1 à 8) : fixe N, M et le λ par défaut.
    quality: int = 1
    ## Mode d'image : @c "gris" (1 canal) ou @c "rgb" (3 canaux).
    mode: str = "gris"
    ## λ de la perte λ·255²·MSE + bpp ; None : λ de la qualité (LAMBDAS).
    lmbda: float | None = None
    ## Vide : poids CompressAI de (base, qualité) ; sinon chemin d'un checkpoint du dépôt.
    init_from: str = ""
    ## Fichier de split (splits/<nom>.json), relatif à config.ROOT ou absolu ; obligatoire pour entraîner.
    split: str = ""
    ## Pas d'apprentissage d'Adam (transformées et densités).
    lr: float = 1e-4
    ## Pas d'apprentissage de l'optimiseur auxiliaire (quantiles).
    aux_lr: float = 1e-3
    ## Nombre de pas.
    steps: int = 20_000
    ## Patchs par lot.
    batch_size: int = 8
    ## Côté des patchs (multiple de 64).
    crop: int = 256
    ## Évaluation tous les eval_every pas.
    eval_every: int = 1_000
    ## Journal tous les log_every pas.
    log_every: int = 100
    ## Sauvegarde du checkpoint tous les save_every pas.
    save_every: int = 1_000
    ## Patchs pré-extraits gardés sur le device.
    n_patches: int = 8_000
    ## Écrêtage de la norme L2 des gradients (clip_grad_norm_).
    grad_clip: float = 1.0
    ## Fraction des pas après laquelle le pas d'apprentissage est divisé par 10.
    lr_decay_at: float = 0.8
    ## Précision mixte fp16 sur g_a, g_s, h_a et h_s (GPU seulement).
    amp: bool = False
    ## Graine des générateurs aléatoires.
    seed: int = 1234
    ## Augmentation des lots d'entraînement et facteur d'époque (training.augment) ; None : default_augment().
    augment: dict | None = None

    def __post_init__(self) -> None:
        """! @brief Normalise les textes (strip), les types numériques et l'augmentation, puis appelle validate().

        @throws ConfigError si un champ est invalide.
        """
        from .augment import validate_augment       # import ici : augment importe ConfigError de ce module
        self.augment = validate_augment(self.augment)
        for f in STR_FIELDS:
            v = getattr(self, f)
            if isinstance(v, str):
                setattr(self, f, v.strip())
        for f in INT_FIELDS:
            setattr(self, f, _int(f, getattr(self, f)))
        for f in FLOAT_FIELDS:
            setattr(self, f, _float(f, getattr(self, f)))
        if self.lmbda is not None:
            self.lmbda = _float("lmbda", self.lmbda)
        self.validate()

    def validate(self) -> None:
        """! @brief Vérifie les types et les plages de chaque champ.

        @throws ConfigError au premier champ invalide, avec un message « champ : problème (reçu valeur) ».
        """
        for f in ("name", "author"):
            v = _str(f, getattr(self, f)).strip()
            _check(len(v) <= MAX_LABEL_LEN, f, f"{MAX_LABEL_LEN} caractères au plus", v)
            _check(not any(ord(c) < 32 or ord(c) == 127 for c in v), f, "caractère de contrôle interdit", v)
        for f in ("init_from", "split"):
            _str(f, getattr(self, f))
        _check(_str("base", self.base) in BASES, "base", "factorized ou hyperprior attendu", self.base)
        _check(_str("mode", self.mode) in MODES, "mode", "gris ou rgb attendu", self.mode)
        ints = {f: _int(f, getattr(self, f)) for f in INT_FIELDS}
        floats = {f: _float(f, getattr(self, f)) for f in FLOAT_FIELDS}
        _check(ints["quality"] in LAMBDAS, "quality", "entier de 1 à 8 attendu", ints["quality"])
        if self.lmbda is not None:
            lam = _float("lmbda", self.lmbda)
            _check(0 < lam <= 1, "lmbda", "entre 0 (exclu) et 1 attendu (convention CompressAI)", lam)
        _check(0 < floats["lr"] <= 0.01, "lr", "entre 0 (exclu) et 0,01 attendu", floats["lr"])
        _check(0 < floats["aux_lr"] <= 0.1, "aux_lr", "entre 0 (exclu) et 0,1 attendu", floats["aux_lr"])
        _check(1 <= ints["steps"] <= 10_000_000, "steps", "entre 1 et 10 000 000 attendu", ints["steps"])
        _check(1 <= ints["batch_size"] <= 256, "batch_size", "entre 1 et 256 attendu", ints["batch_size"])
        crop = ints["crop"]
        _check(crop % 64 == 0 and 64 <= crop <= 1024, "crop", "multiple de 64 entre 64 et 1024 attendu", crop)
        for f in ("eval_every", "log_every", "save_every"):
            _check(ints[f] >= 1, f, "au moins 1 attendu", ints[f])
        n = ints["n_patches"]
        _check(1 <= n <= 200_000, "n_patches", "entre 1 et 200000 attendu", n)
        _check(n * MODES[self.mode] * crop * crop <= MAX_BANK_BYTES, "n_patches",
               "banque de patchs de plus de 2 Gio (réduisez n_patches ou crop)", n)
        _check(floats["grad_clip"] > 0, "grad_clip", "strictement positif attendu", floats["grad_clip"])
        _check(0 < floats["lr_decay_at"] <= 1, "lr_decay_at", "entre 0 (exclu) et 1 attendu", floats["lr_decay_at"])
        _check(isinstance(self.amp, bool), "amp", "booléen attendu", self.amp)
        _check(ints["seed"] >= 0, "seed", "positif ou nul attendu", ints["seed"])
        from .augment import validate_augment
        validate_augment(self.augment)

    @classmethod
    def from_dict(cls, d: dict) -> "FinetuneConfig":
        """! @brief Construit une configuration depuis un dictionnaire ; les champs absents prennent leur défaut.

        @param d  Dictionnaire des champs.
        @return La configuration validée.
        @throws ConfigError si c'est une ancienne configuration Ballé 2017 (clé @c N sans @c base, message
                qui renvoie à la branche aidge-train-V1), si une clé est inconnue, un type ou une valeur invalide.
        """
        if not isinstance(d, dict):
            raise ConfigError(f"configuration : dictionnaire attendu (reçu {type(d).__name__})")
        if is_legacy_config(d):
            raise ConfigError(LEGACY_MESSAGE)
        known = {f.name for f in dataclasses.fields(cls)}
        for k in d:
            if k not in known:
                raise ConfigError(f"clé de configuration inconnue : {k!r}")
        return cls(**d)

    @classmethod
    def from_job(cls, d: dict) -> "FinetuneConfig":
        """! @brief Relit la configuration stockée dans un job, sans les clés réservées aux colonnes de la base.

        Un job enregistré avant l'augmentation (pas de clé @c augment) garde le comportement de l'époque :
        augment.legacy_augment() (miroirs seulement), pas le réglage par défaut actuel.
        @param d  Configuration du job (voir to_job()).
        @return La configuration validée.
        @throws ConfigError si c'est un ancien job Ballé 2017 ou si la configuration est invalide.
        """
        if not isinstance(d, dict):
            raise ConfigError(f"configuration : dictionnaire attendu (reçu {type(d).__name__})")
        if is_legacy_config(d):
            raise ConfigError(LEGACY_MESSAGE)
        d = {k: v for k, v in d.items() if k not in JOB_KEYS}
        if "augment" not in d:
            from .augment import legacy_augment
            d["augment"] = legacy_augment()
        return cls.from_dict(d)

    @classmethod
    def from_yaml(cls, path) -> "FinetuneConfig":
        """! @brief Lit une configuration YAML (UTF-8).

        @param path  Fichier YAML.
        @return La configuration validée.
        @throws FileNotFoundError si le fichier est absent.
        @throws ConfigError si le YAML est illisible, si sa racine n'est pas un dictionnaire ou s'il est invalide.
        """
        text = Path(path).read_text(encoding="utf-8")
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ConfigError(f"YAML illisible ({Path(path).name}) : {e}") from e
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ConfigError(f"YAML invalide ({Path(path).name}) : un dictionnaire est attendu à la racine")
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        """! @brief Tous les champs en types Python natifs, sérialisable en JSON.

        @return Dictionnaire dans l'ordre des champs.
        """
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        for f in FLOAT_FIELDS:
            d[f] = float(d[f])
        d["lmbda"] = None if self.lmbda is None else float(self.lmbda)
        d["augment"] = copy.deepcopy(self.augment)       # jamais partagé avec la configuration
        return d

    def to_job(self) -> dict:
        """! @brief Configuration à soumettre à JobStore.submit, avec les valeurs des colonnes de la base.

        @c lmbda y prend sa valeur effective (celle de la qualité si elle n'est pas fixée), et @c in_ch,
        @c N, @c M sont ajoutés ; from_job() relit ce dictionnaire.
        @return Dictionnaire sérialisable en JSON.
        """
        return {**self.to_dict(), "lmbda": self.effective_lmbda, "in_ch": self.in_ch, "N": self.N, "M": self.M}

    def to_yaml(self, path=None) -> str:
        """! @brief YAML de to_dict() (ordre des champs, accents conservés).

        @param path  Si donné, le texte est aussi écrit dans ce fichier (UTF-8).
        @return Le texte YAML.
        @throws OSError si l'écriture échoue.
        """
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_cfg_dict(self) -> dict:
        """! @brief Dictionnaire @c cfg du checkpoint : to_dict() sans name ni author (ils vont dans @c run).

        @c lmbda y prend sa valeur effective ; @c in_ch, @c N et @c M sont ajoutés pour le banc d'essai.
        @return Dictionnaire de types natifs (relisible avec torch.load(weights_only=True)).
        """
        d = self.to_dict()
        d.pop("name")
        d.pop("author")
        d.update(lmbda=self.effective_lmbda, in_ch=self.in_ch, N=self.N, M=self.M)
        return d

    @property
    def in_ch(self) -> int:
        """! @brief Canaux de l'image : 1 en gris, 3 en RGB."""
        return MODES[self.mode]

    @property
    def effective_lmbda(self) -> float:
        """! @brief λ utilisé : celui de la configuration, sinon celui de la qualité."""
        return float(self.lmbda) if self.lmbda is not None else LAMBDAS[self.quality]

    @property
    def pruned(self):
        """! @brief Élagage du checkpoint @c init_from (clé @c pruned), ou None (pas d'init_from ou non élagué)."""
        return checkpoint_pruned(self.init_from) if self.init_from else None

    @property
    def N(self) -> int:
        """! @brief Canaux des couches cachées : ceux du checkpoint élagué @c init_from, sinon channels(quality)."""
        p = self.pruned
        return int(p["N"]) if p else channels(self.quality)[0]

    @property
    def M(self) -> int:
        """! @brief Canaux du latent : ceux du checkpoint élagué @c init_from, sinon channels(quality)."""
        p = self.pruned
        return int(p["M"]) if p else channels(self.quality)[1]


def is_legacy_config(d) -> bool:
    """! @brief Vrai pour une configuration Ballé 2017 (entraînement depuis zéro) : pas de clé @c base, mais @c N ou une autre clé de 2017.

    @param d  Dictionnaire de configuration (d'un YAML ou d'un job).
    @return True si c'est un ancien format.
    """
    return isinstance(d, dict) and "base" not in d and any(k in d for k in LEGACY_KEYS)


## Préréglages (§ 4) : champs communs, puis un dictionnaire par job créé (qualité, λ...).
PRESETS = {
    "test_rapide": {"fields": dict(steps=200, batch_size=4, crop=128, n_patches=200, eval_every=100,
                                   log_every=10, save_every=100),
                    "jobs": [dict(quality=1)]},
    "echelle_debit_minimal": {"fields": dict(),
                              "jobs": [dict(quality=1, lmbda=0.0018), dict(quality=1, lmbda=0.0009),
                                       dict(quality=1, lmbda=0.00045), dict(quality=2, lmbda=0.0035),
                                       dict(quality=3, lmbda=0.0067)]},
    "recuperation": {"fields": dict(steps=5_000, lr=5e-5), "jobs": [dict()]},
}


def preset_configs(key: str, **fields) -> list:
    """! @brief Configurations des jobs d'un préréglage.

    @param key     Clé de PRESETS.
    @param fields  Champs communs ajoutés (name, author, base, mode, split...) ; ils priment sur ceux du préréglage,
                   mais pas sur ceux propres à chaque job (qualité, λ).
    @return Liste de FinetuneConfig validées, une par job.
    @throws ConfigError si le préréglage est inconnu, si un champ est invalide, ou si @c recuperation n'a pas d'init_from.
    """
    if key not in PRESETS:
        raise ConfigError(f"préréglage inconnu : {key!r}")
    p = PRESETS[key]
    if key == "recuperation" and not fields.get("init_from"):
        raise ConfigError("préréglage recuperation : init_from (checkpoint élagué) obligatoire")
    return [FinetuneConfig.from_dict({**p["fields"], **fields, **job}) for job in p["jobs"]]


def schedule_for(steps: int) -> dict:
    """! @brief Réglages non exposés dans l'interface, déduits du nombre de pas.

    @param steps  Nombre de pas de fine-tuning.
    @return Dictionnaire @c log_every, @c eval_every et @c save_every.
    """
    return {"log_every": min(100, max(10, steps // 30)),
            "eval_every": min(1000, max(1, steps // 4)),
            "save_every": min(1000, max(1, steps // 4))}


def resolve_path(p) -> Path:
    """! @brief Chemin absolu tel quel, sinon relatif à config.ROOT (lu à l'appel).

    @param p  Chemin absolu ou relatif au dépôt.
    @return Chemin absolu.
    """
    p = Path(p)
    return p if p.is_absolute() else project_config.ROOT / p
