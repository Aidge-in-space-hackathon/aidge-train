"""! @brief Ballé et al. 2018 : poids pré-entraînés de CompressAI (licence BSD 3-Clause Clear) et modèles fine-tunés.

Les poids (entraînés en RGB pour la MSE, 8 niveaux de qualité) sont téléchargés au premier usage
dans outputs/weights. Les architectures sont réimplémentées dans aidge_in_space.nn.

Les checkpoints de la plateforme de fine-tuning (outputs/checkpoints/bmshj2018-*_ft*.pt) qui portent la clé
@c roundtrip (checkpoint final dont le contrôle de bout en bout a réussi) sont regroupés en séries : une par (base, canaux, N, M, nom du run), un niveau par λ, du plus bas au plus haut débit.
Une série grise n'est proposée qu'en mode gris (pas de réplication sur 3 canaux).
"""
import torch

from .. import config
from ..coding import HyperpriorCoding
from ..config import WEIGHTS_DIR
from ..nn import FactorizedPrior2018, ScaleHyperprior2018, load_compatible
from ..training import config as ft_config
from ..training.adapt import CODINGS, build_model, checkpoint_arch
from .balle2017 import slug
from .base import LearnedCodec, Level

## Racine des poids pré-entraînés de CompressAI.
ROOT_URL = "https://compressai.s3.amazonaws.com/models/v1"
## Fichier de poids par codec et par qualité (le suffixe est le début du SHA-256, vérifié au téléchargement).
URLS = {
    "bmshj2018-factorized": {
        1: "bmshj2018-factorized-prior-1-446d5c7f.pth.tar",
        2: "bmshj2018-factorized-prior-2-87279a02.pth.tar",
        3: "bmshj2018-factorized-prior-3-5c6f152b.pth.tar",
        4: "bmshj2018-factorized-prior-4-1ed4405a.pth.tar",
        5: "bmshj2018-factorized-prior-5-866ba797.pth.tar",
        6: "bmshj2018-factorized-prior-6-9b02ea3a.pth.tar",
        7: "bmshj2018-factorized-prior-7-6dfd6734.pth.tar",
        8: "bmshj2018-factorized-prior-8-5232faa3.pth.tar",
    },
    "bmshj2018-hyperprior": {
        1: "bmshj2018-hyperprior-1-7eb97409.pth.tar",
        2: "bmshj2018-hyperprior-2-93677231.pth.tar",
        3: "bmshj2018-hyperprior-3-6d87be32.pth.tar",
        4: "bmshj2018-hyperprior-4-de1b779c.pth.tar",
        5: "bmshj2018-hyperprior-5-f8b614e1.pth.tar",
        6: "bmshj2018-hyperprior-6-1ab9c41e.pth.tar",
        7: "bmshj2018-hyperprior-7-3804dcbd.pth.tar",
        8: "bmshj2018-hyperprior-8-a583f0cf.pth.tar",
    },
}


## Motif des checkpoints de fine-tuning (docs/conception_finetuning.md, § 7).
FT_PATTERN = "bmshj2018-*_ft*.pt"
## Nom affiché de chaque base.
BASE_LABELS = {"factorized": "factorisé", "hyperprior": "hyperprior"}
## Cache de checkpoint_entry() : chemin -> ((mtime_ns, taille), résultat), pour ne pas relire les fichiers
## (états d'Adam compris) à chaque découverte des codecs.
_ENTRY_CACHE = {}


def channels(quality):
    """! @brief Canaux (N, M) des modèles pré-entraînés : plus de canaux pour les hauts débits.

    @param quality  Qualité CompressAI, de 1 à 8.
    @return Couple (N, M).
    """
    return ft_config.channels(quality)


def pretrained_state_dict(key, quality):
    """! @brief Poids CompressAI d'un modèle, téléchargés une fois dans WEIGHTS_DIR (empreinte vérifiée).

    @param key      Clé de URLS (@c "bmshj2018-factorized" ou @c "bmshj2018-hyperprior").
    @param quality  Qualité, de 1 à 8.
    @return Dictionnaire de poids (noms de clés de CompressAI).
    @throws Exception si le téléchargement échoue ou si l'empreinte ne correspond pas.
    """
    url = f"{ROOT_URL}/{URLS[key][quality]}"
    return torch.hub.load_state_dict_from_url(url, model_dir=str(WEIGHTS_DIR), map_location="cpu",
                                              check_hash=True, progress=False)


class Pretrained2018(LearnedCodec):
    """! @brief Base des modèles 2018 pré-entraînés : 8 niveaux de qualité, poids téléchargés à la demande."""

    ## Modèles RGB ; en mode gris, l'image est répliquée sur 3 canaux.
    modes = ("rgb", "gris")
    ## Classe d'architecture de aidge_in_space.nn, construite avec channels(qualité).
    arch = None

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels

        La valeur de chaque niveau est la qualité CompressAI (1 à 8).
        """
        return [Level(q, f"qualité {q}") for q in range(1, 9)]

    def make_model(self, level):
        """! @copydoc aidge_in_space.codecs.base.LearnedCodec.make_model"""
        return self.arch(*channels(level.value))

    def load_weights(self, model, level):
        """! @brief Télécharge (une fois, empreinte vérifiée) puis charge les poids CompressAI.

        @param model  Modèle renvoyé par make_model(level).
        @param level  Level du codec.
        @throws Exception si le téléchargement échoue ou si le checkpoint est incompatible.
        """
        load_compatible(model, pretrained_state_dict(self.key, level.value))

    def architecture(self, level):
        """! @copydoc aidge_in_space.codecs.base.LearnedCodec.architecture"""
        N, M = channels(level.value)
        return f"N={N}, M={M}"


class Factorized2018(Pretrained2018):
    """! @brief bmshj2018-factorized pré-entraîné."""

    ## Identifiant (clé de URLS), nom affiché et architecture.
    key, label, arch = "bmshj2018-factorized", "Ballé 2018 factorisé (pré-entraîné)", FactorizedPrior2018
    ## Description affichée.
    description = ("Même principe que 2017 (GDN + prior factorisé) avec 4 conv 5x5 de pas 2. "
                   "Poids CompressAI, RGB, optimisés pour la MSE.")


class Hyperprior2018(Pretrained2018):
    """! @brief bmshj2018-hyperprior pré-entraîné."""

    ## Identifiant (clé de URLS), nom affiché et architecture.
    key, label, arch = "bmshj2018-hyperprior", "Ballé 2018 hyperprior (pré-entraîné)", ScaleHyperprior2018
    ## Description affichée.
    description = ("Ajoute un hyper-latent z qui prédit l'échelle de chaque latent : meilleur débit, "
                   "mais h_a et h_s s'exécutent aussi à bord. Poids CompressAI, RGB, MSE.")
    ## Codage en deux flux : hyper-latent z puis latents y.
    coding = HyperpriorCoding()


class FineTuned2018(LearnedCodec):
    """! @brief Série de modèles fine-tunés par la plateforme : même base, canaux, N, M et nom de run ; un niveau par λ."""

    def __init__(self, base, in_ch, N, M, series, entries):
        """! @brief Crée le codec d'une série.

        @param base     @c "factorized" ou @c "hyperprior".
        @param in_ch    Canaux de l'image (1 = gris, 3 = RGB).
        @param N        Canaux des couches cachées.
        @param M        Canaux du latent.
        @param series   Nom du run.
        @param entries  Checkpoints, dictionnaires avec les clés @c path, @c lmbda, @c quality, @c step,
                        @c steps, @c job_id, @c author.
        """
        super().__init__()
        ## Architecture commune : base, canaux de l'image, des couches cachées et du latent.
        self.base, self.in_ch, self.N, self.M = base, in_ch, N, M
        ## Nom du run de la série.
        self.series = series
        ## Checkpoints triés par λ croissant (donc par débit croissant), puis par numéro de job.
        self.entries = sorted(entries, key=lambda e: (e["lmbda"], -1 if e.get("job_id") is None else e["job_id"]))
        ## Codage entropique de la base.
        self.coding = CODINGS[base]()
        color = "gris" if in_ch == 1 else "RGB"
        ## Identifiant, par exemple @c bmshj2018-factorized-ft-c1-n128-m192-lune.
        self.key = f"bmshj2018-{base}-ft-c{in_ch}-n{N}-m{M}-{slug(series)}"
        ## Nom affiché.
        self.label = f"Ballé 2018 {BASE_LABELS[base]} fine-tuné · {color} · N={N}, M={M} · {series}"
        authors = sorted({e["author"] for e in self.entries if e.get("author")})
        ## Description affichée, avec le nombre de checkpoints.
        self.description = (f"Run « {series} » ({', '.join(authors) or 'auteur inconnu'}), fine-tuné depuis les "
                            f"poids CompressAI : {len(self.entries)} checkpoint(s).")
        ## Une série grise n'est proposée qu'en mode gris ; une série RGB accepte les deux.
        self.modes = ("gris",) if in_ch == 1 else ("rgb", "gris")

    def levels(self, mode):
        """! @copydoc aidge_in_space.codecs.base.Codec.levels

        La valeur de chaque niveau est le chemin de son checkpoint.
        """
        return [Level(str(e["path"]), f"λ={e['lmbda']:g} · q{e['quality']} ({e['step']:,} pas)".replace(",", " ")
                      + ("" if e.get("job_id") is None else f" · job {e['job_id']}")
                      + ("" if e["step"] >= e["steps"] else " · en cours"))
                for e in self.entries]

    def make_model(self, level):
        """! @copydoc aidge_in_space.codecs.base.LearnedCodec.make_model"""
        return build_model(self.base, self.N, self.M, self.in_ch)

    def load_weights(self, model, level):
        """! @copydoc aidge_in_space.codecs.base.LearnedCodec.load_weights"""
        ck = torch.load(level.value, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])

    def architecture(self, level):
        """! @copydoc aidge_in_space.codecs.base.LearnedCodec.architecture"""
        return f"N={self.N}, M={self.M}"


def is_verified(ck):
    """! @brief Vrai si le checkpoint porte un contrôle de bout en bout réussi (clé @c roundtrip, @c ok vrai).

    Seul le checkpoint final d'un fine-tuning la porte : un checkpoint périodique, ou celui d'un job sorti
    en échec (code 1), ne l'a pas.
    @param ck  Checkpoint (dictionnaire de torch.load).
    @return Booléen.
    """
    rt = ck.get("roundtrip") if isinstance(ck, dict) else None
    return isinstance(rt, dict) and rt.get("ok") is True


def checkpoint_entry(path):
    """! @brief Métadonnées d'un checkpoint de fine-tuning vérifié, mises en cache par (mtime, taille).

    Le fichier est lu en @c mmap (rien n'est copié en mémoire hors des clés lues) ; seules quelques valeurs
    sont gardées.
    @param path  Fichier du checkpoint.
    @return Couple (clé de série (base, in_ch, N, M, nom du run), entrée de FineTuned2018), ou None si le
            checkpoint n'est pas vérifié (pas de clé @c roundtrip).
    @throws Exception si le fichier est illisible ou n'est pas un checkpoint de fine-tuning.
    """
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _ENTRY_CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    try:
        result = None
        if is_verified(ck):
            base, in_ch, N, M = checkpoint_arch(ck)
            cfg, run = ck["cfg"], ck.get("run") or {}
            entry = {"path": path, "lmbda": float(cfg["lmbda"]), "quality": int(cfg.get("quality", 0)),
                     "step": int(ck.get("step", 0)), "steps": int(cfg.get("steps", 0)),
                     "job_id": run.get("job_id"), "author": str(run.get("author") or "")}
            result = ((base, in_ch, N, M, str(run.get("name") or "") or "run"), entry)
    finally:
        del ck                  # libère le mmap (sous Windows, un fichier projeté bloque os.replace)
    _ENTRY_CACHE[path] = (stamp, result)
    return result


def finetuned_codecs(ckpt_dir=None):
    """! @brief Une série par (base, canaux, N, M, nom du run) parmi les checkpoints de fine-tuning vérifiés.

    Seuls les checkpoints qui portent la clé @c roundtrip (checkpoint final, contrôle de bout en bout réussi)
    sont retenus : un checkpoint périodique ou celui d'un job en échec n'entre ni dans le banc ni dans la
    preuve. Les fichiers illisibles sont signalés et ignorés. Une clé de série déjà prise reçoit un suffixe
    @c -2, @c -3...
    @param ckpt_dir  Dossier des checkpoints ; None : config.CKPT_DIR (lu à l'appel).
    @return Liste de FineTuned2018.
    """
    ckpt_dir = config.CKPT_DIR if ckpt_dir is None else ckpt_dir
    groups = {}
    for path in sorted(ckpt_dir.glob(FT_PATTERN)):
        try:
            hit = checkpoint_entry(path)
        except Exception as e:
            print(f"Checkpoint ignoré ({path.name}) : {e}")
            continue
        if hit is None:
            continue
        (base, in_ch, N, M, name), entry = hit
        groups.setdefault((base, in_ch, N, M, slug(name)), {"series": name, "entries": []})["entries"].append(entry)
    found, used = [], set()
    for (base, in_ch, N, M, _), g in groups.items():
        c = FineTuned2018(base, in_ch, N, M, g["series"], g["entries"])
        key, k = c.key, 2
        while c.key in used:
            c.key, k = f"{key}-{k}", k + 1
        used.add(c.key)
        found.append(c)
    return found


def codecs():
    """! @brief Les deux modèles 2018 pré-entraînés, puis les séries fine-tunées."""
    return [Factorized2018(), Hyperprior2018()] + finetuned_codecs()
