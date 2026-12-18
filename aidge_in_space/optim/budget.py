"""! @brief Budget mémoire analytique de l'encodeur embarqué, depuis l'architecture seule (sans torch ni Aidge).

Exécution couche par couche : le pic d'activations est celui de la couche la plus lourde. Une convolution garde son
entrée et sa sortie ; une GDN gelée garde TROIS tampons FP32 vivants (x, x², norme). Les activations restent en FP32
autour de la GDN, même dans les recettes entières (mixte INT8, mixte INT4) : le pic est donc le même pour toutes les
recettes. Mesuré par Aidge en tuile 64 : N128 1 536 Kio, N64 768 Kio.

CORRECTION : la première version annonçait 1 024 et 512 Kio en FP32, et 256 et 128 Kio en INT8. C'était faux : elle
ne comptait que deux tampons pour la GDN et supposait des activations en octets. Les tailles de poids, elles, étaient
exactes. Contrat : docs/conception_finetuning.md (§ 11.1).
"""
from ..training.config import ConfigError
from .config import DEFAULT_BRAM_KIB, DEFAULT_DDR_BUDGET_MB

## Côtés de tuile comparés, en pixels.
TILES = (64, 128, 256)
## Taille de l'image entière de référence (largeur, hauteur) : une prise lunaire PCAM.
FULL_IMAGE = (2352, 1728)
## Bases possibles.
BASES = ("factorized", "hyperprior")
## Variantes de référence du § 11.1 : (base, in_ch, N).
REFERENCE_VARIANTS = (("factorized", 1, 128), ("factorized", 1, 96), ("factorized", 1, 64), ("hyperprior", 1, 128))
## Octets par Kio et par Mio.
KIB, MIB = 1024, 1024 * 1024
## Tampons FP32 vivants en même temps pendant une GDN : x, x² et la norme.
GDN_BUFFERS = 3


def check_budgets(ddr_budget_mb, bram_kib):
    """! @brief Valide les deux budgets.

    @param ddr_budget_mb  Budget DDR en Mo, strictement positif.
    @param bram_kib       BRAM en Kio, strictement positive.
    @return Le couple (ddr_budget_mb, bram_kib) en flottants.
    @throws ConfigError si une valeur n'est pas un nombre strictement positif.
    """
    out = []
    for name, v in (("ddr_budget_mb", ddr_budget_mb), ("bram_kib", bram_kib)):
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and 0 < v < float("inf")
        if not ok:
            raise ConfigError(f"{name} : nombre strictement positif attendu (reçu {v!r})")
        out.append(float(v))
    return tuple(out)


def layers(in_ch, N, M, base):
    """! @brief Couches de la partie embarquée : (nom, cin, cout, noyau, pas), noyau 0 = GDN, négatif = conv transposée.

    @param in_ch  Canaux de l'image.
    @param N      Largeur des couches.
    @param M      Canaux du latent.
    @param base   `factorized` ou `hyperprior` (ajoute h_a et h_s).
    @return Liste de tuples.
    @throws ConfigError si @p base est inconnue ou une taille non positive.
    """
    if base not in BASES:
        raise ConfigError(f"base : {' ou '.join(BASES)} attendu (reçu {base!r})")
    for name, v in (("in_ch", in_ch), ("N", N), ("M", M)):
        if not isinstance(v, int) or v <= 0:
            raise ConfigError(f"{name} : entier strictement positif attendu (reçu {v!r})")
    L = [("conv1", in_ch, N, 5, 2), ("gdn1", N, N, 0, 1), ("conv2", N, N, 5, 2), ("gdn2", N, N, 0, 1),
         ("conv3", N, N, 5, 2), ("gdn3", N, N, 0, 1), ("conv4", N, M, 5, 2)]
    if base == "hyperprior":
        L += [("h_a1", M, N, 3, 1), ("h_a2", N, N, 5, 2), ("h_a3", N, N, 5, 2),
              ("h_s1", N, N, -5, 2), ("h_s2", N, N, -5, 2), ("h_s3", N, M, 3, 1)]
    return L


def weight_counts(L):
    """! @brief Nombre de poids : (total, poids des conv seuls).

    @param L  Résultat de layers().
    @return Couple d'entiers ; le reste (biais, GDN) reste en FP32 dans la recette mixte.
    """
    total = conv = 0
    for _n, ci, co, k, _s in L:
        if k == 0:
            total += co * co + co
        else:
            w = ci * co * k * k
            conv += w
            total += w + co
    return total, conv


def weights_int4(L, first_conv_bits=8):
    """! @brief Octets des poids de la recette mixte INT4 : convolutions rangées 2 par octet, biais INT32, GDN FP32.

    @param L                Résultat de layers().
    @param first_conv_bits  Bits de la première convolution (8 dans la recette ; 4 pour compter comme le spike : 897 Kio).
    @return Nombre d'octets.
    """
    total, conv = weight_counts(L)
    first = next(ci * co * k * k for _n, ci, co, k, _s in L if k > 0)
    rest = conv - first
    first_bytes = first if first_conv_bits == 8 else -(-first // 2)
    return first_bytes + -(-rest // 2) + (total - conv) * 4


def peak_activations(L, h, w):
    """! @brief Pic d'activations (en valeurs) d'une image h×w : couche la plus lourde.

    Convolution : entrée + sortie ; GDN : GDN_BUFFERS tampons de la taille de sa sortie.

    @param L  Résultat de layers().
    @param h  Hauteur.
    @param w  Largeur.
    @return Nombre de valeurs.
    """
    worst = 0
    for _n, ci, co, k, s in L:
        ins = ci * h * w
        h, w = (h * s, w * s) if k < 0 else (-(-h // s), -(-w // s))
        worst = max(worst, GDN_BUFFERS * co * h * w if k == 0 else ins + co * h * w)
    return worst


def variant_budget(base, in_ch, N, M=192, ddr_budget_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Budget mémoire d'une variante, avec les drapeaux de dépassement.

    Tailles en octets. Le pic d'activations (@c fp32) est le même pour toutes les recettes (activations FP32, voir le
    module). La « DDR » dépasse si poids + pic > budget ; la « BRAM » si le pic > budget (les poids vivent en DDR).
    @param base           `factorized` ou `hyperprior`.
    @param in_ch          Canaux de l'image.
    @param N              Largeur.
    @param M              Canaux du latent.
    @param ddr_budget_mb  Budget DDR (Mo).
    @param bram_kib       BRAM (Kio).
    @return Dictionnaire : @c weights_fp32, @c weights_int8, @c weights_int4, @c rows (liste, une par taille : @c name,
            @c fp32 (pic en octets), @c int8 (alias de @c fp32, nom conservé), @c ddr_fp32, @c ddr_int8, @c ddr_int4,
            @c bram, @c bram_int8 (alias de @c bram) ; les drapeaux sont vrais si cela dépasse).
    @throws ConfigError si un argument est invalide.
    """
    ddr, bram = check_budgets(ddr_budget_mb, bram_kib)
    L = layers(in_ch, N, M, base)
    total, conv = weight_counts(L)
    w32, w8, w4 = total * 4, conv + (total - conv) * 4, weights_int4(L)
    rows = []
    sizes = [(f"tuile {t}", t, t) for t in TILES] + [(f"image {FULL_IMAGE[0]}×{FULL_IMAGE[1]}", FULL_IMAGE[1], FULL_IMAGE[0])]
    for name, h, w in sizes:
        n = peak_activations(L, h, w)
        peak = n * 4
        over = peak > bram * KIB
        rows.append({"name": name, "fp32": peak, "int8": peak, "ddr_fp32": w32 + peak > ddr * MIB,
                     "ddr_int8": w8 + peak > ddr * MIB, "ddr_int4": w4 + peak > ddr * MIB, "bram": over, "bram_int8": over})
    return {"base": base, "in_ch": in_ch, "N": N, "M": M, "weights_fp32": w32, "weights_int8": w8, "weights_int4": w4,
            "rows": rows}


def _size(n):
    """! @brief Taille en octets lisible (Kio ou Mio, virgule française)."""
    text = f"{n / MIB:.1f} Mio" if n >= MIB else f"{n / KIB:.0f} Kio"
    return text.replace(".", ",")


def _fits(over):
    """! @brief « Tient » ou « Ne tient pas » selon le drapeau de dépassement."""
    return "Ne tient pas" if over else "Tient"


def budget_table(budgets):
    """! @brief Lignes du tableau (liste de listes) pour une liste de budgets de variantes.

    @param budgets  Résultats de variant_budget().
    @return Lignes : modèle, poids FP32, poids INT8, taille traitée, pic FP32, pic INT8, DDR, BRAM.
    """
    out = []
    for b in budgets:
        label = f"{'hyperprior' if b['base'] == 'hyperprior' else 'factorisé'} {'gris' if b['in_ch'] == 1 else 'RGB'} N{b['N']}"
        for r in b["rows"]:
            out.append([label, _size(b["weights_fp32"]), _size(b["weights_int8"]), r["name"], _size(r["fp32"]),
                        _size(r["int8"]), _fits(r["ddr_fp32"]), _fits(r["bram_int8"])])
    return out


def budget_verdict(budgets, ddr_budget_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Verdict en clair pour des étudiants : ce qui tient, ce qui ne tient pas.

    @param budgets        Résultats de variant_budget().
    @param ddr_budget_mb  Budget DDR (Mo), pour le texte.
    @param bram_kib       BRAM (Kio), pour le texte.
    @return Texte Markdown.
    """
    if not budgets:
        return "Cochez un modèle à l'étape 1 pour voir son budget mémoire."
    lines = []
    for b in budgets:
        tiles = [r for r in b["rows"] if r["name"].startswith("tuile")]
        full = b["rows"][-1]
        label = f"N{b['N']} {'hyperprior' if b['base'] == 'hyperprior' else 'factorisé'}"
        small = [r for r in tiles if not r["bram_int8"]]
        bram = (f"une {small[-1]['name']} tient dans la BRAM" if small
                else "même la plus petite tuile ne tient pas dans la BRAM")
        if not full["ddr_fp32"]:
            ddr = "l'image entière tient dans la DDR"
        elif full["ddr_int8"]:
            ddr = "l'image entière ne tient pas dans la DDR, même en entiers : le découpage en tuiles est obligatoire"
        else:
            ddr = ("l'image entière ne tient pas dans la DDR en flottants et tient de justesse en entiers : "
                   "le découpage en tuiles reste le plus sûr")
        lines.append(f"- **{label}** : {bram} ; {ddr}.")
    return (f"Budgets : DDR {ddr_budget_mb:g} Mo, BRAM {bram_kib:g} Kio.\n\n" + "\n".join(lines))


## En-têtes du tableau de budget.
TABLE_HEADERS = ["Modèle", "Poids FP32", "Poids INT8 (conv)", "Taille traitée", "Pic FP32", "Pic mixte", "DDR", "BRAM"]


def budget_for_sources(checkpoints, sources, ddr_budget_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Budget des checkpoints cochés puis des variantes de référence du § 11.1 (fonction pure).

    @param checkpoints    Chemins cochés (valeurs de list_sources()).
    @param sources        Résultat de list_sources() ; lit @c base (défaut factorized) et @c M (défaut 192).
    @param ddr_budget_mb  Budget DDR (Mo).
    @param bram_kib       BRAM (Kio).
    @return Couple (lignes du tableau, verdict Markdown).
    @throws ConfigError si un budget est invalide.
    """
    check_budgets(ddr_budget_mb, bram_kib)
    known = {s["checkpoint"]: s for s in sources or []}
    budgets, seen = [], set()
    for c in checkpoints or []:
        s = known.get(c)
        if s is None:
            continue
        key = (s.get("base", "factorized"), s["in_ch"], s["N"], s.get("M", 192))
        if key not in seen:
            seen.add(key)
            budgets.append(variant_budget(*key, ddr_budget_mb=ddr_budget_mb, bram_kib=bram_kib))
    chosen = list(budgets)
    for base, in_ch, N in REFERENCE_VARIANTS:
        if (base, in_ch, N, 192) not in seen:
            budgets.append(variant_budget(base, in_ch, N, 192, ddr_budget_mb, bram_kib))
    verdict = budget_verdict(chosen, ddr_budget_mb, bram_kib)
    return budget_table(budgets), verdict
