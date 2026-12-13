"""! @brief Budget mémoire analytique de l'encodeur embarqué, depuis l'architecture seule (sans torch ni Aidge).

Même méthode que `scripts/spike_finetune/memoire.py` : exécution couche par couche, pic d'activations = entrée + sortie
de la couche la plus lourde, en FP32 puis en INT8. Contrat : docs/conception_finetuning.md (§ 11.1).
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


def peak_activations(L, h, w):
    """! @brief Pic d'activations (en valeurs) d'une image h×w : entrée + sortie de la couche la plus lourde.

    @param L  Résultat de layers().
    @param h  Hauteur.
    @param w  Largeur.
    @return Nombre de valeurs.
    """
    worst = 0
    for _n, ci, co, k, s in L:
        ins = ci * h * w
        h, w = (h * s, w * s) if k < 0 else (-(-h // s), -(-w // s))
        worst = max(worst, ins + co * h * w)
    return worst


def variant_budget(base, in_ch, N, M=192, ddr_budget_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB):
    """! @brief Budget mémoire d'une variante, avec les drapeaux de dépassement.

    Tailles en octets. Une mémoire « DDR » dépasse si poids + pic d'activations FP32 > budget ; la « BRAM » est dépassée
    si le pic d'activations INT8 > budget (les poids vivent en DDR).
    @param base           `factorized` ou `hyperprior`.
    @param in_ch          Canaux de l'image.
    @param N              Largeur.
    @param M              Canaux du latent.
    @param ddr_budget_mb  Budget DDR (Mo).
    @param bram_kib       BRAM (Kio).
    @return Dictionnaire : @c weights_fp32, @c weights_int8, @c rows (liste, une par taille : @c name, @c fp32, @c int8,
            @c ddr_fp32, @c ddr_int8, @c bram_int8 ; les trois derniers vrais si cela dépasse).
    @throws ConfigError si un argument est invalide.
    """
    ddr, bram = check_budgets(ddr_budget_mb, bram_kib)
    L = layers(in_ch, N, M, base)
    total, conv = weight_counts(L)
    w32, w8 = total * 4, conv + (total - conv) * 4
    rows = []
    sizes = [(f"tuile {t}", t, t) for t in TILES] + [(f"image {FULL_IMAGE[0]}×{FULL_IMAGE[1]}", FULL_IMAGE[1], FULL_IMAGE[0])]
    for name, h, w in sizes:
        n = peak_activations(L, h, w)
        rows.append({"name": name, "fp32": n * 4, "int8": n, "ddr_fp32": w32 + n * 4 > ddr * MIB,
                     "ddr_int8": w8 + n > ddr * MIB, "bram_int8": n > bram * KIB})
    return {"base": base, "in_ch": in_ch, "N": N, "M": M, "weights_fp32": w32, "weights_int8": w8, "rows": rows}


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
        bram = (f"en entiers, une {small[-1]['name']} tient dans la BRAM" if small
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
TABLE_HEADERS = ["Modèle", "Poids FP32", "Poids INT8 (conv)", "Taille traitée", "Pic FP32", "Pic INT8", "DDR", "BRAM (INT8)"]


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
