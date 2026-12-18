"""! @brief Arbre des branches de l'onglet 5 : pré-entraîné, fine-tuné, élagués, variantes quantifiées (fonctions pures).

Aucun import de gradio, de torch ni d'Aidge : le module construit des noeuds (dictionnaires) à partir des modèles sources
(optim/sources.py) et des rapports (optim/results.py), puis rend un SVG, des jauges et une carte en HTML. Tout texte venu
de l'utilisateur (nom de run, de série) est échappé avec html.escape avant d'entrer dans le HTML. La couleur ne porte jamais
seule l'information : chaque type a aussi sa forme de pastille et une étiquette écrite (FP32, ÉLAGUÉ, INT8, INT4).
"""
from __future__ import annotations

import html
from pathlib import Path

from . import results, size
from .config import DEFAULT_BRAM_KIB, DEFAULT_DDR_BUDGET_MB, RECIPE_BITS, RECIPE_LABELS

## Types de noeud.
PRETRAINED, FINETUNE, PRUNED, QUANT = "pretrained", "finetune", "pruned", "quant"
## Style par type : (couleur de pastille, forme, étiquette écrite).
STYLES = {PRETRAINED: ("#6b7280", "pill", "PRÉ-ENTRAÎNÉ"), FINETUNE: ("#2563eb", "circle", "FP32"),
          PRUNED: ("#d97706", "square", "ÉLAGUÉ"), QUANT: ("#059669", "diamond", "QUANTIFIÉ")}
## Largeur et hauteur d'un noeud, écart entre colonnes et entre lignes, marge (pixels du SVG).
NODE_W, NODE_H, COL_GAP, ROW_GAP, MARGIN = 250, 58, 50, 14, 10
## Longueur maximale du libellé affiché dans un noeud.
LABEL_MAX = 30
## Tuile de calcul des tailles de l'arbre.
DEFAULT_TILE_SIDE = 64
## Message de l'arbre sans modèle.
EMPTY_TREE = "Aucun modèle à afficher : fine-tunez un modèle dans **1. Fine-tuner**, puis revenez ici."
## Texte d'une valeur absente.
ABSENT = "non mesuré"


def esc(value) -> str:
    """! @brief Texte échappé pour du HTML ou du SVG (guillemets compris).

    @param value  Texte quelconque.
    @return Texte sûr.
    """
    return html.escape(str(value), quote=True)


def format_bytes(n) -> str:
    """! @brief Taille lisible en Kio ou Mio, avec la virgule française ; « non mesuré » si absente.

    @param n  Octets ou None.
    @return Texte.
    """
    if n is None:
        return ABSENT
    n = float(n)
    text = f"{n / size.MIB:.1f} Mio" if n >= size.MIB else f"{n / size.KIB:.0f} Kio"
    return text.replace(".", ",")


def node_id(source_id: str, recipe: str | None = None) -> str:
    """! @brief Identifiant d'un noeud : le fichier d'un modèle, ou « fichier::recette » pour une variante quantifiée.

    @param source_id  Nom du checkpoint.
    @param recipe     Recette, ou None pour le modèle lui-même.
    @return Identifiant.
    """
    return source_id if recipe is None else f"{source_id}::{recipe}"


def split_node_id(nid: str) -> tuple:
    """! @brief Sépare un identifiant de noeud en (fichier, recette ou None).

    @param nid  Identifiant de node_id().
    @return Couple (fichier, recette).
    """
    head, sep, tail = str(nid).partition("::")
    return head, (tail if sep else None)


def _attr(obj, name, default=None):
    """! @brief Attribut ou clé d'un objet ou d'un dictionnaire.

    @param obj      Source (objet ou dictionnaire).
    @param name     Nom.
    @param default  Valeur par défaut.
    @return Valeur.
    """
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def sizes_for(base, in_ch, N, M, recipe, tile_side, bram_kib):
    """! @brief Poids et pic d'un modèle par la formule de budget (sans torch), None si l'architecture est inconnue.

    @param base       Base bmshj2018.
    @param in_ch      Canaux de l'image.
    @param N          Canaux cachés.
    @param M          Canaux du latent (None : 192).
    @param recipe     Recette.
    @param tile_side  Côté de la tuile.
    @param bram_kib   BRAM en Kio.
    @return Dictionnaire @c weights (octets), @c peak (octets), @c bram_ok, ou None. Une base inconnue (ancien
            Ballé 2017) est comptée comme le factorisé.
    """
    try:
        from . import budget
        base = base if base in budget.BASES else "factorized"
        L = budget.layers(int(in_ch), int(N), int(M or 192), base)
        rep = size.sizes_report(size.inventory_from_layers(L), recipe, base, int(in_ch), int(N), int(M or 192),
                                (int(in_ch), tile_side, tile_side), bram_kib=bram_kib)
    except Exception:
        return None
    return {"weights": rep["weights"]["total"], "peak": rep["peak_bytes"], "bram_ok": rep["bram"]["fits"]}


def _report_source_name(report) -> str:
    """! @brief Nom du checkpoint source d'un rapport (fichier seul), vide si absent.

    @param report  Rapport de results.read_reports().
    @return Nom de fichier.
    """
    try:
        return Path(str(report["config"]["source"]["checkpoint"])).name
    except (KeyError, TypeError):
        return ""


def _variant_node(src_node, report, recipe, variant, tile_side, bram_kib):
    """! @brief Noeud d'une variante quantifiée, avec les tailles du rapport quand il en porte.

    @param src_node   Noeud du modèle quantifié.
    @param report     Rapport.
    @param recipe     Recette.
    @param variant    Entrée de la variante.
    @param tile_side  Côté de tuile de repli.
    @param bram_kib   BRAM (Kio).
    @return Dictionnaire de noeud.
    """
    rd, mem = variant.get("rd") or {}, results.report_sizes(report, recipe)
    weights = (mem.get("weights") or {}).get("total")
    peak = mem.get("peak_bytes")
    calc = sizes_for(src_node["base"], src_node["in_ch"], src_node["N"], src_node["M"], recipe, tile_side, bram_kib) or {}
    weights = weights if weights is not None else calc.get("weights")
    peak = peak if peak is not None else calc.get("peak")
    bits = RECIPE_BITS.get(recipe)
    tag = {8: "INT8", 4: "INT4 simulé"}.get(bits, recipe)
    return {"id": node_id(src_node["id"], recipe), "parent": src_node["id"], "kind": QUANT, "recipe": recipe,
            "label": f"{tag} · {src_node['label']}", "tag": tag, "weights": weights, "peak": peak,
            "bram_ok": None if peak is None else peak <= bram_kib * size.KIB, "psnr": rd.get("psnr"), "bpp": rd.get("bpp"),
            "delta_psnr": rd.get("delta_psnr_db"), "delta_bpp": rd.get("delta_bpp_pct"), "status": variant.get("status"),
            "export": variant.get("export"), "report_id": report.get("id"), "base": src_node["base"],
            "in_ch": src_node["in_ch"], "N": src_node["N"], "M": src_node["M"]}


def build_nodes(sources, reports=(), tile_side=DEFAULT_TILE_SIDE, bram_kib=DEFAULT_BRAM_KIB) -> list:
    """! @brief Noeuds de l'arbre : pré-entraîné, fine-tunés, élagués, puis variantes quantifiées des rapports.

    Un fine-tuné dont le parent n'est pas un fichier (poids CompressAI) s'accroche à un noeud « pré-entraîné » commun à sa
    qualité. Un élagué s'accroche à son parent s'il est présent, sinon à la racine. Un ancien Ballé 2017 est un noeud de
    tête sans parent. Les variantes (recette autre que fp32, statut @c ok) viennent des rapports dont le checkpoint est
    un des modèles ; le rapport le plus récent d'une même variante l'emporte, et le PSNR et le débit d'un modèle sont ceux
    de sa variante fp32 quand un rapport en porte.
    @param sources    Modèles de optim/sources.list_sources() (objets ou dictionnaires).
    @param reports    Rapports de results.read_reports(), du plus ancien au plus récent.
    @param tile_side  Côté de la tuile des tailles (64 : tuile de référence).
    @param bram_kib   BRAM en Kio (badge BRAM).
    @return Liste de dictionnaires : @c id, @c parent, @c kind, @c label, @c tag, @c recipe, @c weights, @c peak,
            @c bram_ok, @c psnr, @c bpp, @c delta_psnr, @c delta_bpp, @c export, @c base, @c in_ch, @c N, @c M.
    """
    by_file: dict = {}
    for r in reports or ():
        for recipe, variant in (r.get("variants") or {}).items():
            by_file.setdefault(_report_source_name(r), {})[recipe] = (r, variant)
    nodes, roots = [], {}
    ids = {str(_attr(s, "id")) for s in sources}
    for s in sources:
        sid, kind = str(_attr(s, "id")), _attr(s, "kind")
        base, in_ch, N, M = _attr(s, "base", "factorized"), _attr(s, "in_ch", 3), _attr(s, "N", 128), _attr(s, "M")
        parent = None
        meta = _attr(s, "parent") or {}
        pruned = _attr(s, "pruned") or {}
        ref = Path(str(meta.get("ref") or pruned.get("from") or "")).name
        if kind == "legacy":
            parent = None
        elif ref in ids and ref != sid:
            parent = ref
        elif meta.get("kind") != "checkpoint":
            q = meta.get("quality", _attr(s, "quality", 0))
            parent = f"compressai:q{q}"
            roots.setdefault(parent, {"id": parent, "parent": None, "kind": PRETRAINED, "label": f"pré-entraîné CompressAI q{q}",
                                      "tag": STYLES[PRETRAINED][2], "recipe": None, "base": base, "in_ch": in_ch, "N": N, "M": M})
        calc = sizes_for(base, in_ch, N, M, "fp32", tile_side, bram_kib) or {}
        fp = by_file.get(sid, {}).get("fp32")
        rd = (fp[1].get("rd") if fp else None) or {}
        nodes.append({"id": sid, "parent": parent, "kind": PRUNED if kind == "pruned" else FINETUNE, "recipe": None,
                      "label": _attr(s, "label", sid), "tag": STYLES[PRUNED if kind == "pruned" else FINETUNE][2],
                      "weights": calc.get("weights"), "peak": calc.get("peak"), "bram_ok": calc.get("bram_ok"),
                      "psnr": rd.get("psnr"), "bpp": rd.get("bpp"), "delta_psnr": None, "delta_bpp": None, "export": None,
                      "base": base, "in_ch": in_ch, "N": N, "M": M})
    for root in roots.values():                                   # la racine prend l'architecture de son premier fine-tuné
        calc = sizes_for(root["base"], root["in_ch"], root["N"], root["M"], "fp32", tile_side, bram_kib) or {}
        root.update({"weights": calc.get("weights"), "peak": calc.get("peak"), "bram_ok": calc.get("bram_ok"), "psnr": None,
                     "bpp": None, "delta_psnr": None, "delta_bpp": None, "export": None})
    by_id = {n["id"]: n for n in nodes}
    for n in nodes:                                               # Δ face au parent : PSNR du modèle moins celui du parent
        p = by_id.get(n["parent"])
        if p is not None and n["psnr"] is not None and p["psnr"] is not None:
            n["delta_psnr"] = n["psnr"] - p["psnr"]
            if n["bpp"] is not None and p["bpp"]:
                n["delta_bpp"] = (n["bpp"] / p["bpp"] - 1) * 100
    out = list(roots.values()) + nodes
    for n in nodes:
        for recipe, (report, variant) in by_file.get(n["id"], {}).items():
            if recipe != "fp32" and variant.get("status") == "ok" and recipe in RECIPE_BITS:
                out.append(_variant_node(n, report, recipe, variant, tile_side, bram_kib))
    return out


def node_choices(nodes) -> list:
    """! @brief Choix du menu « branche sélectionnée » : couples (type et libellé, identifiant), dans l'ordre de l'arbre.

    @param nodes  Noeuds de build_nodes().
    @return Liste de couples.
    """
    return [(f"{'    ' * _depth(n, nodes)}{n['tag']} · {n['label']}", n["id"]) for n in _ordered(nodes)]


def _children(nodes) -> dict:
    """! @brief Enfants de chaque noeud, dans l'ordre de la liste.

    @param nodes  Noeuds.
    @return Dictionnaire identifiant du parent vers liste de noeuds.
    """
    ids = {n["id"] for n in nodes}
    kids: dict = {}
    for n in nodes:
        key = n["parent"] if n["parent"] in ids else None
        kids.setdefault(key, []).append(n)
    return kids


def _ordered(nodes) -> list:
    """! @brief Noeuds dans l'ordre d'un parcours en profondeur (racines d'abord), sans boucle possible.

    @param nodes  Noeuds.
    @return Liste ordonnée, tous les noeuds une fois.
    """
    kids, out, seen = _children(nodes), [], set()

    def walk(n):
        """! @brief Visite un noeud puis ses enfants.

        @param n  Noeud.
        """
        if n["id"] in seen:
            return
        seen.add(n["id"])
        out.append(n)
        for c in kids.get(n["id"], []):
            walk(c)

    for r in kids.get(None, []):
        walk(r)
    for n in nodes:                                               # filet : cycle de parents, rien ne disparaît
        walk(n)
    return out


def _depth(node, nodes) -> int:
    """! @brief Profondeur d'un noeud (0 pour une racine), bornée contre les cycles.

    @param node   Noeud.
    @param nodes  Noeuds.
    @return Entier.
    """
    by_id, depth, cur = {n["id"]: n for n in nodes}, 0, node
    while cur["parent"] in by_id and depth < 20:
        cur, depth = by_id[cur["parent"]], depth + 1
    return depth


def layout(nodes) -> dict:
    """! @brief Position (x, y) de chaque noeud : une colonne par profondeur, une ligne par feuille, parent centré.

    @param nodes  Noeuds.
    @return Dictionnaire identifiant vers (x, y), plus les clés @c width et @c height en dimensions du dessin.
    """
    kids, pos, row = _children(nodes), {}, [0]

    def place(n, depth, trail):
        """! @brief Place un noeud et ses enfants ; retourne l'ordonnée du noeud.

        @param n      Noeud.
        @param depth  Profondeur.
        @param trail  Identifiants déjà sur le chemin (anti-cycle).
        @return Ordonnée y.
        """
        if n["id"] in pos or n["id"] in trail:
            return pos.get(n["id"], (0, 0))[1]
        sub = [c for c in kids.get(n["id"], []) if c["id"] not in pos]
        ys = [place(c, depth + 1, trail | {n["id"]}) for c in sub]
        if ys:
            y = (min(ys) + max(ys)) / 2
        else:
            y = MARGIN + row[0] * (NODE_H + ROW_GAP)
            row[0] += 1
        pos[n["id"]] = (MARGIN + depth * (NODE_W + COL_GAP), y)
        return y

    for r in kids.get(None, []):
        place(r, 0, frozenset())
    for n in nodes:
        place(n, _depth(n, nodes), frozenset())
    width = MARGIN * 2 + (max((p[0] for p in pos.values()), default=0) // 1) + NODE_W
    height = MARGIN * 2 + max((p[1] for p in pos.values()), default=0) + NODE_H
    return {"pos": pos, "width": int(width), "height": int(height)}


def _marker(shape, color, x, y):
    """! @brief Pastille d'un type de noeud : cercle, carré, losange ou gélule (la forme double la couleur).

    @param shape  @c circle, @c square, @c diamond ou @c pill.
    @param color  Couleur de remplissage.
    @param x      Abscisse du centre.
    @param y      Ordonnée du centre.
    @return Élément SVG.
    """
    if shape == "circle":
        return f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>'
    if shape == "square":
        return f'<rect x="{x - 7}" y="{y - 7}" width="14" height="14" fill="{color}"/>'
    if shape == "diamond":
        return f'<polygon points="{x},{y - 9} {x + 9},{y} {x},{y + 9} {x - 9},{y}" fill="{color}"/>'
    return f'<rect x="{x - 9}" y="{y - 5}" width="18" height="10" rx="5" fill="{color}"/>'


def bram_badge(node) -> str:
    """! @brief Texte du badge BRAM d'un noeud : « BRAM oui », « BRAM non » ou « BRAM ? ».

    @param node  Noeud.
    @return Texte.
    """
    ok = node.get("bram_ok")
    return "BRAM ?" if ok is None else ("BRAM oui" if ok else "BRAM non")


def tree_svg(nodes, selected=None) -> str:
    """! @brief SVG de l'arbre, enveloppé dans un @c div HTML ; message si aucun noeud.

    Chaque noeud porte un titre (@c title) et un texte alternatif complets ; le noeud choisi a un contour épais.
    @param nodes     Noeuds de build_nodes().
    @param selected  Identifiant du noeud sélectionné, ou None.
    @return HTML.
    """
    if not nodes:
        return f'<div class="optim-tree-empty">{esc(EMPTY_TREE.replace("**", ""))}</div>'
    lay = layout(nodes)
    pos = lay["pos"]
    by_id = {n["id"]: n for n in nodes}
    parts = [f'<svg class="optim-tree" xmlns="http://www.w3.org/2000/svg" role="img" width="{lay["width"]}" '
             f'height="{lay["height"]}" viewBox="0 0 {lay["width"]} {lay["height"]}" '
             f'aria-label="Arbre des branches : {len(nodes)} noeuds">']
    for n in nodes:
        if n["parent"] in by_id and n["id"] in pos and n["parent"] in pos:
            (px, py), (cx, cy) = pos[n["parent"]], pos[n["id"]]
            x1, y1, x2, y2 = px + NODE_W, py + NODE_H / 2, cx, cy + NODE_H / 2
            mid = (x1 + x2) / 2
            parts.append(f'<path d="M{x1:g},{y1:g} C{mid:g},{y1:g} {mid:g},{y2:g} {x2:g},{y2:g}" fill="none" '
                         'stroke="#9ca3af" stroke-width="1.5"/>')
    for n in nodes:
        if n["id"] not in pos:
            continue
        x, y = pos[n["id"]]
        color, shape, tag = STYLES[n["kind"]]
        label = n["label"] if len(n["label"]) <= LABEL_MAX else n["label"][:LABEL_MAX - 1] + "…"
        chosen = n["id"] == selected
        stroke, sw = ("#111827", 3) if chosen else (color, 1.5)
        detail = f"poids {format_bytes(n.get('weights'))} · {bram_badge(n)}"
        title = f"{n['tag']} · {n['label']} · {detail}" + (" · sélectionné" if chosen else "")
        parts.append(
            f'<g class="optim-node" data-id="{esc(n["id"])}" data-kind="{esc(n["kind"])}"><title>{esc(title)}</title>'
            f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{NODE_H}" rx="8" fill="#ffffff" fill-opacity="0.92" '
            f'stroke="{stroke}" stroke-width="{sw}"/>{_marker(shape, color, x + 18, y + 18)}'
            f'<text x="{x + 34}" y="{y + 22}" font-size="11" font-weight="700" fill="{color}">{esc(n["tag"])}</text>'
            f'<text x="{x + 12}" y="{y + 40}" font-size="12" fill="#111827">{esc(label)}</text>'
            f'<text x="{x + 12}" y="{y + 54}" font-size="11" fill="#374151">{esc(detail)}</text></g>')
    parts.append("</svg>")
    legend = " ".join(f"{esc(STYLES[k][2])}" for k in (PRETRAINED, FINETUNE, PRUNED, QUANT))
    return (f'<div class="optim-tree-wrap" style="overflow-x:auto">{"".join(parts)}'
            f'<div class="optim-tree-legend" style="font-size:12px">Types : {legend}. '
            'Forme : gélule, cercle, carré, losange.</div></div>')


def gauge_html(label, needed, budget_bytes) -> str:
    """! @brief Jauge d'une mémoire face à son budget : barre, valeurs et verdict écrit ; valeurs absentes sans erreur.

    @param label         Nom de la jauge (« DDR », « BRAM »).
    @param needed        Octets nécessaires, ou None.
    @param budget_bytes  Budget en octets, ou None.
    @return HTML.
    """
    name = esc(label)
    if needed is None or not budget_bytes or budget_bytes <= 0:
        return f'<div class="optim-gauge"><b>{name}</b> : {ABSENT}</div>'
    ratio = needed / budget_bytes
    pct = round(ratio * 100)
    ok = ratio <= 1
    color = "#059669" if ok else "#dc2626"
    verdict = "tient" if ok else "dépasse"
    width = min(100, max(0, ratio * 100))
    return (f'<div class="optim-gauge"><b>{name}</b> : {esc(format_bytes(needed))} sur {esc(format_bytes(budget_bytes))} '
            f'({pct} %), {verdict}'
            f'<div role="img" aria-label="{name} {pct} %" style="background:#e5e7eb;height:10px;border-radius:5px">'
            f'<div style="width:{width:.0f}%;background:{color};height:10px;border-radius:5px"></div></div></div>')


def _signed(v, unit, digits) -> str:
    """! @brief Nombre signé avec virgule française et unité, « non mesuré » si absent.

    @param v       Valeur ou None.
    @param unit    Unité.
    @param digits  Décimales.
    @return Texte.
    """
    if v is None:
        return ABSENT
    return f"{v:+.{digits}f}".replace(".", ",") + f" {unit}"


def export_state(node) -> str:
    """! @brief État de l'export d'un noeud en clair (fonction pure).

    @param node  Noeud.
    @return Texte.
    """
    if node.get("kind") != QUANT:
        return "pas d'export pour ce modèle : quantifiez-le d'abord" if node.get("kind") != PRETRAINED else "sans objet"
    return results.export_text(node.get("export"))


def branch_card(node, ddr_mb=DEFAULT_DDR_BUDGET_MB, bram_kib=DEFAULT_BRAM_KIB) -> str:
    """! @brief Carte d'une branche : débit, PSNR, écart face au parent, jauges DDR et BRAM, état de l'export.

    @param node     Noeud de build_nodes(), ou None.
    @param ddr_mb   Budget DDR (Mo).
    @param bram_kib BRAM (Kio).
    @return HTML ; un message si aucun noeud.
    """
    if not node:
        return '<div class="optim-card">Choisissez une branche dans le menu pour voir ses mesures.</div>'
    bpp, psnr = node.get("bpp"), node.get("psnr")
    weights, peak = node.get("weights"), node.get("peak")
    ddr_need = None if weights is None or peak is None else weights + peak
    rows = [("Débit", ABSENT if bpp is None else f"{bpp:.3f} bpp".replace(".", ",")),
            ("PSNR", ABSENT if psnr is None else f"{psnr:.2f} dB".replace(".", ",")),
            ("Écart de PSNR face au parent", _signed(node.get("delta_psnr"), "dB", 3)),
            ("Écart de débit face au parent", _signed(node.get("delta_bpp"), "%", 2)),
            ("Poids", format_bytes(weights)), ("Export", export_state(node))]
    body = "".join(f"<tr><td>{esc(k)}</td><td><b>{esc(v)}</b></td></tr>" for k, v in rows)
    return (f'<div class="optim-card"><div><b>{esc(node["tag"])}</b> · {esc(node["label"])}</div>'
            f'<table>{body}</table>'
            f'{gauge_html("DDR (poids + pic)", ddr_need, ddr_mb * size.MIB)}'
            f'{gauge_html("BRAM (pic des activations)", peak, bram_kib * size.KIB)}</div>')


def chart_rows(nodes) -> list:
    """! @brief Points du graphique PSNR selon la taille des poids : un par noeud qui a les deux mesures.

    @param nodes  Noeuds de build_nodes().
    @return Liste de dictionnaires @c recette, @c poids (Kio), @c PSNR (dB), @c modèle ; vide sans mesure.
    """
    out = []
    for n in nodes:
        if n.get("psnr") is None or n.get("weights") is None:
            continue
        recipe = RECIPE_LABELS.get(n.get("recipe"), n.get("recipe")) if n.get("recipe") else (
            "fp32 élagué" if n["kind"] == PRUNED else "fp32")
        out.append({"recette": "mixte INT8" if recipe == "mixte" else recipe, "poids (Kio)": round(n["weights"] / size.KIB, 1),
                    "PSNR (dB)": round(float(n["psnr"]), 3), "modèle": n["label"]})
    return out
