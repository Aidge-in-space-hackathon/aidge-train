"""! @brief Tests des fonctions pures de l'onglet 5 : arbre SVG, libellés, jauges, graphique, menu, message du bouton Lancer."""
import json
import re
from pathlib import Path

import pytest

from aidge_in_space import config, ui_optim
from aidge_in_space.jobs import JobStore
from aidge_in_space.optim import tree


def source(sid="m_ft74.pt", label="ft74 · factorisé RGB N128 · λ 0,0067", kind="finetune", N=128, parent=None, pruned=None,
           group="lune · factorisé RGB N128", run="lune <b>"):
    """! @brief Source de test au format de ui_optim.list_sources()."""
    return {"id": sid, "label": label, "group": group, "checkpoint": f"outputs/checkpoints/{sid}", "codec": "", "in_ch": 3,
            "N": N, "M": 192, "base": "factorized", "lmbda": 0.0067, "kind": kind, "quality": 1, "run": run,
            "parent": parent or {"kind": "compressai", "ref": "w.pth.tar", "quality": 1}, "pruned": pruned}


def report(job="7", sid="m_ft74.pt", recipes=("fp32", "mixte", "mixte4"), name="série <i>x</i>"):
    """! @brief Rapport minimal avec lignée, bits, tailles et variantes mesurées."""
    variants = {}
    for i, r in enumerate(recipes):
        variants[r] = {"status": "ok", "rd": {"bpp": 1.0 + 0.01 * i, "psnr": 30.0 - 0.1 * i, "delta_bpp_pct": 0.5 * i,
                                              "delta_psnr_db": -0.1 * i}, "export": {"status": "verifie"}}
    return {"id": job, "name": name, "config": {"source": {"checkpoint": f"outputs/checkpoints/{sid}"}},
            "source": {"N": 128, "lmbda": 0.0067, "in_ch": 3}, "tile": [3, 64, 64], "variants": variants,
            "lineage": [], "bits": {"fp32": 32, "mixte": 8, "mixte4": 4}, "sizes": {}}


def test_arbre_racine_fine_tune_elague_et_quantifies():
    """! @brief Racine pré-entraînée, fine-tuné sous elle, élagué sous le fine-tuné, variantes sous leur modèle."""
    ft = source()
    pr = source("m_pr74-N128.pt", "pr74 · factorisé RGB N64 · λ 0,0067", "pruned", 64,
                {"kind": "checkpoint", "ref": "m_ft74.pt", "quality": 1}, {"N": 64, "M": 192, "from": "m_ft74.pt"})
    nodes = tree.build_nodes([ft, pr], [report()])
    kinds = {n["id"]: n["kind"] for n in nodes}
    assert kinds["compressai:q1"] == "pretrained" and kinds["m_ft74.pt"] == "finetune"
    assert kinds["m_pr74-N128.pt"] == "pruned" and kinds["m_ft74.pt::mixte"] == "quant" and kinds["m_ft74.pt::mixte4"] == "quant"
    parents = {n["id"]: n["parent"] for n in nodes}
    assert parents["m_ft74.pt"] == "compressai:q1" and parents["m_pr74-N128.pt"] == "m_ft74.pt"
    assert parents["m_ft74.pt::mixte"] == "m_ft74.pt"
    by_id = {n["id"]: n for n in nodes}
    assert by_id["m_ft74.pt::mixte4"]["weights"] < by_id["m_ft74.pt::mixte"]["weights"] < by_id["m_ft74.pt"]["weights"]
    assert by_id["m_pr74-N128.pt"]["weights"] < by_id["m_ft74.pt"]["weights"]
    assert by_id["m_ft74.pt::mixte"]["delta_psnr"] == pytest.approx(-0.0) or by_id["m_ft74.pt::mixte"]["delta_psnr"] <= 0


def test_svg_structure_couleurs_formes_et_badges():
    """! @brief Le SVG a un noeud par modèle, une couleur et une forme par type, une étiquette écrite et un badge BRAM."""
    nodes = tree.build_nodes([source()], [report()])
    svg = tree.tree_svg(nodes, "m_ft74.pt::mixte")
    assert svg.count('class="optim-node"') == len(nodes) and svg.count("<path") == len(nodes) - 1
    for kind in ("pretrained", "finetune", "quant"):
        assert f'data-kind="{kind}"' in svg
    for tag in ("PRÉ-ENTRAÎNÉ", "FP32", "INT8", "INT4 simulé"):
        assert tag in svg
    assert tree.STYLES["finetune"][0] in svg and tree.STYLES["quant"][0] in svg
    assert "<circle" in svg and "<polygon" in svg                       # forme : cercle (FP32) et losange (quantifié)
    assert re.search(r"BRAM (oui|non)", svg)
    assert 'stroke-width="3"' in svg                                      # le noeud choisi se distingue sans la couleur
    assert "Kio" in svg or "Mio" in svg


def test_svg_echappe_les_noms_de_run_et_de_serie():
    """! @brief Un nom de run ou de série qui contient du HTML n'ouvre jamais de balise."""
    evil = source(label='<script>alert(1)</script> "x"', sid='a"><img src=x onerror=1>.pt')
    nodes = tree.build_nodes([evil], [report(sid='a"><img src=x onerror=1>.pt', name="<b>n</b>")])
    svg = tree.tree_svg(nodes, None)
    assert "<script" not in svg and "<img" not in svg and "&lt;script&gt;" in svg
    assert 'onerror=1>' not in svg
    card = tree.branch_card(nodes[1], 256, 615)
    assert "<script" not in card and "&lt;script&gt;" in card


def test_svg_vide_et_labels_longs():
    """! @brief Sans noeud : un message. Un libellé trop long est coupé."""
    assert "Aucun modèle" in tree.tree_svg([], None)
    nodes = tree.build_nodes([source(label="x" * 200)], [])
    assert "…" in tree.tree_svg(nodes, None)


def test_badge_bram_et_tailles_a_la_tuile_64():
    """! @brief À la tuile 64, N128 ne tient pas dans 615 Kio (pic 1 536 Kio), N64 non plus (768 Kio) : badge « non »."""
    nodes = {n["id"]: n for n in tree.build_nodes([source(), source("p.pt", N=64, kind="pruned",
                                                  parent={"kind": "checkpoint", "ref": "m_ft74.pt"})], [])}
    assert tree.bram_badge(nodes["m_ft74.pt"]) == "BRAM non" and nodes["m_ft74.pt"]["peak"] == 1536 * 1024
    assert nodes["p.pt"]["peak"] == 768 * 1024
    assert tree.bram_badge({"bram_ok": True}) == "BRAM oui" and tree.bram_badge({}) == "BRAM ?"
    big = {n["id"]: n for n in tree.build_nodes([source()], [], bram_kib=2048)}
    assert tree.bram_badge(big["m_ft74.pt"]) == "BRAM oui"


def test_jauges_tolerent_les_valeurs_absentes():
    """! @brief Jauge : barre et verdict écrit ; None ou budget nul : « non mesuré », jamais d'exception."""
    ok = tree.gauge_html("DDR", 100 * 1024 * 1024, 256 * 1024 * 1024)
    assert "tient" in ok and "39 %" in ok and "#059669" in ok
    over = tree.gauge_html("BRAM", 2 * 1024 * 1024, 615 * 1024)
    assert "dépasse" in over and "#dc2626" in over
    assert tree.ABSENT in tree.gauge_html("DDR", None, 1000) and tree.ABSENT in tree.gauge_html("DDR", 10, None)
    assert tree.ABSENT in tree.gauge_html("DDR", 10, 0)
    node = tree.build_nodes([source()], [])[1]
    card = tree.branch_card(node, 256, 615)                          # sans rapport : débit et PSNR non mesurés
    assert tree.ABSENT in card and "DDR" in card and "BRAM" in card
    assert "Choisissez une branche" in tree.branch_card(None)
    assert tree.format_bytes(None) == tree.ABSENT and tree.format_bytes(1536 * 1024) == "1,5 Mio"


def test_carte_d_une_variante_donne_debit_psnr_ecart_et_export():
    """! @brief La carte d'une branche quantifiée montre ses mesures, son écart face au parent et l'état de l'export."""
    nodes = {n["id"]: n for n in tree.build_nodes([source()], [report()])}
    card = tree.branch_card(nodes["m_ft74.pt::mixte"], 256, 615)
    assert "bpp" in card and "30,00" not in card.replace("29,90", "") or "29,90" in card
    assert "-0,100 dB" in card and "vérifié" in card


def test_donnees_du_graphique_et_etat_vide():
    """! @brief Une ligne par noeud mesuré, une couleur (recette) par type ; vide : message, pas d'erreur."""
    nodes = tree.build_nodes([source()], [report()])
    frame = ui_optim.chart_frame(nodes)
    assert list(frame.columns) == ui_optim.CHART_COLUMNS
    assert set(frame["recette"]) == {"fp32", "mixte INT8", RECIPE_INT4}
    assert (frame["poids (Kio)"] > 0).all()
    empty = ui_optim.chart_frame(tree.build_nodes([source()], []))
    assert empty.empty and "Aucune mesure" in ui_optim.chart_hint(empty)
    assert ui_optim.chart_frame([]).empty
    assert "Plus haut" in ui_optim.chart_hint(frame)


RECIPE_INT4 = "mixte INT4 simulé"


def test_menu_des_branches_et_noeud_choisi():
    """! @brief Le menu liste les noeuds avec leur type, dans l'ordre de l'arbre ; les identifiants se relisent."""
    nodes = tree.build_nodes([source()], [report()])
    choices = tree.node_choices(nodes)
    assert [v for _, v in choices][:2] == ["compressai:q1", "m_ft74.pt"]
    assert any(label.strip().startswith("INT8") for label, _ in choices)
    assert tree.split_node_id("a.pt::mixte4") == ("a.pt", "mixte4") and tree.split_node_id("a.pt") == ("a.pt", None)
    assert ui_optim.node_by_id(nodes, "m_ft74.pt")["kind"] == "finetune" and ui_optim.node_by_id(nodes, "x") is None


def test_groupes_du_menu_des_modeles(tmp_path, monkeypatch):
    """! @brief Fine-tunés puis élagués groupés par série, anciens Ballé 2017 en fin de menu."""
    torch = pytest.importorskip("torch")
    cfg = {"base": "factorized", "in_ch": 3, "quality": 1, "lmbda": 0.0067, "N": 128, "M": 192}
    parent = {"kind": "compressai", "ref": "w", "quality": 1}
    torch.save({"state_dict": {}, "cfg": cfg, "step": 1, "run": {"job_id": 74, "name": "lune"}, "parent": parent,
                "pruned": None, "roundtrip": {"ok": True}}, tmp_path / "bmshj2018-factorized_c3_N128_M192_q1_lambda0.0067_ft74.pt")
    torch.save({"state_dict": {}, "cfg": {"in_ch": 1, "N": 128, "lmbda": 0.01}, "step": 1}, tmp_path / "bls2017_c1_N128_lambda0.01.pt")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    found = ui_optim.list_sources(tmp_path)
    assert [s["kind"] for s in found] == ["finetune", "legacy"]
    choices = ui_optim.source_choices(found)
    assert choices[0][0].startswith("lune") and "ft74 · factorisé RGB N128 · λ 0,0067" in choices[0][0]
    assert choices[-1][0].startswith("ancien")
    assert ui_optim.sources_hint([]).startswith("**Aucun modèle")           # plus de « vague 2 »
    assert "vague 2" not in ui_optim.sources_hint([]) and "vague 2" not in ui_optim.sources_hint(choices)


def test_branche_et_source():
    """! @brief La branche d'une variante pointe son modèle ; la racine pré-entraînée et l'inconnu sont refusés."""
    sources = [source()]
    assert ui_optim.source_by_branch("m_ft74.pt::mixte", sources)["id"] == "m_ft74.pt"
    assert ui_optim.source_by_branch("outputs/checkpoints/m_ft74.pt", sources)["id"] == "m_ft74.pt"
    with pytest.raises(ValueError, match="pré-entraînée"):
        ui_optim.source_by_branch("compressai:q1", sources)
    with pytest.raises(ValueError, match="inconnue"):
        ui_optim.source_by_branch("x.pt", sources)
    with pytest.raises(ValueError, match="Choisissez"):
        ui_optim.source_by_branch(None, sources)
    assert ui_optim.branch_of_model("outputs/checkpoints/m_ft74.pt", sources) == "m_ft74.pt"


def test_estimation_avant_lancement():
    """! @brief Estimation instantanée : quantifier, élaguer, exporter ; budget invalide et source absente sans exception."""
    src = source()
    text = ui_optim.estimate_markdown("quantifier", src, None, ["mixte", "mixte4"], 64, 256, 615)
    assert "mixte" in text and "INT4" in text and "BRAM de 615 Kio : non" in text and "tient" in text
    text = ui_optim.estimate_markdown("elaguer", src, None, [], 64, 256, 615)
    assert "élagué N64" in text and "768 Kio" in text
    assert "quantifiée" in ui_optim.estimate_markdown("exporter", src, None, [], 64, 256, 615)
    nodes = tree.build_nodes([src], [report()])
    node = ui_optim.node_by_id(nodes, "m_ft74.pt::mixte")
    assert "paquet contiendra" in ui_optim.estimate_markdown("exporter", src, node, [], 64, 256, 615)
    assert "Choisissez" in ui_optim.estimate_markdown("quantifier", None, None, [], 64, 256, 615)
    assert "Budget invalide" in ui_optim.estimate_markdown("quantifier", src, None, ["mixte"], 64, -1, 615)
    assert "ne tient pas" in ui_optim.estimate_markdown("quantifier", src, None, ["fp32"], 64, 1, 615)


def test_verification_de_l_elagage():
    """! @brief Élaguer : fine-tuné factorisé seulement, cible 96 ou 64 strictement sous N."""
    assert ui_optim.check_prune(source(), 96) == 96 and ui_optim.check_prune(source(), "64") == 64
    with pytest.raises(ValueError, match="fine-tuné"):
        ui_optim.check_prune(source(kind="pruned"), 64)
    with pytest.raises(ValueError, match="impossible"):
        ui_optim.check_prune(source(N=64), 64)
    with pytest.raises(ValueError, match="impossible"):
        ui_optim.check_prune(source(), 100)
    hyper = source()
    hyper["base"] = "hyperprior"
    with pytest.raises(ValueError, match="factorisé"):
        ui_optim.check_prune(hyper, 64)
    msg = ui_optim.prune_message("x/m_pr74-N128.pt", 12, 64)
    assert "n°12" in msg and "2. Suivre" in msg and "m_pr74-N128.pt" in msg and "N64" in msg


def test_message_du_bouton_lancer_et_actions(tmp_path):
    """! @brief Quantifier dépose un job (nom composé si vide) ; les erreurs sont des messages ; int8 n'est plus un choix."""
    store = JobStore(tmp_path / "runs.sqlite")
    sources = [source()]
    msg, produced = ui_optim.launch_action(store, "quantifier", "m_ft74.pt", sources, [], ["mixte", "mixte4"], 64, "", "",
                                           64, "MSE", True, 8, "jeu", 2, True, True)
    jobs = store.list_jobs()
    assert len(jobs) == 1  # id dépendant des checkpoints _ft présents (amorce de l'AUTOINCREMENT)
    assert produced is None and f"Job déposé : n°{jobs[0].id}" in msg and "3. Suivre" in msg
    job = store.get(jobs[0].id)
    assert job.config["name"] == "ft74-mixte-mixte4-N128" and job.config["recipes"] == ["fp32", "mixte", "mixte4"]
    assert job.config["ptq"]["per_channel"] is True and job.config["ptq"]["clipping"] == "MSE"
    with pytest.raises(ValueError, match="recette"):
        ui_optim.launch_action(store, "quantifier", "m_ft74.pt", sources, [], [], 64, "n", "", 64, "MSE", True, 8, "jeu", 2,
                               True, True)
    with pytest.raises(ValueError, match="quantifiée"):
        ui_optim.launch_action(store, "exporter", "m_ft74.pt", sources, [], [], 64, "", "", 64, "MSE", True, 8, "jeu", 2,
                               True, True)
    with pytest.raises(ValueError, match="Action inconnue"):
        ui_optim.launch_action(store, "zzz", "m_ft74.pt", sources, [], [], 64, "", "", 64, "MSE", True, 8, "jeu", 2, True, True)
    with pytest.raises(ValueError, match="fine-tuné"):
        ui_optim.launch_action(store, "elaguer", "p.pt", [source("p.pt", kind="pruned")], [], [], 64, "", "", 64, "MSE", True,
                               8, "jeu", 2, True, True)
    assert [v for _, v in ui_optim.RECIPE_CHOICES] == ["mixte", "mixte4", "fp32"]
    assert "int8" not in [v for _, v in ui_optim.RECIPE_CHOICES]
    assert ui_optim.default_series_name(source(), ["fp32"]).startswith("ft74-fp32")
    assert len(ui_optim.default_series_name(source(label="x" * 90), ["mixte"])) <= ui_optim.AUTO_NAME_MAX


def test_vues_de_branche_pures():
    """! @brief branch_views regroupe arbre, carte, menu et graphique ; une branche disparue retombe sur la première."""
    v = ui_optim.branch_views("m_ft74.pt::mixte", [source()], [report()], 256, 615)
    assert v["branch"] == "m_ft74.pt::mixte" and "<svg" in v["tree"] and "optim-card" in v["card"] and not v["chart"].empty
    assert ui_optim.branch_views("disparu", [source()], [], 256, 615)["branch"] == "compressai:q1"
    empty = ui_optim.branch_views(None, [], [], 256, 615)
    assert empty["branch"] is None and "Aucun modèle" in empty["tree"] and empty["chart"].empty
    rows, verdict = ui_optim.budget_view("m_ft74.pt", [source()])
    assert rows and "Budgets" in verdict


def test_config_par_defaut_par_canal_et_mse():
    """! @brief Le réglage par défaut de la quantification (formulaire et config) est par canal avec écrêtage MSE."""
    from aidge_in_space.optim.config import PtqConfig
    assert PtqConfig(calibration_set="jeu").per_channel is True and PtqConfig(calibration_set="jeu").clipping == "MSE"
    assert ui_optim.DEFAULT_CLIPPING == "MSE"


def test_les_variantes_restent_decouvertes_par_les_onglets_3_et_4(tmp_path, monkeypatch):
    """! @brief Un rapport avec lignée, bits, tailles et une source fine-tunée est toujours lu et décrit sans Aidge."""
    from aidge_in_space.optim import results
    monkeypatch.setattr(config, "OPTIM_DIR", tmp_path)
    folder = tmp_path / "7"
    folder.mkdir()
    rep = report()
    rep.update(schema=results.REPORT_SCHEMA, status="done", source={"N": 128, "lmbda": 0.0067, "in_ch": 3, "gdn_last": True})
    rep["lineage"] = [{"kind": "compressai", "ref": "w"}, {"kind": "finetune", "ref": "m_ft74.pt"}]
    (folder / results.REPORT_NAME).write_text(json.dumps(rep), encoding="utf-8")
    reports = results.read_reports()
    assert [r["id"] for r in reports] == ["7"]
    assert results.report_lineage(reports[0])[1]["kind"] == "finetune"
    assert results.report_bits(reports[0])["mixte4"] == 4
    assert {r["recette"] for r in results.variant_rows(reports)} == {"fp32", "mixte", "mixte4"}
    from aidge_in_space.codecs import aidge_variants
    found = aidge_variants.codecs()                       # un codec par recette mesurée, avec une source fine-tunée
    assert {c.recipe for c in found} == {"fp32", "mixte", "mixte4"} and all(c.N == 128 and c.in_ch == 3 for c in found)


def test_codec_mixte4_reconstruit_avec_4_bits(tmp_path, monkeypatch):
    """! @brief Le codec d'une variante mixte4 reconstruit son graphe avec bits=4 (et mixte avec bits=8), jamais par try_int8."""
    import numpy as np
    from aidge_in_space.codecs import aidge_variants
    from aidge_in_space.optim import graph, ptq
    np.savez(tmp_path / "calib.npz", tiles=np.zeros((1, 1, 8, 8), dtype=np.float32))
    calls = []
    monkeypatch.setattr(ptq, "build_mixed", lambda enc, tile, cal, clip, pc, bits: calls.append(bits) or "g")
    monkeypatch.setattr(ptq, "try_int8", lambda *a, **k: pytest.fail("try_int8 ne doit pas être appelé"))
    monkeypatch.setattr(graph, "Runner", lambda g: g)
    for recipe, bits in (("mixte4", 4), ("mixte", 8)):
        codec = object.__new__(aidge_variants.AidgeVariantCodec)
        codec.recipe, codec.tile = recipe, (1, 8, 8)
        codec._by_value = {1: {"_dir": str(tmp_path), "config": {"ptq": {"clipping": "MSE", "per_channel": True}}}}
        model = type("M", (), {})()
        codec.model = codec.encoder = lambda level, model=model: model
        assert codec._graph_runner(type("L", (), {"value": 1})()) == "g" and calls[-1] == bits


def test_onglet_se_construit(tmp_path, monkeypatch):
    """! @brief L'onglet se construit sans exception, sans modèle ni rapport."""
    import gradio as gr
    monkeypatch.setattr(config, "OPTIM_DIR", tmp_path / "optim")
    monkeypatch.setattr(config, "CKPT_DIR", tmp_path / "ckpt")
    with gr.Blocks():
        with gr.Tabs():
            ui_optim.build_tab(JobStore(tmp_path / "runs.sqlite"))
