"""Tests du serveur MCP de l'interface (ui_mcp) : python -m pytest tests/test_ui_mcp.py

L'interface est construite sans être lancée, sauf dans le dernier test (vrai serveur et vrai client MCP, sauté sans
le paquet mcp). Dossiers temporaires uniquement.
"""
import asyncio
import importlib.util
import inspect
import json

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")
gr = pytest.importorskip("gradio")
ui_mcp = pytest.importorskip("aidge_in_space.ui_mcp")

from gradio.utils import get_function_description   # noqa: E402

from aidge_in_space import config, ui_training   # noqa: E402

HAS_MCP = importlib.util.find_spec("mcp") is not None


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "CKPT_DIR", tmp_path / "ckpts")
    monkeypatch.setattr(config, "TRAIN_DIR", tmp_path / "train")
    monkeypatch.setattr(ui_training, "_codecs_loaded", None)
    from aidge_in_space import app
    return app.build("127.0.0.1")


def _tools(demo):
    return {f.api_name: f.fn for f in demo.fns.values() if getattr(f.fn, "_aidge_tool", False)}


def test_seuls_les_outils_sont_publics(demo):
    assert set(demo.get_api_info()["named_endpoints"]) == {f"/{name}" for name in ui_mcp.TOOLS}
    publics = [f.api_name for f in demo.fns.values() if f.api_visibility != "private"]
    assert sorted(publics) == sorted(ui_mcp.TOOLS)


def test_chaque_outil_est_nomme_et_tous_ses_parametres_decrits(demo):
    tools = _tools(demo)
    assert set(tools) == set(ui_mcp.TOOLS)
    for name, fn in tools.items():
        assert fn.__name__ == name
        description, params, returns = get_function_description(fn)
        assert description and returns, name
        sans_description = [p for p in inspect.signature(fn).parameters if not params.get(p)]
        assert not sans_description, f"{name} : paramètres non décrits dans ui_mcp.TOOLS : {sans_description}"


def test_descriptions_de_parametres_sur_une_ligne():
    """Gradio ne garde que la première ligne d'un paramètre : une suite serait perdue pour l'agent."""
    for name, doc in ui_mcp.TOOLS.items():
        args = doc.partition("Args:\n")[2].partition("\n\n")[0]
        suites = [line for line in args.splitlines() if line.startswith(" " * 5)]
        assert not suites, f"{name} : {suites}"


def test_parametres_simples_et_facultatifs(demo):
    """Les défauts trouvés en essai : niveau entier, aucun champ d'image ou de référence obligatoire."""
    sig = inspect.signature(_tools(demo)["test_model"])
    assert sig.parameters["level"].annotation is int
    assert [p for p, v in sig.parameters.items() if v.default is inspect.Parameter.empty] == ["model"]
    assert "upload" not in sig.parameters
    bench_sig = inspect.signature(_tools(demo)["benchmark"])
    assert bench_sig.parameters["reference"].default is None
    assert inspect.signature(_tools(demo)["launch_optim"]).parameters["tile"].annotation is int


def test_list_options_lit_les_valeurs_a_l_appel(demo):
    options = json.loads(_tools(demo)["list_options"]())
    assert {"models", "codecs", "datasets", "backends", "sizes", "campaigns", "optim"} <= set(options)
    assert "jpeg" in [c["codec"] for c in options["codecs"]["gris"]]
    assert "512 x 512" in options["sizes"] and "torch" in options["backends"]
    assert options["optim"]["tiles"] == [32, 64, 128, 256] and options["optim"]["default_recipe"] == "mixte"
    assert options["optim"]["recipes"] == ["mixte", "mixte4", "fp32"] and options["optim"]["prune_targets"] == [96, 64]
    assert options["optim"]["default_ddr_budget_mb"] == 256 and options["optim"]["default_bram_kib"] == 615
    assert all({"checkpoint", "label", "group", "kind"} <= set(c) for c in options["optim"]["checkpoints"])


def test_launch_train_un_seul_parametre_obligatoire(demo):
    sig = inspect.signature(_tools(demo)["launch_train"])
    assert [p for p, v in sig.parameters.items() if v.default is inspect.Parameter.empty] == ["name"]
    assert sig.parameters["quality"].annotation == (int | None)
    assert sig.parameters["lambdas"].annotation == (list[float] | None)
    assert sig.parameters["augment"].annotation == (dict | None)
    assert sig.parameters["split"].default == "auto"
    params = {p["parameter_name"]: p for p in
              demo.get_api_info()["named_endpoints"]["/launch_train"]["parameters"]}      # ce que Gradio annonce
    assert [n for n, p in params.items() if not p["parameter_has_default"]] == ["name"]
    assert {"type": "object", "additionalProperties": {}} in params["augment"]["type"]["oneOf"]
    assert {"type": "array", "items": {"type": "number"}} in params["lambdas"]["type"]["oneOf"]
    assert {"type": "integer"} in params["quality"]["type"]["oneOf"]


def test_compare_encoders_et_suivi_des_jobs(demo):
    tools = _tools(demo)
    assert isinstance(json.loads(tools["compare_encoders"]()), list)
    assert json.loads(tools["list_optim_jobs"]()) == []
    assert json.loads(tools["list_train_jobs"]()) == []


def test_les_erreurs_de_valeur_arrivent_a_l_agent(demo):
    tools = _tools(demo)
    with pytest.raises(gr.Error, match="list_options"):
        tools["test_model"]("modele-inexistant")
    with pytest.raises(gr.Error, match="Taille inconnue"):
        tools["compare_encoders"]("3 x 3")
    with pytest.raises(gr.Error, match="checkpoint"):
        tools["launch_optim"]("serie", [], "jeu")
    for recette in ("int8", "inconnue"):                      # int8 est retirée : refusée, pas acceptée en silence
        with pytest.raises(gr.Error, match="recette"):
            tools["launch_optim"]("serie", ["a.pt"], "jeu", recipes=[recette])
        with pytest.raises(gr.Error, match="recette"):
            tools["analyze_optim"](["a.pt"], recipes=[recette])


# --- entraînement : launch_train, list_train_jobs, list_options["train"] ---------------------------------------

def _write_images(folder, n, seed=0, couleur=False):
    """n petites images distinctes dans folder, grises par défaut."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.random.default_rng(seed + i).integers(0, 256, (96, 96, 3) if couleur else (96, 96), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"{i}.png")


@pytest.fixture
def train_env(demo, tmp_path, monkeypatch):
    """Dépôt temporaire : jeu « lune » de 12 images, un split fichier (64 px imposés), un checkpoint de départ."""
    root = tmp_path / "repo"
    monkeypatch.setattr(config, "ROOT", root)
    _write_images(tmp_path / "train" / "lune", 12)
    for part, seed in (("s1", 0), ("s2", 50), ("s3", 100)):
        _write_images(tmp_path / "train" / "sites" / part, 2, seed)
    (root / "splits").mkdir(parents=True)
    (root / "splits" / "sites.json").write_text(json.dumps(
        {"name": "sites", "mode": "gris", "train": ["sites/s1"], "val": ["sites/s2"], "test": ["sites/s3"],
         "crop": 64}), encoding="utf-8")
    import torch
    (tmp_path / "ckpts").mkdir()
    for nom, cfg in {"a_q3": {"base": "factorized", "quality": 3, "lmbda": 0.005, "in_ch": 1, "N": 128, "M": 192},
                     "b_hyper_q6": {"base": "hyperprior", "quality": 6, "lmbda": 0.0483, "in_ch": 3, "N": 192, "M": 320},
                     }.items():
        torch.save({"roundtrip": {"ok": True}, "cfg": cfg}, tmp_path / "ckpts" / f"bmshj2018-{nom}.pt")
    torch.save({"pruned": {"N": 96, "M": 100}, "cfg": {"base": "factorized", "quality": 2, "lmbda": 0.0035, "in_ch": 1}},
               tmp_path / "ckpts" / "bmshj2018-c_elague.pt")
    return demo


def _launch(env, **kw):
    """Appelle l'outil launch_train du MCP ; renvoie le JSON décodé."""
    return json.loads(_tools(env)["launch_train"](**{"name": "essai", "dataset": "lune", **kw}))


def _starts(env):
    """Checkpoints de départ proposés par list_options : q3 gris, hyperprior q6 RGB, élagué."""
    options = json.loads(_tools(env)["list_options"]())["train"]["recovery_checkpoints"]
    return [c["checkpoint"] for c in options]


def _jobs():
    """Jobs de la file par défaut (celle de l'outil), du plus ancien au plus récent."""
    from aidge_in_space.jobs import JobStore
    return sorted(JobStore().list_jobs(), key=lambda j: j.id)


def test_launch_train_defauts_du_formulaire(train_env):
    out = _launch(train_env, author="Alice")
    (job,) = _jobs()
    assert out["jobs"] == [job.id] and "list_train_jobs" in out["suivi"]
    assert out["split"] == job.config["split"] and out["split"].endswith(".json")
    d = ui_training.FORM_DEFAULTS
    c = job.config
    assert (c["steps"], c["batch_size"], c["crop"], c["n_patches"], c["seed"], c["quality"]) == (
        d["steps"], d["batch_size"], d["crop"], d["n_patches"], d["seed"], d["quality"])
    assert c["base"] == "factorized" and c["in_ch"] == 1 and job.author == "Alice" and job.status == "queued"
    assert c["augment"]["hflip"]["on"] and not c["augment"]["rotate"]["on"]


def test_launch_train_preset_et_valeurs_explicites(train_env):
    _launch(train_env, preset="test_rapide")
    _launch(train_env, preset="test_rapide", steps=50, quality=2, crop=64, seed=7)
    quick, custom = [j.config for j in _jobs()]
    assert (quick["steps"], quick["crop"], quick["n_patches"], quick["quality"]) == (200, 128, 200, 1)
    assert (custom["steps"], custom["crop"], custom["quality"], custom["seed"]) == (50, 64, 2, 7)
    assert custom["n_patches"] == 200                                    # non donné : celui du préréglage


def test_launch_train_un_job_par_lambda(train_env):
    out = _launch(train_env, lambdas=[0.0067, 0.0009, 0.0009], steps=40)
    assert [j.lmbda for j in _jobs()] == [0.0009, 0.0067] and len(out["jobs"]) == 2


def test_launch_train_preset_a_plusieurs_jobs(train_env):
    out = _launch(train_env, preset="echelle_debit_minimal", steps=40)
    jobs = _jobs()
    assert len(out["jobs"]) == 5 and [j.lmbda for j in jobs] == [0.0018, 0.0009, 0.00045, 0.0035, 0.0067]
    assert {j.config["steps"] for j in jobs} == {40} and {j.config["split"] for j in jobs} == {out["split"]}


def test_launch_train_taille_imposee_par_le_split(train_env):
    _launch(train_env, dataset=None, split="splits/sites.json")
    (job,) = _jobs()
    assert job.config["crop"] == 64 and job.config["split"] == "splits/sites.json"
    with pytest.raises(gr.Error, match="64"):                           # valeur donnée : jamais corrigée en silence
        _launch(train_env, dataset=None, split="splits/sites.json", crop=128)
    assert len(_jobs()) == 1


def test_launch_train_augmentation_partielle_fusionnee(train_env):
    _launch(train_env, augment={"factor": 3, "rotate": {"on": True, "strength": 10}})
    a = _jobs()[0].config["augment"]
    assert a["factor"] == 3 and a["rotate"] == {"on": True, "p": 0.5, "strength": 10.0}
    assert a["hflip"]["on"] and not a["noise"]["on"]                    # le reste vient des défauts


def test_launch_train_recuperation(train_env):
    q3, hyper, elague = _starts(train_env)
    _launch(train_env, preset="recuperation", init_from=q3, steps=30)
    _launch(train_env, preset="recuperation", init_from=hyper)                  # checkpoint RGB, passé en gris
    _launch(train_env, preset="recuperation", init_from=elague)
    out = _launch(train_env, preset="recuperation", init_from=q3, quality=2)    # mêmes N et M : λ de la qualité donnée
    a, b, c, d = [j.config for j in _jobs()]
    assert a["init_from"] == q3 and a["lr"] == 5e-5 and a["steps"] == 30
    assert (a["base"], a["quality"], a["lmbda"]) == ("factorized", 3, 0.005)    # ceux du checkpoint
    assert (b["base"], b["quality"], b["lmbda"]) == ("hyperprior", 6, 0.0483)
    assert (c["quality"], c["lmbda"]) == (2, 0.0035)
    assert (d["quality"], d["lmbda"]) == (2, 0.0035) and out["réglages"][0]["lmbda"] == 0.0035


def test_launch_train_recuperation_incompatible_refusee_avant_la_file(train_env):
    q3, hyper, _ = _starts(train_env)
    for kw, message in (({"init_from": q3, "base": "hyperprior"}, "base"), ({"init_from": q3, "quality": 6}, "N=128"),
                        ({"init_from": q3, "mode": "rgb"}, "gris"), ({"init_from": hyper, "quality": 1}, "N=192")):
        with pytest.raises(gr.Error, match=message):
            _launch(train_env, preset="recuperation", **kw)
    assert _jobs() == []


def test_launch_train_rgb(train_env):
    _write_images(config.TRAIN_DIR / "couleur", 12, couleur=True)
    _launch(train_env, dataset="couleur", mode="rgb", augment={"saturation": {"on": True}})
    (job,) = _jobs()
    assert job.config["in_ch"] == 3 and job.config["augment"]["saturation"]["on"]


@pytest.mark.parametrize("kw, message", [
    ({"init_from": "depart.pt"}, "recuperation"),
    ({"preset": "echelle_debit_minimal", "quality": 2}, "echelle_debit_minimal"),
    ({"preset": "echelle_debit_minimal", "lambdas": [0.0009]}, "lambdas"),
    ({"split": "splits/sites.json"}, "dataset"),
    ({"split": "../../etc/passwd", "dataset": None}, "split"),
    ({"split": "C:/Windows/win.ini", "dataset": None}, "split"),
    ({"split": "", "dataset": None}, "split"),
    ({"dataset": "../train"}, "dataset"),
    ({"dataset": "absent"}, "dataset"),
    ({"dataset": None}, "dataset"),
    ({"preset": "inconnu"}, "inconnu"),
    ({"preset": "recuperation"}, "init_from"),
    ({"preset": "recuperation", "init_from": "../../autre.pt"}, "init_from"),
    ({"preset": "recuperation", "init_from": "C:/Windows/win.ini"}, "init_from"),
    ({"augment": {"inconnue": {"on": True}}}, "inconnue"),
    ({"augment": {"rotate": {"strength": 999}}}, "strength"),
    ({"mode": "rgb"}, "couleur"),
    ({"mode": "noir"}, "mode"),
    ({"name": "  "}, "nom"),
    ({"quality": 9}, "quality"),
    ({"steps": 0}, "steps"),
    ({"lambdas": [i / 1000 for i in range(1, 12)]}, "10 valeurs"),
    ({"lambdas": [float("inf")]}, "nombre"),
    ({"augment": {"saturation": {"on": True}}}, "saturation"),
])
def test_launch_train_refus_sans_rien_mettre_en_file(train_env, kw, message):
    with pytest.raises(gr.Error, match=message):
        _launch(train_env, **kw)
    assert _jobs() == []


def test_list_train_jobs_apres_un_lancement(train_env):
    _launch(train_env, name="serie-lune", steps=40)
    (row,) = json.loads(_tools(train_env)["list_train_jobs"]())
    assert row["nom"] == "serie-lune" and row["statut"] == ui_training.STATUS_LABELS["queued"]
    assert row["mode"] == "gris" and row["progression (%)"] == 0


def test_list_options_par_section(train_env):
    outil = _tools(train_env)["list_options"]
    assert set(json.loads(outil("train"))) == {"train"} and set(json.loads(outil("optim"))) == {"optim"}
    assert {"models", "codecs"} <= set(json.loads(outil("mesures"))) and "train" not in json.loads(outil("mesures"))
    from rag import config as rag_config
    assert len(outil("train")) < rag_config.MCP_RESULT_MAX_CHARS                # sinon coupé par l'assistant
    with pytest.raises(gr.Error, match="section inconnue"):
        outil("autre")


def test_list_options_cle_train(train_env):
    train = json.loads(_tools(train_env)["list_options"]())["train"]
    assert {"datasets", "splits", "modes", "bases", "qualities", "presets", "recovery_checkpoints", "augmentation",
            "defaults"} <= set(train)
    assert {"name": "lune", "images": 12} in train["datasets"]
    assert train["splits"][0]["split"] == "auto" and "splits/sites.json" in [s["split"] for s in train["splits"]]
    assert train["modes"] == ["gris", "rgb"] and train["bases"] == ["factorized", "hyperprior"]
    assert {"quality": 1, "default_lambda": 0.0018} in train["qualities"] and len(train["qualities"]) == 8
    assert [p["preset"] for p in train["presets"]] == ["test_rapide", "echelle_debit_minimal", "recuperation"]
    assert {p["preset"]: p["jobs"] for p in train["presets"]}["echelle_debit_minimal"] == 5
    echelle = train["presets"][1]
    assert "quality" not in echelle["values"] and [j["quality"] for j in echelle["job_settings"]] == [1, 1, 1, 2, 3]
    starts = train["recovery_checkpoints"]
    assert [c["checkpoint"].replace("\\", "/").rpartition("/ckpts/")[2] for c in starts] == [
        "bmshj2018-a_q3.pt", "bmshj2018-b_hyper_q6.pt", "bmshj2018-c_elague.pt"]
    techniques = {t["key"]: t for t in train["augmentation"]["techniques"]}
    assert techniques["rotate"]["strength_max"] == 180.0 and techniques["hflip"]["default"]["on"]
    assert train["augmentation"]["factor"] == {"min": 1, "max": 100, "default": 1}
    assert train["defaults"]["steps"] == ui_training.FORM_DEFAULTS["steps"] and train["defaults"]["split"] == "auto"
    json.dumps(train)


def test_l_enveloppe_garde_la_fonction_d_origine_intacte():
    def additionne(a: int, b: int = 2) -> int:
        """! @brief Doxygen."""
        return a + b

    tool = ui_mcp._as_tool(additionne, "somme", "Somme.\n\nArgs:\n    a: x\n    b: y")
    assert tool(1) == 3 and tool(1, b=5) == 6
    assert tool.__name__ == "somme" and str(inspect.signature(tool)) == "(a: int, b: int = 2) -> int"
    assert additionne.__name__ == "additionne" and additionne.__doc__.startswith("!")


def test_l_enveloppe_refuse_generateurs_et_coroutines():
    def gen():
        """! @brief Générateur."""
        yield 1

    async def coro():
        """! @brief Coroutine."""

    for fn in (gen, coro):
        with pytest.raises(TypeError):
            ui_mcp._as_tool(fn, "x", "")


def test_restrict_api_signale_un_outil_absent():
    with gr.Blocks() as demo:
        gr.api(ui_mcp._as_tool(ui_mcp.list_options, "list_options", ui_mcp.TOOLS["list_options"]),
               api_name="list_options")
    with pytest.raises(ValueError, match="benchmark"):
        ui_mcp.restrict_api(demo)


@pytest.fixture
def env_mcp(monkeypatch):
    for var in (ui_mcp.ENABLE_VAR, ui_mcp.TRUSTED_AUTH_VAR, "AIDGE_UI_BIND", "AIDGE_UI_HOST"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(ui_mcp.importlib.util, "find_spec", lambda name: object())
    return monkeypatch


def test_adresse_locale_du_serveur():
    assert ui_mcp.local_url("0.0.0.0", 7860) == "http://127.0.0.1:7860/gradio_api/mcp/"
    assert ui_mcp.local_url("192.168.1.10", 80) == "http://192.168.1.10:80/gradio_api/mcp/"
    assert ui_mcp.local_url("::", 7860) == "http://[::1]:7860/gradio_api/mcp/"


def test_main_branche_l_assistant_seulement_si_le_mcp_est_lance(env_mcp):
    from aidge_in_space import app, ui_assistant
    lance = {}

    class FauxBlocks:
        def queue(self):
            return self

        def launch(self, **kwargs):
            lance.update(kwargs)

    env_mcp.setattr(app, "build", lambda host: FauxBlocks())
    env_mcp.setattr(app, "download_kodak", lambda: None)
    env_mcp.setattr(app, "discover", lambda: None)
    env_mcp.setattr(ui_assistant, "_mcp_url", None)
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "0")
    app.main(["--port", "7871"])
    assert lance["mcp_server"] is False and ui_assistant._mcp_url is None
    env_mcp.delenv(ui_mcp.ENABLE_VAR)
    app.main(["--port", "7871"])
    assert lance["mcp_server"] is True
    assert ui_assistant._mcp_url == "http://127.0.0.1:7871/gradio_api/mcp/"


def test_status_actif_par_defaut(env_mcp):
    assert ui_mcp.status("127.0.0.1", docker=False) == (True, "")


def test_status_zero_desactive(env_mcp):
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "0")
    assert ui_mcp.status("127.0.0.1", docker=False) == (False, "")
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "oui")
    assert ui_mcp.status("127.0.0.1", docker=False) == (False, "")


def test_status_variable_vide_vaut_defaut(env_mcp):
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "")
    env_mcp.setenv(ui_mcp.TRUSTED_AUTH_VAR, "")
    assert ui_mcp.status("127.0.0.1", docker=False) == (True, "")
    assert ui_mcp.status("0.0.0.0", docker=False) == (True, "")


def test_status_local_actif(env_mcp):
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "1")
    assert ui_mcp.status("127.0.0.1", docker=False) == (True, "")
    env_mcp.setenv("AIDGE_UI_BIND", "127.0.0.1")
    assert ui_mcp.status("0.0.0.0", docker=True) == (True, "")


def test_status_exposee_avec_defauts_est_active(env_mcp):
    assert ui_mcp.status("0.0.0.0", docker=False) == (True, "")
    env_mcp.setenv("AIDGE_UI_BIND", "0.0.0.0")
    assert ui_mcp.status("0.0.0.0", docker=True) == (True, "")


def test_status_exposee_refusee_si_trusted_auth_zero(env_mcp):
    env_mcp.setenv(ui_mcp.ENABLE_VAR, "1")
    env_mcp.setenv(ui_mcp.TRUSTED_AUTH_VAR, "0")
    on, message = ui_mcp.status("0.0.0.0", docker=False)
    assert not on and ui_mcp.TRUSTED_AUTH_VAR in message
    env_mcp.setenv("AIDGE_UI_BIND", "0.0.0.0")
    assert not ui_mcp.status("0.0.0.0", docker=True)[0]
    env_mcp.setenv(ui_mcp.TRUSTED_AUTH_VAR, "1")
    assert ui_mcp.status("0.0.0.0", docker=True) == (True, "")


def test_status_sans_paquet_mcp(env_mcp):
    env_mcp.setattr(ui_mcp.importlib.util, "find_spec", lambda name: None)
    on, message = ui_mcp.status("127.0.0.1", docker=False)
    assert not on and "mcp" in message


@pytest.mark.skipif(not HAS_MCP, reason="paquet mcp absent")
def test_vrai_serveur_mcp(train_env):
    demo = train_env
    from mcp import ClientSession
    try:
        from mcp.client.streamable_http import streamable_http_client as streamablehttp_client
    except ImportError:   # mcp plus ancien
        from mcp.client.streamable_http import streamablehttp_client

    demo.queue().launch(server_name="127.0.0.1", mcp_server=True, prevent_thread_lock=True, quiet=True)
    try:
        async def session():
            async with streamablehttp_client(f"{demo.local_url}gradio_api/mcp/") as (read, write, _):
                async with ClientSession(read, write) as s:
                    await s.initialize()
                    tools = {t.name: t for t in (await s.list_tools()).tools}
                    jobs = await s.call_tool("list_optim_jobs", {})
                    unknown = await s.call_tool("test_model", {"model": "modele-inexistant", "level": 3})
                    launched = await s.call_tool("launch_train", {
                        "name": "mcp", "dataset": "lune", "preset": "test_rapide", "lambdas": [0.0009, 0.0018],
                        "augment": {"factor": 2}})
                    return tools, jobs, unknown, launched

        tools, jobs, unknown, launched = asyncio.run(session())
        # même serveur, par le client de l'assistant
        from rag.mcp_tools import make_registry
        assistant = make_registry(f"{demo.local_url}gradio_api/mcp/")
        charges = assistant.call("platform_tools", "{}")
        suivi = assistant.call("list_optim_jobs", "{}")
        refus = assistant.call("launch_optim", {"name": "serie", "checkpoints": [], "calibration_set": "jeu"})
    finally:
        demo.close()
    assert set(charges["outils"]) == set(ui_mcp.TOOLS)
    assert suivi == []
    assert "checkpoint" in refus["erreur"], refus
    assert set(tools) == set(ui_mcp.TOOLS)
    schema = tools["test_model"].inputSchema
    assert schema["properties"]["level"]["type"] == "integer", schema
    assert schema["required"] == ["model"], schema
    assert tools["launch_optim"].inputSchema["properties"]["n_calibration"]["description"]
    train_schema = tools["launch_train"].inputSchema
    assert train_schema["required"] == ["name"] and "augment" in train_schema["properties"], train_schema
    assert not jobs.isError, jobs.content
    assert json.loads(jobs.content[0].text) == []
    assert not launched.isError, launched.content
    assert len(json.loads(launched.content[0].text)["jobs"]) == 2
    assert [(j.lmbda, j.config["steps"], j.config["augment"]["factor"]) for j in _jobs()] == [
        (0.0009, 200, 2), (0.0018, 200, 2)]
    assert unknown.isError, unknown.content
    assert "list_options" in unknown.content[0].text, unknown.content
