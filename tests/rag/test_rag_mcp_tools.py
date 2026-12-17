"""Outils MCP de la plateforme pour l'agent : chargement à la demande, résultats, erreurs.

Serveur simulé, sans paquet mcp ; le vrai serveur est testé par tests/test_ui_mcp.py.
"""
import asyncio
import json
from types import SimpleNamespace as NS

import pytest
from test_rag_agent import FakeClient, text_chunks, tool_chunks

from rag import config, mcp_tools
from rag.agent import SYSTEM_PROMPT, Agent
from rag.tools import REGISTRY

URL = "http://127.0.0.1:7860/gradio_api/mcp/"


def result(text, error=False):
    return NS(content=[NS(type="text", text=text)], isError=error)


class FakeSession:
    """Session MCP simulée : deux outils, garde les appels reçus."""

    def __init__(self):
        self.calls = []

    async def list_tools(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "url": {"type": "string"}}}
        return NS(tools=[NS(name="list_optim_jobs", description="Suivi", inputSchema={"type": "object",
                                                                                      "properties": {}}),
                         NS(name="launch_optim", description="Lance", inputSchema=schema)])

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append((name, arguments, read_timeout_seconds.total_seconds()))
        return result('[{"job": 3, "statut": "terminé"}]')


@pytest.fixture
def session(monkeypatch):
    fake = FakeSession()
    fake.opened = 0

    def run(url, action):
        assert url == URL
        fake.opened += 1
        return asyncio.run(action(fake))

    monkeypatch.setattr(mcp_tools, "_session", run)
    return fake


def test_tools_are_loaded_on_demand_and_only_for_this_registry(session):
    reg = mcp_tools.make_registry(URL)
    assert reg.names() == ["search_docs", "platform_tools"] and session.opened == 0
    assert reg.call("platform_tools", "{}")["outils"] == ["list_optim_jobs", "launch_optim"]
    assert reg.names() == ["search_docs", "platform_tools", "list_optim_jobs", "launch_optim"]
    assert "erreur" not in reg.call("platform_tools", "{}")                   # second appel sans effet
    assert REGISTRY.names() == ["search_docs"]
    assert mcp_tools.make_registry(URL).names() == ["search_docs", "platform_tools"]


def test_arguments_named_like_internal_parameters_reach_the_tool(session):
    reg = mcp_tools.make_registry(URL)
    reg.call("platform_tools", "{}")
    out = reg.call("launch_optim", '{"name": "lune", "url": "u", "invente": 1}')
    assert out == [{"job": 3, "statut": "terminé"}]
    assert session.calls == [("launch_optim", {"name": "lune", "url": "u"}, config.MCP_CALL_TIMEOUT_S)]


def test_read_result(monkeypatch):
    assert mcp_tools.read_result(result('{"a": 1}')) == {"a": 1}
    assert mcp_tools.read_result(result("du texte")) == {"texte": "du texte"}
    assert mcp_tools.read_result(result("Valeur inconnue", error=True)) == {"erreur": "Valeur inconnue"}
    monkeypatch.setattr(config, "MCP_RESULT_MAX_CHARS", 10)
    cut = mcp_tools.read_result(result(json.dumps(list(range(100)))))
    assert len(cut["debut"]) == 10 and "coupé" in cut["remarque"]


def test_agent_uses_the_platform_then_answers(session):
    client = FakeClient([tool_chunks("platform_tools", "{}", "c0"), tool_chunks("list_optim_jobs", "{}", "c1"),
                         text_chunks("Le job 3 est terminé.")])
    events = list(Agent(client, "assistant", **mcp_tools.agent_options(URL)).run("Où en sont les jobs ?"))
    assert [e.kind for e in events] == ["tool", "tool", "text", "sources"] and events[-1].data == []
    first, second, third = client.requests
    assert first["messages"][0]["content"] == SYSTEM_PROMPT + mcp_tools.INSTRUCTIONS
    assert [t["function"]["name"] for t in first["tools"]] == ["search_docs", "platform_tools"]
    assert "launch_optim" in [t["function"]["name"] for t in second["tools"]]
    assert json.loads(third["messages"][-1]["content"]) == [{"job": 3, "statut": "terminé"}]


def test_without_server_the_agent_is_unchanged():
    assert mcp_tools.agent_options(None) == {}
    agent = Agent(FakeClient([]), "assistant")
    assert agent.system_prompt == SYSTEM_PROMPT and agent.registry is REGISTRY


def test_unreachable_server_is_reported_to_the_llm():
    pytest.importorskip("mcp")
    import socket
    with socket.socket() as s:                                  # port réservé puis libéré : personne n'y écoute
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = mcp_tools.make_registry(f"http://127.0.0.1:{port}/gradio_api/mcp/").call("platform_tools", "{}")
    assert "injoignable" in out["erreur"]
