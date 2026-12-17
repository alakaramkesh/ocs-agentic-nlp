import inspect
from pathlib import Path
from typing import Any

import pytest

from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.code_sandbox import CodeSandbox
from tools.corpus_search import CorpusSearch
from tools.mcp_server import (
    DEFAULT_TRAIN_UD_PATH,
    MCPToolServer,
    _build_typed_fastmcp_callable,
    _serialize_value,
    create_default_mcp_server,
)
from tools.rule_validator import RuleValidator
from tools.run_logger import RunLogger
from tools.ud_loader import UDLoader

SAMPLE_CONLLU = """# sent_id = s-1
# text = градомь домомь
1\tградомь\tградъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tдомомь\tдомъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t1\tconj\t_\t_
"""


# Build a fresh MCPToolServer instance and clean resources for tests.
def _make_server(tmp_path: Path) -> tuple[MCPToolServer, ArtefactStore, RunLogger]:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_CONLLU, split="train"))
    logger = RunLogger(run_id="run-2026-12-17-01", logs_dir=tmp_path)
    store = ArtefactStore(db_path=tmp_path / "mcp_artefacts.db")
    server = MCPToolServer(
        corpus_search=CorpusSearch(agent_sents),
        code_sandbox=CodeSandbox(timeout_seconds=2.0),
        rule_validator=RuleValidator(),
        artefact_tools=ArtefactTools(store=store),
        logger=logger,
    )
    return server, store, logger


# Verify MCP server lists expected tools with schemas, executes calls safely, and logs invocations.
def test_mcp_server_tool_listing_and_calls(tmp_path: Path) -> None:
    server, store, logger = _make_server(tmp_path)

    try:
        tools = server.list_tools()
        tool_names = [t["name"] for t in tools]
        assert tool_names == sorted(tool_names)
        assert "corpus_search" in tool_names
        assert "group_by_form_key" in tool_names
        assert "run_code" in tool_names
        assert "validate_rule" in tool_names
        assert "add_or_update_lexicon" in tool_names

        corpus_meta = next(t for t in tools if t["name"] == "corpus_search")
        assert "query" in corpus_meta["arguments"]
        assert "query" in corpus_meta["input_schema"]["required"]

        search_res = server.call_tool("corpus_search", {"query": "омь", "match_mode": "suffix"})
        assert search_res["ok"] is True
        assert search_res["error"] is None
        assert len(search_res["result"]) == 2

        grouped_res = server.call_tool("group_by_form_key", {})
        assert grouped_res["ok"] is True
        assert grouped_res["result"]["градомь"] == ["градомь"]
        assert grouped_res["result"]["домомь"] == ["домомь"]

        lex_res = server.call_tool(
            "add_or_update_lexicon",
            {"lemma": "домъ", "upos": "NOUN", "meaning_en": "house", "confidence": 0.9},
        )
        assert lex_res["ok"] is True
        assert lex_res["result"]["lemma_id"] == "L00001"

        unknown_res = server.call_tool("non_existent_tool", {})
        assert unknown_res["ok"] is False
        assert unknown_res["result"] is None
        assert "Unknown tool" in (unknown_res["error"] or "")

        assert len(logger.read_events()) == 4
    finally:
        store.close()


# Verify typed FastMCP callables expose real parameter names instead of a single kwargs wrapper.
def test_typed_fastmcp_callable_signature_and_invocation() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    def _fake_invoke(name: str, payload: dict[str, Any]) -> dict[str, Any]:
        recorded.append((name, payload))
        return {"ok": True, "tool_name": name, "result": payload, "error": None}

    fn = _build_typed_fastmcp_callable(
        tool_name="corpus_search",
        description="Search tokens",
        properties={
            "query": {"type": "string", "description": "Query string"},
            "limit": {"type": "integer", "default": 100, "description": "Max hits"},
        },
        required_fields=["query"],
        invoker=_fake_invoke,
    )
    sig = inspect.signature(fn)
    assert "kwargs" not in sig.parameters
    assert "query" in sig.parameters
    assert "limit" in sig.parameters

    res = fn(query="рече")
    assert res["ok"] is True
    assert recorded == [("corpus_search", {"query": "рече", "limit": 100})]


# Verify tool handler exceptions, missing mcp<2 runtime error, and nested serialization.
def test_mcp_server_error_handling_and_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server, store, _ = _make_server(tmp_path)

    try:
        missing_arg_res = server.call_tool("corpus_search", {})
        assert missing_arg_res["ok"] is False
        assert missing_arg_res["result"] is None
        assert "KeyError" in (missing_arg_res["error"] or "")

        monkeypatch.setattr("tools.mcp_server.FastMCP", None)
        with pytest.raises(RuntimeError, match="mcp<2"):
            server.build_fastmcp_server()
        with pytest.raises(RuntimeError, match="mcp<2"):
            server.run()

        nested = {
            "items": [server.corpus_search.sentences[0].tokens[0]],
            "pair": (1, 2),
        }
        serialized = _serialize_value(nested)
        assert serialized["pair"] == [1, 2]
        assert serialized["items"][0]["form"] == "градомь"
    finally:
        store.close()


# Verify default server factory defaults UD corpus to train split and initializes cleanly.
def test_create_default_mcp_server(tmp_path: Path) -> None:
    assert DEFAULT_TRAIN_UD_PATH.name == "cu_proiel-ud-train.conllu"
    server, store = create_default_mcp_server(
        ud_path=tmp_path / "missing.conllu",
        db_path=tmp_path / "default_artefacts.db",
        logs_dir=tmp_path / "logs",
    )
    try:
        assert len(server.list_tools()) >= 15
        assert server.corpus_search.sentences == []
    finally:
        if store is not None:
            store.close()