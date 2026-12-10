from pathlib import Path

from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.code_sandbox import CodeSandbox
from tools.corpus_search import CorpusSearch
from tools.mcp_server import MCPToolServer
from tools.rule_validator import RuleValidator
from tools.run_logger import RunLogger
from tools.ud_loader import UDLoader

SAMPLE_CONLLU = """# sent_id = s-1
# text = градомь домомь
1\tградомь\tградъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tдомомь\tдомъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t1\tconj\t_\t_
"""


# Verify MCP server lists expected tools, executes calls safely, and logs invocations.
def test_mcp_server_tool_listing_and_calls(tmp_path: Path) -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_CONLLU, split="train"))
    logger = RunLogger(run_id="run-2026-12-10-01", logs_dir=tmp_path)
    store = ArtefactStore(db_path=tmp_path / "mcp_artefacts.db")

    try:
        server = MCPToolServer(
            corpus_search=CorpusSearch(agent_sents),
            code_sandbox=CodeSandbox(timeout_seconds=2.0),
            rule_validator=RuleValidator(),
            artefact_tools=ArtefactTools(store=store),
            logger=logger,
        )

        tool_names = [t["name"] for t in server.list_tools()]
        assert "corpus_search" in tool_names
        assert "run_code" in tool_names
        assert "validate_rule" in tool_names
        assert "add_or_update_lexicon" in tool_names

        search_res = server.call_tool("corpus_search", {"query": "омь", "match_mode": "suffix"})
        assert search_res["ok"] is True
        assert len(search_res["result"]) == 2

        lex_res = server.call_tool(
            "add_or_update_lexicon",
            {"lemma": "домъ", "upos": "NOUN", "meaning_en": "house", "confidence": 0.9},
        )
        assert lex_res["ok"] is True
        assert lex_res["result"]["lemma_id"] == "L00001"

        unknown_res = server.call_tool("non_existent_tool", {})
        assert unknown_res["ok"] is False
        assert "Unknown tool" in (unknown_res["error"] or "")

        assert len(logger.read_events()) == 3
    finally:
        store.close()