from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from tools.artefact_tools import ArtefactTools
from tools.code_sandbox import CodeSandbox
from tools.corpus_search import CorpusSearch
from tools.rule_validator import RuleValidator
from tools.run_logger import RunLogger

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
except ImportError:
    FastMCP = None  # type: ignore[assignment, misc]


# Convert dataclasses and nested structures into plain JSON-serializable Python objects.
def _serialize_value(val: Any) -> Any:
    if is_dataclass(val) and not isinstance(val, type):
        return asdict(val)
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_serialize_value(item) for item in val]
    return val


class MCPToolServer:
    """Exposes corpus, sandbox, rule validation, and artefact tools via MCP-compatible handlers."""

    # Initialize the tool registry with existing agent-safe tools and optional logger.
    def __init__(
        self,
        corpus_search: CorpusSearch,
        code_sandbox: CodeSandbox,
        rule_validator: RuleValidator,
        artefact_tools: ArtefactTools,
        logger: RunLogger | None = None,
        server_name: str = "ocs-agentic-nlp-tools",
    ) -> None:
        self.corpus_search = corpus_search
        self.code_sandbox = code_sandbox
        self.rule_validator = rule_validator
        self.artefact_tools = artefact_tools
        self.logger = logger
        self.server_name = server_name
        self._handlers = self._build_handlers()

    # Map each exposed tool name to its execution callable.
    def _build_handlers(self) -> dict[str, Any]:
        return {
            "corpus_search": lambda args: self.corpus_search.search(
                query=args["query"],
                match_mode=args.get("match_mode", "contains"),
                use_normalized=args.get("use_normalized", True),
                limit=args.get("limit", 100),
            ),
            "words_ending_with": lambda args: self.corpus_search.words_ending_with(
                suffix=args["suffix"],
                use_normalized=args.get("use_normalized", True),
            ),
            "group_by_prefix": lambda args: self.corpus_search.group_by_prefix(
                prefix_len=args.get("prefix_len", 3),
                use_normalized=args.get("use_normalized", True),
            ),
            "count_suffixes": lambda args: self.corpus_search.count_suffixes(
                suffix_len=args.get("suffix_len", 2),
                use_normalized=args.get("use_normalized", True),
            ),
            "run_code": lambda args: self.code_sandbox.run_code(
                code=args["code"],
                context_data=args.get("context_data"),
            ),
            "validate_rule": lambda args: self.rule_validator.validate_rule(
                rule_name=args["rule_name"],
                rule_fn=self.rule_validator.compile_rule_code(
                    code=args["rule_code"],
                    fn_name=args.get("fn_name", "lemmatize_rule"),
                ),
                sentences=self.corpus_search.sentences,
                use_normalized=args.get("use_normalized", True),
                sample_limit=args.get("sample_limit", 10),
                error_limit=args.get("error_limit", 10),
            ),
            "add_or_update_lexicon": lambda args: self.artefact_tools.add_or_update_lexicon(
                lemma=args["lemma"],
                lemma_id=args.get("lemma_id"),
                upos=args.get("upos", ""),
                feats=args.get("feats", ""),
                meaning_ru=args.get("meaning_ru", ""),
                meaning_en=args.get("meaning_en", ""),
                attested_forms=args.get("attested_forms"),
                form_analyses=args.get("form_analyses"),
                confidence=args.get("confidence", 0.0),
                evidence_ids=args.get("evidence_ids"),
                run_id=args.get("run_id"),
            ),
            "get_lexicon": lambda args: self.artefact_tools.get_lexicon(
                lemma_id=args["lemma_id"],
            ),
            "search_lexicon": lambda args: self.artefact_tools.search_lexicon(
                lemma_query=args.get("lemma_query"),
                upos=args.get("upos"),
            ),
            "add_or_update_ending": lambda args: self.artefact_tools.add_or_update_ending(
                ending=args["ending"],
                ending_id=args.get("ending_id"),
                upos=args.get("upos", ""),
                lemma_class=args.get("lemma_class", ""),
                feats=args.get("feats", ""),
                examples=args.get("examples"),
                evidence_ids=args.get("evidence_ids"),
                confidence=args.get("confidence", 0.0),
                run_id=args.get("run_id"),
            ),
            "get_ending": lambda args: self.artefact_tools.get_ending(
                ending_id=args["ending_id"],
            ),
            "search_endings": lambda args: self.artefact_tools.search_endings(
                ending_query=args.get("ending_query"),
                upos=args.get("upos"),
                feats=args.get("feats"),
            ),
            "add_or_update_rule": lambda args: self.artefact_tools.add_or_update_rule(
                name=args["name"],
                rule_id=args.get("rule_id"),
                description=args.get("description", ""),
                code_or_spec=args.get("code_or_spec", ""),
                confidence=args.get("confidence", 0.0),
                evidence_ids=args.get("evidence_ids"),
                run_id=args.get("run_id"),
            ),
            "get_rule": lambda args: self.artefact_tools.get_rule(
                rule_id=args["rule_id"],
            ),
            "get_artefact_history": lambda args: self.artefact_tools.get_artefact_history(
                artefact_id=args.get("artefact_id"),
            ),
        }

    # Return metadata for all tools exposed by this server.
    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": name, "description": f"Execute {name} tool."}
            for name in sorted(self._handlers.keys())
        ]
    
    # Invoke a registered tool by name and return a structured result payload.
    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = dict(arguments or {})
        if tool_name not in self._handlers:
            error_msg = f"Unknown tool: {tool_name}"
            if self.logger:
                self.logger.log_tool_call(
                    tool_name=f"mcp:{tool_name}",
                    inputs=payload,
                    output=None,
                    duration_ms=0.0,
                    error=error_msg,
                )
            return {
                "ok": False,
                "tool_name": tool_name,
                "result": None,
                "error": error_msg,
            }

        # Execute the underlying tool handler and serialize its return value.
        def _run() -> dict[str, Any]:
            try:
                raw_out = self._handlers[tool_name](payload)
                return {
                    "ok": True,
                    "tool_name": tool_name,
                    "result": _serialize_value(raw_out),
                    "error": None,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "tool_name": tool_name,
                    "result": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

        if self.logger:
            with self.logger.track_tool(f"mcp:{tool_name}", payload) as ctx:
                response = _run()
                ctx["output"] = response["result"]
                if response["error"]:
                    ctx["error"] = response["error"]
                return response
        return _run()

    # Build a FastMCP server instance if the official mcp package is installed.
    def build_fastmcp_server(self) -> Any:
        if FastMCP is None:
            raise RuntimeError("The 'mcp' package is not installed in this environment.")
        app = FastMCP(self.server_name)

        for name in self._handlers:
            # Register each tool wrapper dynamically on FastMCP.
            def _make_tool(t_name: str):
                def _tool_fn(**kwargs: Any) -> dict[str, Any]:
                    return self.call_tool(t_name, kwargs)

                _tool_fn.__name__ = t_name
                return _tool_fn

            app.tool()(_make_tool(name))
        return app