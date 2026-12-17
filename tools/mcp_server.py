from __future__ import annotations

import argparse
import inspect
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from tools.artefact_store import ArtefactStore
from tools.artefact_tools import ArtefactTools
from tools.code_sandbox import CodeSandbox
from tools.corpus_search import CorpusSearch
from tools.rule_validator import RuleValidator
from tools.run_logger import RunLogger
from tools.ud_loader import UDLoader

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
except ImportError:
    FastMCP = None  # type: ignore[assignment, misc]

DEFAULT_TRAIN_UD_PATH = Path("data/raw/ud/cu_proiel-ud-train.conllu")

_JSON_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "corpus_search": {
        "description": "Search UD corpus tokens by exact, prefix, suffix, or substring mode.",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "Search string to match against token forms."},
            "match_mode": {
                "type": "string",
                "default": "contains",
                "enum": ["exact", "prefix", "suffix", "contains"],
                "description": "Matching strategy: exact, prefix, suffix, or contains.",
            },
            "use_normalized": {
                "type": "boolean",
                "default": True,
                "description": "Whether to search normalized forms instead of raw forms.",
            },
            "limit": {
                "type": "integer",
                "default": 100,
                "description": "Maximum number of matching hits to return.",
            },
        },
    },
    "words_ending_with": {
        "description": "Return sorted distinct word forms ending with the given suffix.",
        "required": ["suffix"],
        "properties": {
            "suffix": {"type": "string", "description": "Target trailing substring."},
            "use_normalized": {
                "type": "boolean",
                "default": True,
                "description": "Whether to inspect normalized forms.",
            },
        },
    },
    "group_by_prefix": {
        "description": "Group distinct word forms sharing a prefix of length prefix_len.",
        "required": [],
        "properties": {
            "prefix_len": {
                "type": "integer",
                "default": 3,
                "description": "Character length of the prefix key.",
            },
            "use_normalized": {
                "type": "boolean",
                "default": True,
                "description": "Whether to inspect normalized forms.",
            },
        },
    },
    "count_suffixes": {
        "description": "Count frequencies of trailing substrings of length suffix_len.",
        "required": [],
        "properties": {
            "suffix_len": {
                "type": "integer",
                "default": 2,
                "description": "Character length of the suffix key.",
            },
            "use_normalized": {
                "type": "boolean",
                "default": True,
                "description": "Whether to inspect normalized forms.",
            },
        },
    },
    "group_by_form_key": {
        "description": "Group distinct corpus forms by canonical OCSNormalizer.form_key.",
        "required": [],
        "properties": {
            "use_normalized": {
                "type": "boolean",
                "default": False,
                "description": "Whether to compute form_key from normalized_form instead of raw form.",
            },
        },
    },
    "run_code": {
        "description": "Execute a restricted Python snippet in a timeout-guarded subprocess.",
        "required": ["code"],
        "properties": {
            "code": {"type": "string", "description": "Python code assigning output to `result`."},
            "context_data": {
                "type": "object",
                "default": None,
                "description": "Optional dictionary bound to `data` inside the sandbox.",
            },
        },
    },
    "validate_rule": {
        "description": "Compile and validate a candidate rule function over corpus forms.",
        "required": ["rule_name", "rule_code"],
        "properties": {
            "rule_name": {"type": "string", "description": "Identifier for the rule being validated."},
            "rule_code": {
                "type": "string",
                "description": "Python source defining lemmatize_rule(form) or apply_rule(form).",
            },
            "fn_name": {
                "type": "string",
                "default": "lemmatize_rule",
                "description": "Target callable name inside rule_code.",
            },
            "use_normalized": {
                "type": "boolean",
                "default": True,
                "description": "Whether to validate over normalized forms.",
            },
            "sample_limit": {
                "type": "integer",
                "default": 10,
                "description": "Maximum number of sample transformations to include.",
            },
            "error_limit": {
                "type": "integer",
                "default": 10,
                "description": "Maximum number of rule execution errors to include.",
            },
        },
    },
    "add_or_update_lexicon": {
        "description": "Insert or update a lexicon entry in ArtefactStore.",
        "required": ["lemma"],
        "properties": {
            "lemma": {"type": "string", "description": "Canonical lemma string."},
            "lemma_id": {"type": "string", "default": None, "description": "Existing ID to update, if any."},
            "upos": {"type": "string", "default": "", "description": "Universal POS tag."},
            "feats": {"type": "string", "default": "", "description": "Morphological features string."},
            "meaning_ru": {"type": "string", "default": "", "description": "Russian gloss/meaning."},
            "meaning_en": {"type": "string", "default": "", "description": "English gloss/meaning."},
            "attested_forms": {"type": "array", "default": None, "description": "Attested word forms."},
            "form_analyses": {"type": "array", "default": None, "description": "Per-form morphological analyses."},
            "confidence": {"type": "number", "default": 0.0, "description": "Confidence score in [0, 1]."},
            "evidence_ids": {"type": "array", "default": None, "description": "Supporting corpus evidence IDs."},
            "run_id": {"type": "string", "default": None, "description": "Associated run identifier."},
        },
    },
    "get_lexicon": {
        "description": "Fetch a single lexicon entry by lemma_id.",
        "required": ["lemma_id"],
        "properties": {
            "lemma_id": {"type": "string", "description": "Lexicon entry ID (e.g. L00001)."},
        },
    },
    "search_lexicon": {
        "description": "Search lexicon entries by lemma substring and/or UPOS tag.",
        "required": [],
        "properties": {
            "lemma_query": {"type": "string", "default": None, "description": "Substring filter for lemma."},
            "upos": {"type": "string", "default": None, "description": "UPOS tag filter."},
        },
    },
    "add_or_update_ending": {
        "description": "Insert or update a morphological ending entry in ArtefactStore.",
        "required": ["ending"],
        "properties": {
            "ending": {"type": "string", "description": "Morphological ending string."},
            "ending_id": {"type": "string", "default": None, "description": "Existing ending ID to update."},
            "upos": {"type": "string", "default": "", "description": "Universal POS tag."},
            "lemma_class": {"type": "string", "default": "", "description": "Inflectional or stem class."},
            "feats": {"type": "string", "default": "", "description": "Morphological features string."},
            "examples": {"type": "array", "default": None, "description": "Example forms exhibiting this ending."},
            "evidence_ids": {"type": "array", "default": None, "description": "Supporting evidence IDs."},
            "confidence": {"type": "number", "default": 0.0, "description": "Confidence score in [0, 1]."},
            "run_id": {"type": "string", "default": None, "description": "Associated run identifier."},
        },
    },
    "get_ending": {
        "description": "Fetch a single morphological ending entry by ending_id.",
        "required": ["ending_id"],
        "properties": {
            "ending_id": {"type": "string", "description": "Ending entry ID."},
        },
    },
    "search_endings": {
        "description": "Search morphological endings by ending substring, UPOS, or features.",
        "required": [],
        "properties": {
            "ending_query": {"type": "string", "default": None, "description": "Substring filter for ending."},
            "upos": {"type": "string", "default": None, "description": "UPOS tag filter."},
            "feats": {"type": "string", "default": None, "description": "Morphological features filter."},
        },
    },
    "add_or_update_rule": {
        "description": "Insert or update a candidate rule entry in ArtefactStore.",
        "required": ["name"],
        "properties": {
            "name": {"type": "string", "description": "Rule name."},
            "rule_id": {"type": "string", "default": None, "description": "Existing rule ID to update."},
            "description": {"type": "string", "default": "", "description": "Human-readable rule summary."},
            "code_or_spec": {"type": "string", "default": "", "description": "Rule implementation or specification."},
            "confidence": {"type": "number", "default": 0.0, "description": "Confidence score in [0, 1]."},
            "evidence_ids": {"type": "array", "default": None, "description": "Supporting evidence IDs."},
            "run_id": {"type": "string", "default": None, "description": "Associated run identifier."},
        },
    },
    "get_rule": {
        "description": "Fetch a single candidate rule entry by rule_id.",
        "required": ["rule_id"],
        "properties": {
            "rule_id": {"type": "string", "description": "Rule entry ID."},
        },
    },
    "get_artefact_history": {
        "description": "Retrieve artefact version history, optionally filtered by artefact_id.",
        "required": [],
        "properties": {
            "artefact_id": {"type": "string", "default": None, "description": "Optional artefact ID filter."},
        },
    },
}


# Convert dataclasses and nested structures into plain JSON-serializable Python objects.
def _serialize_value(val: Any) -> Any:
    if is_dataclass(val) and not isinstance(val, type):
        return asdict(val)
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_serialize_value(item) for item in val]
    return val


# Build an explicit typed callable for FastMCP from tool schema definitions without external deps.
def _build_typed_fastmcp_callable(
    tool_name: str,
    description: str,
    properties: dict[str, dict[str, Any]],
    required_fields: list[str],
    invoker: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> Callable[..., dict[str, Any]]:
    required_set = set(required_fields)
    sig_params: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {"return": dict[str, Any]}
    defaults_map: dict[str, Any] = {}

    for param_name, spec in properties.items():
        json_type = spec.get("type", "string")
        base_py_type = _JSON_TYPE_MAP.get(json_type, Any)
        has_default = "default" in spec
        default_val = spec.get("default") if has_default else None

        if param_name in required_set and not has_default:
            py_annotation = base_py_type
            sig_params.append(
                inspect.Parameter(
                    param_name,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    annotation=py_annotation,
                )
            )
        else:
            py_annotation = Optional[base_py_type] if default_val is None else base_py_type
            defaults_map[param_name] = default_val
            sig_params.append(
                inspect.Parameter(
                    param_name,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    default=default_val,
                    annotation=py_annotation,
                )
            )
        annotations[param_name] = py_annotation

    # Execute the registered tool using explicit keyword arguments instead of a kwargs wrapper.
    def _typed_tool(**kwargs: Any) -> dict[str, Any]:
        for req_name in required_set:
            if req_name not in kwargs or kwargs[req_name] is None:
                raise KeyError(req_name)
        merged: dict[str, Any] = {**defaults_map, **kwargs}
        payload = {
            k: v
            for k, v in merged.items()
            if v is not None or k in required_set
        }
        return invoker(tool_name, payload)

    _typed_tool.__name__ = tool_name
    _typed_tool.__doc__ = description
    _typed_tool.__annotations__ = annotations
    _typed_tool.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=sig_params,
        return_annotation=dict[str, Any],
    )
    return _typed_tool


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
    def _build_handlers(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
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
            "group_by_form_key": lambda args: self.corpus_search.group_by_form_key(
                use_normalized=args.get("use_normalized", False),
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

    # Return metadata and argument schemas for all tools exposed by this server.
    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for name in sorted(self._handlers.keys()):
            schema = _TOOL_SCHEMAS.get(
                name,
                {
                    "description": f"Execute {name} tool.",
                    "required": [],
                    "properties": {},
                },
            )
            tools.append(
                {
                    "name": name,
                    "description": schema["description"],
                    "arguments": schema["properties"],
                    "input_schema": {
                        "type": "object",
                        "properties": schema["properties"],
                        "required": list(schema["required"]),
                    },
                }
            )
        return tools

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

    # Build a FastMCP server instance using explicit tool argument schemas (requires mcp<2).
    def build_fastmcp_server(self) -> Any:
        if FastMCP is None or not hasattr(FastMCP, "tool"):
            raise RuntimeError(
                "Compatible FastMCP (<2) is not available in this environment. "
                "Install `pip install \"mcp<2\"` (e.g. 1.30) and use MCPToolServer.call_tool() "
                "for in-process calls."
            )
        app = FastMCP(self.server_name)

        for tool_meta in self.list_tools():
            typed_fn = _build_typed_fastmcp_callable(
                tool_name=tool_meta["name"],
                description=tool_meta["description"],
                properties=tool_meta["input_schema"]["properties"],
                required_fields=tool_meta["input_schema"]["required"],
                invoker=self.call_tool,
            )
            app.tool(name=tool_meta["name"], description=tool_meta["description"])(typed_fn)
        return app

    # Run the FastMCP server using the requested transport (default: stdio).
    def run(self, transport: str = "stdio", **kwargs: Any) -> Any:
        app = self.build_fastmcp_server()
        return app.run(transport=transport, **kwargs)


# Build an MCPToolServer wired to local corpus/artefact paths, defaulting UD to train.
def create_default_mcp_server(
    ud_path: str | Path | None = None,
    db_path: str | Path | None = None,
    logs_dir: str | Path | None = None,
    server_name: str = "ocs-agentic-nlp-tools",
) -> tuple[MCPToolServer, ArtefactStore | None]:
    resolved_db = Path(
        db_path or os.environ.get("OCS_ARTEFACT_DB", "data/artefacts.db")
    )
    resolved_logs = Path(
        logs_dir or os.environ.get("OCS_LOGS_DIR", "logs")
    )
    logger = RunLogger(logs_dir=resolved_logs)
    resolved_db.parent.mkdir(parents=True, exist_ok=True)
    store = ArtefactStore(db_path=resolved_db)

    sentences = []
    candidate_ud = Path(ud_path) if ud_path else DEFAULT_TRAIN_UD_PATH
    if candidate_ud.exists():
        loader = UDLoader()
        raw_text = candidate_ud.read_text(encoding="utf-8")
        split_name = "dev" if "dev" in candidate_ud.stem else "train"
        sentences = loader.to_agent_view(loader.parse_conllu(raw_text, split=split_name))

    server = MCPToolServer(
        corpus_search=CorpusSearch(sentences=sentences, logger=logger),
        code_sandbox=CodeSandbox(timeout_seconds=2.0, logger=logger),
        rule_validator=RuleValidator(logger=logger),
        artefact_tools=ArtefactTools(store=store, logger=logger),
        logger=logger,
        server_name=server_name,
    )
    return server, store


# CLI entry point allowing direct execution as an MCP server process.
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the OCS Agentic NLP MCP server.")
    parser.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    parser.add_argument(
        "--ud-path",
        default=str(DEFAULT_TRAIN_UD_PATH),
        help="Path to UD CoNLL-U corpus (defaults to train split).",
    )
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--logs-dir", default=None)
    args = parser.parse_args(argv)

    server, store = create_default_mcp_server(
        ud_path=args.ud_path,
        db_path=args.db_path,
        logs_dir=args.logs_dir,
    )
    try:
        server.run(transport=args.transport)
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()