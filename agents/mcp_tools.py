"""The agent's tools through Ala's MCP server (task M2-A4b).

The agent no longer calls Ala's tools as Python objects in its own process. It starts Ala's
server (`python -m tools.mcp_server`) as a separate process and talks to it over MCP (stdio),
like any MCP client would:

    corpus_search            example sentences for a form             (Agent.contexts)
    search_lexicon           entries already in the lexicon            (merging, export)
    add_or_update_lexicon    save an entry                             (Agent.save, save_seed)
    add_or_update_ending     save an ending pattern                    (Agent.save)

McpCorpus and McpArtefactTools offer the same methods as Ala's CorpusSearch and ArtefactTools,
so the agent's code is the same with either (induce_lexicon.py --tools mcp | direct). The
server reads only the WORDS of UD train (UDLoader.to_agent_view) and writes the run's lexicon
database. Every call is logged in the agent's run log as "mcp:<tool>", and the server keeps
its own log in logs/mcp/<run ID>/.

Needs the mcp package, version 1:  pip install "mcp<2"
"""

import asyncio
import concurrent.futures
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent
TRAIN = REPO / "data" / "raw" / "ud" / "cu_proiel-ud-train.conllu"


class McpError(RuntimeError):
    """A tool call through MCP failed (the server's own error message is included)."""


class McpConnection:
    """Starts Ala's MCP server as a separate process and calls its tools, one at a time.

    The MCP client is asynchronous; it runs in a background thread with its own event loop,
    so the agent can call `conn.call("corpus_search", query=...)` like a normal function.
    """

    def __init__(self, db_path, logs_dir, ud_path=TRAIN, timeout=120, startup_timeout=300):
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise SystemExit('The mcp package is missing: run  pip install "mcp<2"  (with the .venv on).') from exc
        if not Path(ud_path).exists():   # Ala's server would start with an empty corpus
            raise McpError(f"No UD file at {ud_path}: run  python data/download_ud.py  first.")
        self._client = (ClientSession, StdioServerParameters, stdio_client)
        self.params = {"ud_path": str(ud_path), "db_path": str(db_path), "logs_dir": str(logs_dir)}
        self.timeout = timeout
        self.tool_names = []
        self._ready = concurrent.futures.Future()
        self._done = concurrent.futures.Future()
        self._loop = asyncio.new_event_loop()
        self._queue = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        try:
            self._ready.result(timeout=startup_timeout)
        except Exception as exc:  # the server did not start: show why, from its own messages
            log = Path(self.params["logs_dir"]) / "server_stderr.log"
            tail = log.read_text(encoding="utf-8")[-1500:] if log.exists() else ""
            raise McpError(f"Ala's MCP server did not start ({type(exc).__name__}: {exc}).\n"
                           f"Its last messages ({log}):\n{tail}") from exc

    # -- background thread ------------------------------------------------------------------
    def _run(self):
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001  (reported to the caller, never swallowed)
            if not self._ready.done():
                self._ready.set_exception(exc)
            if not self._done.done():
                self._done.set_exception(exc)
        else:
            if not self._done.done():
                self._done.set_result(True)

    async def _serve(self):
        ClientSession, StdioServerParameters, stdio_client = self._client
        Path(self.params["logs_dir"]).mkdir(parents=True, exist_ok=True)
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "tools.mcp_server", "--transport", "stdio", "--ud-path", self.params["ud_path"],
                  "--db-path", self.params["db_path"], "--logs-dir", self.params["logs_dir"]],
            cwd=str(REPO))
        self._queue = asyncio.Queue()
        # the server's own messages ("Processing request of type CallToolRequest", errors) go to a
        # file next to its log, so they do not bury the agent's progress lines
        errlog = open(Path(self.params["logs_dir"]) / "server_stderr.log", "a", encoding="utf-8")
        try:
            await self._talk(stdio_client(server, errlog=errlog), ClientSession)
        finally:
            errlog.close()

    async def _talk(self, client, ClientSession):
        async with client as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self.tool_names = sorted(t.name for t in (await session.list_tools()).tools)
                self._ready.set_result(True)
                while True:
                    item = await self._queue.get()
                    if item is None:
                        break
                    name, args, fut = item
                    try:
                        fut.set_result(await session.call_tool(name, args))
                    except BaseException as exc:  # noqa: BLE001
                        fut.set_exception(exc)

    # -- what the agent uses -----------------------------------------------------------------
    def call(self, name, **args):
        """Call one tool. -> its result (Ala's server wraps it as {"ok", "result", "error"})."""
        fut = concurrent.futures.Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (name, args, fut))
        res = fut.result(timeout=self.timeout)
        text = "".join(getattr(c, "text", "") for c in (res.content or []))
        if res.isError:
            raise McpError(f"MCP tool {name} failed: {text[:500]}")
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise McpError(f"MCP tool {name} gave an answer that is not JSON: {text[:200]}") from exc
        if isinstance(data, dict) and "ok" in data and "result" in data:
            if not data["ok"]:
                raise McpError(f"MCP tool {name} failed: {data.get('error')}")
            return data["result"]
        return data

    def close(self):
        if self._queue is None or self._loop.is_closed() or not self._thread.is_alive():
            return
        self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        try:
            self._done.result(timeout=30)
        except Exception:  # noqa: BLE001  (closing: nothing left to save)
            pass
        self._thread.join(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _logged(logger, name, args, run, summarize=None):
    """Run one MCP call, logged in the agent's run log as mcp:<tool> (outputs summarised)."""
    if logger is None:
        return run()
    with logger.track_tool(f"mcp:{name}", args) as ctx:
        out = run()
        ctx["output"] = summarize(out) if summarize else out
        return out


class McpCorpus:
    """Ala's CorpusSearch.search, through MCP. Matches come back as objects with the same
    fields (sent_id, token_id, form, normalized_form, sentence_text, translation)."""

    def __init__(self, conn, logger=None):
        self.conn, self.logger = conn, logger

    def search(self, query, match_mode="contains", use_normalized=True, limit=100):
        args = {"query": query, "match_mode": match_mode, "use_normalized": use_normalized, "limit": limit}
        hits = _logged(self.logger, "corpus_search", args, lambda: self.conn.call("corpus_search", **args),
                       lambda out: [h.get("sent_id") for h in out])
        return [SimpleNamespace(**h) for h in hits]


class McpArtefactTools:
    """The ArtefactTools methods the agent uses, through MCP. `store` is the object itself, so
    code written for Ala's ArtefactTools (`tools.store.search_lexicon()`) works unchanged."""

    def __init__(self, conn, logger=None):
        self.conn, self.logger = conn, logger
        self.store = self

    def _call(self, name, args, summarize=None):
        args = {k: v for k, v in args.items() if v is not None}   # None = the tool's default
        return _logged(self.logger, name, args, lambda: self.conn.call(name, **args), summarize)

    def search_lexicon(self, lemma_query=None, upos=None):
        return self._call("search_lexicon", {"lemma_query": lemma_query, "upos": upos},
                          lambda out: [e.get("lemma_id") for e in out])

    def add_or_update_lexicon(self, **kwargs):
        return self._call("add_or_update_lexicon", kwargs)

    def add_or_update_ending(self, **kwargs):
        return self._call("add_or_update_ending", kwargs)

    def close(self):
        """The database belongs to the server; closing the connection closes it."""
