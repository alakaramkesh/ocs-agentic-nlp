from __future__ import annotations

import multiprocessing
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from tools.run_logger import RunLogger

_BLOCKED_BUILTINS = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "help",
        "memoryview",
    }
)


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of running agent-supplied Python code in the sandbox."""

    ok: bool
    result: Any = None
    error: str | None = None
    duration_ms: float = 0.0


# Execute user code in a worker process and send back the return value or error.
def _worker_exec(
    code: str,
    context_data: dict[str, Any],
    conn: multiprocessing.connection.Connection,
) -> None:
    try:
        builtins_obj = __builtins__
        raw_builtins = (
            builtins_obj if isinstance(builtins_obj, dict) else builtins_obj.__dict__
        )
        safe_builtins = {
            name: val
            for name, val in raw_builtins.items()
            if name not in _BLOCKED_BUILTINS
        }
        sandbox_globals: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "data": context_data,
            "result": None,
            "re": re,
            "Counter": Counter,
            "defaultdict": defaultdict,
        }
        exec(code, sandbox_globals, sandbox_globals)
        conn.send({"ok": True, "result": sandbox_globals.get("result"), "error": None})
    except Exception as exc:
        conn.send({"ok": False, "result": None, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


class CodeSandbox:
    """Sandboxed runner with timeout and restricted builtins for agent test scripts."""

    # Initialize the sandbox with a positive timeout in seconds and an optional run logger.
    def __init__(
        self,
        timeout_seconds: float = 2.0,
        logger: RunLogger | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        self.logger = logger

    # Run a Python snippet with optional input data and return a SandboxResult.
    def run_code(
        self,
        code: str,
        context_data: dict[str, Any] | None = None,
    ) -> SandboxResult:
        payload_data = dict(context_data or {})
        inputs = {"timeout_seconds": self.timeout_seconds, "has_context": bool(payload_data)}

        if self.logger:
            with self.logger.track_tool("code_sandbox", inputs) as ctx:
                res = self._execute_isolated(code, payload_data)
                ctx["output"] = asdict(res)
                if res.error:
                    ctx["error"] = res.error
                return res
        return self._execute_isolated(code, payload_data)

    # Spawn a child process to enforce timeout and isolate execution state.
    def _execute_isolated(self, code: str, context_data: dict[str, Any]) -> SandboxResult:
        start = time.perf_counter()
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_worker_exec,
            args=(code, context_data, child_conn),
        )
        proc.start()
        child_conn.close()

        proc.join(timeout=self.timeout_seconds)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if proc.is_alive():
            proc.terminate()
            proc.join()
            parent_conn.close()
            return SandboxResult(
                ok=False,
                error=f"TimeoutError: execution exceeded {self.timeout_seconds}s",
                duration_ms=round(elapsed_ms, 3),
            )

        try:
            if parent_conn.poll():
                msg = parent_conn.recv()
                return SandboxResult(
                    ok=bool(msg.get("ok")),
                    result=msg.get("result"),
                    error=msg.get("error"),
                    duration_ms=round(elapsed_ms, 3),
                )
        finally:
            parent_conn.close()

        return SandboxResult(
            ok=False,
            error="SandboxError: worker exited without returning a result",
            duration_ms=round(elapsed_ms, 3),
        )