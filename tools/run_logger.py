from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class RunLogger:
    """Structured JSONL logger for agent runs, tool calls, model calls, hypotheses, and costs."""

    # Initialize the logger with a run ID (generated if omitted) and log directory.
    def __init__(
        self,
        run_id: str | None = None,
        logs_dir: str | Path = "logs",
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or self._generate_run_id()
        self.log_path = self.logs_dir / f"{self.run_id}.jsonl"

    # Generate the next sequential run ID in the run-YYYY-MM-DD-NN format for today.
    def _generate_run_id(self) -> str:
        date_prefix = datetime.now(timezone.utc).strftime("run-%Y-%m-%d")
        existing = sorted(self.logs_dir.glob(f"{date_prefix}-*.jsonl"))
        max_num = 0
        for path in existing:
            suffix = path.stem.rsplit("-", 1)[-1]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
        return f"{date_prefix}-{max_num + 1:02d}"

    # Return the current UTC timestamp in ISO format.
    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # Append a single JSON record line to the run's JSONL log file.
    def _append_event(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        record = {
            "timestamp": self._now_iso(),
            "run_id": self.run_id,
            "event_type": event_type,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    # Log initial run metadata such as model version, temperature, prompt version, and seed.
    def log_run_start(self, settings: dict[str, Any]) -> dict[str, Any]:
        return self._append_event("run_start", {"settings": settings})

    # Log a single tool invocation with inputs, output, duration, and optional cost.
    def log_tool_call(
        self,
        tool_name: str,
        inputs: dict[str, Any],
        output: Any,
        duration_ms: float,
        cost_usd: float = 0.0,
        error: str | None = None,
    ) -> dict[str, Any]:
        return self._append_event(
            "tool_call",
            {
                "tool_name": tool_name,
                "inputs": inputs,
                "output": output,
                "duration_ms": round(duration_ms, 3),
                "cost_usd": cost_usd,
                "error": error,
            },
        )

    # Log an LLM API or local endpoint call with token counts, latency, and cost.
    def log_model_call(
        self,
        model: str,
        provider: str,
        duration_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        error: str | None = None,
    ) -> dict[str, Any]:
        return self._append_event(
            "model_call",
            {
                "model": model,
                "provider": provider,
                "duration_ms": round(duration_ms, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cost_usd": cost_usd,
                "error": error,
            },
        )

    # Log a morphological or linguistic hypothesis proposed or tested during a run.
    def log_hypothesis(
        self,
        hypothesis: str,
        status: str,
        confidence: float | None = None,
        evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._append_event(
            "hypothesis",
            {
                "hypothesis": hypothesis,
                "status": status,
                "confidence": confidence,
                "evidence": evidence or [],
            },
        )

    # Log an artefact creation or update event with optional token/monetary cost.
    def log_artefact_change(
        self,
        artefact_type: str,
        artefact_id: str,
        action: str,
        details: dict[str, Any] | None = None,
        cost_usd: float = 0.0,
    ) -> dict[str, Any]:
        return self._append_event(
            "artefact_change",
            {
                "artefact_type": artefact_type,
                "artefact_id": artefact_id,
                "action": action,
                "details": details or {},
                "cost_usd": cost_usd,
            },
        )

    # Log run completion along with total duration and total cost summary.
    def log_run_end(
        self,
        status: str = "completed",
        total_duration_ms: float = 0.0,
        total_cost_usd: float = 0.0,
        summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._append_event(
            "run_end",
            {
                "status": status,
                "total_duration_ms": round(total_duration_ms, 3),
                "total_cost_usd": total_cost_usd,
                "summary": summary or {},
            },
        )

    # Measure execution time of a block and automatically record a tool_call event.
    @contextmanager
    def track_tool(
        self,
        tool_name: str,
        inputs: dict[str, Any],
        cost_usd: float = 0.0,
    ) -> Iterator[dict[str, Any]]:
        state: dict[str, Any] = {"output": None, "error": None}
        start = time.perf_counter()
        try:
            yield state
        except Exception as exc:
            state["error"] = str(exc)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.log_tool_call(
                tool_name=tool_name,
                inputs=inputs,
                output=state["output"],
                duration_ms=elapsed_ms,
                cost_usd=cost_usd,
                error=state["error"],
            )

    # Read and return all logged JSONL records for this run in chronological order.
    def read_events(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    events.append(json.loads(stripped))
        return events