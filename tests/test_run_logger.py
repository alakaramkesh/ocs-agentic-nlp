import re
from pathlib import Path

from tools.run_logger import RunLogger


# Verify run IDs follow the run-YYYY-MM-DD-NN format and increment sequentially.
def test_run_id_format_and_increment(tmp_path: Path) -> None:
    logger1 = RunLogger(logs_dir=tmp_path)
    logger1.log_run_start({"model": "gpt-5", "temperature": 0.0})

    logger2 = RunLogger(logs_dir=tmp_path)
    logger2.log_run_start({"model": "qwen3-8b", "temperature": 0.0})

    assert re.fullmatch(r"run-\d{4}-\d{2}-\d{2}-\d{2}", logger1.run_id)
    assert logger1.run_id.endswith("-01")
    assert logger2.run_id.endswith("-02")


# Verify tool calls, model calls, hypotheses, artefact changes, and summaries are written to JSONL.
def test_logging_events_and_track_tool(tmp_path: Path) -> None:
    logger = RunLogger(run_id="run-2026-12-09-01", logs_dir=tmp_path)
    logger.log_run_start({"model": "gpt-5", "prompt_version": "v1"})

    with logger.track_tool("corpus_search", {"query": "омь"}, cost_usd=0.001) as ctx:
        ctx["output"] = ["градомь", "домомь"]

    logger.log_model_call(
        model="gpt-5",
        provider="openai",
        duration_ms=420.0,
        prompt_tokens=150,
        completion_tokens=45,
        cost_usd=0.004,
    )
    logger.log_hypothesis(
        hypothesis="-омь marks instrumental singular",
        status="accepted",
        confidence=0.9,
        evidence=["s-1"],
    )
    logger.log_artefact_change(
        artefact_type="ending",
        artefact_id="E00001",
        action="insert",
        cost_usd=0.002,
    )
    logger.log_run_end(status="completed", total_duration_ms=545.5, total_cost_usd=0.007)

    events = logger.read_events()
    assert [e["event_type"] for e in events] == [
        "run_start",
        "tool_call",
        "model_call",
        "hypothesis",
        "artefact_change",
        "run_end",
    ]
    assert events[1]["output"] == ["градомь", "домомь"]
    assert events[1]["duration_ms"] >= 0.0
    assert events[2]["prompt_tokens"] == 150