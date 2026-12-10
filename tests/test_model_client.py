from pathlib import Path
from typing import Any

import pytest

from tools.model_client import UnifiedModelClient
from tools.run_logger import RunLogger


# Verify custom transport calls return normalized ModelResponse and log usage.
def test_unified_model_client_custom_transport_and_logging(tmp_path: Path) -> None:
    logger = RunLogger(run_id="run-2026-12-10-02", logs_dir=tmp_path)

    def fake_transport(payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["model"] == "qwen3-8b"
        return {
            "model": "qwen3-8b",
            "choices": [{"message": {"content": "отьць"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    client = UnifiedModelClient(
        model="qwen3-8b",
        provider="local",
        base_url="http://localhost:8000/v1",
        logger=logger,
        transport=fake_transport,
    )
    resp = client.generate("Lemmatize: отъче", system_prompt="You are an OCS linguist.")

    assert resp.text == "отьць"
    assert resp.model == "qwen3-8b"
    assert resp.provider == "local"
    assert resp.prompt_tokens == 20
    assert resp.completion_tokens == 5
    assert resp.cost_usd == 0.0

    events = logger.read_events()
    assert len(events) == 1
    assert events[0]["event_type"] == "model_call"
    assert events[0]["model"] == "qwen3-8b"


# Verify mock mode works without network access and invalid timeout raises ValueError.
def test_mock_provider_and_invalid_timeout() -> None:
    client = UnifiedModelClient(model="gpt-5", provider="mock")
    resp = client.generate("домъ")
    assert "[mock:gpt-5]" in resp.text

    with pytest.raises(ValueError):
        UnifiedModelClient(timeout_seconds=-1.0)