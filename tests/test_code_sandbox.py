from pathlib import Path

import pytest

from tools.code_sandbox import CodeSandbox
from tools.run_logger import RunLogger


# Verify valid code with input data computes and returns the expected result.
def test_sandbox_executes_valid_snippet(tmp_path: Path) -> None:
    logger = RunLogger(run_id="run-2026-12-09-01", logs_dir=tmp_path)
    sandbox = CodeSandbox(timeout_seconds=2.0, logger=logger)

    code = "result = dict(Counter(w[-3:] for w in data['words']))"
    res = sandbox.run_code(code, context_data={"words": ["градомь", "града", "домомь"]})

    assert res.ok is True
    assert res.result == {"омь": 2, "ада": 1}
    assert res.error is None
    assert len(logger.read_events()) == 1


# Verify blocked operations like open() and infinite loops are safely rejected.
def test_sandbox_blocks_open_and_enforces_timeout() -> None:
    sandbox = CodeSandbox(timeout_seconds=0.3)

    blocked = sandbox.run_code("result = open('/etc/passwd').read()")
    assert blocked.ok is False
    assert blocked.error is not None

    timed_out = sandbox.run_code("while True:\n    pass")
    assert timed_out.ok is False
    assert "TimeoutError" in (timed_out.error or "")


# Verify non-positive timeout values raise ValueError.
def test_invalid_timeout_raises() -> None:
    with pytest.raises(ValueError):
        CodeSandbox(timeout_seconds=0.0)