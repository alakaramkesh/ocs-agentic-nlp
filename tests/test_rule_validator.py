from pathlib import Path

import pytest

from tools.rule_validator import RuleValidator
from tools.run_logger import RunLogger
from tools.ud_loader import UDLoader

SAMPLE_TEXT = """# sent_id = s-1
# text = градомь домомь града
1\tградомь\tградъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t0\troot\t_\t_
2\tдомомь\tдомъ\tNOUN\t_\tCase=Ins|Gender=Masc|Number=Sing\t1\tconj\t_\t_
3\tграда\tградъ\tNOUN\t_\tCase=Gen|Gender=Masc|Number=Sing\t1\tnmod\t_\t_
"""


# Verify rule compilation and coverage reporting over agent-visible corpus forms.
def test_rule_validator_coverage_and_logging(tmp_path: Path) -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    logger = RunLogger(run_id="run-2026-12-09-01", logs_dir=tmp_path)
    validator = RuleValidator(logger=logger)

    rule_code = """
def lemmatize_rule(form: str) -> str:
    if form.endswith("омь"):
        return form[:-3] + "ъ"
    return form
"""
    rule_fn = validator.compile_rule_code(rule_code)
    report = validator.validate_rule("ins_sg_om_to_u", rule_fn, agent_sents)

    assert report.total_tokens == 3
    assert report.unique_forms == 3
    assert report.transformed_forms_count == 2
    assert report.transformed_tokens_count == 2
    assert report.coverage_ratio == round(2 / 3, 4)
    assert report.token_coverage_ratio == round(2 / 3, 4)
    assert len(report.sample_transformations) == 2
    assert len(report.errors) == 0
    assert len(logger.read_events()) == 1


# Verify runtime errors inside a rule function are captured rather than crashing validation.
def test_rule_validator_captures_runtime_errors() -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    validator = RuleValidator()

    def faulty_rule(form: str) -> str:
        if form == "домомь":
            raise ValueError("broken token")
        return form

    report = validator.validate_rule("faulty_test", faulty_rule, agent_sents)
    assert len(report.errors) == 1
    assert report.errors[0]["form"] == "домомь"


# Verify negative limits raise ValueError.
def test_negative_limits_raise() -> None:
    loader = UDLoader()
    agent_sents = loader.to_agent_view(loader.parse_conllu(SAMPLE_TEXT, split="train"))
    validator = RuleValidator()

    with pytest.raises(ValueError):
        validator.validate_rule("bad_limit", lambda w: w, agent_sents, sample_limit=-1)