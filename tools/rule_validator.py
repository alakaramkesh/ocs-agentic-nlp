from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

from tools.run_logger import RunLogger
from tools.ud_loader import AgentSentence

LemmatizeRuleFn = Callable[[str], str]

_SAFE_RULE_BUILTINS = {
    "len": len,
    "str": str,
    "min": min,
    "max": max,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "any": any,
    "all": all,
    "isinstance": isinstance,
    "ValueError": ValueError,
    "TypeError": TypeError,
}


@dataclass(frozen=True)
class RuleValidationReport:
    """Validation summary for a candidate rule evaluated over agent-visible forms."""

    rule_name: str
    total_tokens: int
    unique_forms: int
    transformed_forms_count: int
    transformed_tokens_count: int
    coverage_ratio: float
    token_coverage_ratio: float
    sample_transformations: list[dict[str, str]] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)


class RuleValidator:
    """Validates candidate Python lemmatization/stemming rules against corpus forms."""

    # Initialize the validator with an optional run logger.
    def __init__(self, logger: RunLogger | None = None) -> None:
        self.logger = logger

    # Compile a Python code snippet that defines lemmatize_rule(form) or apply_rule(form).
    @staticmethod
    def compile_rule_code(code: str, fn_name: str = "lemmatize_rule") -> LemmatizeRuleFn:
        globals_env: dict[str, Any] = {
            "__builtins__": _SAFE_RULE_BUILTINS,
            "re": re,
        }
        namespace: dict[str, Any] = {}
        exec(code, globals_env, namespace)
        candidate = namespace.get(fn_name) or namespace.get("apply_rule")
        if not callable(candidate):
            raise ValueError(f"Rule code must define a callable '{fn_name}' or 'apply_rule'.")
        return candidate

    # Evaluate a rule callable over unique word forms from agent-visible sentences.
    def validate_rule(
        self,
        rule_name: str,
        rule_fn: LemmatizeRuleFn,
        sentences: Iterable[AgentSentence],
        use_normalized: bool = True,
        sample_limit: int = 10,
        error_limit: int = 10,
    ) -> RuleValidationReport:
        if sample_limit < 0 or error_limit < 0:
            raise ValueError("sample_limit and error_limit must be non-negative")

        inputs = {
            "rule_name": rule_name,
            "use_normalized": use_normalized,
            "sample_limit": sample_limit,
        }
        if self.logger:
            with self.logger.track_tool("rule_validator", inputs) as ctx:
                report = self._run_validation(
                    rule_name, rule_fn, sentences, use_normalized, sample_limit, error_limit
                )
                ctx["output"] = asdict(report)
                return report
        return self._run_validation(
            rule_name, rule_fn, sentences, use_normalized, sample_limit, error_limit
        )

    # Execute the rule across corpus tokens and compute coverage, samples, and errors.
    def _run_validation(
        self,
        rule_name: str,
        rule_fn: LemmatizeRuleFn,
        sentences: Iterable[AgentSentence],
        use_normalized: bool,
        sample_limit: int,
        error_limit: int,
    ) -> RuleValidationReport:
        sent_list = list(sentences)
        total_tokens = 0
        form_token_counts: dict[str, int] = {}
        unique_forms: list[str] = []

        for sent in sent_list:
            for tok in sent.tokens:
                total_tokens += 1
                form = tok.normalized_form if use_normalized else tok.form
                if form not in form_token_counts:
                    unique_forms.append(form)
                form_token_counts[form] = form_token_counts.get(form, 0) + 1

        transformed_forms_count = 0
        transformed_tokens_count = 0
        samples: list[dict[str, str]] = []
        errors: list[dict[str, str]] = []

        for form in unique_forms:
            try:
                out = rule_fn(form)
                if not isinstance(out, str):
                    raise TypeError(f"Expected str output, got {type(out).__name__}")
                if out != form:
                    transformed_forms_count += 1
                    transformed_tokens_count += form_token_counts[form]
                    if len(samples) < sample_limit:
                        samples.append({"form": form, "output": out})
            except Exception as exc:
                if len(errors) < error_limit:
                    errors.append({"form": form, "error": f"{type(exc).__name__}: {exc}"})

        total_unique = len(unique_forms)
        coverage = round(transformed_forms_count / total_unique, 4) if total_unique > 0 else 0.0
        token_coverage = (
            round(transformed_tokens_count / total_tokens, 4) if total_tokens > 0 else 0.0
        )

        return RuleValidationReport(
            rule_name=rule_name,
            total_tokens=total_tokens,
            unique_forms=total_unique,
            transformed_forms_count=transformed_forms_count,
            transformed_tokens_count=transformed_tokens_count,
            coverage_ratio=coverage,
            token_coverage_ratio=token_coverage,
            sample_transformations=samples,
            errors=errors,
        )