from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

from tools.run_logger import RunLogger
from tools.ud_loader import AgentSentence

LemmatizeRuleFn = Callable[[str], str]


@dataclass(frozen=True)
class RuleValidationReport:
    """Validation summary for a candidate rule evaluated over agent-visible forms."""

    rule_name: str
    total_tokens: int
    unique_forms: int
    transformed_forms_count: int
    coverage_ratio: float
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
        namespace: dict[str, Any] = {}
        exec(code, {}, namespace)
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
        unique_forms: list[str] = []
        seen: set[str] = set()

        for sent in sent_list:
            for tok in sent.tokens:
                total_tokens += 1
                form = tok.normalized_form if use_normalized else tok.form
                if form not in seen:
                    seen.add(form)
                    unique_forms.append(form)

        transformed_count = 0
        samples: list[dict[str, str]] = []
        errors: list[dict[str, str]] = []

        for form in unique_forms:
            try:
                out = rule_fn(form)
                if not isinstance(out, str):
                    raise TypeError(f"Expected str output, got {type(out).__name__}")
                if out != form:
                    transformed_count += 1
                    if len(samples) < sample_limit:
                        samples.append({"form": form, "output": out})
            except Exception as exc:
                if len(errors) < error_limit:
                    errors.append({"form": form, "error": f"{type(exc).__name__}: {exc}"})

        total_unique = len(unique_forms)
        coverage = round(transformed_count / total_unique, 4) if total_unique > 0 else 0.0

        return RuleValidationReport(
            rule_name=rule_name,
            total_tokens=total_tokens,
            unique_forms=total_unique,
            transformed_forms_count=transformed_count,
            coverage_ratio=coverage,
            sample_transformations=samples,
            errors=errors,
        )