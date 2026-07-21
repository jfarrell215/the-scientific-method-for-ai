"""Typed record schemas for the Research Lab foundation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from research_lab.immutability import (
    freeze_json_value,
    freeze_metric_mapping,
    freeze_text_sequence,
)
from research_lab.schema_versions import (
    DEFAULT_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    validate_schema_version,
)

SUPPORTED_PREDICTION_TYPES = frozenset(
    {"binary", "numeric", "probability", "classification"}
)

PredictionValue = bool | float | str
OutcomeValue = bool | float | str
ConfidenceValue = float | str


@dataclass(frozen=True)
class PredictionRecord:
    """A model forecast and, when available, the matching real-world outcome.

    The core fields are intentionally domain-neutral. Domain-specific context
    belongs in ``metadata`` and is never used as a substitute for required
    identifiers or timestamps.
    """

    prediction_id: str
    model_name: str
    model_version: str
    prediction_timestamp: datetime
    event_id: str
    prediction_type: str
    predicted_value: PredictionValue
    predicted_probability: float | None = None
    confidence: ConfidenceValue | None = None
    actual_value: PredictionValue | None = None
    outcome_timestamp: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            validate_schema_version(self.schema_version),
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_json_value(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class OutcomeRecord:
    """One authoritative observed outcome for a domain-neutral event."""

    outcome_id: str
    event_id: str
    actual_value: OutcomeValue
    outcome_timestamp: datetime
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            validate_schema_version(self.schema_version),
        )
        object.__setattr__(
            self,
            "metadata",
            freeze_json_value(self.metadata, "metadata"),
        )


@dataclass(frozen=True)
class ExperimentRecord:
    """An auditable record of a proposed or completed model experiment."""

    experiment_id: str
    model_name: str
    previous_version: str
    new_version: str
    created_at: datetime
    objective: str
    variables_changed: tuple[str, ...]
    hypothesis: str
    before_metrics: Mapping[str, float]
    after_metrics: Mapping[str, float]
    outcome: str
    conclusion: str
    ai_suggested: bool
    human_decision: str
    human_decision_reason: str
    schema_version: str = DEFAULT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "schema_version",
            validate_schema_version(self.schema_version),
        )
        object.__setattr__(
            self,
            "variables_changed",
            freeze_text_sequence(self.variables_changed, "variables_changed"),
        )
        object.__setattr__(
            self,
            "before_metrics",
            freeze_metric_mapping(self.before_metrics, "before_metrics"),
        )
        object.__setattr__(
            self,
            "after_metrics",
            freeze_metric_mapping(self.after_metrics, "after_metrics"),
        )
