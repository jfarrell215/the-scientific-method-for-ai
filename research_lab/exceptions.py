"""Exception hierarchy for expected Research Lab failures."""

from __future__ import annotations


class ResearchLabError(ValueError):
    """Base class for expected Research Lab errors."""


class ValidationError(ResearchLabError):
    """Raised when a Research Lab record is invalid or incomplete."""


class IntegrityError(ResearchLabError):
    """Raised when persisted Research Lab history fails integrity checks."""


class LockAcquisitionError(IntegrityError):
    """Raised when a local persistence lock cannot be acquired in time."""


class DuplicateRecordError(IntegrityError):
    """Raised when a persisted record ID is already present with identical content."""


class ConflictingDuplicateError(IntegrityError):
    """Raised when a persisted record ID is already present with different content."""


class UnsupportedPredictionTypeError(ValidationError):
    """Raised when a prediction type is outside the supported Research Lab set."""


class UnsupportedSchemaVersionError(ValidationError):
    """Raised when a record declares a missing or unsupported schema version."""


class IngestionError(ValidationError):
    """Raised when an input dataset cannot be decoded or parsed safely."""


class MatchingError(ValidationError):
    """Raised when predictions and outcomes cannot be matched safely."""


class ComparisonError(ValidationError):
    """Raised when model versions cannot be compared deterministically."""


class OutputError(ResearchLabError):
    """Raised when a Research Lab artifact cannot be written safely."""


class ContextError(ValidationError):
    """Raised when model or version-change context is invalid."""


class DuplicateContextIdError(ContextError):
    """Raised when identical contexts repeat a globally unique context ID."""


class ConflictingContextIdError(ContextError):
    """Raised when different contexts repeat a globally unique context ID."""


class LinkageError(ValidationError):
    """Raised when research evidence cannot be linked coherently."""


class RecommendationError(ValidationError):
    """Raised when a recommendation workflow lacks grounded evidence."""


class OpenAIContractError(RecommendationError):
    """Raised when an untrusted OpenAI contract record fails closed."""


class DuplicatePredictionError(DuplicateRecordError):
    """Raised when an ingestion set repeats an identical prediction ID."""


class ConflictingPredictionError(ConflictingDuplicateError):
    """Raised when an ingestion set repeats a prediction ID with new content."""


class DuplicateOutcomeError(DuplicateRecordError):
    """Raised when an ingestion set repeats an identical outcome identity."""


class ConflictingOutcomeError(ConflictingDuplicateError):
    """Raised when an outcome ID or event has conflicting authoritative content."""


class DuplicateDecisionError(DuplicateRecordError):
    """Raised when a persisted decision ID repeats identical content."""


class ConflictingDecisionError(ConflictingDuplicateError):
    """Raised when a persisted decision ID repeats conflicting content."""


class DuplicateOpenAIAttemptError(DuplicateRecordError):
    """Raised when an OpenAI attempt ID repeats identical content."""


class ConflictingOpenAIAttemptError(ConflictingDuplicateError):
    """Raised when an OpenAI attempt ID repeats conflicting content."""


# Backward-compatible names from the initial Research Lab foundation.
ResearchLabValidationError = ValidationError
ExperimentLogError = IntegrityError
ExperimentLogIntegrityError = IntegrityError
DuplicateExperimentError = DuplicateRecordError
ConflictingExperimentError = ConflictingDuplicateError
