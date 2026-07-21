"""Central logical-delta calculation for immutable model contexts."""

from __future__ import annotations

from dataclasses import dataclass

from research_lab.assistant_schemas import ModelContext


@dataclass(frozen=True)
class ContextDelta:
    """Exact logical differences between two model-context records."""

    features_added: tuple[str, ...]
    features_removed: tuple[str, ...]
    feature_descriptions_changed: tuple[str, ...]
    rules_added: tuple[str, ...]
    rules_removed: tuple[str, ...]
    rules_changed: tuple[str, ...]
    thresholds_added: tuple[str, ...]
    thresholds_removed: tuple[str, ...]
    thresholds_changed: tuple[str, ...]
    components_added: tuple[str, ...]
    components_removed: tuple[str, ...]
    components_changed: tuple[str, ...]
    constraints_added: tuple[str, ...]
    constraints_removed: tuple[str, ...]
    data_limitations_added: tuple[str, ...]
    data_limitations_removed: tuple[str, ...]
    prohibited_inputs_added: tuple[str, ...]
    prohibited_inputs_removed: tuple[str, ...]
    model_description_changed: bool

    def model_affecting_variables(
        self,
        *,
        editorial_only_changes: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        """Return exact model-affecting variable IDs after editorial exclusions."""

        editorial = set(editorial_only_changes)
        variables = {
            *(f"feature:{name}" for name in self.features_added),
            *(f"feature:{name}" for name in self.features_removed),
            *(
                f"feature:{name}"
                for name in self.feature_descriptions_changed
                if f"feature_description:{name}" not in editorial
            ),
            *(f"rule:{name}" for name in self.rules_added),
            *(f"rule:{name}" for name in self.rules_removed),
            *(f"rule:{name}" for name in self.rules_changed),
            *(f"threshold:{name}" for name in self.thresholds_added),
            *(f"threshold:{name}" for name in self.thresholds_removed),
            *(f"threshold:{name}" for name in self.thresholds_changed),
            *(f"component:{name}" for name in self.components_added),
            *(f"component:{name}" for name in self.components_removed),
            *(f"component:{name}" for name in self.components_changed),
        }
        return tuple(sorted(variables))

    def actual_editorial_changes(self) -> tuple[str, ...]:
        """Return editorial identifiers that are supported by an actual text delta."""

        changes = {
            *(f"feature_description:{name}" for name in self.feature_descriptions_changed),
        }
        if self.model_description_changed:
            changes.add("model_description")
        return tuple(sorted(changes))


def compute_context_delta(
    baseline: ModelContext,
    candidate: ModelContext,
) -> ContextDelta:
    """Compute the exact logical difference without relying on feature unions."""

    baseline_features = set(baseline.input_features)
    candidate_features = set(candidate.input_features)
    common_features = baseline_features & candidate_features
    return ContextDelta(
        features_added=tuple(sorted(candidate_features - baseline_features)),
        features_removed=tuple(sorted(baseline_features - candidate_features)),
        feature_descriptions_changed=tuple(
            sorted(
                name
                for name in common_features
                if baseline.feature_descriptions[name]
                != candidate.feature_descriptions[name]
            )
        ),
        rules_added=_added(baseline.rules, candidate.rules),
        rules_removed=_added(candidate.rules, baseline.rules),
        rules_changed=_changed(baseline.rules, candidate.rules),
        thresholds_added=_added(baseline.thresholds, candidate.thresholds),
        thresholds_removed=_added(candidate.thresholds, baseline.thresholds),
        thresholds_changed=_changed(baseline.thresholds, candidate.thresholds),
        components_added=_added(baseline.components, candidate.components),
        components_removed=_added(candidate.components, baseline.components),
        components_changed=_changed(baseline.components, candidate.components),
        constraints_added=tuple(
            sorted(set(candidate.known_constraints) - set(baseline.known_constraints))
        ),
        constraints_removed=tuple(
            sorted(set(baseline.known_constraints) - set(candidate.known_constraints))
        ),
        data_limitations_added=tuple(
            sorted(
                set(candidate.known_data_limitations)
                - set(baseline.known_data_limitations)
            )
        ),
        data_limitations_removed=tuple(
            sorted(
                set(baseline.known_data_limitations)
                - set(candidate.known_data_limitations)
            )
        ),
        prohibited_inputs_added=tuple(
            sorted(
                set(candidate.prohibited_inputs)
                - set(baseline.prohibited_inputs)
            )
        ),
        prohibited_inputs_removed=tuple(
            sorted(
                set(baseline.prohibited_inputs)
                - set(candidate.prohibited_inputs)
            )
        ),
        model_description_changed=(
            baseline.model_description != candidate.model_description
        ),
    )


def context_variable_ids(context: ModelContext) -> frozenset[str]:
    """Return every explicitly declared model variable in one context."""

    return frozenset(
        {
            *(f"feature:{name}" for name in context.input_features),
            *(f"rule:{name}" for name in context.rules),
            *(f"threshold:{name}" for name in context.thresholds),
            *(f"component:{name}" for name in context.components),
        }
    )


def _added(baseline, candidate) -> tuple[str, ...]:
    return tuple(sorted(set(candidate) - set(baseline)))


def _changed(baseline, candidate) -> tuple[str, ...]:
    return tuple(
        sorted(
            key
            for key in set(baseline) & set(candidate)
            if baseline[key] != candidate[key]
        )
    )
