"""Public results and checkpoint loading for Explorer searches."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

import torch
from optuna.trial import FixedTrial, FrozenTrial, TrialState
from torch import nn

from elasticai.explorer.hw_nas.optimization_criteria import ObjectiveDirection, hard_constraint_values
from elasticai.explorer.hw_nas.search_space.capabilities import TargetCapabilities
from elasticai.explorer.knowledge_repository import KnowledgeRepository


def load_checkpoint(path: Path, *, repository: KnowledgeRepository | None = None) -> nn.Module:
    """Reconstruct the model with the exact weights stored in an Explorer checkpoint."""
    from elasticai.explorer.hw_nas.hw_nas import sample_and_create_model

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    provenance = checkpoint.get("target_capabilities")
    capabilities = None
    if provenance is not None:
        capabilities = (repository or KnowledgeRepository()).restore_target_capabilities(provenance)
    model = sample_and_create_model(
        FixedTrial(checkpoint["trial_params"]), checkpoint["search_space"], capabilities=capabilities
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


@dataclass(frozen=True)
class TrialArtifacts:
    bundle_path: Path | None = None
    checkpoint_path: Path | None = None
    resource_counts: dict[str, int] = field(default_factory=dict)

    def record(self, trial) -> None:
        trial.set_user_attr(
            "artifacts",
            {
                "bundle_path": str(self.bundle_path) if self.bundle_path is not None else None,
                "checkpoint_path": str(self.checkpoint_path)
                if self.checkpoint_path is not None
                else None,
                "resource_counts": self.resource_counts,
            },
        )


@dataclass(frozen=True)
class TrialResult:
    parameters: dict[str, Any]
    score: float | None
    feasible: bool
    metrics: dict[str, Any]
    artifacts: TrialArtifacts | None
    metric_history: dict[str, list[Any]] = field(default_factory=dict)
    objective_values: dict[str, float] = field(default_factory=dict)
    model: nn.Module | None = field(default=None, repr=False, compare=False)
    _search_space: dict | None = field(default=None, repr=False, compare=False)
    _capabilities: TargetCapabilities | None = field(default=None, repr=False, compare=False)

    def build_model(self, *, seed: int | None = None) -> nn.Module:
        """Build the sampled architecture with freshly initialized parameters."""
        from elasticai.explorer.hw_nas.hw_nas import sample_and_create_model

        if self._search_space is None:
            raise ValueError("This result has no search-space configuration.")
        trial = FixedTrial(self.parameters)
        space = deepcopy(self._search_space)
        if seed is None:
            return sample_and_create_model(trial, space, capabilities=self._capabilities)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return sample_and_create_model(trial, space, capabilities=self._capabilities)


@dataclass(frozen=True)
class SearchResults(Sequence[TrialResult]):
    """Selected search results as a sequence."""

    top_trials: tuple[TrialResult, ...]
    objective_directions: dict[str, str] = field(default_factory=dict)
    score_direction: ObjectiveDirection | None = None

    def __len__(self) -> int:
        return len(self.top_trials)

    @overload
    def __getitem__(self, index: int) -> TrialResult: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[TrialResult, ...]: ...

    def __getitem__(self, index: int | slice) -> TrialResult | tuple[TrialResult, ...]:
        return self.top_trials[index]

    @property
    def winner(self) -> TrialResult | None:
        return self.top_trials[0] if self.top_trials and not self.objective_directions else None

    @property
    def pareto_front(self) -> tuple[TrialResult, ...]:
        return self.top_trials if self.objective_directions else ()


def is_feasible(trial: FrozenTrial) -> bool:
    if trial.state != TrialState.COMPLETE or any(value > 0 for value in hard_constraint_values(trial)):
        return False
    if hasattr(trial, "constraints"):
        return all(value <= 0 for value in trial.constraints.values())
    return all(value <= 0 for value in trial.system_attrs.get("constraints", ()))


def trial_result(
    trial: FrozenTrial,
    *,
    model: nn.Module | None = None,
    search_space: dict | None = None,
    capabilities: TargetCapabilities | None = None,
) -> TrialResult:
    attrs = trial.user_attrs
    history = {
        key.removesuffix("_intermediates"): value
        for key, value in attrs.items()
        if key.endswith("_intermediates") and isinstance(value, list)
    }
    saved = attrs.get("artifacts") or {}
    bundle = saved.get("bundle_path")
    checkpoint = attrs.get("checkpoint_path") or saved.get("checkpoint_path")
    artifacts = (
        TrialArtifacts(
            Path(bundle) if bundle is not None else None,
            Path(checkpoint) if checkpoint is not None else None,
            saved.get("resource_counts", {}),
        )
        if saved or checkpoint is not None
        else None
    )
    return TrialResult(
        parameters=trial.params,
        score=trial.value if len(trial.values or ()) <= 1 else None,
        feasible=is_feasible(trial),
        metrics={
            key: value
            for key, value in attrs.items()
            if key in history or (isinstance(value, (int, float)) and key != "duplicate_of")
        },
        artifacts=artifacts,
        metric_history=history,
        objective_values=attrs.get("objective_values", {}),
        model=model,
        _search_space=search_space,
        _capabilities=capabilities,
    )
