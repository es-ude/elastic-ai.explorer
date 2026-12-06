"""Use synthesis of a trained Creator model to predict FPGA resource usage."""

from pathlib import Path
from tempfile import TemporaryDirectory

from torch import Tensor, nn

from elasticai.explorer.hw_nas.estimators import Estimator
from elasticai.explorer.hw_nas.search_results import TrialArtifacts
from elasticai.explorer.platforms.generator.generator import Generator

from .spartan7 import CreatorSpartan7S50Generator
from .spartan7_synthesis import (
    CELL_COUNT_PREFIX,
    synthesize_spartan7,
)

RESOURCE_METRICS = ("logic_luts", "lutram_primitives", "dsp48e1", "ramb18e1", "ramb36e1")
PREDICTED_CELL_PREFIX = f"predicted_{CELL_COUNT_PREFIX}"


def _is_cell_metric(metric: str) -> bool:
    return metric.startswith(CELL_COUNT_PREFIX) and len(metric) > len(CELL_COUNT_PREFIX)


class Spartan7ResourcePredictor(Estimator):
    """Map the supplied weights to XC7 primitives once and report all counts.

    The primary metric can be a summary name or `cell:<Yosys type>`. All raw
    counts are also available as `predicted_cell:<Yosys type>` on the trial.
    Objectives and constraints can select these metrics on the same predictor.
    """

    def __init__(
        self,
        input_sample: Tensor,
        *,
        metric: str = "dsp48e1",
        bundle: Path | None = None,
        trial_bundles: Path | None = None,
        generator: Generator | None = None,
        ghdl: str = "ghdl",
        yosys: str = "yosys",
    ):
        if metric not in RESOURCE_METRICS and not _is_cell_metric(metric):
            raise ValueError(f"Unknown FPGA resource metric: {metric!r}")
        if bundle is not None and trial_bundles is not None:
            raise ValueError("Choose either a single bundle or per-trial bundles.")
        super().__init__(f"predicted_{metric}", "explorer.Spartan7ResourcePredictor")
        self.input_sample = input_sample
        self.metric = metric
        self.bundle = bundle
        self.trial_bundles = trial_bundles
        self.ghdl = ghdl
        self.yosys = yosys
        self.generator = generator if generator is not None else CreatorSpartan7S50Generator()

    def _predict(self, model: nn.Module, path: Path) -> dict[str, int]:
        bundle = self.generator.generate(model, path, self.input_sample)
        return synthesize_spartan7(bundle, bundle / "synthesis", ghdl=self.ghdl, yosys=self.yosys)

    def estimate(self, model_sample: nn.Module) -> tuple[int, list[int], list[dict[str, int]]]:
        if self.bundle is None:
            with TemporaryDirectory(prefix="explorer-fpga-") as workdir:
                counts = self._predict(model_sample, Path(workdir) / "model")
        else:
            counts = self._predict(model_sample, self.bundle)
        return self._result(counts)

    def estimate_trial(self, model_sample, trial):
        if self.trial_bundles is None:
            return self.estimate(model_sample)
        bundle = (self.trial_bundles / f"trial_{trial.number}").resolve()
        counts = self._predict(model_sample, bundle)
        TrialArtifacts(bundle_path=bundle, resource_counts=counts).record(trial)
        trial.set_user_attr("fpga_bundle", str(bundle))
        return self._result(counts)

    def _result(self, counts: dict[str, int]) -> tuple[int, list[int], list[dict[str, int]]]:
        primary = counts[self.metric] if self.metric in counts else self.missing_metric(self.metric_name)
        return (
            primary,
            [],
            [{f"predicted_{name}": count for name, count in counts.items() if name != self.metric}],
        )

    def missing_metric(self, metric: str) -> int:
        if metric.startswith(PREDICTED_CELL_PREFIX) and len(metric) > len(PREDICTED_CELL_PREFIX):
            return 0
        raise ValueError(f"Unknown FPGA resource metric: {metric!r}")
