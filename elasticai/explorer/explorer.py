import datetime
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

import optuna.samplers
from torch import nn

from elasticai.explorer._helper import get_path_to_experiments
from elasticai.explorer.hw_nas import hw_nas
from elasticai.explorer.hw_nas.hw_nas import HWNASParameters
from elasticai.explorer.hw_nas.optimization_criteria import (
    SearchCriteria,
    WeightedCriteria,
)
from elasticai.explorer.hw_nas.search_results import SearchResults, TrialResult
from elasticai.explorer.hw_nas.search_space.capabilities import TargetCapabilities
from elasticai.explorer.hw_nas.search_space.utils import yaml_to_dict
from elasticai.explorer.hw_nas.search_space.validation import validate_search_space
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms.deployment.compiler import CompilerParams
from elasticai.explorer.platforms.deployment.device_communication import (
    SerialParams,
    SSHParams,
)
from elasticai.explorer.platforms.deployment.hw_manager import (
    HWManager,
    Metric,
)
from elasticai.explorer.platforms.generator.generator import Generator
from elasticai.explorer.training import data
from elasticai.explorer.utils import data_utils
from elasticai.explorer.utils.logging_utils import (
    dataclass_instance_to_toml,
    opt_crit_registry_to_toml,
)


class Explorer:
    """
    The explorer class manages the HW-NAS and the deployment on hardware.
    """

    def __init__(
        self,
        knowledge_repository: KnowledgeRepository,
        experiment_name: Optional[str] = None,
    ):
        """
        Args:
            knowledge_repository
            experiment_name (str, optional): The name of the current experiment. Defaults to timestamp at instantiation.
        """
        self.logger = logging.getLogger("explorer")
        self.target_hw_platform: Optional[HWPlatform] = None
        self.knowledge_repository: KnowledgeRepository = knowledge_repository
        self.generator: Optional[Generator] = None
        self.hw_manager: Optional[HWManager] = None
        self.search_space_cfg: Optional[dict] = None
        self.target_capabilities: TargetCapabilities | None = None

        if not experiment_name:
            self.experiment_name: str = f"{datetime.datetime.now():%Y-%m-%d-%H-%M-%S}"
        else:
            self.experiment_name: str = experiment_name

    @property
    def experiment_name(self):
        return self._experiment_name

    @property
    def experiment_dir(self):
        return self._experiment_dir

    @property
    def model_dir(self):
        return self._model_dir

    @property
    def metric_dir(self):
        return self._metric_dir

    @property
    def plot_dir(self):
        return self._plot_dir

    @experiment_name.setter
    def experiment_name(self, value: str):
        """Setting experiment name updates the experiment paths as well."""
        self._experiment_name: str = value
        self._experiment_dir: Path = get_path_to_experiments() / self._experiment_name
        self._update_experiment_paths()

    @experiment_dir.setter
    def experiment_dir(self, value: Path):
        """Setting the experiment directory updates the experiment name to the Path-Stem."""
        self._experiment_dir: Path = value
        self._experiment_name: str = self._experiment_dir.stem
        self._update_experiment_paths()

    def generate_search_space(self, path_to_searchspace: Path):
        search_space = yaml_to_dict(path_to_searchspace)
        if self.target_capabilities is not None:
            validate_search_space(search_space, self.target_capabilities)
        self.search_space_cfg = search_space
        self.logger.info("Generated search space:\n %s", self.search_space_cfg)

    @property
    def get_number_configurations(self) -> int:
        """Returning the number of possible configurations from the search space"""
        return hw_nas.count_configurations(self.search_space_cfg, capabilities=self.target_capabilities)[
            0
        ]

    def search(
        self,
        sampler: optuna.samplers.BaseSampler,
        optimization_criteria: SearchCriteria = WeightedCriteria(),
        hw_nas_parameters: HWNASParameters = HWNASParameters(),
        dump_configuration: bool = True,
        direction: hw_nas.SearchOptimization = hw_nas.SearchOptimization.MAXIMIZE,
        *,
        objective: Callable[[optuna.Trial], tuple[float, nn.Module]] | None = None,
        trial_sort_key: Callable[[optuna.trial.FrozenTrial], Any] | None = None,
        result_sort_key: Callable[[TrialResult], Any] | None = None,
        count_search_space: bool = True,
        mode: hw_nas.SearchMode = "weighted",
    ) -> SearchResults:
        """Run an Optuna study and return trial metrics and top evaluated models.

        A custom objective must return a (score, model) pair.
        If supplied, trial_sort_key
        ranks completed feasible trials in descending order. Disable
        count_search_space to skip enumerating the space before the study.
        Use result_sort_key to rank public TrialResult objects instead.
        The returned SearchResults includes the ranked trials and artifacts.
        Pareto mode requires ParetoCriteria and returns the full feasible front.
        """
        hw_nas.validate_search_mode(
            mode,
            optimization_criteria,
            sampler,
            custom_objective=objective is not None,
            custom_ranking=trial_sort_key is not None or result_sort_key is not None,
        )
        self.logger.info(
            "Start Hardware NAS with trial limit %s, searching for top %d models.",
            hw_nas_parameters.max_search_trials,
            hw_nas_parameters.top_n_models,
        )
        if self.search_space_cfg:
            if count_search_space:
                total, valid = hw_nas.count_configurations(
                    self.search_space_cfg, capabilities=self.target_capabilities
                )
                self.logger.info("Search space has %d configurations (%d valid).", total, valid)
            results, model_parameters, metrics = hw_nas.search(
                path2study=self._experiment_dir,
                sampler=sampler,
                search_space_cfg=self.search_space_cfg,
                optimization_criteria=optimization_criteria,
                hw_nas_parameters=hw_nas_parameters,
                direction=direction,
                objective=objective,
                trial_sort_key=trial_sort_key,
                result_sort_key=result_sort_key,
                include_results=True,
                mode=mode,
                capabilities=self.target_capabilities,
            )
        else:
            self.logger.error(
                "Generate a search space before starting the HW-NAS with Explorer.search()!"
            )
            exit(-1)
        data_utils.save_list_to_json(
            model_parameters, path_to_dir=self._model_dir, filename="models.json"
        )
        data_utils.save_list_to_json(metrics, path_to_dir=self._metric_dir, filename="metrics.json")

        if dump_configuration:
            data_utils.save_to_toml(
                dataclass_instance_to_toml(
                    hw_nas_parameters,
                    additional_info={},
                ),
                self._experiment_dir,
                "hw_nas_params.toml",
            )
            data_utils.save_to_toml(
                opt_crit_registry_to_toml(optimization_criteria),
                self._experiment_dir,
                "optimization_criteria.toml",
            )

        return results

    def open_dashboard(self):
        if (self._experiment_dir / "results.db").exists():
            self.logger.info(
                "\n\n=================================\nOpening optuna dashboard ...\n=================================\n"
            )
            os.system(f"optuna-dashboard sqlite:////{self._experiment_dir}/results.db")
        else:
            self.logger.error("No study results are available")

    def choose_target_hw(
        self,
        target_platform_name: str,
        compiler_params: CompilerParams | None = None,
        communication_params: SSHParams | SerialParams | None = None,
        *,
        export_only: bool = False,
    ):
        """Select a platform, optionally configuring only its generator."""
        platform = self.knowledge_repository.load_target(target_platform_name)
        generator = platform.model_generator()
        capabilities = self.knowledge_repository.load_target_capabilities(
            platform.id, generator=generator
        )
        if self.search_space_cfg is not None and capabilities is not None:
            validate_search_space(self.search_space_cfg, capabilities)
        manager = None
        if not export_only and platform.platform_manager is not None:
            if compiler_params is None or communication_params is None:
                raise ValueError("Deployment requires compiler and communication parameters.")
            assert platform.communication_protocol is not None and platform.compiler is not None
            manager = platform.platform_manager(
                platform.communication_protocol(communication_params),
                platform.compiler(compiler_params, platform.id),
            )
        self.generator = generator
        self.target_hw_platform = platform
        self.target_capabilities = capabilities
        self.hw_manager = manager
        self.logger.info(
            "Configure chosen Target Hardware Platform. Name: %s, HW PLatform:\n%s",
            target_platform_name,
            self.target_hw_platform,
        )

    def choose_project_target(self, project_dir: Path, *, export_only: bool = True) -> HWPlatform:
        """Activate the target saved by the CLI in this Python process."""
        platform = self.knowledge_repository.load_project_target(project_dir)
        self.choose_target_hw(platform.id, export_only=export_only)
        return platform

    def hw_setup_on_target(
        self, measurement_source_path_by_metric: dict[Metric, Path], data_spec: data.DatasetSpecification
    ):
        """
        Args:
            measurement_source_path_by_metric:
                Dictionary of source code paths of the programs used for taking
                measurements, keyed by the corresponding measured metric.
                For example: measurement_source_path_by_metric = {Metric.ACCURACY: Path("/path/to/measure_accuracy.cpp")}
            data_spec:
                Specification of the dataset to install on the target device
                for on-device measurements.

        """
        self.logger.info("Setup Hardware target for experiments.")

        if not self.hw_manager:
            if self.target_hw_platform is not None:
                raise RuntimeError(f"{self.target_hw_platform.id} supports export only.")
            self.logger.error(
                "HwManager is not initialized! First run choose_target_hw(deploy_cfg) before hw_setup_on_target()."
            )
            exit(-1)

        self.hw_manager.install_dataset_on_target(data_spec)

        for metric, source in measurement_source_path_by_metric.items():
            self.logger.info(f"Installing program for {metric.name}: {source}")
            self.hw_manager.install_code_on_target(source, metric)

    def run_measurement(self, metric: Metric, model_name: str) -> dict:
        model_path = self._model_dir / model_name
        if self.hw_manager:
            self.hw_manager.deploy_model(model_path)
            measurement = self.hw_manager.measure_metric(metric, model_path)
            self.logger.info(measurement)
        else:
            if self.target_hw_platform is not None:
                raise RuntimeError(f"{self.target_hw_platform.id} supports export only.")
            self.logger.error(
                "HwManager is not initialized! First run choose_target_hw(deploy_cfg) and hw_setup_on_target(path_to_testdata), before run_measurement()."
            )
            exit(-1)
        return measurement

    def generate_for_hw_platform(
        self, model: nn.Module, model_name: str, dataset_spec: data.DatasetSpecification
    ) -> Any:
        model_path = self._model_dir / model_name
        sample_input, _ = next(iter(dataset_spec.dataset))
        if self.generator:
            return self.generator.generate(model, model_path, sample_input)
        else:
            self.logger.error(
                "Generator is not initialized! First run choose_target_hw(deploy_cfg), before generate_for_hw_platform()"
            )
            exit(-1)

    def _update_experiment_paths(self):
        self._model_dir: Path = self._experiment_dir / "models"
        self._metric_dir: Path = self._experiment_dir / "metrics"
        self._plot_dir: Path = self._experiment_dir / "plots"
        self.logger.info(
            f"Experiment directory changed to {self._experiment_dir} and experiment name to {self._experiment_name}"
        )
