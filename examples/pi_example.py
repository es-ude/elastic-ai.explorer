import logging.config
from pathlib import Path

import torch
from optuna.samplers import NSGAIISampler

from elasticai.explorer import AccuracyMeasurement, HWNASParameters, get_path_to_project
from elasticai.explorer.explorer import Explorer
from elasticai.explorer.platforms.deployment.compiler import CompilerParams
from elasticai.explorer.platforms.deployment.device_communication import SSHParams
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from examples.example_helpers import (
    measure_on_device,
    setup_example_optimization_criteria,
    setup_knowledge_repository,
    setup_mnist,
)

logging.config.fileConfig(get_path_to_project() / "logging.conf", disable_existing_loggers=False)

logger = logging.getLogger("explorer.main")
device = str(torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))


def search_generate_measure_for_pi(
    explorer: Explorer,
    rpi_type: str,
    ssh_params: SSHParams,
    compiler_params: CompilerParams,
    search_space_path: Path,
    retrain_epochs: int = 4,
    max_search_trials: int = 4,
    top_n_models: int = 2,
    accuracy_sample_count: int | None = None,
):
    explorer.choose_target_hw(rpi_type, compiler_params, ssh_params)
    explorer.generate_search_space(search_space_path)

    path_to_test_data = get_path_to_project() / Path("data/mnist")
    dataset_spec = setup_mnist(path_to_test_data)
    criteria_reg = setup_example_optimization_criteria(dataset_spec, device)

    top_models = explorer.search(
        sampler=NSGAIISampler(),
        optimization_criteria=criteria_reg,
        hw_nas_parameters=HWNASParameters(max_search_trials, top_n_models),
    )
    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy.cpp"),
        Metric.LATENCY: Path("code/measure_latency.cpp"),
    }
    explorer.hw_setup_on_target(metric_to_source)
    explorer.setup_accuracy_measurement(
        AccuracyMeasurement(
            dataset=setup_mnist(path_to_test_data, train=False),
            sample_count=accuracy_sample_count,
        )
    )

    df = measure_on_device(explorer, top_models, metric_to_source, retrain_epochs, device, dataset_spec)

    logger.info("Summary:\n %s", df)


if __name__ == "__main__":
    ### Hyperparameters
    max_search_trials = 6
    top_n_models = 2
    retrain_epochs = 3
    rpi_type = "rpi5"

    ssh_params = SSHParams(
        hostname="<hostname>", username="<username>"
    )  # <-- connection details for your RPi
    compiler_params = CompilerParams()  # <-- configure this only if necessary
    knowledge_repo = setup_knowledge_repository()
    explorer = Explorer(knowledge_repo)

    search_space = get_path_to_project() / "examples/search_space_examples/pi_search_space.yaml"

    search_generate_measure_for_pi(
        explorer=explorer,
        rpi_type=rpi_type,
        ssh_params=ssh_params,
        compiler_params=compiler_params,
        search_space_path=search_space,
        retrain_epochs=retrain_epochs,
        max_search_trials=max_search_trials,
        top_n_models=top_n_models,
    )
