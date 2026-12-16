import argparse
import logging.config
from pathlib import Path

import torch
from optuna.samplers import NSGAIISampler

from elasticai.explorer import AccuracyMeasurement, get_path_to_project
from elasticai.explorer.explorer import Explorer
from elasticai.explorer.hw_nas.hw_nas import HWNASParameters
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import CompilerParams, PicoCompilerParams
from elasticai.explorer.platforms.deployment.device_communication import SerialParams
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from examples.example_helpers import (
    measure_on_device,
    setup_example_optimization_criteria,
    setup_knowledge_repository,
    setup_mnist,
)

logging.config.fileConfig(get_path_to_project() / "logging.conf", disable_existing_loggers=False)
logger = logging.getLogger("explorer.main")
device = str(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def search_generate_measure_for_pico(
    explorer: Explorer,
    serial_params: SerialParams,
    compiler_params: CompilerParams,
    search_space: Path,
    retrain_epochs: int = 4,
    max_search_trials: int = 2,
    top_n_models: int = 2,
    accuracy_sample_count: int | None = None,
    board: PlatformID = PlatformID.PICO,
):
    explorer.choose_target_hw(board, compiler_params, serial_params)
    explorer.generate_search_space(search_space)

    path_to_dataset = get_path_to_project() / Path("data/mnist")
    dataset_spec = setup_mnist(path_to_dataset)
    criteria = setup_example_optimization_criteria(dataset_spec, device)

    top_models = explorer.search(
        sampler=NSGAIISampler(),
        hw_nas_parameters=HWNASParameters(max_search_trials=max_search_trials, top_n_models=top_n_models),
        optimization_criteria=criteria,
    )

    metric_to_source = {
        Metric.ACCURACY: Path("code/measure_accuracy"),
        Metric.LATENCY: Path("code/measure_latency"),
    }
    explorer.hw_setup_on_target(metric_to_source)
    explorer.setup_accuracy_measurement(
        AccuracyMeasurement(
            dataset=setup_mnist(path_to_dataset, train=False),
            sample_count=accuracy_sample_count,
        )
    )

    df = measure_on_device(
        explorer,
        top_models,
        metric_to_source,
        retrain_epochs,
        "cpu",
        dataset_spec,
        model_suffix=".tflite",
    )
    logger.info("Models:\n %s", df)


if __name__ == "__main__":
    ### Hyperparameters
    max_search_trials = 1
    top_n_models = 1
    retrain_epochs = 2

    parser = argparse.ArgumentParser(description="Search and measure models on a Raspberry Pi Pico.")
    parser.add_argument("--board", choices=["pico", "pico2"], default="pico")
    parser.add_argument("--device-path", type=Path, help="Mounted BOOTSEL volume")
    parser.add_argument("--serial-port", default="/dev/tty.usbmodem1101")
    args = parser.parse_args()
    board = PlatformID(args.board)
    volume = "RP2350" if board == PlatformID.PICO2 else "RPI-RP2"
    serial_params = SerialParams(
        device_path=args.device_path or Path("/Volumes") / volume,
        serial_port=args.serial_port,
    )
    compiler_params = PicoCompilerParams()

    knowledge_repo = setup_knowledge_repository()
    explorer = Explorer(knowledge_repo)
    search_space = Path("examples/search_space_examples/pico_search_space.yaml")
    search_generate_measure_for_pico(
        explorer,
        board=board,
        compiler_params=compiler_params,
        serial_params=serial_params,
        search_space=search_space,
        retrain_epochs=retrain_epochs,
        max_search_trials=max_search_trials,
        top_n_models=top_n_models,
        accuracy_sample_count=100,
    )
