import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from elasticai.explorer import Explorer
from elasticai.explorer.hw_nas.estimators import ParamEstimator
from elasticai.explorer.hw_nas.optimization_criteria import OptimizationCriteria
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import PicoCompiler
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.platforms.generator.tflite_to_resolver import get_tflite_ops
from elasticai.explorer.training.data import DatasetSpecification
from elasticai.explorer.training.trainer import SupervisedTrainer
from examples import pico_example


@pytest.mark.parametrize(
    "arguments, variants",
    [
        ([], ["fp32"]),
        (["--quantization", "int8"], ["int8"]),
        (["--quantization", "both"], ["fp32", "int8"]),
    ],
    ids=["default-fp32", "int8", "both"],
)
def test_pico_example_exports_selected_variants_once(tmp_path, monkeypatch, arguments, variants, caplog):
    pytest.importorskip("litert_torch")
    from ai_edge_litert.interpreter import Interpreter

    monkeypatch.setattr(sys, "argv", ["pico_example.py", "--board", "pico2", *arguments])
    explorer = Explorer(pico_example.setup_knowledge_repository())
    explorer.experiment_dir = tmp_path
    monkeypatch.setattr(pico_example, "Explorer", lambda repository: explorer)
    monkeypatch.setattr(PicoCompiler, "is_setup", lambda self: True)

    # Keep search and export real, with a tiny dataset and no hardware access.
    dataset = TensorDataset(torch.randn(20, 1, 28, 28), torch.arange(20) % 10)
    spec = DatasetSpecification(dataset)
    monkeypatch.setattr(pico_example, "setup_mnist", lambda path, train=True: spec)
    criteria = OptimizationCriteria()
    criteria.register_objective(ParamEstimator())
    monkeypatch.setattr(
        pico_example, "setup_example_optimization_criteria", lambda spec, device: criteria
    )
    train = Mock()
    monkeypatch.setattr(SupervisedTrainer, "train", train)
    generate = Mock(wraps=explorer.generate_for_hw_platform)
    monkeypatch.setattr(explorer, "generate_for_hw_platform", generate)

    def measure(metric, model_name):
        if metric == Metric.ACCURACY:
            return {"Accuracy": {"unit": "percent", "value": 90 if "fp32" in model_name else 88}}
        return {"Latency": {"unit": "microseconds", "value": 50 if "fp32" in model_name else 25}}

    monkeypatch.setattr(explorer, "run_measurement", measure)
    pico_example.main()

    assert explorer.target_hw_platform is not None
    assert explorer.target_hw_platform.id == PlatformID.PICO2
    train.assert_called_once()
    assert generate.call_count == len(variants)
    assert all(call.args[0] is train.call_args.args[0] for call in generate.call_args_list)
    results = pd.read_csv(tmp_path / "experiment_data.csv")
    assert len(results) == 1
    for variant in variants:
        path = explorer.model_dir / f"model_0_{variant}.tflite"
        assert path.with_suffix(".cpp").is_file()
        interpreter = Interpreter(model_path=str(path))
        expected_type = np.int8 if variant == "int8" else np.float32
        assert interpreter.get_input_details()[0]["dtype"] == expected_type
        output_type = interpreter.get_output_details()[0]["dtype"]
        if variant == "int8" and output_type == np.float32:
            # The LSTM example can dequantize before the final activation.
            assert "DEQUANTIZE" in get_tflite_ops(path)
            assert f"Static INT8 quantization of {path.name} is incomplete" in caplog.text
        else:
            assert output_type == expected_type
        label = variant.upper()
        assert results.at[0, f"{label} Accuracy on device (percent)"] == (90 if variant == "fp32" else 88)
        assert results.at[0, f"{label} Latency on device (microseconds)"] == (
            50 if variant == "fp32" else 25
        )
