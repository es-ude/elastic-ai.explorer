from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from elasticai.explorer import get_path_to_rbpi_environment
from elasticai.explorer.platforms.deployment.hw_manager import (
    CommandBuilder,
    Metric,
    RPiHWManager,
)


class TestPiHWManager:
    def testCommandBuilder(self):
        builder = CommandBuilder("measure_latency")
        builder.add_argument("model_0.pt")
        builder.add_argument("dataset")
        command = builder.build()
        assert "./measure_latency model_0.pt dataset" == command

    def test_run_latency_measurements(self):
        target = MagicMock()
        compiler = Mock()
        output = '{ "Latency": { "value": 57474 , "unit": "microseconds"}}'

        expected = {"Latency": {"value": 57474, "unit": "microseconds"}}
        attr = {"run_command.return_value": output}
        target.configure_mock(**attr)
        self.hwmanager = RPiHWManager(target, compiler)
        path: Path = get_path_to_rbpi_environment() / "bin" / "measure_latency"
        self.hwmanager._register_metric_to_source(Metric.LATENCY, Path("measure_latency"))

        metric = Metric.LATENCY
        result = self.hwmanager.measure_metric(metric, path_to_model=path)
        assert expected == result

    def test_accuracy_requires_a_configured_dataset(self):
        target = MagicMock()
        manager = RPiHWManager(target, Mock())
        manager._register_metric_to_source(Metric.ACCURACY, Path("measure_accuracy"))
        with pytest.raises(ValueError, match="setup_accuracy_measurement"):
            manager.measure_metric(Metric.ACCURACY, Path("model.pt"))
        target.run_command.assert_not_called()
