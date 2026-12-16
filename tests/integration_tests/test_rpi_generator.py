from io import BytesIO
from unittest.mock import create_autospec

import torch

from elasticai.explorer.explorer import Explorer
from elasticai.explorer.knowledge_repository import HWPlatform, KnowledgeRepository
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment.compiler import CompilerParams, RPICompiler
from elasticai.explorer.platforms.deployment.device_communication import RPiHost, SSHParams
from elasticai.explorer.platforms.deployment.hw_manager import RPiHWManager
from elasticai.explorer.platforms.generator.RPIGenerator import RPiGenerator
from elasticai.explorer.training.data import BaseDataset, DatasetSpecification
from tests.integration_tests.samples.sample_MLP import SampleMLP


class SampleDataset(BaseDataset):
    def __init__(self):
        self.inputs = torch.tensor([[1.0, -2.0], [0.5, 3.0]])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], idx


def test_generate_for_hw_platform(tmp_path):
    repository = KnowledgeRepository()
    repository.register_hw_platform(
        HWPlatform(
            PlatformID.RPI5,
            "Raspberry Pi 5",
            RPiGenerator,
            RPiHWManager,
            RPiHost,
            create_autospec(RPICompiler),
        )
    )
    explorer = Explorer(repository)
    explorer.experiment_dir = tmp_path
    explorer.choose_target_hw(
        PlatformID.RPI5,
        compiler_params=CompilerParams(),
        communication_params=SSHParams("", ""),
    )

    dataset = SampleDataset()
    model = SampleMLP(input_dim=2).eval()
    with torch.no_grad():
        expected = model(dataset.inputs)

    explorer.generate_for_hw_platform(
        model=model, model_name="model.pt", dataset_spec=DatasetSpecification(dataset=dataset)
    )

    files = {"latency_inputs.pt": b""}
    restored = torch.jit.load(str(explorer.model_dir / "model.pt"), _extra_files=files)
    (placeholder,) = torch.load(BytesIO(files["latency_inputs.pt"]), weights_only=True)
    torch.testing.assert_close(placeholder, torch.zeros_like(dataset.inputs[:1]))
    with torch.no_grad():
        torch.testing.assert_close(restored(dataset.inputs), expected)
