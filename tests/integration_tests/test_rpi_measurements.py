"""Run the Pi measurement programs locally with the LibTorch bundled with PyTorch."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from elasticai.explorer import get_path_to_rbpi_environment
from elasticai.explorer.platforms.generator.rpi_dataset import export_dataset_for_rpi
from elasticai.explorer.platforms.generator.RPIGenerator import RPiGenerator

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None or sys.platform not in {"darwin", "linux"}:
        pytest.skip("Native LibTorch tests require a C++ compiler on macOS or Linux.")
    destination = tmp_path_factory.mktemp("pi-programs")
    torch_dir = Path(torch.__file__).parent
    for name in ("measure_accuracy", "measure_latency"):
        subprocess.run(
            [
                compiler,
                "-std=c++20",
                f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                f"-I{torch_dir}/include",
                f"-I{torch_dir}/include/torch/csrc/api/include",
                str(get_path_to_rbpi_environment() / "code" / f"{name}.cpp"),
                f"-L{torch_dir}/lib",
                f"-Wl,-rpath,{torch_dir}/lib",
                "-ltorch",
                "-ltorch_cpu",
                "-lc10",
                "-o",
                str(destination / name),
            ],
            check=True,
        )
    return destination


class MaskedRegression(nn.Module):
    def forward(self, indices: torch.Tensor, mask: torch.Tensor):
        assert indices.dtype == torch.int64 and indices.size() == [1, 7]
        assert mask.dtype == torch.bool and mask.size() == [1, 7]
        return indices.masked_fill(mask, 0).float().mean(1)


@pytest.mark.parametrize("named", [False, True])
def test_latency_uses_exported_shapes_dtypes_and_argument_names(programs, tmp_path, named):
    indices = torch.arange(7).unsqueeze(0)
    mask = indices > 3
    inputs = {"mask": mask, "indices": indices} if named else (indices, mask)
    model = tmp_path / "regression.pt"
    RPiGenerator().generate(MaskedRegression(), model, inputs)
    result = json.loads(subprocess.check_output([programs / "measure_latency", model]))["Latency"]
    assert result["unit"] == "microseconds"
    assert result["value"] >= 0


def test_latency_without_input_metadata_explains_how_to_reexport(programs, tmp_path):
    model = tmp_path / "legacy.pt"
    RPiGenerator().generate(nn.Linear(7, 2), model)
    result = subprocess.run([programs / "measure_latency", model], capture_output=True, text=True)
    assert result.returncode != 0
    assert "input_sample" in result.stderr


def test_accuracy_preserves_integer_embedding_indices(programs, tmp_path):
    classifier = nn.Sequential(nn.Embedding.from_pretrained(torch.eye(3)), nn.Flatten())
    indices = torch.tensor([[2], [1], [0]])
    dataset = export_dataset_for_rpi(TensorDataset(indices, indices.flatten()), tmp_path)
    model = tmp_path / "embedding.pt"
    RPiGenerator().generate(classifier, model, indices[:1])
    command = [programs / "measure_accuracy", model, dataset]
    assert json.loads(subprocess.check_output(command))["Accuracy"]["value"] == 100


@pytest.mark.parametrize(("shape", "classes"), [((3, 5, 6), 3), ((2, 8), 1)])
def test_accuracy_matches_pytorch_including_partial_batch(programs, tmp_path, shape, classes):
    features = torch.arange(67 * torch.Size(shape).numel(), dtype=torch.float32).reshape(67, *shape)
    features = features.remainder(7) - 3
    linear = nn.Linear(features[0].numel(), classes, bias=False)
    classifier = nn.Sequential(nn.Flatten(), linear).eval()
    with torch.no_grad():
        linear.weight.copy_(torch.eye(classes, features[0].numel()))
        scores = classifier(features)
        labels = (scores[:, 0] >= 0).long() if classes == 1 else scores.argmax(1)
    labels[64] = (labels[64] + 1) % max(classes, 2)
    dataset = export_dataset_for_rpi(
        TensorDataset(features, labels), tmp_path, sample_count=65, binary_threshold=0.0
    )
    model = tmp_path / "classifier.pt"
    RPiGenerator().generate(classifier, model, features[:1])
    command = [programs / "measure_accuracy", model, dataset]
    result = json.loads(subprocess.check_output(command))["Accuracy"]
    assert result["unit"] == "percent"
    assert result["value"] == pytest.approx(100 * 64 / 65, abs=0.001)


def test_accuracy_rejects_out_of_range_labels(programs, tmp_path):
    model = tmp_path / "classifier.pt"
    RPiGenerator().generate(nn.Linear(3, 2), model)
    dataset = export_dataset_for_rpi(TensorDataset(torch.zeros(1, 3), torch.tensor([2])), tmp_path)
    result = subprocess.run(
        [programs / "measure_accuracy", model, dataset], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "class range" in result.stderr
