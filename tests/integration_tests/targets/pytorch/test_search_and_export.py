import pytest
import torch
from torch import nn

from elasticai.explorer import Explorer, KnowledgeRepository, cli
from tests.search_helpers import search_one


@pytest.mark.parametrize(
    ("shape", "operation", "params"),
    [
        ([3], "linear", {"width": 4, "activation": "prelu"}),
        ([1, 8], "conv1d", {"out_channels": 2, "kernel_size": 3}),
        ([1, 6, 6], "conv2d", {"out_channels": 2, "kernel_size": 3}),
        ([4, 3], "lstm", {"hidden_size": 4}),
    ],
)
def test_pytorch_target_search_and_export(tmp_path, shape, operation, params):
    explorer = Explorer(KnowledgeRepository())
    assert cli.main(["targets", "use", "pytorch", "--project-dir", str(tmp_path)]) == 0
    explorer.choose_project_target(tmp_path)
    explorer.experiment_dir = tmp_path / "study"
    explorer.search_space_cfg = {
        "input": shape,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": operation, operation: params},
            {"block": "output", "op_candidates": "linear"},
        ],
    }
    result = search_one(explorer)
    model = result.model.train()
    if operation == "linear":
        fresh = result.build_model()
        assert next(m for m in model.modules() if isinstance(m, nn.PReLU)) is not next(
            m for m in fresh.modules() if isinstance(m, nn.PReLU)
        )
    sample = torch.randn(*shape)
    artifact = explorer.generator.generate(model, tmp_path / "models" / "winner", sample)
    assert model.training
    exported = torch.export.load(artifact).module()
    for example in (sample, -sample):
        inputs = example.unsqueeze(0)
        torch.testing.assert_close(exported(inputs), model.eval()(inputs))
