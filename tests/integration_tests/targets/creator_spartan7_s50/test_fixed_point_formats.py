import shutil

import pytest
import torch
from torch import nn

from elasticai.explorer.targets.creator_spartan7_s50.creator_capabilities import fixed_point_choices
from elasticai.explorer.targets.creator_spartan7_s50.spartan7 import CreatorSpartan7S50Generator


@pytest.mark.spartan7_extended
@pytest.mark.parametrize("fmt", fixed_point_choices().values(), ids=fixed_point_choices().keys())
def test_dense_format_matches_vhdl(tmp_path, fmt):
    pytest.importorskip("elasticai.creator")
    if not shutil.which("ghdl"):
        pytest.skip("GHDL is required for RTL verification.")
    from elasticai.explorer.targets.creator_spartan7_s50.creator_fixed_point import Spartan7Linear

    bits, frac = fmt
    layer = Spartan7Linear(2, 2, bits, frac)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.5, -1.0], [-0.5, 0.5]]))
        layer.bias.copy_(torch.tensor([1, -1]) / (1 << frac))
    model = nn.Sequential(layer).eval()
    limit = 1 << (bits - 1)
    samples = torch.tensor([[-limit, limit - 1], [limit - 1, -limit], [1, -1], [0, 0]]) / (1 << frac)
    generator = CreatorSpartan7S50Generator()
    bundle = generator.generate(model, tmp_path / "model", samples[0])
    verified = generator.verify(model, bundle, samples)
    assert (verified.inputs_checked, verified.outputs_checked) == (4, 8)
