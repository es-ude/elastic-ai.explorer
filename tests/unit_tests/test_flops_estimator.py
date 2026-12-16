import pytest
import torch
from torch import nn

from elasticai.explorer.hw_nas.estimators import FLOPsEstimator


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize(
    ("layers", "bidirectional", "projection"),
    [(1, False, 0), (2, False, 0), (2, True, 0), (2, True, 2)],
    ids=["single", "stacked", "bidirectional", "projected"],
)
def test_lstm_flops_match_weight_shapes(batch_first, layers, bidirectional, projection):
    model = nn.LSTM(
        input_size=3,
        hidden_size=5,
        num_layers=layers,
        batch_first=batch_first,
        bidirectional=bidirectional,
        proj_size=projection,
    )
    sample = torch.zeros(2, 4, 3) if batch_first else torch.zeros(4, 2, 3)

    # Each weight participates in one multiply and one add per sequence position.
    weights = sum(p.numel() for name, p in model.named_parameters() if name.startswith("weight_"))
    cells = layers * (2 if bidirectional else 1) * model.hidden_size
    expected_per_position = 2 * weights + (3 + 5) * cells
    assert FLOPsEstimator(sample).estimate(model) == 2 * 4 * expected_per_position
