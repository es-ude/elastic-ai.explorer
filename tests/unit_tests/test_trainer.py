from unittest.mock import Mock, call

import torch
from torch import nn
from torch.optim import Optimizer

from elasticai.explorer.training.data import DatasetSpecification
from elasticai.explorer.training.trainer import ReconstructionAutoencoderTrainer


def test_autoencoder_trainer_uses_input_as_reconstruction_target():
    samples = torch.ones(8, 1)
    dataset = DatasetSpecification(dataset=samples, train_val_test_ratio=[0.5, 0.25, 0.25])
    trainer = ReconstructionAutoencoderTrainer("cpu", dataset, batch_size=4)
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    optimizer = Mock(spec=Optimizer)
    trainer.configure_optimizer(optimizer)

    trainer.train_epoch(model, epoch=0)

    assert optimizer.method_calls == [call.zero_grad(set_to_none=True), call.step()]
    assert model.weight.grad.item() == -2.0
    assert trainer.validate(model) == ({}, 1.0)
    assert trainer.test(model) == ({}, 1.0)
