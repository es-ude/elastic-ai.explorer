import operator
import shutil

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from elasticai.explorer import Explorer, HWNASParameters, KnowledgeRepository, WeightedCriteria
from elasticai.explorer.hw_nas.estimators import ValidationAccuracyEstimator
from elasticai.explorer.hw_nas.search_space.exhaustive_sampler import ExhaustiveGridSampler
from elasticai.explorer.targets.creator_spartan7_s50.creator_dense import (
    CreatorBatchNormedLinearLayer,
    CreatorBufferedIdentityLayer,
    CreatorBufferlessIdentityLayer,
)
from elasticai.explorer.targets.creator_spartan7_s50.spartan7 import CreatorSpartan7S50Generator
from elasticai.explorer.training.data import DatasetSpecification
from elasticai.explorer.training.trainer import SupervisedTrainer


@pytest.mark.parametrize(
    "identity_builder",
    [
        CreatorBufferedIdentityLayer,
        pytest.param(CreatorBufferlessIdentityLayer, marks=pytest.mark.spartan7_extended),
    ],
)
def test_creator_batch_normalized_dense_and_identity_match_vhdl(tmp_path, identity_builder):
    pytest.importorskip("elasticai.creator")
    if not shutil.which("ghdl"):
        pytest.skip("GHDL is required for RTL verification.")

    dense = CreatorBatchNormedLinearLayer((8, 4))
    hidden, features = dense.build_layer(8, {"width": 4})
    identity, features = identity_builder((8, 4)).build_layer(features, {})
    output, _ = dense.get_last_layer(features, {"bias": False, "bn_affine": False}, 2)
    model = nn.Sequential(hidden, identity, output)

    # Update non-default running statistics on non-square weight matrices.
    inputs = torch.randn(10, 8, generator=torch.Generator().manual_seed(7)) + 1
    with torch.no_grad():
        hidden.bn_weight.copy_(torch.tensor([0.75, -1.5, 0.4, 1.0]))
        hidden.bn_bias.copy_(torch.tensor([1.0, -0.5, 0.25, 0.3]))
        model(inputs)
    model.eval()

    generator = CreatorSpartan7S50Generator()
    bundle = generator.generate(model, tmp_path / "model", inputs[0])
    verification = generator.verify(model, bundle)
    assert verification.outputs_checked == 2 * verification.inputs_checked


@pytest.mark.parametrize(
    "operations",
    [
        pytest.param(["creator_bufferless_identity"], id="single"),
        pytest.param(
            ["creator_bufferless_identity", "creator_buffered_identity"],
            id="both",
            marks=pytest.mark.spartan7_extended,
        ),
    ],
)
def test_search_uses_target_registered_dense_and_identity_layers(tmp_path, operations):
    pytest.importorskip("elasticai.creator")
    if not shutil.which("ghdl") or not shutil.which("yosys"):
        pytest.skip("GHDL and Yosys are required for FPGA-aware search.")

    explorer = Explorer(KnowledgeRepository())
    explorer.choose_target_hw("creator-spartan7-s50", export_only=True)
    explorer.experiment_dir = tmp_path / "study"
    space = tmp_path / "space.yaml"
    space.write_text(
        'input: 8\noutput: 2\ncreator_fixed_point: "8.4"\n'
        "sequence:\n"
        "  - block: dense\n"
        "    op_candidates: creator_batch_normed_linear\n"
        "    creator_batch_normed_linear: {width: 4, bn_affine: true}\n"
        "  - block: pass_through\n"
        f"    op_candidates: [{', '.join(operations)}]\n"
        "  - block: output\n"
        "    op_candidates: creator_batch_normed_linear\n"
    )
    explorer.generate_search_space(space)

    inputs = torch.randint(-16, 17, (48, 8), generator=torch.Generator().manual_seed(7)) / 16
    labels = (inputs[:, 0] > 0).long()
    dataset = DatasetSpecification(
        dataset=TensorDataset(inputs, labels), train_val_test_ratio=[2 / 3, 1 / 6, 1 / 6]
    )
    criteria = WeightedCriteria()
    criteria.register_objective(
        ValidationAccuracyEstimator(
            lambda _: SupervisedTrainer("cpu", dataset, batch_size=8),
            epochs=1,
            learning_rate=0.01,
        )
    )
    predictor = explorer.target_hw_platform.resource_estimator(
        inputs[0], trial_bundles=explorer.model_dir, generator=explorer.generator
    )
    criteria.register_hard_constraint(predictor, operator.le, 2, metric="predicted_dsp48e1")
    results = explorer.search(
        ExhaustiveGridSampler(shuffle=False),
        criteria,
        HWNASParameters(max_search_trials=len(operations), top_n_models=len(operations), model_seed=7),
        count_search_space=False,
    )

    assert len(results) == len(operations)
    if len(operations) > 1:
        assert {r.parameters["block_pass_through/l0/operation"] for r in results} == set(operations)
    for result in results:
        assert result.artifacts.resource_counts["dsp48e1"] <= 2
        verification = explorer.generator.verify(result.model, result.artifacts.bundle_path)
        assert verification.outputs_checked == 2 * verification.inputs_checked
