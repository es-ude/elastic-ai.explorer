import re
from dataclasses import replace

import pytest

from elasticai.explorer import FormatSpec
from elasticai.explorer.hw_nas.search_space.validation import (
    SearchSpaceValidationError,
    validate_search_space,
)
from tests.fixture_target import create_target


@pytest.fixture(scope="module")
def capabilities():
    return create_target().capabilities_factory()


@pytest.fixture
def formatted(capabilities):
    return replace(
        capabilities,
        operations={name: replace(op, uses_format=True) for name, op in capabilities.operations.items()},
        formats=FormatSpec(
            choices={"low": 1, "high": 2},
            default="low",
            network_key="precision",
            layer_key="layer_precision",
        ),
    )


@pytest.fixture
def standalone(capabilities):
    return replace(
        capabilities, operations={"lstm": replace(capabilities.operations["lstm"], standalone=True)}
    )


@pytest.fixture
def search_space():
    return {
        "input": 8,
        "output": 2,
        "sequence": [
            {"block": "hidden", "op_candidates": "dense_with_activation"},
            {"block": "output", "op_candidates": "linear"},
        ],
        "default_op_params": {"linear": {"width": [4, 8]}},
        "composites": {
            "dense_with_activation": {
                "sequence": [
                    {"block": "dense", "op_candidates": "linear"},
                    {"block": "activation", "op_candidates": "relu"},
                ]
            }
        },
    }


def test_target_accepts_nested_operations_and_repeat_refs(capabilities, search_space):
    search_space["sequence"].insert(
        1, {"block": "more_hidden", "type_repeat": {"type": "repeat_block", "ref_block": "hidden"}}
    )
    validate_search_space(search_space, capabilities)


def test_target_rejects_all_unsupported_operation_choices(capabilities, search_space):
    block = search_space["composites"]["dense_with_activation"]["sequence"][1]
    block["op_candidates"] = ["relu", "absent"]
    path = "composites.dense_with_activation.sequence[1].op_candidates[1]"
    with pytest.raises(SearchSpaceValidationError, match=re.escape(f"{capabilities.target_id}', {path}")):
        validate_search_space(search_space, capabilities)


def test_target_validates_only_reachable_composites(capabilities, search_space):
    search_space["composites"]["unused"] = {"sequence": [{"block": "invalid", "op_candidates": "absent"}]}
    validate_search_space(search_space, capabilities)


def test_target_rejects_recursive_composites_and_invalid_repeat_refs(capabilities, search_space):
    block = search_space["composites"]["dense_with_activation"]["sequence"][1]
    block["op_candidates"] = "dense_with_activation"
    with pytest.raises(SearchSpaceValidationError, match="recursive composite 'dense_with_activation'"):
        validate_search_space(search_space, capabilities)

    block["op_candidates"] = "relu"
    search_space["sequence"][0]["type_repeat"] = {"type": "repeat_block", "ref_block": "output"}
    with pytest.raises(SearchSpaceValidationError, match=r"sequence\[0\]\.type_repeat\.ref_block"):
        validate_search_space(search_space, capabilities)


def test_target_validates_effective_parameters_and_allows_omitted_output_width(
    capabilities, search_space
):
    search_space["default_op_params"]["linear"] = {"width": 0}
    dense = search_space["composites"]["dense_with_activation"]["sequence"][0]
    # A local declaration replaces the operation's entire default mapping.
    dense["linear"] = {"width": {"start": 2, "end": 8, "step": 2}}
    search_space["sequence"][1]["linear"] = {}
    validate_search_space(search_space, capabilities)

    dense.pop("linear")
    with pytest.raises(SearchSpaceValidationError, match=r"default_op_params\.linear\.width"):
        validate_search_space(search_space, capabilities)

    dense["linear"] = {}
    with pytest.raises(SearchSpaceValidationError, match="missing required parameter"):
        validate_search_space(search_space, capabilities)


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"width": 4.5}, "expected int"),
        ({"width": [True, 4]}, "expected int"),
        ({"width": {"start": 2, "end": 8, "step": 0}}, "positive step"),
        ({"width": {"start": 8, "end": 2}}, "increasing order"),
        ({"width": 4, "pool": "max"}, "unsupported parameter"),
        ({"width": 4, "activation": "unknown"}, "unsupported value"),
    ],
)
def test_target_rejects_invalid_operation_parameter(capabilities, search_space, params, error):
    search_space["default_op_params"]["linear"] = params
    with pytest.raises(SearchSpaceValidationError, match=error):
        validate_search_space(search_space, capabilities)


@pytest.mark.parametrize(
    ("key", "options", "error"),
    [
        ("precision", 8.4, "unsupported format"),
        ("layer_precision", ["low", "unknown"], "unsupported format"),
        ("layer_precision", [], "expected at least one choice"),
    ],
)
def test_target_rejects_invalid_precision_choices(formatted, search_space, key, options, error):
    search_space[key] = options
    with pytest.raises(SearchSpaceValidationError, match=error):
        validate_search_space(search_space, formatted)


def test_target_rejects_formats_unsupported_by_a_specific_operation(formatted, search_space):
    search_space["layer_precision"] = ["low", "high"]
    relu = replace(formatted.operations["relu"], allowed_formats=("low",))
    formatted = replace(formatted, operations={**formatted.operations, "relu": relu})
    with pytest.raises(SearchSpaceValidationError, match=r"layer_precision\[1\].*relu"):
        validate_search_space(search_space, formatted)
    search_space.pop("layer_precision")
    validate_search_space(search_space, formatted)


def test_target_does_not_allow_implicit_identity(capabilities, search_space):
    search_space["sequence"][0]["op_candidates"] = "identity"
    with pytest.raises(SearchSpaceValidationError, match="operation 'identity' is not supported"):
        validate_search_space(search_space, capabilities)


def test_target_accepts_a_standalone_operation_in_a_single_block_composite(standalone, search_space):
    search_space["sequence"] = [{"block": "wrapped", "op_candidates": "recurrent"}]
    search_space["composites"]["recurrent"] = {
        "sequence": [{"block": "network", "op_candidates": "lstm"}]
    }
    validate_search_space(search_space, standalone)


@pytest.mark.parametrize("depth", [0, 2, [0, 1], {"start": 1, "end": 2}])
def test_target_rejects_standalone_operation_with_optional_or_repeat_depth(
    standalone, search_space, depth
):
    search_space["sequence"] = [
        {
            "block": "recurrent",
            "op_candidates": "lstm",
            "type_repeat": {"depth": depth},
        }
    ]
    with pytest.raises(SearchSpaceValidationError, match=r"sequence\[0\]\.op_candidates.*only block"):
        validate_search_space(search_space, standalone)


def test_target_rejects_a_standalone_operation_nested_with_another_block(standalone, search_space):
    search_space["sequence"][0]["op_candidates"] = "recurrent"
    search_space["composites"]["recurrent"] = {
        "sequence": [{"block": "network", "op_candidates": "lstm"}]
    }
    with pytest.raises(
        SearchSpaceValidationError, match=r"composites\.recurrent\.sequence\[0\].*only block"
    ):
        validate_search_space(search_space, standalone)
