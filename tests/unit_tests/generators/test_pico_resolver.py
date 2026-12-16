from runpy import run_path

import pytest

from elasticai.explorer import get_path_to_pico_environment
from elasticai.explorer.platforms.generator import tflite_to_resolver


@pytest.fixture
def extract_registrations():
    script = get_path_to_pico_environment() / "extract_resolver.py"
    return run_path(str(script))["extract_registrations"]


def test_extract_builtin_methods_from_header(extract_registrations):
    header = """
    // TfLiteStatus AddOld() { return AddBuiltin(BuiltinOperator_OLD, x, y); }
    TfLiteStatus AddCustomOp() { return AddCustom("MyOp", Register_MyOp()); }
    TfLiteStatus AddSpecialName(
        const TFLMRegistration& registration = Register_EXAMPLE()) {
      return AddBuiltin(
          BuiltinOperator_EXAMPLE, registration, ParseExample);
    }
    TfLiteStatus AddQuantize() {
      return AddBuiltin(BuiltinOperator_QUANTIZE, Register_QUANTIZE(), ParseQuantize);
    }
    """
    assert extract_registrations(header) == {"EXAMPLE": "AddSpecialName", "QUANTIZE": "AddQuantize"}


@pytest.mark.parametrize(
    "header",
    [
        "no registrations",
        "TfLiteStatus AddA() { return AddBuiltin(BuiltinOperator_A, x, y); }" * 2,
        "TfLiteStatus AddA(int x) { return AddBuiltin(BuiltinOperator_A, x, y); }",
        "TfLiteStatus AddA() { return AddBuiltin(BuiltinOperator_A, x, y); }"
        "TfLiteStatus UnknownForm() { return AddBuiltin(BuiltinOperator_B, x, y); }",
    ],
)
def test_extraction_rejects_incomplete_or_ambiguous_mappings(extract_registrations, header):
    with pytest.raises(ValueError):
        extract_registrations(header)


def test_resolver_counts_distinct_registrations(tmp_path, monkeypatch):
    ops = ["ADD", "ADD", "SIGMOID", "LOGISTIC"]
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ops)
    header = tmp_path / "resolver_ops.h"
    methods = {"ADD": "AddAdd", "SIGMOID": "AddLogistic", "LOGISTIC": "AddLogistic"}
    tflite_to_resolver.generate_resolver_h(tmp_path / "model.tflite", header, methods)

    code = header.read_text()
    assert "MicroMutableOpResolver<2>" in code
    assert code.count("AddAdd()") == 1
    assert code.count("AddLogistic()") == 1


def test_empty_model_still_has_valid_resolver_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: [])
    header = tmp_path / "resolver_ops.h"
    tflite_to_resolver.generate_resolver_h(tmp_path / "model.tflite", header, {})
    assert "MicroMutableOpResolver<1>" in header.read_text()


def test_resolver_rejects_unmapped_ops_before_compilation(tmp_path, monkeypatch):
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ["CUSTOM"])
    with pytest.raises(ValueError, match="CUSTOM"):
        tflite_to_resolver.generate_resolver_h(tmp_path / "model.tflite", tmp_path / "resolver_ops.h", {})
