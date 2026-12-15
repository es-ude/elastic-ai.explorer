import pytest

from elasticai.explorer.platforms.generator import tflite_to_resolver


def test_latency_resolver_counts_distinct_registrations(tmp_path, monkeypatch):
    ops = ["ADD", "ADD", "SIGMOID", "LOGISTIC"]
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ops)
    header = tmp_path / "resolver_ops.h"
    tflite_to_resolver.generate_latency_resolver_h(tmp_path / "model.tflite", header)

    code = header.read_text()
    assert "MicroMutableOpResolver<2>" in code
    assert code.count("AddAdd()") == 1
    assert code.count("AddLogistic()") == 1


def test_latency_resolver_rejects_unmapped_ops_before_compilation(tmp_path, monkeypatch):
    monkeypatch.setattr(tflite_to_resolver, "get_tflite_ops", lambda path: ["CUSTOM"])
    with pytest.raises(ValueError, match="CUSTOM"):
        tflite_to_resolver.generate_latency_resolver_h(
            tmp_path / "model.tflite", tmp_path / "resolver_ops.h"
        )
