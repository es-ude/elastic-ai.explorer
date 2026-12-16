from pathlib import Path

import tflite
from tflite.Model import Model

from elasticai.explorer.platforms import UnsupportedModelError

# kMaxInputNum in the pinned pico-tflmicro kernels/concatenation.cpp.
MAX_CONCATENATION_INPUTS = 10


def _validate_concatenations(model: Model) -> None:
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
            if (
                code == tflite.BuiltinOperator.CONCATENATION
                and op.InputsLength() > MAX_CONCATENATION_INPUTS
            ):
                raise UnsupportedModelError(
                    f"CONCATENATION in subgraph {i}, node {j} has {op.InputsLength()} inputs. "
                    f"Pico TFLite Micro supports at most {MAX_CONCATENATION_INPUTS}. "
                    "For an unrolled LSTM, reduce the sequence length."
                )


def get_tflite_ops(model_path):
    with open(model_path, "rb") as f:
        buf = f.read()
    model = Model.GetRootAs(buf, 0)
    _validate_concatenations(model)

    op_codes = []
    for i in range(model.OperatorCodesLength()):
        op_code = model.OperatorCodes(i)
        if op_code:
            builtin_code = op_code.BuiltinCode()
            name = tflite.opcode2name(builtin_code)
            op_codes.append(name)
    return op_codes


def generate_resolver_h(tflite_file: Path, output_file: Path, resolver_methods: dict[str, str]) -> None:
    """Size the Pico resolver for the distinct registrations in this model."""
    registrations = []
    for op in get_tflite_ops(tflite_file):
        if op not in resolver_methods:
            raise UnsupportedModelError(
                f"The Pico TFLM image has no built-in registration for operator {op}"
            )
        method = resolver_methods[op]
        if method not in registrations:
            registrations.append(method)

    # MicroMutableOpResolver requires a positive capacity even for an identity model.
    capacity = max(1, len(registrations))
    with output_file.open("w") as header:
        header.write("#pragma once\n")
        header.write(f"using ModelResolver = tflite::MicroMutableOpResolver<{capacity}>;\n\n")
        header.write("inline bool registerOperators(ModelResolver& resolver)\n{\n")
        for method in registrations:
            header.write(f"    if (resolver.{method}() != kTfLiteOk) return false;\n")
        header.write("    return true;\n}\n")
