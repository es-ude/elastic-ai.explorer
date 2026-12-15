from pathlib import Path

import tflite
from tflite.Model import Model

# Mapping from TFLite builtin op name -> MicroMutableOpResolver method
OP_TO_RESOLVER = {
    "ADD": "AddAdd",
    "RELU": "AddRelu",
    "FULLY_CONNECTED": "AddFullyConnected",
    "DEPTHWISE_CONV_2D": "AddDepthwiseConv2D",
    "TRANSPOSE": "AddTranspose",
    "CONV_2D": "AddConv2D",
    "LOGISTIC": "AddLogistic",
    "MAX_POOL_2D": "AddMaxPool2D",
    "AVERAGE_POOL_2D": "AddAveragePool2D",
    "SOFTMAX": "AddSoftmax",
    "MUL": "AddMul",
    "SUB": "AddSub",
    "DIV": "AddDiv",
    "EXP": "AddExp",
    "MEAN": "AddMean",
    "SQUEEZE": "AddSqueeze",
    "PAD": "AddPad",
    "RESHAPE": "AddReshape",
    "TANH": "AddTanh",
    "SIGMOID": "AddLogistic",  # logistic is sigmoid
    "ABS": "AddAbs",
    "NEG": "AddNeg",
    "SLICE": "AddSlice",
    "STRIDED_SLICE": "AddStridedSlice",
    "RELU6": "AddRelu6",
    "L2_NORMALIZATION": "AddL2Normalization",
    "CONCATENATION": "AddConcatenation",
    "TRANSPOSE_CONV": "AddTransposeConv",
    "EXPAND_DIMS": "AddExpandDims",
    "SPLIT": "AddSplit",
    "SPLIT_V": "AddSplitV",
    "UNPACK": "AddUnpack",
    "PACK": "AddPack",
    "RESIZE_NEAREST_NEIGHBOR": "AddResizeNearestNeighbor",
    "RESIZE_BILINEAR": "AddResizeBilinear",
    "CAST": "AddCast",
    "FLOOR": "AddFloor",
    "CEIL": "AddCeil",
    "BROADCAST_TO": "AddBroadcastTo",
}


def get_tflite_ops(model_path):
    with open(model_path, "rb") as f:
        buf = f.read()
    model = Model.GetRootAs(buf, 0)

    op_codes = []
    for i in range(model.OperatorCodesLength()):
        op_code = model.OperatorCodes(i)
        if op_code:
            builtin_code = op_code.BuiltinCode()
            name = tflite.opcode2name(builtin_code)
            op_codes.append(name)
    return op_codes


def generate_resolver_h(tflite_file, output_file):
    ops = get_tflite_ops(tflite_file)
    print(f"Detected ops in model: {ops}")

    resolver_calls = []
    for op in ops:
        if op in OP_TO_RESOLVER:
            resolver_calls.append(f"    resolver->{OP_TO_RESOLVER[op]}();")
        else:
            resolver_calls.append(f"    // Add mapping for {op}")

    with open(output_file, "w") as f:
        f.write("// Auto-generated resolver ops\n")
        f.write("// Generated from: {}\n".format(Path(tflite_file).name))
        f.write("\n".join(resolver_calls))
        f.write("\n")

    print(f"Generated {output_file} with {len(resolver_calls)} entries.")


def generate_latency_resolver_h(tflite_file: Path, output_file: Path) -> None:
    """Size the Pico latency resolver for the distinct registrations in this model."""
    registrations = []
    for op in get_tflite_ops(tflite_file):
        if op not in OP_TO_RESOLVER:
            raise ValueError(f"No Pico latency resolver mapping for operator {op}")
        method = OP_TO_RESOLVER[op]
        if method not in registrations:
            registrations.append(method)

    # MicroMutableOpResolver requires a positive capacity even for an identity model.
    capacity = max(1, len(registrations))
    with output_file.open("w") as header:
        header.write("#pragma once\n")
        header.write(f"using LatencyResolver = tflite::MicroMutableOpResolver<{capacity}>;\n\n")
        header.write("inline bool registerOperators(LatencyResolver& resolver)\n{\n")
        for method in registrations:
            header.write(f"    if (resolver.{method}() != kTfLiteOk) return false;\n")
        header.write("    return true;\n}\n")
