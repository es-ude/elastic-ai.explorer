#pragma once

#include <cstdint>

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "model.h"
#include "resolver_ops.h"
#include "tflite_interpreter.h"

inline TfLiteInterpreter* initializeInterpreter(void (*reportError)(const char*))
{
    static ModelResolver resolver;
    if (!registerOperators(resolver))
    {
        reportError("Operator registration failed");
        return nullptr;
    }

    alignas(16) static uint8_t tensorArena[TENSOR_ARENA_BYTES];
    static TfLiteInterpreter interpreter(model_tflite, resolver, sizeof(tensorArena), tensorArena);
    const auto status = interpreter.initialize();
    if (status == TfLiteInterpreter::Ready)
    {
        return &interpreter;
    }

    reportError(status == TfLiteInterpreter::UnsupportedSchema
                    ? "Unsupported model schema"
                    : "Tensor allocation failed");
    return nullptr;
}
