#include <cstdint>
#include <cstdio>
#include <optional>

#include "pico/bootrom.h"
#include "pico/stdlib.h"
#include "pico/time.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "model.h"
#include "resolver_ops.h"
#include "tflite_interpreter.h"

namespace
{
constexpr int warmupRuns = 10;
constexpr int measuredRuns = 256;
constexpr uint32_t serialStartupDelayMs = 2000;
constexpr uint32_t delayBeforeResetMs = 2000;

void reportError(const char* message)
{
    printf("{\"Latency\":{\"value\":-1,\"unit\":\"Error\",\"message\":\"%s\"}}\n", message);
}

void reportLatency(uint64_t averageUs)
{
    printf("{\"Latency\":{\"value\":%llu,\"unit\":\"microseconds\"}}\n", averageUs);
}

TfLiteInterpreter* initializeLatencyInterpreter()
{
    static LatencyResolver resolver;
    if (!registerOperators(resolver))
    {
        reportError("Operator registration failed");
        return nullptr;
    }

    alignas(16) static uint8_t tensorArena[LATENCY_TENSOR_ARENA_BYTES];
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

bool runInferences(TfLiteInterpreter& interpreter, int count)
{
    for (int i = 0; i < count; ++i)
    {
        if (interpreter.invoke() != 0)
        {
            return false;
        }
    }
    return true;
}

std::optional<uint64_t> measureAverageLatencyUs(TfLiteInterpreter& interpreter)
{
    const uint64_t startUs = time_us_64();
    if (!runInferences(interpreter, measuredRuns))
    {
        return std::nullopt;
    }
    return (time_us_64() - startUs) / measuredRuns;
}

void runLatencyBenchmark()
{
    auto* interpreter = initializeLatencyInterpreter();
    if (!interpreter)
    {
        return;
    }
    if (interpreter->prepareSyntheticInputs() != 0)
    {
        return reportError("Invalid or unsupported input tensor");
    }
    if (!runInferences(*interpreter, warmupRuns))
    {
        return reportError("Warmup failed");
    }

    const auto averageUs = measureAverageLatencyUs(*interpreter);
    if (!averageUs)
    {
        return reportError("Inference failed");
    }
    reportLatency(*averageUs);
}
} // namespace

int main()
{
    stdio_init_all();
    sleep_ms(serialStartupDelayMs);
    runLatencyBenchmark();
    sleep_ms(delayBeforeResetMs);
    reset_usb_boot(1, 0);
    return 0;
}
