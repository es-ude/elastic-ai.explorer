#include <algorithm>
#include <cmath>
#include <cstdio>
#include <optional>

#include "pico/bootrom.h"
#include "pico/stdlib.h"
#include "dataset.h"
#include "measurement.h"
#include "output_functions.h"

namespace
{
constexpr uint32_t serialStartupDelayMs = 2000;
constexpr uint32_t delayBeforeResetMs = 2000;

void reportError(const char* message)
{
    printf("{\"Accuracy\":{\"value\":-1,\"unit\":\"Error\",\"message\":\"%s\"}}\n", message);
}

void reportAccuracy(size_t correct)
{
    const double percent = 100.0 * correct / dataset::sampleCount;
    printf("{\"Accuracy\":{\"value\":%.3f,\"unit\":\"percent\"}}\n", percent);
}

bool matchesDataset(const TfLiteTensor& input)
{
    if (input.type != kTfLiteFloat32 || !input.data.f || input.bytes != sizeof(dataset::features[0]))
    {
        return false;
    }

    // Singleton axes can move between channels-first and channels-last exports.
    size_t axis = 0;
    for (int i = 0; i < input.dims->size; ++i)
    {
        const int dimension = input.dims->data[i];
        if (dimension == 1)
        {
            continue;
        }
        if (axis >= dataset::featureShape.size() || dimension != dataset::featureShape[axis])
        {
            return false;
        }
        ++axis;
    }
    return axis == dataset::featureShape.size();
}

bool isSingleScoreVector(const TfLiteTensor& output)
{
    if (output.type != kTfLiteFloat32 || !output.data.f || output.bytes == 0)
    {
        return false;
    }
    // Accept a single score or a class vector, optionally with a batch dimension of one.
    const auto& shape = *output.dims;
    return shape.size <= 1 || (shape.size == 2 && shape.data[0] == 1);
}

std::optional<uint32_t> predictClass(const float* scores, size_t scoreCount)
{
    for (size_t i = 0; i < scoreCount; ++i)
    {
        if (!std::isfinite(scores[i]))
        {
            return std::nullopt;
        }
    }
    if (scoreCount == 1)
    {
        return scores[0] >= dataset::binaryThreshold ? 1 : 0;
    }
    return argmax(scores, scoreCount);
}

void evaluateSamples(TfLiteInterpreter& interpreter, float* input, const TfLiteTensor& output)
{
    const size_t scoreCount = output.bytes / sizeof(float);
    const size_t classCount = scoreCount == 1 ? 2 : scoreCount;
    size_t correct = 0;
    for (size_t i = 0; i < dataset::sampleCount; ++i)
    {
        if (dataset::labels[i] >= classCount)
        {
            return reportError("Class index exceeds the model's class range");
        }

        std::copy_n(dataset::features[i], dataset::featureCount, input);
        if (interpreter.invoke() != 0)
        {
            return reportError("Inference failed");
        }

        const auto prediction = predictClass(output.data.f, scoreCount);
        if (!prediction)
        {
            return reportError("Non-finite class score");
        }
        correct += *prediction == dataset::labels[i];
    }
    reportAccuracy(correct);
}

void measureAccuracy(TfLiteInterpreter& interpreter)
{
    auto* input = interpreter.getInput(0);
    const auto* output = interpreter.getOutput(0);
    if (!input || interpreter.getInput(1) || !matchesDataset(*input))
    {
        return reportError("Expected one float32 input matching the dataset");
    }
    if (!output || interpreter.getOutput(1) || !isSingleScoreVector(*output))
    {
        return reportError("Expected one float32 class score vector");
    }
    evaluateSamples(interpreter, input->data.f, *output);
}
} // namespace

int main()
{
    stdio_init_all();
    sleep_ms(serialStartupDelayMs);
    if (auto* interpreter = initializeInterpreter(reportError))
    {
        measureAccuracy(*interpreter);
    }
    sleep_ms(delayBeforeResetMs);
    reset_usb_boot(1, 0);
    return 0;
}
