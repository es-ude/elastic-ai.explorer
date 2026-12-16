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

size_t elementCount(const TfLiteTensor& tensor)
{
    if (tensor.type == kTfLiteFloat32 && tensor.data.f)
    {
        return tensor.bytes / sizeof(float);
    }
    if (tensor.type == kTfLiteInt8 && tensor.data.int8 &&
        std::isfinite(tensor.params.scale) && tensor.params.scale > 0)
    {
        return tensor.bytes;
    }
    return 0;
}

bool matchesDataset(const TfLiteTensor& input)
{
    if (elementCount(input) != dataset::featureCount)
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
    if (elementCount(output) == 0)
    {
        return false;
    }
    // Accept a single score or a class vector, optionally with a batch dimension of one.
    const auto& shape = *output.dims;
    return shape.size <= 1 || (shape.size == 2 && shape.data[0] == 1);
}

void loadFeatures(TfLiteTensor& input, const float* features)
{
    if (input.type == kTfLiteFloat32)
    {
        std::copy_n(features, dataset::featureCount, input.data.f);
        return;
    }
    for (size_t i = 0; i < dataset::featureCount; ++i)
    {
        const float quantized = std::round(features[i] / input.params.scale) + input.params.zero_point;
        input.data.int8[i] = static_cast<int8_t>(std::clamp(quantized, -128.0f, 127.0f));
    }
}

std::optional<uint32_t> predictClass(const TfLiteTensor& output, size_t scoreCount)
{
    if (output.type == kTfLiteInt8)
    {
        const auto* scores = output.data.int8;
        if (scoreCount == 1)
        {
            const float score = (scores[0] - output.params.zero_point) * output.params.scale;
            return score >= dataset::binaryThreshold ? 1 : 0;
        }
        // A shared positive scale and zero point preserve the order of the scores.
        return std::max_element(scores, scores + scoreCount) - scores;
    }
    const auto* scores = output.data.f;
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

void evaluateSamples(TfLiteInterpreter& interpreter, TfLiteTensor& input, const TfLiteTensor& output)
{
    const size_t scoreCount = elementCount(output);
    const size_t classCount = scoreCount == 1 ? 2 : scoreCount;
    size_t correct = 0;
    for (size_t i = 0; i < dataset::sampleCount; ++i)
    {
        if (dataset::labels[i] >= classCount)
        {
            return reportError("Class index exceeds the model's class range");
        }

        loadFeatures(input, dataset::features[i]);
        if (interpreter.invoke() != 0)
        {
            return reportError("Inference failed");
        }

        const auto prediction = predictClass(output, scoreCount);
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
        return reportError("Expected one float32 or int8 input matching the dataset");
    }
    if (!output || interpreter.getOutput(1) || !isSingleScoreVector(*output))
    {
        return reportError("Expected one float32 or int8 class score vector");
    }
    evaluateSamples(interpreter, *input, *output);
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
