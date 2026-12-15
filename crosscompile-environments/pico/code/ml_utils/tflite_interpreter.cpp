#include "tflite_interpreter.h"

#include <algorithm>
#include <cstring>
#include <new>

#include "tensorflow/lite/micro/system_setup.h"
#include "output_functions.h"

namespace
{
bool matchesFloatBuffer(const TfLiteTensor* tensor, size_t count)
{
    return tensor && tensor->type == kTfLiteFloat32 && tensor->data.f &&
           tensor->bytes == count * sizeof(float);
}

bool fillSyntheticTensor(TfLiteTensor& input)
{
    switch (input.type)
    {
    case kTfLiteFloat32:
        std::fill_n(input.data.f, input.bytes / sizeof(float), 0.5f);
        return true;
    case kTfLiteInt8:
    case kTfLiteUInt8:
        // The zero point represents real zero for quantized tensors.
        std::memset(input.data.raw, input.params.zero_point, input.bytes);
        return true;
    case kTfLiteInt16:
        std::fill_n(input.data.i16, input.bytes / sizeof(int16_t), input.params.zero_point);
        return true;
    case kTfLiteInt32:
    case kTfLiteInt64:
    case kTfLiteBool:
        std::memset(input.data.raw, 0, input.bytes);
        return true;
    default:
        return false;
    }
}
} // namespace

TfLiteInterpreter::TfLiteInterpreter(const uint8_t* modelBuffer, tflite::MicroOpResolver& resolver,
                                     size_t tensorArenaSize, uint8_t* tensorArena)
    : modelBuffer(modelBuffer), resolver(resolver), tensorArenaSize(tensorArenaSize),
      tensorArena(tensorArena) {}

TfLiteInterpreter::InitStatus TfLiteInterpreter::initialize()
{
    if (interpreter)
    {
        return Ready;
    }

    tflite::InitializeTarget();
    const auto* model = tflite::GetModel(modelBuffer);
    if (model->version() != TFLITE_SCHEMA_VERSION)
    {
        return UnsupportedSchema;
    }

    if (!ensureTensorArena() || !createInterpreter(model))
    {
        return AllocationFailed;
    }
    return Ready;
}

bool TfLiteInterpreter::ensureTensorArena()
{
    if (tensorArena)
    {
        return true;
    }

    ownedArena.reset(new (std::nothrow) uint8_t[tensorArenaSize]);
    tensorArena = ownedArena.get();
    return tensorArena != nullptr;
}

bool TfLiteInterpreter::createInterpreter(const tflite::Model* model)
{
    interpreter.emplace(model, resolver, tensorArena, tensorArenaSize);
    if (interpreter->AllocateTensors() != kTfLiteOk)
    {
        interpreter.reset();
        return false;
    }
    return true;
}

TfLiteTensor* TfLiteInterpreter::getInput(size_t index)
{
    return interpreter && index < interpreter->inputs_size() ? interpreter->input(index) : nullptr;
}

TfLiteTensor* TfLiteInterpreter::getOutput(size_t index)
{
    return interpreter && index < interpreter->outputs_size() ? interpreter->output(index) : nullptr;
}

int TfLiteInterpreter::prepareSyntheticInputs()
{
    if (!interpreter)
    {
        return -1;
    }
    for (size_t i = 0; i < interpreter->inputs_size(); ++i)
    {
        auto* input = getInput(i);
        if (!input || !fillSyntheticTensor(*input))
        {
            return -1;
        }
    }
    return 0;
}

int TfLiteInterpreter::invoke()
{
    return interpreter && interpreter->Invoke() == kTfLiteOk ? 0 : -1;
}

int TfLiteInterpreter::classify(const float* sample, size_t inputCount, float* scores, size_t classCount)
{
    auto* input = getInput(0);
    const auto* output = getOutput(0);
    if (!matchesFloatBuffer(input, inputCount) || !matchesFloatBuffer(output, classCount))
    {
        return -1;
    }

    std::copy_n(sample, inputCount, input->data.f);
    if (invoke() != 0)
    {
        return -2;
    }

    std::copy_n(output->data.f, classCount, scores);
    return argmax(scores, classCount);
}
