#ifndef TFLITE_INTERPRETER_H
#define TFLITE_INTERPRETER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "tensorflow/lite/micro/micro_interpreter.h"

class TfLiteInterpreter
{
public:
    // The model, resolver and any caller-provided arena must outlive the interpreter.
    TfLiteInterpreter(const uint8_t* modelBuffer, tflite::MicroOpResolver& resolver,
                      size_t tensorArenaSize, uint8_t* tensorArena = nullptr);

    enum InitStatus { Ready = 0, UnsupportedSchema = -1, AllocationFailed = -2 };
    InitStatus initialize();

    // Return nullptr before initialization or for an invalid tensor index.
    TfLiteTensor* getInput(size_t index);
    TfLiteTensor* getOutput(size_t index);
    int prepareSyntheticInputs();
    int invoke();

    // Keep the accuracy caller's array sizes when forwarding to the classifier.
    template <size_t inputCount, size_t classCount>
    int runInference(const float (&sample)[inputCount], float (&scores)[classCount])
    {
        return classify(sample, inputCount, scores, classCount);
    }

private:
    bool ensureTensorArena();
    bool createInterpreter(const tflite::Model* model);
    int classify(const float* sample, size_t inputCount, float* scores, size_t classCount);

    const uint8_t* modelBuffer;
    tflite::MicroOpResolver& resolver;
    size_t tensorArenaSize;
    std::unique_ptr<uint8_t[]> ownedArena;
    uint8_t* tensorArena;
    std::optional<tflite::MicroInterpreter> interpreter;
};

#endif
