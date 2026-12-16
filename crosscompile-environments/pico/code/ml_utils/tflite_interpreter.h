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

private:
    bool ensureTensorArena();
    bool createInterpreter(const tflite::Model* model);

    const uint8_t* modelBuffer;
    tflite::MicroOpResolver& resolver;
    size_t tensorArenaSize;
    std::unique_ptr<uint8_t[]> ownedArena;
    uint8_t* tensorArena;
    std::optional<tflite::MicroInterpreter> interpreter;
};

#endif
