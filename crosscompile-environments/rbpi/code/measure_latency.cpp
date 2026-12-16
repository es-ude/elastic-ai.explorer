#include <torch/script.h>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr int warmupRuns = 5;
constexpr int measuredRuns = 10;

struct ModelInputs
{
    std::vector<torch::jit::IValue> args;
    torch::jit::Kwargs kwargs;
};

ModelInputs loadInputs(const std::string& data)
{
    if (data.empty())
    {
        throw std::runtime_error("Missing latency inputs. Re-export with RPiGenerator and input_sample.");
    }
    const auto sample = torch::jit::pickle_load(std::vector<char>(data.begin(), data.end()));
    ModelInputs inputs;
    if (sample.isGenericDict())
    {
        for (const auto& entry : sample.toGenericDict())
        {
            inputs.kwargs.emplace(entry.key().toStringRef(), entry.value().toTensor().contiguous());
        }
    }
    else
    {
        for (const auto& value : sample.toTupleRef().elements())
        {
            inputs.args.emplace_back(value.toTensor().contiguous());
        }
    }
    return inputs;
}

int64_t measureLatency(torch::jit::Module& model, const ModelInputs& inputs)
{
    for (int i = 0; i < warmupRuns; ++i)
    {
        model.forward(inputs.args, inputs.kwargs);
    }

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < measuredRuns; ++i)
    {
        model.forward(inputs.args, inputs.kwargs);
    }
    const auto elapsed = Clock::now() - start;
    return std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count() / measuredRuns;
}
} // namespace

int main(int argc, const char* argv[])
{
    if (argc != 2)
    {
        std::cerr << "usage: measure_latency <model>\n";
        return 1;
    }
    try
    {
        torch::NoGradGuard no_grad;
        torch::jit::ExtraFilesMap files{{"latency_inputs.pt", ""}};
        auto model = torch::jit::load(argv[1], torch::kCPU, files);
        model.eval();
        const auto inputs = loadInputs(files.at("latency_inputs.pt"));
        const auto latency = measureLatency(model, inputs);
        std::cout << R"({"Latency":{"value":)" << latency << R"(,"unit":"microseconds"}})" << '\n';
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
