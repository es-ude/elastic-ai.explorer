#include <torch/data.h>
#include <torch/script.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
size_t sampleCount(int argc, const char* argv[], size_t available)
{
    if (argc == 2)
    {
        return available;
    }
    const std::string_view argument(argv[2]);
    const auto end = argument.data() + argument.size();
    size_t count = 0;
    const auto result = std::from_chars(argument.data(), end, count);
    if (result.ec != std::errc{} || result.ptr != end || count == 0)
    {
        throw std::invalid_argument("sample_count must be a positive integer");
    }
    return std::min(count, available);
}

double measureAccuracy(torch::jit::Module& model, int argc, const char* argv[])
{
    auto dataset = torch::data::datasets::MNIST(
                       "data/mnist/MNIST/raw", torch::data::datasets::MNIST::Mode::kTest)
                       .map(torch::data::transforms::Normalize<>(0.1307, 0.3081))
                       .map(torch::data::transforms::Stack<>());
    const size_t count = sampleCount(argc, argv, dataset.size().value());
    auto loader = torch::data::make_data_loader(
        std::move(dataset), torch::data::samplers::SequentialSampler(count), 64);

    size_t correct = 0;
    for (const auto& batch : *loader)
    {
        auto predictions = model.forward({batch.data}).toTensor().argmax(1);
        correct += predictions.eq(batch.target).sum().item<int64_t>();
    }
    return 100.0 * correct / count;
}
} // namespace

int main(int argc, const char* argv[])
{
    if (argc != 2 && argc != 3)
    {
        std::cerr << "usage: measure_accuracy_mnist <model> [sample_count]\n";
        return 1;
    }

    try
    {
        torch::NoGradGuard no_grad;
        auto model = torch::jit::load(argv[1]);
        model.eval();
        const double accuracy = measureAccuracy(model, argc, argv);
        std::printf("{\"Accuracy\": {\"value\": %.3f, \"unit\": \"percent\"}}\n", accuracy);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
