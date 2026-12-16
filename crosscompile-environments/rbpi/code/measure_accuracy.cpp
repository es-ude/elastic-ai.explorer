#include <torch/script.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
constexpr int64_t batchSize = 64;

struct EvaluationDataset
{
    torch::Tensor features;
    torch::Tensor labels;
    double binaryThreshold;
};

EvaluationDataset loadDataset(const char* path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0)
    {
        throw std::runtime_error("Cannot open evaluation dataset or file is empty");
    }
    std::vector<char> bytes(file.tellg());
    file.seekg(0);
    if (!file.read(bytes.data(), bytes.size()))
    {
        throw std::runtime_error("Could not read the evaluation dataset");
    }

    const auto archive = torch::jit::pickle_load(bytes);
    const auto& fields = archive.toTupleRef().elements();
    TORCH_CHECK(fields.size() == 3, "Expected features, labels and binary threshold");
    EvaluationDataset data{fields[0].toTensor(), fields[1].toTensor(), fields[2].toDouble()};
    TORCH_CHECK(data.features.dim() >= 1 && data.features.numel() > 0 &&
                data.labels.dim() == 1 && data.labels.size(0) == data.features.size(0) &&
                data.labels.scalar_type() == torch::kLong && std::isfinite(data.binaryThreshold),
                "Invalid evaluation dataset");
    return data;
}

torch::Tensor predictClasses(const torch::Tensor& scores, const torch::Tensor& labels, double threshold)
{
    TORCH_CHECK((scores.dim() == 1 || scores.dim() == 2) && scores.size(0) == labels.size(0) &&
                scores.numel() > 0, "Expected one score or class vector per sample");
    TORCH_CHECK(torch::isfinite(scores).all().item<bool>(), "Non-finite class score");

    const int64_t width = scores.dim() == 1 ? 1 : scores.size(1);
    const int64_t classes = width == 1 ? 2 : width;
    TORCH_CHECK(labels.min().item<int64_t>() >= 0 && labels.max().item<int64_t>() < classes,
                "Label outside the model's class range");
    if (width == 1)
    {
        return scores.reshape_as(labels).ge(threshold).to(torch::kLong);
    }
    return scores.argmax(1);
}

double measureAccuracy(torch::jit::Module& model, const EvaluationDataset& data)
{
    const int64_t count = data.labels.size(0);
    int64_t correct = 0;
    for (int64_t start = 0; start < count; start += batchSize)
    {
        const auto features = data.features.slice(0, start, start + batchSize);
        const auto labels = data.labels.slice(0, start, start + batchSize);
        const auto scores = model.forward({features}).toTensor();
        const auto predictions = predictClasses(scores, labels, data.binaryThreshold);
        correct += predictions.eq(labels).sum().item<int64_t>();
    }
    return 100.0 * correct / count;
}
} // namespace

int main(int argc, const char* argv[])
{
    if (argc != 3)
    {
        std::cerr << "usage: measure_accuracy <model> <evaluation_dataset>\n";
        return 1;
    }

    try
    {
        torch::NoGradGuard no_grad;
        auto model = torch::jit::load(argv[1], torch::kCPU);
        model.eval();
        const double accuracy = measureAccuracy(model, loadDataset(argv[2]));
        std::printf("{\"Accuracy\": {\"value\": %.3f, \"unit\": \"percent\"}}\n", accuracy);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
