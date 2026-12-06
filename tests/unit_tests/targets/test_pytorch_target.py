from elasticai.explorer import KnowledgeRepository
from elasticai.explorer.targets.pytorch.generator import PyTorchGenerator


def test_pytorch_target_registers_generator_and_search_operations():
    repository = KnowledgeRepository()
    target = repository.load_target("pytorch")
    assert target.model_generator is PyTorchGenerator
    capabilities = repository.load_target_capabilities(target.id)
    assert {"linear", "conv1d", "conv2d", "lstm"} <= capabilities.operations.keys()
