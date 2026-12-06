from elasticai.explorer.platforms.generator.generator import Generator


class FixtureGenerator(Generator):
    def generate(self, model, path, input_sample, quantization="full_precision"):
        raise NotImplementedError("The test target only supports model search.")
