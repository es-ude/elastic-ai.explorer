# Add an Explorer target

Start with the model you want to run and the artifact your runtime consumes. If an existing generator produces that artifact and the standard layers meet your needs, the entire integration is an empty Python package and a TOML file. Write Python for behavior unique to your target, such as a new export format or an operation with different construction rules.

## 1. Add a target with two files

In an editable Explorer checkout, create this directory under `elasticai/explorer/targets/`:

```text
mlp_cpu/
├── __init__.py
└── target.toml
```

Leave `__init__.py` empty. Put the following in `target.toml`:

```toml
standard_adapters = true

[target]
id = "mlp-cpu"
description = "Full-precision MLP inference on CPU"
generator = "elasticai.explorer.targets.pytorch.generator:PyTorchGenerator"

[operations]
include = ["linear", "relu"]
```

This declares a target that can search over linear layers and ReLU and export a PyTorch CPU program. The shared linear builder already knows how to sample hidden widths and derive the final width from the requested output shape. Put `standard_adapters` before the first TOML table so it applies to the whole descriptor.

Run the following in your experiment directory using the environment where Explorer is installed:

```sh
explorer targets list
explorer targets use mlp-cpu
```

Check what the selected target actually exposes:

```python
from pathlib import Path
from elasticai.explorer import Explorer, KnowledgeRepository

explorer = Explorer(KnowledgeRepository())
target = explorer.choose_project_target(Path.cwd())
assert target.id == "mlp-cpu"
assert set(explorer.target_capabilities.operations) == {"linear", "relu"}
```

The CLI discovers bundled subpackages automatically. A separately distributed package registers a factory under the `elasticai.explorer.targets` entry-point group. See the [CLI guide](../README.md#target-cli) for that installation path.

## 2. Add Python only for behavior you change

**A different export format.** Set `generator = ".generator:MyGenerator"` and implement a zero-argument generator in `generator.py`. Its `generate(self, model, path, input_sample, quantization="full_precision")` method receives the evaluated PyTorch model, the destination path, and one unbatched dataset sample. Write the artifact, create any needed parent directories, and return the artifact path if callers need to load it. The [PyTorch implementation](../elasticai/explorer/targets/pytorch/generator.py) is a complete example that exports a batch of one while preserving the original model's training state.

**A new search operation.** For example, to offer a bounded ReLU as a separate searchable block, append the following to the descriptor:

```toml
[operations.relu6]
builder = ".layers:ReLU6Builder"
```

Add `layers.py` next to `target.toml`:

```python
from torch import nn
from elasticai.explorer.hw_nas.search_space.layer_builder import LayerBuilder


class ReLU6Builder(LayerBuilder):
    def build_layer(self, input_shape, search_parameters):
        return nn.ReLU6(), input_shape

    def get_last_layer(self, input_shape, search_parameters, output_shape):
        if input_shape != output_shape:
            raise ValueError("relu6 requires matching input and output shapes.")
        return self.build_layer(input_shape, search_parameters)
```

Both methods return the module and its output shape. Explorer calls the second method for the final layer. Once declared, `relu6` can appear in the experiment's search-space YAML as an `op_candidates` value. The descriptor defines what the target supports; the YAML defines which of those choices a particular experiment explores.

## 3. Descriptor reference

References use `.module:symbol` for code inside your target or `package.module:symbol` for an importable implementation elsewhere. Only the three entries in the first row are required.

| Location | Keys and behavior |
|---|---|
| `[target]` | `id` is the unique string used by the CLI and Python API. `description` describes the target. `generator` references the generator factory. |
| Optional target metadata | `required_tools` lists external executable names. `resource_estimator` references a factory returning an Explorer estimator. |
| Validation and provenance | `validate_model = "generator"` invokes the selected generator's `validate_model(model, input_sample)`; raise `ValueError` for an unsupported model. `revision_provider = "dependency"` records the installed dependency's Git commit or version. Alternatively, supply a callable reference for either field. A custom revision provider takes no arguments and returns a string or `None`. |
| `[dependency]` | `package` names the Python distribution. Optionally add `revision` for the install version, or `git_url` and `revision` for a Git source. Users run `explorer targets add <id>` to install it. External executables are reported separately. |
| `[operations]` | `include` opts into named [standard operations](../elasticai/explorer/targets/standard_operations.py). Omit the table for an empty catalog. |
| `[operations.<name>]` | Supply a `builder` for a custom operation. To specialize an existing operation, use `standard = "linear"`, for example, and override individual fields. `output_parameters` names parameters determined by the output shape in the final layer. `standalone = true` restricts the operation to a single-block model. |
| `[operations.<name>.parameters.<param>]` | Declare `value_type` (`int`, `float`, `bool`, or `str`), enumerated `values`, inclusive `min_value` and `max_value`, or `required`. Omitting the parameters table inherits the standard operation's parameters. Supplying it replaces the entire accepted parameter set. |
| `[formats]` | Set `choices` to a table mapping labels to builder arguments, or to a zero-argument provider returning that mapping. Declare `default`, `network_key`, and `layer_key`. Optional `trial_key` names the per-layer trial parameter. An optional `adapter(source_value, destination_value)` returns a conversion module or `None`. Set `uses_format = true` on participating operations; their builders receive the decoded format at construction. `allowed_formats` can narrow an operation to a list of labels or a provider returning them. |
| `[[adapters]]` | `from`, `to`, and `builder` register a shape transition between operations. Use `from = "*"` for a fallback. Reference a zero-argument module class with `forward(x)` and `infer_output_shape(input_shape)`. The root `standard_adapters` flag opts into the shared shape adapters. |

## 4. Verify the integration

- **Discovery:** list the target in a fresh environment before installing its optional SDK. After installation, select it and inspect its capabilities as in step 1.
- **Search:** run a small search with one supported candidate and check the returned model's layers and output shape. Try an undeclared operation to check that validation identifies it before training.
- **Export:** export the evaluated model with a representative input, reload or run the artifact in the target runtime, and compare its output with the model. For a generator that exposes verification, exercise its `verify()` method. If you distribute a wheel, repeat discovery and export from that wheel to catch missing descriptors or runtime assets.

The [PyTorch descriptor](../elasticai/explorer/targets/pytorch/target.toml) shows a target composed entirely of standard search operations. The [Creator Spartan-7 descriptor](../elasticai/explorer/targets/creator_spartan7_s50/target.toml) shows custom layers, format providers, adapters, model validation, and a synthesis-backed resource estimator together.
