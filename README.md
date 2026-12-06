# elasticAI.explorer
HW-NAS-based toolbox for optimizing DNN architectures for different target HW platforms, automated deployment and testing.
Currently supported are the **Raspberry Pi 4/5** and the **Raspberry Pi Pico**. 

This project is still in active development and has no official release yet.

# Install Dependencies
Recommended:
Use **UV** as a Package Manager (https://docs.astral.sh/uv/configuration/installer/)

Then Run following command in project root. 

For Linux Users run:

```
 uv sync --all-groups
 ```
For Mac:

```
 uv sync --no-group nomac
 ```

If you don't need dev dependencies add:

```
 --no-dev
 ```

# Setup for Deployment and System Tests:
 To compile for deployment on hardware you need to install:

### Either:
- [Docker-Desktop](https://docs.docker.com/desktop/)

### Or:
- The [Docker Engine](https://docs.docker.com/engine/install/)
- With the [Docker-Buildx-Plugin](https://github.com/docker/buildx)

>First Deployment with Docker for each platform is slow because the necessary Docker-Images have to be created, after that the Docker-Images can be reused and deployment is much faster. 

### Troubleshooting

To resolve the following error:
```
Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?
```
Follow the steps in the Docker documentation: [How do I use Docker SDKs with Docker Desktop for Linux?](https://docs.docker.com/desktop/troubleshoot-and-support/faqs/linuxfaqs/#how-do-i-use-docker-sdks-with-docker-desktop-for-linux)

## Set up your Raspberry Pi 4/5 for Deployment
To use the Explorer to deploy models on your Raspberry Pi, we recommend using Bookworm 64-Bit as an OS. You also need to enable ssh connections on your RPi and make one initial connection between your host PC and the RPi. Make sure to add you public SSH key to the Raspberry Pi under `~/.ssh/authorized_keys`.

libtorch is required both on the Pi (`/code/libtorch`) and in the docker build context on your host (`crosscompile-environments/rbpi/code/libtorch`). The correct version will be downloaded automatically if you set the `id` on your `HWPlatform` to `PlatformID.RPI4` or `PlatformID.RPI5`.

Precompiled libtorch builds for Bookworm on RPi4/RPi5 are hosted on the elasticAI.explorer's [GitHub Release Assets Page](https://github.com/es-ude/elastic-ai.explorer/releases).

You can also trigger the automatic install ahead of time via the CLI:
```
python -m elasticai.explorer.platforms.deployment.libtorch_installer {rpi4|rpi5} [--docker] [--pi-host HOST] [--pi-user USER]
```

After this you can use the System Tests by creating your own system_test_settings.toml as shown in example_system_test_settings.toml in the system test folder. Similarly, you can use the example (pi_example.py) by adding your RPi's credentials to the SSHParams. 

## Set up your Raspberry Pi Pico for Deployment
There should be no setup on device necessary, just connect the Pico with your host PC and find the correct device path (on Linux probably `/media/RPI-RP2`). Additionally, it can be necessary to add the user to dialout and tty group at the serial port (default is `/dev/ttyACM0`) in order to communicate over the serial connection.

After this you can use the System Tests for Pico by creating your own system_test_settings.toml as shown in example_system_test_settings.toml in the system test folder. Similarly, you can use the example (pico_example.py) by adding your device path and serial port to the SerialParams. 

## Target CLI

For a working example, the descriptor fields, and Python extension points, see [Add an Explorer target](docs/adding-a-target.md).

The `explorer` command is installed with the Explorer package. Run these
commands in the project directory or supply `--project-dir` to `list`, `use`,
`clear`, or `remove`.

```sh
explorer targets list
explorer targets use pytorch
explorer targets show
```

For a target with a managed dependency, `list` shows the installed revision as
`current` and the configured revision as `latest`. Use `add <id>` to install it or
`update <id> --revision <git-sha>` to select a Git revision. For an independently
distributed target, pass its package requirement or wheel to
`explorer targets add <id> --package <package>`.
Run `explorer targets show` to see the selected target's valid `op_candidates`
and parameter names. Use `explorer targets show --operation linear` for types,
bounds, enumerated choices, and applicable format labels. An explicit target
such as `explorer targets show pytorch` lets you inspect another target while
keeping the project's selection. Both forms accept `--project-dir`.

To bundle a target, add a public subpackage such as
`elasticai.explorer.targets.my_board` containing an `__init__.py` (which can
be empty) and a `target.toml`. A target that reuses standard search operations
only needs to name them:

```toml
[target]
id = "my-board"
description = "CPU inference on My Board"
generator = "elasticai.explorer.targets.pytorch.generator:PyTorchGenerator"

[operations]
include = ["linear", "relu", "maxpool", "dropout"]
```

This target reuses the existing PyTorch generator directly. A fully qualified
`package.module:Class` reference resolves in the Explorer Python environment.
For a generator implemented inside the target package, use a relative reference
such as `.generator:MyGenerator`. Listing bundled
targets and managing their dependencies use descriptor metadata without
loading the generator. Each target explicitly opts into its standard
operations. The included operations carry their existing builders, parameters,
and output-shape rules. Set `standard_adapters = true` **before the first TOML
table** to opt into the standard shape adapters as well.

Use `[target].required_tools` for executable names and an optional
`[dependency]` table with `package`, `revision`, and, for Git installs,
`git_url`. Use the string from `[target].id` for both CLI and Python target selection.

The CLI discovers independently installed plugins from the entry-point group below. Raspberry Pi and Pico
platforms remain available through the programmatic platform API.

Each factory returns an `HWPlatform` with the advertised ID. Set its
`dependency` to a `TargetDependency` (from `elasticai.explorer.targets.management`)
and its `required_tools` to a tuple of executable names. For example,
`TargetDependency(package="board-sdk", revision="1.2.0")` installs a package
index release. Supply `git_url` and a commit or tag as `revision` for a Git
dependency. The same declarations drive listing, installation, updates,
selection checks, tool checks and removal. Factories must be loadable before
their managed dependency is installed. A plugin that omits its dependency
uses its own entry-point distribution. A built-in without a dependency can
be selected directly.

```toml
[project.entry-points."elasticai.explorer.targets"]
my-board = "my_target_package:make_platform"
```

`use` saves the target ID in `.elasticai-explorer/target` for the project.
`explorer targets clear` deletes that selection and keeps the installed packages.
`explorer targets remove <id>` uninstalls the managed dependency, if present, and clears a matching project selection.

Activate the saved selection before loading the search-space YAML.

```python
from pathlib import Path
from elasticai.explorer import Explorer, KnowledgeRepository

explorer = Explorer(KnowledgeRepository())
explorer.choose_project_target(Path.cwd())
explorer.generate_search_space(Path("search_space.yaml"))
```

To select a target in code, call
`explorer.choose_target_hw("my-board", export_only=True)`. This works for
built-in targets, installed plugins, and platforms added to the repository
with `register_hw_platform()`.

For on-device measurements, call `choose_target_hw` with the compiler and
communication parameters for the selected target.

### Target-provided search operations

A descriptor can specialize a standard operation under the same YAML name.
This example replaces the builder and declares the complete parameter set
for its version of `linear`. The standard output-width rule is inherited.

```toml
[operations.linear]
standard = "linear"
builder = ".layers:MyDenseBuilder"

[operations.linear.parameters.width]
value_type = "int"
min_value = 2
required = true
```

For a new operation, omit `standard` and declare its builder, parameters, and
any `output_parameters` or `standalone` restriction. Set `uses_format = true`
on operations that accept a target format. A `[formats]` table declares the
choices, default, network and per-layer keys, and adapter factory. Computed
choices can reference a Python provider in the target package. A target can
also name its resource estimator, model validator, and revision provider
under `[target]`. Set `revision_provider = "dependency"` to record the installed
dependency's Git commit or package version in checkpoint provenance. An absent
distribution gives no revision. Set `validate_model = "generator"` to validate
candidates using the selected generator's `validate_model(model, input_sample)`
method. Custom callable references are also supported for both fields.
See the [PyTorch descriptor](elasticai/explorer/targets/pytorch/target.toml) for a target built from standard operations.

The loader produces the same `HWPlatform`, `TargetCapabilities`, and
`OperationSpec` objects available through the programmatic API. Existing
Python target factories and separately installed entry-point plugins remain
supported.

Explorer uses the selected target's operations as the list of allowed YAML
choices. It reports unsupported operations, parameter values, and fixed-point
formats with the target ID and YAML path before starting the study, including
choices in nested composites. A target can also provide `validate_model` to
check each constructed architecture before training or synthesis.

A target with selectable formats registers a `FormatSpec` on
`TargetCapabilities.formats`. Its `choices` map search labels to the values
accepted by its layer builders. The target declares the default label, the
network-wide and per-layer search-space keys, and optionally the per-layer
trial parameter name. Mark participating operations with `uses_format=True`
and use `allowed_formats` to restrict an operation to a subset of labels.
For adjacent participating layers with different labels, Explorer calls
the target's `adapter(source_value, destination_value)`. The callback returns
a module to insert, or `None` if no conversion is needed.
Low-level sampling and reconstruction
accept the selected profile as `capabilities=explorer.target_capabilities`.

Checkpoints from target-aware searches record the target ID and the target
revision when the factory supplies one. `load_checkpoint()` reloads the matching
target capabilities. Pass `repository=` when restoring a checkpoint for a
target registered only in code.

Any target can supply a `resource_estimator` factory on its `HWPlatform`.
The factory returns an Explorer `Estimator`; its constructor arguments and
metric names are defined by the target. The field defaults to `None`.
One estimator can supply distinct metrics for objectives and hard constraints.

`Explorer.search()` returns the top feasible results in rank order, up to
`HWNASParameters.top_n_models`. Each result includes the model as evaluated
during search, its measured metrics, and any metric history recorded by
its estimators. `build_model()` creates a fresh instance of the same
architecture. Its optional seed controls fresh initialization.

```python
results = explorer.search(sampler, optimization_criteria=criteria)
for result in results:
    print(result.metrics)
    evaluated = result.model
    fresh = result.build_model()
```

The evaluated models are available in memory by default. Set
`HWNASParameters(save_checkpoints=True)` to persist their weights to disk.
In weighted mode, set `HWNASParameters(top_n_models=...)` to control how many
results are returned. `results.winner` gives the first ranked result.
`results.score_direction` tells you whether lower (`"minimize"`) or higher
(`"maximize"`) scores are better. In Pareto mode, it is `None`, and
`results.objective_directions` gives the direction of each objective.
A custom objective passed to `Explorer.search()` returns a `(score, model)`
pair so Explorer can retain it.

Use `WeightedCriteria` with `mode="weighted"` (the default) and
`ParetoCriteria` with `mode="pareto"`. Explorer checks that the criteria type
matches the requested mode before evaluating candidates. Both types share the
hard-constraint API. The original `OptimizationCriteria` name remains an
alias for `WeightedCriteria`.

When a weighted objective specifies a direction,
Explorer gives its weighted contribution the sign appropriate for the
study's overall direction. Objectives without an explicit direction keep
the legacy signed-weight behavior. Use `mode="pareto"` to optimize each
directed objective separately:

```python
from elasticai.explorer import ParetoCriteria

criteria = ParetoCriteria()
criteria.register_objective(accuracy_estimator, direction="maximize")
criteria.register_objective(
    resource_predictor, metric="memory_bytes", direction="minimize"
)
criteria.register_hard_constraint(resource_predictor, operator.le, 1024, metric="memory_bytes")
results = explorer.search(sampler, optimization_criteria=criteria, mode="pareto")
for result in results.pareto_front:
    print(result.objective_values)
```

In Pareto mode each objective contributes its measured value, or its
transformed value if a transform was registered. `ParetoCriteria` requires
an objective direction and its registration API accepts neither weights nor
soft constraints. Weighted mode uses a weight of 1 for objectives that omit
it. Pareto mode returns the full
feasible front with no automatic winner and requires a compatible sampler
such as TPE. Use hard constraints to
define feasibility and register any soft penalty as its own objective.

When synthesis produced a bundle, the result also exposes its path and
resource counts. Pass `result.model` and `result.artifacts.bundle_path` to
the selected generator's `verify()` method for export verification.

## PyTorch CPU target

Select the bundled target with `explorer targets use pytorch`. It uses the
PyTorch installation required by Explorer. Its full-precision search space
includes linear layers, 1D and 2D convolutions, max and average pooling,
batch-first unidirectional LSTMs, dropout, activations, and identity.

After a search, export a result with an **unbatched** dataset sample.
The `.pt2` artifact runs inference on CPU with a batch of one and the same
input shape as the sample.

```python
path = explorer.generator.generate(result.model, Path("models/winner"), sample)
inference_model = torch.export.load(path).module()
prediction = inference_model(sample.cpu().unsqueeze(0))
```

## Examples 
For the full workflow from HW-NAS to on-device measurements, see the examples folder.

To configure the Explorer for your specific setup, create your own OptimizationCriteriaRegistry and add your objectives, soft constraints, and hard constraints linked to the estimates provided by the Estimators. Additionally, you can set search strategies and search parameters to further configure your search.

For test deployment and hardware-specific search, create your own HWPlatform with a Generator, Compiler, Host, and HwManager. You can also use the out-of-the-box solutions shown in the examples, or write your own classes using the provided interfaces.

For an example of running the Explorer on an HPC system with SLURM, Apptainer,
and NVIDIA GPUs, see the [HPC Apptainer Example](hpc/README.md).

# Search Space Specification
To learn how to specify your own search space for a HW-NAS in YAML format or to learn how to extend the supported operations in code
see the [Search Space Specification](elasticai/explorer/hw_nas/search_space/README.md).

## Running tests

From the Explorer checkout, run `uv run pytest` for the unit suite. Pytest defaults to
`tests/unit_tests`. The pull-request, main-branch, and release build workflows run
the unit suite before packaging. Locally, use `devenv tasks run package:build`
or `uv run pytest && uv build` for the same check.

Run the software integration suite with `uv run pytest tests/integration_tests -m 'not hardware'`.

GitHub Actions runs the integration workflow on relevant pull requests and pushes to
main, on manual dispatch, and daily at 02:17 UTC on the default branch. The
`hardware` marker is reserved for tests requiring physical devices.
