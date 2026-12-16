# elasticAI.explorer
HW-NAS-based toolbox for optimizing DNN architectures for different target HW platforms, automated deployment and testing.
Supported targets include **Raspberry Pi 4/5**, **Raspberry Pi Pico** and **Raspberry Pi Pico 2** (Arm).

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

libtorch is required both on the Pi (`/code/libtorch`) and in the Raspberry Pi crosscompile environment directory on your host (`crosscompile-environments/rbpi/code/libtorch`). The correct version will be downloaded automatically if you set the `id` on your `HWPlatform` to `PlatformID.RPI4` or `PlatformID.RPI5`.

Precompiled libtorch builds for Bookworm on RPi4/RPi5 are hosted on the elasticAI.explorer's [GitHub Release Assets Page](https://github.com/es-ude/elastic-ai.explorer/releases).

You can also trigger the automatic install ahead of time via the CLI:
```
python -m elasticai.explorer.platforms.deployment.libtorch_installer {rpi4|rpi5} [--docker] [--pi-host HOST] [--pi-user USER]
```

After this you can use the System Tests by creating your own system_test_settings.toml as shown in example_system_test_settings.toml in the system test folder. Similarly, you can use the example (pi_example.py) by adding your RPi's credentials to the SSHParams. 

## Export a PyTorch model to LiteRT

Install the converter with `uv sync --group pico`. Export runs locally without Docker or a device.

```python
from pathlib import Path

import torch
from torch import nn

from elasticai.explorer.platforms.generator.litert_generator import LitertGenerator

model = nn.Sequential(nn.Conv1d(2, 4, 3), nn.ReLU(), nn.Flatten())
sample = torch.randn(1, 2, 32)
converted = LitertGenerator().generate(model, Path("exports/signal"), sample)
prediction = converted(sample)
```

This writes `exports/signal.tflite` and `exports/signal.cpp`. Pass the same input shape
and layout you use for PyTorch inference. A tuple supplies positional inputs and
a dictionary supplies named inputs. Export uses a CPU copy in evaluation mode and
converts floating-point weights and inputs to float32. Use float32 for floating-point
inputs when calling the converted model.
Full precision is the default. Use `quantization="int8"` for dynamic quantization of
supported weights with floating-point inputs and outputs. The Pico's fully connected
kernel rejects this combination. For Pico inference, use `quantization="int8_static"`
to quantize both weights and activations. The generator calibrates the ranges on
`input_sample`, so supply representative values. Check the exported tensor types
before calling the converted model locally, as it can require INT8 inputs.
If any operators still use floating-point tensors after static INT8 conversion,
the generator logs their names and keeps the exported model. This can happen
with LSTMs even when the model inputs and outputs are INT8.

`Explorer.generate_for_hw_platform()` creates a batch of one from a dataset item.
Datasets can return features alone or a `(features, target)` pair. For custom collation,
sequence-first models or already batched data, pass `input_sample=...` to supply the
exact model inputs. The example determines the exported shapes.

The Pico needs TensorFlow Lite Micro support for the exported operators and enough
memory for the model and tensor arena. Latency uses synthetic inputs and times 256
invocations after 10 warmups.

## Set up on-device measurements

After selecting a device with `choose_target_hw()`, register its measurement programs.
For latency alone, register just `Metric.LATENCY` and skip the accuracy setup.
The following example evaluates the first 64 labelled test samples on the Pico.

```python
from pathlib import Path

from elasticai.explorer import AccuracyMeasurement
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.training.data import DatasetSpecification

explorer.hw_setup_on_target({
    Metric.ACCURACY: Path("code/measure_accuracy"),
    Metric.LATENCY: Path("code/measure_latency"),
})

evaluation = DatasetSpecification(dataset=test_dataset)
explorer.setup_accuracy_measurement(
    AccuracyMeasurement(dataset=evaluation, sample_count=64)
)
explorer.generate_for_hw_platform(model, "classifier.tflite", evaluation)
result = explorer.run_measurement(Metric.ACCURACY, "classifier.tflite")
```

`sample_count` is a positive upper bound. Omit it to use the device default.
Call `setup_accuracy_measurement()` again to change the evaluation settings.

### Raspberry Pi Pico and Pico 2

The Pico embeds up to 256 samples by default. It takes samples in dataset order.
Use a PyTorch `Subset` to choose specific examples. Apply the same preprocessing used
for inference. Each item must supply one fixed-shape input and a zero-based integer
class index. Each float32 feature and each label uses four bytes. Reduce the count
if the firmware exceeds flash capacity. Changing the samples requires recompilation.

Accuracy supports one input and one output per sample, each float32 or per-tensor
INT8. Keep dataset features and thresholds in their original floating-point units.
The firmware converts them using the model's quantization parameters. For a vector of
class scores the largest score wins. A single probability predicts class 1 at or above
0.5. For a single logit, use `AccuracyMeasurement(dataset=evaluation, binary_threshold=0.0)`.

To reuse a pre-exported `dataset.h`, set `deployable_dataset_path` on the dataset
specification to the directory containing the header. The header defines its own
sample count and threshold. Regenerate it to change these settings.

### Raspberry Pi 4 and 5

Use the Pi programs below with a TorchScript-compatible model and a PyTorch test dataset.
The accuracy program is now `code/measure_accuracy.cpp`.

```python
from pathlib import Path

from elasticai.explorer import AccuracyMeasurement
from elasticai.explorer.platforms.deployment.hw_manager import Metric
from elasticai.explorer.training.data import DatasetSpecification

evaluation = DatasetSpecification(dataset=test_dataset)
explorer.hw_setup_on_target({
    Metric.ACCURACY: Path("code/measure_accuracy.cpp"),
    Metric.LATENCY: Path("code/measure_latency.cpp"),
})
explorer.setup_accuracy_measurement(AccuracyMeasurement(evaluation, sample_count=100))
explorer.generate_for_hw_platform(model, "classifier.pt", evaluation)
accuracy = explorer.run_measurement(Metric.ACCURACY, "classifier.pt")
latency = explorer.run_measurement(Metric.LATENCY, "classifier.pt")
```

**Accuracy** uses the dataset's Python transforms and sample order. Each item must
provide a single fixed-shape input and a zero-based integer class index. The model
receives batches of up to 64 samples with the batch dimension first. It can return
class scores shaped `[batch, classes]` or binary scores shaped `[batch]` or
`[batch, 1]`. The binary threshold defaults to 0.5. Use `binary_threshold=0.0`
for logits.

The host uploads the selected samples once as `evaluation.bin`. The Pi loads this
file into memory for each accuracy run. By default the entire evaluation dataset
is included. Set `sample_count` to limit both memory use and transfer size. To
reuse a prepared file, call `export_dataset_for_rpi` from
`elasticai.explorer.platforms.generator.rpi_dataset` and set
`deployable_dataset_path` to its output directory. Set the sample limit and
threshold when exporting the file.

**Latency** uses zero-filled tensors with the shapes and dtypes recorded during
export. It supports a single tensor, positional inputs as a tuple, or named inputs
as a dictionary. The model file stores no sample values. Re-export older models
through `generate_for_hw_platform()` or pass `input_sample` to
`RPiGenerator.generate()` to include this information. No evaluation file is
needed for latency.

## Deploy to a Raspberry Pi Pico or Pico 2

Start Docker and connect the board while holding BOOTSEL. The example builds and
flashes firmware for each measurement. Adjust the volume and serial port to match
your computer. For example, on macOS with a Pico 2, run

```bash
uv run --group pico python -m examples.pico_example --board pico2 \
    --device-path /Volumes/RP2350 --serial-port /dev/tty.usbmodem1101
```

The original Pico remains the default. Each board gets its own Docker image on
the first build and its own output directory under `crosscompile-environments/pico`.

| Board | `--board` or `PICO_BOARD` | BOOTSEL volume | Docker image | Firmware directory |
|---|---|---|---|---|
| Pico (RP2040) | `pico` | `RPI-RP2` | `picobase:pico` | `bin/pico` |
| Pico 2 (RP2350, Arm) | `pico2` | `RP2350` | `picobase:pico2` | `bin/pico2` |

Each base image extracts the built-in operator registrations from its own
`micro_mutable_op_resolver.h`. The compiler reads that list once and generates
`resolver_ops.h` with just the operators each model needs. Images that predate
this feature are rebuilt automatically. Custom operators still require separate
kernel support. A registration alone does not guarantee support for all tensor types.

In Python, register `create_pico_platform(PlatformID.PICO2)` from
`elasticai.explorer.platforms.pico` with your knowledge repository and call
`explorer.choose_target_hw(PlatformID.PICO2, PicoCompilerParams(), serial_params)`.
The examples register both boards for you.

The tensor arena reserves RAM for inference. The Pico defaults to 60 KiB for
latency and 100 KiB for accuracy. The Pico 2 defaults to 256 KiB for each.
To adjust either size, pass `latency_tensor_arena_bytes` or
`accuracy_tensor_arena_bytes` to `PicoCompilerParams` in
`elasticai.explorer.platforms.deployment.compiler`.

### Compare FP32 and INT8 on the same board

```bash
uv run --group pico python -m examples.pico_example --board pico2 --quantization both
```

`both` retrains each selected MNIST classifier once and exports the same weights
as FP32 and static INT8. It flashes four programs per model to measure accuracy
on the same first 100 test images and latency with synthetic inputs. The example
prints both sets of results and saves them in `experiments/<run>/experiment_data.csv`.
The `models` directory contains separate `model_0_fp32.tflite` and
`model_0_int8.tflite` files and their C++ arrays.

The Pico and Raspberry Pi examples log a warning and continue with the next
variant or model if export fails or the board cannot run the model. If only
one measurement fails, the examples still try the other metric. The CSV keeps
each model on its original row, leaves failed measurements blank and records
the target and reason in an error column. Connection failures and unrelated
build errors still stop the run.

Use `--quantization int8` for static INT8 alone. Use `both` for a direct
comparison, since separate runs search and train independently. The example
uses `pico_search_space.yaml` for all modes. Its LSTM can retain floating-point
operations. For a fully connected model that supports integer inference, use
`pico_int8_search_space.yaml` as the search space in `pico_example.py`.

The Pico runtime accepts up to 10 inputs per `CONCATENATION` operation.
In this example, the linear layer before the LSTM determines the sequence
length, and the exported LSTM concatenates one tensor per time step.

### Pico system tests

For the Pico system tests, copy `tests/system_tests/example_system_test_settings.toml`
to `tests/system_tests/system_test_settings.toml` if you don't already have a local file.
Set `PICO_BOARD` and both paths for your board. The table shows a Pico 2 setup.

| Setting | Purpose | macOS example | Linux example |
|---|---|---|---|
| `PICO_BOARD` | Firmware target | `pico2` | `pico2` |
| `PICO_DEVICE_PATH` | BOOTSEL volume for flashing firmware | `/Volumes/RP2350` | `/media/<username>/RP2350` |
| `PICO_SERIAL_PORT` | Serial port for reading measurements | `/dev/tty.usbmodem1101` | `/dev/ttyACM0` |

The serial port appears when the measurement firmware runs. Its name can vary by USB
connection. The system tests default to `/dev/ttyACM0` if the port is omitted.
The standalone example reads its command-line arguments independently of these settings.

## Examples 
For the full workflow from HW-NAS to on-device measurements, see the examples folder.

To configure the Explorer for your specific setup, create your own OptimizationCriteriaRegistry and add your objectives, soft constraints, and hard constraints linked to the estimates provided by the Estimators. Additionally, you can set search strategies and search parameters to further configure your search.

For test deployment and hardware-specific search, create your own HWPlatform with a Generator, Compiler, Host, and HwManager. You can also use the out-of-the-box solutions shown in the examples, or write your own classes using the provided interfaces.

For an example of running the Explorer on an HPC system with SLURM, Apptainer,
and NVIDIA GPUs, see the [HPC Apptainer Example](hpc/README.md).

# Search Space Specification
To learn how to specify your own search space for a HW-NAS in YAML format or to learn how to extend the supported operations in code
see the [Search Space Specification](elasticai/explorer/hw_nas/search_space/README.md).
