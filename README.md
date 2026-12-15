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

LibTorch is required both on the Raspberry Pi 4/5 (`/code/libtorch`) and in the crosscompile environment directory on your host (By default: `crosscompile-environments/{rpi4 or rpi5}/code/libtorch`). The correct version will be downloaded automatically if you set the `id` on your `HWPlatform` to `PlatformID.RPI4` or `PlatformID.RPI5`.

Precompiled libtorch builds for Bookworm on RPi4/RPi5 are hosted on the elasticAI.explorer's [GitHub Release Assets Page](https://github.com/es-ude/elastic-ai.explorer/releases).

You can also trigger the automatic install ahead of time via the CLI:
```
python -m elasticai.explorer.platforms.deployment.deployment_asset_installer {rpi4|rpi5|pico} PATH [--pi-host HOST --pi-user USER]
```

After this you can use the System Tests by creating your own system_test_settings.toml as shown in example_system_test_settings.toml in the system test folder. Similarly, you can use the example (pi_example.py) by adding your RPi's credentials to the SSHParams. 

## Set up your Raspberry Pi Pico for Deployment
There should be no setup on device necessary, just connect the Pico with your host PC and find the correct device path (on Linux probably `/media/RPI-RP2`). Additionally, it can be necessary to add the user to dialout and tty group at the serial port (default is `/dev/ttyACM0`) in order to communicate over the serial connection.

After this you can use the System Tests for Pico by creating your own system_test_settings.toml as shown in example_system_test_settings.toml in the system test folder. Similarly, you can use the example (pico_example.py) by adding your device path and serial port to the SerialParams. 

## Examples 
For the full workflow from HW-NAS to on-device measurements, see the examples folder.

To configure the Explorer for your specific setup, create your own OptimizationCriteriaRegistry and add your objectives, soft constraints, and hard constraints linked to the estimates provided by the Estimators. Additionally, you can set search strategies and search parameters to further configure your search.

For test deployment and hardware-specific search, create your own HWPlatform with a Generator, Compiler, Host, and HwManager. You can also use the out-of-the-box solutions shown in the examples, or write your own classes using the provided interfaces.

For an example of running the Explorer on an HPC system with SLURM, Apptainer,
and NVIDIA GPUs, see the [HPC Apptainer Example](hpc/README.md).

# Search Space Specification
To learn how to specify your own search space for a HW-NAS in YAML format or to learn how to extend the supported operations in code
see the [Search Space Specification](elasticai/explorer/hw_nas/search_space/README.md).
