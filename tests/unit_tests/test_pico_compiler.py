from pathlib import Path
from unittest.mock import Mock

import pytest
from python_on_whales.exceptions import DockerException, NoSuchImage

from elasticai.explorer import Explorer
from elasticai.explorer.platforms import PlatformID
from elasticai.explorer.platforms.deployment import compiler
from elasticai.explorer.platforms.deployment.compiler import (
    CompilerParams,
    FirmwareSizeError,
    PicoCompiler,
    PicoCompilerParams,
)
from elasticai.explorer.platforms.deployment.device_communication import SerialParams
from examples.example_helpers import setup_knowledge_repository


@pytest.fixture
def docker(monkeypatch):
    client = Mock()
    client.image.inspect.return_value.config.labels = {"org.elasticai.pico.resolver": "1"}
    monkeypatch.setattr(compiler, "docker", client)
    return client


@pytest.mark.parametrize("board", [PlatformID.PICO, PlatformID.PICO2])
def test_selected_board_controls_base_image_and_firmware(board, docker, tmp_path):
    docker.image.inspect.side_effect = NoSuchImage(["docker", "image", "inspect"], 1)
    explorer = Explorer(setup_knowledge_repository())
    params = PicoCompilerParams(build_context=tmp_path)
    explorer.choose_target_hw(board, params, SerialParams(tmp_path))
    assert explorer.hw_manager is not None
    firmware = explorer.hw_manager.compiler.compile_code(Path("code/measure_latency"))

    image = f"picobase:{board}"
    docker.image.inspect.assert_called_once_with(image)
    base, build = docker.build.call_args_list
    assert base.kwargs["tags"] == image
    assert base.kwargs["file"] == tmp_path / "Dockerfile.picobase"
    assert base.kwargs["build_args"]["PICO_BOARD"] == board.value
    assert build.kwargs["build_args"]["PICO_BOARD"] == board.value
    assert build.kwargs["build_args"]["BASE_IMAGE"] == image
    assert firmware == tmp_path / "bin" / board.value / "measure_latency.uf2"


def test_image_without_resolver_is_rebuilt(docker):
    docker.image.inspect.return_value.config.labels = None
    PicoCompiler(PicoCompilerParams())
    docker.build.assert_called_once()


def test_resolver_is_read_once_from_the_selected_image(docker):
    docker.run.return_value = '{"QUANTIZE": "AddQuantize"}'
    compiler = PicoCompiler(PicoCompilerParams(), PlatformID.PICO2)
    assert compiler.resolver_methods["QUANTIZE"] == "AddQuantize"
    assert compiler.resolver_methods["QUANTIZE"] == "AddQuantize"
    docker.run.assert_called_once_with(
        "picobase:pico2", ["cat", "/opt/tflm-resolver.json"], remove=True, networks=["none"]
    )
    docker.build.assert_not_called()


def test_arena_overrides_reuse_cached_base_image(docker):
    params = PicoCompilerParams(latency_tensor_arena_bytes=65536, accuracy_tensor_arena_bytes=131072)
    PicoCompiler(params, PlatformID.PICO2).compile_code(Path("code/measure_accuracy"))
    docker.build.assert_called_once()
    args = docker.build.call_args.kwargs["build_args"]
    assert args["LATENCY_TENSOR_ARENA_BYTES"] == "65536"
    assert args["ACCURACY_TENSOR_ARENA_BYTES"] == "131072"


def test_existing_pico_configuration_defaults_to_rp2040(docker):
    params = CompilerParams(image_name="custom", library_path=Path("code"))
    PicoCompiler(params).compile_code(Path("code/measure_latency"))
    docker.image.inspect.assert_called_once_with("custom:pico")
    args = docker.build.call_args.kwargs["build_args"]
    assert args["PICO_BOARD"] == "pico"
    assert "LATENCY_TENSOR_ARENA_BYTES" not in args
    assert "ACCURACY_TENSOR_ARENA_BYTES" not in args


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_arena_size_must_be_a_positive_integer(size):
    with pytest.raises(ValueError, match="positive integers"):
        PicoCompilerParams(accuracy_tensor_arena_bytes=size)


def test_pico_compiler_rejects_other_platforms():
    with pytest.raises(ValueError, match="Unsupported Pico board"):
        PicoCompiler(PicoCompilerParams(), PlatformID.RPI5)


def test_linker_overflow_is_a_measurement_failure(docker):
    docker.build.side_effect = DockerException(
        ["docker", "build"], 1, stderr=b"ld: region 'FLASH' overflowed by 512 bytes"
    )
    with pytest.raises(FirmwareSizeError, match="FLASH.*512 bytes"):
        PicoCompiler(PicoCompilerParams()).compile_code(Path("code/measure_accuracy"))
    assert docker.build.call_args.kwargs["progress"] is False


def test_unrelated_build_errors_propagate(docker):
    docker.build.side_effect = DockerException(["docker", "build"], 1, stderr=b"Daemon unavailable")
    with pytest.raises(DockerException, match="Daemon unavailable"):
        PicoCompiler(PicoCompilerParams()).compile_code(Path("code/measure_latency"))
