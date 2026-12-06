"""Export Creator models for out-of-context synthesis on an XC7S50."""

import json
import math
import re
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from elasticai.explorer.hw_nas.search_space.layer_adapter import ToLinearAdapter
from elasticai.explorer.targets.generator import VerifiableGenerator, VerificationResult

from .creator_builders import DEFAULT_CREATOR_FORMAT
from .spartan7_verification import verify_spartan7


class CreatorSpartan7S50Generator(VerifiableGenerator):
    """Export Creator models with signed fixed-point formats."""

    def __init__(self, part: str = "xc7s50csga324-1", clock_period_ns: float = 20.0):
        if not re.fullmatch(
            r"xc7s50(?:csga324|ftgb196|fgga484)-[12](?:[ciq])?|xc7s50(?:csga324|ftgb196|fgga484)-1il",
            part,
        ):
            raise ValueError(f"Expected an XC7S50 Vivado part, got {part!r}.")
        if not math.isfinite(clock_period_ns) or clock_period_ns <= 0:
            raise ValueError("Clock period must be positive and finite.")
        self.part = part
        self.clock_period_ns = clock_period_ns

    @staticmethod
    def _layers(module: nn.Module):
        if isinstance(module, nn.Sequential):
            for child in module:
                yield from CreatorSpartan7S50Generator._layers(child)
        else:
            yield module

    def generate(
        self,
        model: nn.Module,
        path: Path,
        input_sample: torch.Tensor,
        quantization: str = "fixed_point",
    ) -> Path:
        if quantization != "fixed_point":
            raise ValueError("Spartan-7 export requires fixed-point quantization.")
        if input_sample.ndim == 2:
            from .creator_sequences import generate_creator_sequence

            bundle = generate_creator_sequence(
                model, path, input_sample, part=self.part, clock_period_ns=self.clock_period_ns
            )
            if bundle is not None:
                return bundle
        design, features, input_format, output_format = self._plan_mlp(model, input_sample)
        return save_creator_bundle(
            design,
            path,
            tuple(input_sample.shape),
            (features,),
            input_format,
            output_format,
            part=self.part,
            clock_period_ns=self.clock_period_ns,
        )

    def validate_model(self, model: nn.Module, input_sample: torch.Tensor) -> None:
        """Check model and interface compatibility before evaluating a candidate."""
        if input_sample.ndim == 2:
            from .creator_sequences import validate_creator_sequence

            validate_creator_sequence(model, input_sample)
            return
        self._plan_mlp(model, input_sample)

    def _plan_mlp(self, model: nn.Module, input_sample: torch.Tensor):
        if input_sample.ndim != 1:
            raise ValueError("Spartan-7 MLP export requires a single 1D input sample.")
        # Explorer can insert this adapter before each Linear. Every supported
        # layer keeps activations flat, so the batched flatten is a no-op.
        layers = [layer for layer in self._layers(model) if type(layer) is not ToLinearAdapter]

        try:
            from elasticai.creator.nn import BufferedIdentity, BufferlessIdentity, Sequential
            from elasticai.creator.nn.fixed_point import Linear, ReLU
        except ModuleNotFoundError as error:
            if error.name not in {"elasticai.creator", "elasticai.creator.file_generation.on_disk_path"}:
                raise
            raise RuntimeError(
                "Install the documented elasticAI.creator revision for FPGA export."
            ) from error

        from .creator_activations import (
            Spartan7HardSigmoid,
            Spartan7Lookup,
        )
        from .creator_dense_layers import (
            Spartan7BatchNormedLinear,
            Spartan7BufferlessIdentity,
        )
        from .creator_fixed_point import (
            Spartan7HardTanh,
            Spartan7Linear,
            Spartan7Requantize,
        )

        creator_linear_types = (Linear, Spartan7Linear, Spartan7BatchNormedLinear)
        linear_types = (nn.Linear, *creator_linear_types)
        if not layers or type(layers[0]) not in linear_types or type(layers[-1]) not in linear_types:
            raise ValueError("Spartan-7 export requires an MLP starting and ending with Linear.")
        configured_activations = (Spartan7HardTanh, Spartan7HardSigmoid, Spartan7Lookup)
        identities = (BufferedIdentity, BufferlessIdentity, Spartan7BufferlessIdentity)
        if any(
            type(layer) not in (*linear_types, *identities, nn.ReLU, ReLU, Spartan7Requantize)
            and not isinstance(layer, configured_activations)
            for layer in layers
        ):
            raise ValueError(
                "Spartan-7 MLP export supports only Linear and ReLU layers or registered "
                "Creator dense, identity, and activation layers."
            )

        native = next((layer for layer in layers if type(layer) in creator_linear_types), None)
        input_format = (
            DEFAULT_CREATOR_FORMAT
            if native is None
            else (
                native.fixed_point_format
                if isinstance(native, Spartan7BatchNormedLinear)
                else (native._config.total_bits, native._config.frac_bits)
            )
        )
        if type(layers[0]) is nn.Linear:
            input_format = getattr(layers[0], "fixed_point_format", input_format)
        total_bits, frac_bits = input_format
        converted = []
        features = input_sample.numel()
        with torch.no_grad():
            for layer in layers:
                if type(layer) is Spartan7Requantize:
                    if layer.input_format != (total_bits, frac_bits):
                        raise ValueError("Requantization input format must match the preceding layer.")
                    total_bits, frac_bits = layer.output_format
                    converted.append(layer)
                    continue
                if type(layer) in (nn.ReLU, ReLU):
                    if type(layer) is ReLU and layer._total_bits != total_bits:
                        raise ValueError("Creator ReLU width must match its incoming signal width.")
                    converted.append(deepcopy(layer) if type(layer) is ReLU else ReLU(total_bits))
                    continue
                if isinstance(layer, configured_activations):
                    if (layer._config.total_bits, layer._config.frac_bits) != (total_bits, frac_bits):
                        raise ValueError("Creator activation format must match its incoming signal.")
                    converted.append(deepcopy(layer).cpu())
                    continue
                if type(layer) in identities:
                    if layer._num_input_bits != total_bits:
                        raise ValueError("Creator identity width must match its incoming signal width.")
                    if type(layer) is BufferedIdentity and layer._num_input_features != features:
                        raise ValueError(
                            "Creator buffered identity must match its incoming feature count."
                        )
                    converted.append(
                        Spartan7BufferlessIdentity(total_bits)
                        if type(layer) is BufferlessIdentity
                        else deepcopy(layer).cpu()
                    )
                    continue
                if layer.in_features != features or min(layer.in_features, layer.out_features) < 2:
                    raise ValueError("Creator Linear layers require matching widths of at least two.")
                converted.append(creator_linear_for_export(layer, (total_bits, frac_bits)))
                features = layer.out_features

        return (
            Sequential(*converted).create_design("network"),
            features,
            input_format,
            (total_bits, frac_bits),
        )

    def verify(
        self,
        model: nn.Module,
        bundle: Path,
        inputs: torch.Tensor | None = None,
        *,
        output_dir: Path | None = None,
        executable: str | None = None,
    ) -> VerificationResult:
        """Run GHDL and require bit-exact equality with the reference model."""
        return verify_spartan7(model, bundle, inputs, output_dir=output_dir, ghdl=executable or "ghdl")


def creator_linear_for_export(layer: nn.Module, fixed_point: tuple[int, int]) -> nn.Module:
    """Prepare a copy with the exact parameters used by Creator's dense RTL."""
    from elasticai.creator.nn.fixed_point import Linear

    from .creator_dense_layers import Spartan7BatchNormedLinear
    from .creator_fixed_point import Spartan7Linear

    if isinstance(layer, Spartan7BatchNormedLinear):
        if layer.fixed_point_format != fixed_point:
            raise ValueError("Creator batch-normalized Linear format must match its incoming signal.")
        return deepcopy(layer).cpu().eval()

    if type(layer) is nn.Linear and getattr(layer, "fixed_point_format", fixed_point) != fixed_point:
        raise ValueError("Linear export format must match its incoming signal.")
    for parameter in (layer.weight, layer.bias):
        if parameter is not None and not torch.isfinite(parameter).all():
            raise ValueError("Cannot export non-finite model parameters.")
    if type(layer) in (Linear, Spartan7Linear):
        if (layer._config.total_bits, layer._config.frac_bits) != fixed_point:
            raise ValueError("Creator Linear format must match its incoming signal.")
        return deepcopy(layer).cpu()

    with torch.random.fork_rng(devices=[]):
        fixed = Linear(layer.in_features, layer.out_features, *fixed_point, bias=layer.bias is not None)
    with torch.no_grad():
        fixed.weight.copy_(layer.weight)
        if layer.bias is not None:
            fixed.bias.copy_(layer.bias)
    return fixed


def _adapt_creator_vhdl(vhdl_files):
    # Creator 0.68 packs one bias per output into the dense weight ROM.
    # Its VHDL counter omits those addresses and its always-enabled ROM
    # infers a latch in GHDL. Correct only this dense layer/ROM pair.
    for layer_file in vhdl_files:
        rom_file = layer_file.with_name(f"{layer_file.stem}_rom.vhd")
        if layer_file.stem.startswith("relu_"):
            # The combinational ReLU reads both its data and its enable.
            layer_file.write_text(layer_file.read_text().replace("process (fxp_input)", "process(all)"))
        if not rom_file.exists():
            continue
        layer_text = layer_file.read_text()
        old_width = "log2(IN_FEATURE_NUM*OUT_FEATURE_NUM)"
        if old_width in layer_text:
            layer_text = layer_text.replace(old_width, "log2((IN_FEATURE_NUM+1)*OUT_FEATURE_NUM)")
            # Subsequent layers sample on the rising edge, including their first address.
            layer_text = layer_text.replace(
                "if rising_edge(clock) then\n            if (done_int = '1') then",
                "if falling_edge(clock) then\n            if (done_int = '1') then",
            )
            layer_file.write_text(layer_text)
            rom_text = rom_file.read_text().replace("process(addr)", "process(all)")
            rom_read = "data <= ROM(to_integer(unsigned(addr)));"
            rom_text = rom_text.replace(
                rom_read, f"{rom_read}\n        else\n            data <= (others => '0');"
            )
            rom_file.write_text(rom_text)


def save_creator_bundle(
    design,
    path: Path,
    input_shape: tuple[int, ...],
    output_shape: tuple[int, ...],
    input_format: tuple[int, int],
    output_format: tuple[int, int],
    *,
    part: str,
    clock_period_ns: float,
    manifest_fields: dict | None = None,
    vhdl_source_key=None,
) -> Path:
    from elasticai.creator.file_generation.on_disk_path import OnDiskPath

    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    design.save_to(OnDiskPath("rtl", parent=str(path)))
    # VHDL direct instantiations require ROMs before layers and layers before the top.
    top = design.name
    if vhdl_source_key is None:
        vhdl_source_key = lambda file: (file.stem == top, not file.stem.endswith("_rom"), file)
    vhdl_files = sorted((path / "rtl").rglob("*.vhd"), key=vhdl_source_key)
    _adapt_creator_vhdl(vhdl_files)
    sources = [file.relative_to(path).as_posix() for file in vhdl_files]
    manifest = {
        "part": part,
        "top": top,
        "input_features": math.prod(input_shape),
        "output_features": math.prod(output_shape),
        "input_shape": input_shape,
        "output_shape": output_shape,
        "total_bits": input_format[0],
        "fractional_bits": input_format[1],
        "output_total_bits": output_format[0],
        "output_fractional_bits": output_format[1],
        "clock_period_ns": clock_period_ns,
        "vhdl_sources": sources,
    }
    manifest.update(manifest_fields or {})
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    source_list = " ".join("{" + source + "}" for source in sources)
    clock_port = manifest.get("clock_port", "clock")
    (path / "clock.xdc").write_text(
        f"create_clock -name network_clock -period {clock_period_ns} [get_ports {clock_port}]\n",
        encoding="utf-8",
    )
    (path / "synthesize.tcl").write_text(
        f"""cd [file dirname [file normalize [info script]]]
read_vhdl -vhdl2008 [list {source_list}]
read_xdc clock.xdc
synth_design -part {part} -top {manifest["top"]} -mode out_of_context
report_utilization -file utilization.rpt
report_timing_summary -file timing.rpt
write_checkpoint -force network.dcp
""",
        encoding="utf-8",
    )
    return path
