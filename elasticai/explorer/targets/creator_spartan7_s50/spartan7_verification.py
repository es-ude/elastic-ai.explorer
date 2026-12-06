"""Verify the addressed Creator VHDL interface in GHDL."""

import json
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from elasticai.explorer.targets.generator import VerificationError, VerificationResult


def verify_spartan7(
    model: nn.Module,
    bundle: Path,
    inputs: torch.Tensor | None = None,
    *,
    output_dir: Path | None = None,
    ghdl: str = "ghdl",
) -> VerificationResult:
    bundle = bundle.resolve()
    simulation_dir = output_dir.resolve() if output_dir is not None else bundle / "simulation"
    manifest = json.loads((bundle / "manifest.json").read_text())
    input_width, output_width = manifest["input_features"], manifest["output_features"]
    input_shape = tuple(manifest.get("input_shape", [input_width]))
    output_shape = tuple(manifest.get("output_shape", [output_width]))
    bits, frac = manifest["total_bits"], manifest["fractional_bits"]
    output_bits = manifest.get("output_total_bits", bits)
    output_frac = manifest.get("output_fractional_bits", frac)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if inputs is None:
        rng = torch.Generator().manual_seed(7)
        inputs = torch.cat(
            (
                torch.randint(max(lo, -24), min(hi, 24) + 1, (16, input_width), generator=rng),
                torch.randint(lo, hi + 1, (128, input_width), generator=rng),
                torch.tensor([[lo] * input_width, [hi] * input_width, [0] * input_width]),
            )
        )
    else:
        if inputs.ndim != len(input_shape) + 1 or not len(inputs) or inputs.shape[1:] != input_shape:
            raise ValueError(f"Expected a nonempty batch with per-sample shape {input_shape}.")
        if not torch.isfinite(inputs).all():
            raise ValueError("Verification inputs must be finite.")
        inputs = (inputs.detach().cpu().double() * (1 << frac)).trunc().clamp(lo, hi).long()
        inputs = inputs.reshape(len(inputs), input_width)
    reference = deepcopy(model).cpu().eval()
    with torch.no_grad():
        decoded = inputs.reshape(len(inputs), *input_shape).float() / (1 << frac)
        encoded = (reference(decoded) * (1 << output_frac)).trunc()
    if encoded.shape != (len(inputs), *output_shape):
        raise ValueError(f"Expected reference output shape {output_shape} per input.")
    encoded = encoded.reshape(len(inputs), output_width)
    bound = 1 << (output_bits - 1)
    if not torch.isfinite(encoded).all() or ((encoded < -bound) | (encoded >= bound)).any():
        raise ValueError("Reference output is outside the exported fixed-point range.")
    expected = encoded.long()

    def rows(values: torch.Tensor) -> str:
        return ",\n".join(
            f"{index} => ({', '.join(f'{position} => {value}' for position, value in enumerate(row))})"
            for index, row in enumerate(values.tolist())
        )

    input_address_bits = max(1, (input_width - 1).bit_length())
    output_address_bits = max(1, (output_width - 1).bit_length())
    timeout_ns = max(50_000, (manifest.get("inference_cycles", 0) + 5) * 20)
    testbench = f"""library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity network_tb is end;
architecture test of network_tb is
    type x_vector is array (0 to {input_width - 1}) of integer;
    type y_vector is array (0 to {output_width - 1}) of integer;
    type x_table is array (0 to {len(inputs) - 1}) of x_vector;
    type y_table is array (0 to {len(inputs) - 1}) of y_vector;
    constant inputs : x_table := ({rows(inputs)});
    constant outputs : y_table := ({rows(expected)});
    signal clock, enable, done : std_logic := '0';
    signal x_data : std_logic_vector({bits - 1} downto 0) := (others => '0');
    signal y_data : std_logic_vector({output_bits - 1} downto 0);
    signal x_address : std_logic_vector({input_address_bits - 1} downto 0);
    signal y_address : std_logic_vector({output_address_bits - 1} downto 0) := (others => '0');
    signal sample : integer range inputs'range := 0;
begin
    clock <= not clock after 10 ns;
    dut : entity work.network(rtl) port map (
        clock => clock, enable => enable, done => done,
        x => x_data, y => y_data, x_address => x_address, y_address => y_address
    );
    process(clock)
    begin
        if falling_edge(clock) then
            x_data <= std_logic_vector(to_signed(inputs(sample)(to_integer(unsigned(x_address))), {bits}));
        end if;
    end process;
    process
        variable actual : integer;
    begin
        for i in inputs'range loop
            enable <= '0';
            sample <= i;
            wait for 60 ns;
            enable <= '1';
            wait until done = '1' for {timeout_ns} ns;
            assert done = '1' report "Timed out waiting for inference" severity failure;
            for j in y_vector'range loop
                y_address <= std_logic_vector(to_unsigned(j, {output_address_bits}));
                wait for 40 ns;
                actual := to_integer(signed(y_data));
                assert y_data = std_logic_vector(to_signed(outputs(i)(j), {output_bits}))
                    report "sample " & integer'image(i) & " output " & integer'image(j)
                        & " expected " & integer'image(outputs(i)(j))
                        & " observed " & integer'image(actual)
                    severity failure;
            end loop;
        end loop;
        report "Bit-exact match on {len(inputs)} inputs and {expected.numel()} logits";
        std.env.finish;
    end process;
end architecture;
"""
    simulation_dir.mkdir(parents=True, exist_ok=True)
    bench_path = simulation_dir / "network_tb.vhd"
    bench_path.write_text(testbench)
    sources = [str(bundle / name) for name in manifest["vhdl_sources"]]
    flags = ["--std=08", "-fsynopsys"]
    log_path = simulation_dir / "ghdl.log"
    try:
        with (
            tempfile.TemporaryDirectory(prefix="creator-ghdl-") as workdir,
            log_path.open("w") as log,
        ):
            commands = (
                [ghdl, "-a", *flags, *sources, str(bench_path)],
                [ghdl, "-e", *flags, "network_tb"],
                [ghdl, "-r", *flags, "network_tb", "--assert-level=error"],
            )
            for command in commands:
                subprocess.run(command, cwd=workdir, stdout=log, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError as error:
        raise VerificationError(log_path) from error
    return VerificationResult(len(inputs), expected.numel(), log_path)
