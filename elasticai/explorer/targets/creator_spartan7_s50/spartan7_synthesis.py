"""Out-of-context GHDL/Yosys mapping for Creator's Spartan-7 export bundles."""

import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

CELL_COUNT_PREFIX = "cell:"


def synthesize_spartan7(
    bundle: Path, output_dir: Path, *, ghdl: str = "ghdl", yosys: str = "yosys"
) -> dict[str, int]:
    """Return resource summaries and every mapped cell count as `cell:<type>`."""
    bundle = bundle.resolve()
    manifest = json.loads((bundle / "manifest.json").read_text())
    top = manifest["top"]
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", top):
        raise ValueError(f"Invalid VHDL top entity: {top!r}")
    binaries = [shutil.which(tool) for tool in (ghdl, yosys)]
    if not all(binaries):
        raise FileNotFoundError(f"GHDL and Yosys must be executable: {ghdl!r}, {yosys!r}")
    ghdl, yosys = (str(Path(binary).resolve()) for binary in binaries if binary is not None)
    sources = [str(bundle / name) for name in manifest["vhdl_sources"]]
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "network.v").open("w") as rtl, (output_dir / "ghdl.log").open("w") as log:
        subprocess.run(
            [ghdl, "--synth", "--std=08", "-fsynopsys", "--out=verilog", *sources, "-e", top],
            cwd=output_dir,
            stdout=rtl,
            stderr=log,
            check=True,
        )
    (output_dir / "synth.ys").write_text(
        "read_verilog network.v\n"
        f"synth_xilinx -family xc7 -top {top} -flatten -noiopad -noclkbuf\n"
        "write_json mapped.json\n"
        "tee -o yosys_stats.json stat -json -tech xilinx\n",
        encoding="utf-8",
    )
    subprocess.run([yosys, "-Q", "-T", "-q", "-l", "yosys.log", "synth.ys"], cwd=output_dir, check=True)
    netlist = json.loads((output_dir / "mapped.json").read_text())
    counts = Counter(cell["type"] for cell in netlist["modules"][top]["cells"].values())
    stats = json.loads((output_dir / "yosys_stats.json").read_text())
    if counts != stats["design"]["num_cells_by_type"]:
        raise ValueError("Mapped netlist and Yosys statistics disagree.")
    usage = {
        "logic_luts": sum(counts[f"LUT{i}"] for i in range(1, 7)),
        "lutram_primitives": sum(count for name, count in counts.items() if re.match(r"^RAM\d", name)),
        "dsp48e1": counts["DSP48E1"],
        "ramb18e1": counts["RAMB18E1"],
        "ramb36e1": counts["RAMB36E1"],
        **{f"{CELL_COUNT_PREFIX}{name}": count for name, count in sorted(counts.items())},
    }
    (output_dir / "usage.json").write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    return usage
