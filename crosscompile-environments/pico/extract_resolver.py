"""Extract callable built-in registrations from the Pico image's TFLM header."""

import json
import re
import sys
from pathlib import Path


def extract_registrations(header: str) -> dict[str, str]:
    # Match the actual AddBuiltin argument, since method names vary in capitalization.
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", header, flags=re.DOTALL)
    builtin = re.compile(r"\bAddBuiltin\s*\(\s*BuiltinOperator_(\w+)\s*,")
    methods = re.compile(r"\bTfLiteStatus\s+(Add\w+)\s*\(([^{};]*)\)\s*\{([^{}]*)\}")
    registrations = {}
    for method, parameters, body in methods.findall(code):
        registration = builtin.search(body)
        if not registration:
            continue
        op = registration.group(1)
        if parameters.strip() and "=" not in parameters:
            raise ValueError(f"{method} requires arguments for {op}")
        if op in registrations:
            raise ValueError(f"Duplicate TFLM registration for {op}")
        registrations[op] = method

    # Fail at image build time if a new header layout would silently omit operators.
    if not registrations or len(registrations) != len(builtin.findall(code)):
        raise ValueError("Could not extract all AddBuiltin registrations from the TFLM header")
    return registrations


if __name__ == "__main__":
    header, output = map(Path, sys.argv[1:])
    registrations = extract_registrations(header.read_text())
    output.write_text(json.dumps(registrations, sort_keys=True))
    print(f"Extracted {len(registrations)} built-in registrations from {header}")
