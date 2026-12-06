"""Command-line entry point for elasticAI.Explorer."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

from elasticai.explorer import Explorer, KnowledgeRepository
from elasticai.explorer.hw_nas.search_space.capabilities import ParameterSpec, TargetCapabilities
from elasticai.explorer.knowledge_repository import PROJECT_TARGET_FILE
from elasticai.explorer.targets import catalog, management
from elasticai.explorer.targets.descriptor import TargetDescriptor


def _selected_target(selection: Path) -> str | None:
    try:
        return selection.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None


def _save_target(project_dir: Path, target: str) -> None:
    destination = project_dir / PROJECT_TARGET_FILE
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(target + "\n")
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def _format_target_row(name: str, status: str, details: tuple[tuple[str, str], ...], width: int) -> str:
    row = f"{name}\t{status}"
    if details:
        row += "\t" + "\t   ".join(f"{label} {value}" for label, value in details)
    if len(row.expandtabs()) <= width:
        return row

    heading = fill(f"{name}  {status}", width=width, break_on_hyphens=False)
    label_width = max((len(label) for label, _ in details), default=0)
    return "\n".join(
        [
            heading,
            *(
                fill(
                    f"{label:<{label_width}} {value}",
                    width=width,
                    initial_indent="  ",
                    subsequent_indent="    ",
                )
                for label, value in details
            ),
        ]
    )


def _parameter_details(spec: ParameterSpec) -> list[str]:
    parts = [spec.value_type.__name__] if spec.value_type else []
    if spec.min_value is not None:
        parts.append(f">= {spec.min_value}")
    if spec.max_value is not None:
        parts.append(f"<= {spec.max_value}")
    if spec.values is not None:
        parts.append("one of " + ", ".join(map(repr, spec.values)))
    return parts


def _format_overview(caps: TargetCapabilities, operation: str | None, width: int) -> str:
    lines = [caps.target_id]
    if operation is not None and operation not in caps.operations:
        raise ValueError(f"{caps.target_id!r} does not provide operation {operation!r}.")
    if not caps.operations:
        return "\n".join([*lines, "No search operations."])

    if operation is None:
        lines.append("Operations for op_candidates")
        for name, spec in sorted(caps.operations.items()):
            details = ", ".join(spec.parameters)
            if spec.standalone:
                details += " (standalone)"
            lines.append(f"  {name}  {details}".rstrip())
    else:
        spec = caps.operations[operation]
        lines.append(f"Operation  {operation}")
        if spec.standalone:
            lines.append("Must be the only block, with depth 1.")
        lines.append("Parameters" if spec.parameters else "No search parameters.")
        for name, param in spec.parameters.items():
            parts = _parameter_details(param)
            if name in spec.output_parameters:
                parts.append("derived from output shape in final layer")
                if param.required:
                    parts.append("required elsewhere")
            else:
                parts.append("required" if param.required else "optional")
            lines.append(
                fill(
                    f"{name}  " + ", ".join(parts),
                    width=width,
                    initial_indent="  ",
                    subsequent_indent="    ",
                )
            )

    formats = caps.formats
    if formats is not None and (operation is None or caps.operations[operation].uses_format):
        lines.extend(
            [
                "Formats",
                f"  Network key  {formats.network_key}",
                f"  Per-layer key  {formats.layer_key}",
                f"  Network default  {formats.default!r}",
            ]
        )
        if operation is not None:
            allowed = caps.operations[operation].allowed_formats
            choices = formats.choices if allowed is None else allowed
            lines.append(
                fill(
                    "Allowed  " + ", ".join(map(repr, choices)),
                    width=width,
                    initial_indent="  ",
                    subsequent_indent="    ",
                )
            )
        else:
            lines.append(f"  {len(formats.choices)} choices across the target")
    if operation is None:
        lines.append("Use --operation NAME for parameter constraints and allowed choices.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    summaries = {
        "list": "List managed targets, their status, and dependency revisions.",
        "show": "Show the operations and parameters a target supports for search.",
        "add": "Install a target dependency or a third-party target package.",
        "update": "Reinstall a target dependency at its declared or requested revision.",
        "remove": "Uninstall a target dependency and clear a matching project selection.",
        "use": "Select a target for this project.",
        "clear": "Clear this project's target selection.",
    }
    overview = "\n".join(f"  targets {name:<6}  {summary}" for name, summary in summaries.items())
    parser = argparse.ArgumentParser(
        prog="explorer",
        description=__doc__,
        epilog=f"Target commands:\n{overview}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    groups = parser.add_subparsers(dest="group", required=True)
    group_summary = "Manage hardware targets and project selection."
    targets = groups.add_parser("targets", help=group_summary, description=group_summary)
    commands = targets.add_subparsers(dest="command", required=True)
    subcommands = {
        name: commands.add_parser(name, help=summary, description=summary)
        for name, summary in summaries.items()
    }
    show = subcommands["show"]
    show.add_argument(
        "target", nargs="?", help="Inspect this managed target instead of the selected one."
    )
    show.add_argument("--operation", metavar="NAME", help="Show one operation's parameters and formats.")
    add = subcommands["add"]
    add.add_argument("target")
    add.add_argument("--package", help="Package requirement or local wheel for a third-party target.")
    update = subcommands["update"]
    update.add_argument("target", metavar="TARGET")
    update.add_argument(
        "--revision", help="Git ref or package version. Defaults to the target’s declared revision."
    )
    subcommands["remove"].add_argument("target", metavar="TARGET")
    subcommands["use"].add_argument("target")
    for name in ("list", "show", "use", "clear", "remove"):
        command = subcommands[name]
        command.add_argument("--project-dir", type=Path, default=Path.cwd(), help="Project directory.")

    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            selected = _selected_target(args.project_dir / PROJECT_TARGET_FILE)
            width = shutil.get_terminal_size().columns
            for name in catalog.managed_target_ids():
                metadata = catalog.target_metadata(name)
                status = "available"
                details = ()
                if dependency := metadata.dependency:
                    installed = dependency.installed()
                    if installed is None:
                        status = "installable"
                    current = (
                        management.installed_revision(installed) if installed is not None else "none"
                    )
                    details = (("current:", current),)
                    if dependency.revision:
                        details += (("latest:", dependency.revision),)
                print(
                    _format_target_row(name, "selected" if name == selected else status, details, width)
                )
        elif args.command == "show":
            name = args.target or _selected_target(args.project_dir / PROJECT_TARGET_FILE)
            if not name:
                raise ValueError(
                    "No target selected. Run 'explorer targets use TARGET' or 'explorer targets show TARGET'."
                )
            metadata = catalog.target_metadata(name)
            if metadata.dependency and metadata.dependency.installed() is None:
                raise ValueError(
                    f"Run 'explorer targets add {name}' to install {metadata.dependency.package}."
                )
            platform = metadata.create_target() if isinstance(metadata, TargetDescriptor) else metadata
            repository = KnowledgeRepository()
            repository.register_hw_platform(platform)
            caps = repository.load_target_capabilities(name)
            if caps is None:
                raise ValueError(f"Target {name!r} does not declare a search-space catalog.")
            print(_format_overview(caps, args.operation, shutil.get_terminal_size().columns))
        elif args.command == "clear":
            (args.project_dir / PROJECT_TARGET_FILE).unlink(missing_ok=True)
            print("Cleared project target selection")
        else:
            if args.command == "add" and args.package:
                catalog.check_plugin_package_target(args.target)
                management.install_package(args.package)
            metadata = catalog.target_metadata(args.target)
            dependency = metadata.dependency
            if args.command in ("add", "update"):
                if args.command == "add" and dependency:
                    dependency.add()
                if args.command == "update":
                    if dependency:
                        dependency.update(args.revision)
                    elif args.revision:
                        raise ValueError(f"{metadata.id} has no versioned dependency.")
                action = "Updated" if args.command == "update" else "Available"
                print(f"{action} target {metadata.id}")
                missing = [tool for tool in metadata.required_tools if shutil.which(tool) is None]
                if missing:
                    print(f"External tools needed: {', '.join(missing)}")
            elif args.command == "remove":
                if dependency:
                    dependency.remove()
                selection = args.project_dir / PROJECT_TARGET_FILE
                if _selected_target(selection) == args.target:
                    selection.unlink(missing_ok=True)
                if args.target in catalog.managed_target_ids():
                    status = "installable" if dependency else "available"
                else:
                    status = "removed"
                print(f"{args.target}\t{status}")
            else:
                if dependency and dependency.installed() is None:
                    raise ValueError(
                        f"Run 'explorer targets add {args.target}' to install {dependency.package}."
                    )
                platform = (
                    metadata.create_target() if isinstance(metadata, TargetDescriptor) else metadata
                )
                repository = KnowledgeRepository()
                repository.register_hw_platform(platform)
                Explorer(repository).choose_target_hw(args.target, export_only=True)
                _save_target(args.project_dir, args.target)
                print(f"Selected target {args.target}")
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"explorer: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
