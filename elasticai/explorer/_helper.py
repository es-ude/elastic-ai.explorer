from pathlib import Path

from elasticai.explorer.platforms import PlatformID


def get_path_to_project(new_folder: str = "") -> Path:
    """Function for getting the path to find the project folder structure in application.
    :return:            Absolute path to start the project structure
    """
    max_levels: int = 5

    cwd = Path(".").absolute()
    current = cwd

    for _ in range(max_levels):
        if (current / "pyproject.toml").exists():
            break
        current = current.parent
    return (current / new_folder).resolve().absolute()

def get_path_to_crosscompile_environments(platform: PlatformID | None = None) -> Path:
    return get_path_to_project("crosscompile-environments") / platform.value if platform else get_path_to_project("crosscompile-environments")

def get_path_to_experiments() -> Path:
    return get_path_to_project("experiments")
