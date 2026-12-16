import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from torchvision import datasets


def save_list_to_json(list: list, path_to_dir: Path, filename: str):
    os.makedirs(path_to_dir, exist_ok=True)
    with open(path_to_dir / filename, "w+") as outfile:
        json.dump(list, outfile)


def save_to_toml(toml_str: str, path_to_dir: Path, filename: str):
    os.makedirs(path_to_dir, exist_ok=True)
    with open(path_to_dir / filename, "w") as outfile:
        outfile.write(toml_str + "\n")


def load_json(path_to_json: Path | str) -> Any:
    with open(path_to_json, "r") as f:
        return json.load(f)


def read_csv(csv_path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def setup_mnist_for_cpp(root_dir_mnist: Path, root_dir_cpp_mnist: Path, transf: Any):
    """Compatibility helper for callers that pre-export the MNIST test split."""
    from elasticai.explorer.platforms.generator.cpp_dataset import export_dataset_for_cpp

    dataset = datasets.MNIST(root=root_dir_mnist, train=False, download=True, transform=transf)
    export_dataset_for_cpp(dataset, root_dir_cpp_mnist, sample_count=256)
