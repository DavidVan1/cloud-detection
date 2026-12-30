import numpy as np
import torch
import yaml
from pathlib import Path

def project_root():
    """
    Get the root directory of the project.

    Returns:
        str: The absolute path to the project root directory.
    """
    return str(Path(__file__).resolve().parents[3])


def load_config(config_path: str | Path) -> dict:
    """
    Load a YAML configuration file.

    Args:
        config_path (str): Path to the YAML configuration file.

    Returns:
        dict: The loaded configuration as a dictionary.
    """
    path = Path(config_path)

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    base = cfg.pop("base_config", None)
    if base:
        base_cfg = load_config(path.parent / base)
        cfg = {**base_cfg, **cfg}

        for key in base_cfg:
            if isinstance(base_cfg[key], dict) and isinstance(cfg.get(key), dict):
                cfg[key] = {**base_cfg[key], **cfg[key]}

    return cfg

def set_seed(seed: int = 42):
    """
    Set the random seed for reproducibility.

    Args:
        seed (int): The seed value to set.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
