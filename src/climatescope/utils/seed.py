"""Deterministic random seeding utilities across standard and ML libraries."""

from __future__ import annotations

import os
import random


def set_seed(seed: int = 42) -> int:
    """Seed Python, NumPy, and PyTorch (when installed) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    return seed
