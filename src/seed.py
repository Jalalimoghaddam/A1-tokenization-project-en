import random

import numpy as np
import torch


def set_seed(seed):
    """Fix all random number generators so that runs can be repeated."""
    random.seed(seed)                 # dice 1: Python's built-in random
    np.random.seed(seed)              # dice 2: numpy
    torch.manual_seed(seed)           # dice 3: PyTorch on CPU
    torch.cuda.manual_seed_all(seed)  # dice 4: PyTorch on all GPUs