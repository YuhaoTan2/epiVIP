from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.utils.data import DataLoader

from model.data import WholeExpDatasetPaired
from model.train_epoch import parse_inputs, run_model_forward


@dataclass
class PairwiseModelConfig:
    use_rna: bool = True
    use_hla: bool = True
    use_flank: int = 0
    use_gene: bool = False
    device: Optional[str] = None


def load_model_checkpoint(model_path: str, device: Optional[str] = None):
    """Load a torch model saved with torch.save(model).

    If a state_dict checkpoint is provided, you must load it manually and
    supply the model instance before calling this helper.
    """
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = torch.load(model_path, map_location=torch_device, weights_only=False)
    if hasattr(model, "eval"):
        model.eval()
    return model, torch_device

