"""Shared constants, default paths and small helpers."""
import random
from pathlib import Path

import numpy as np
import torch

# Every line image is resized onto a HEIGHT x WIDTH canvas before it reaches the model.
HEIGHT, WIDTH = 40, 320

# Characters of the first (equation-only) reader. Later models extend this alphabet;
# the real alphabet of a model is always stored inside its checkpoint.
EQUATION_ALPHABET = '0123456789x+-='

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT / 'checkpoints'
DATA_DIR = ROOT / 'data'
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / 'mltu_resnet_slash.pt'
CORRECTION_DIR = ROOT / 'human_corrections'          # corrected line crops + corrections.csv
UPDATE_DIR = CHECKPOINT_DIR / 'corrections'           # weights produced by learning from corrections


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')
