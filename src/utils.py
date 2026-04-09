import yaml
import torch
import random
import numpy as np
import os

def load_config(config_path="config/config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # ENABLE CUDA OPTIMIZATION
    torch.backends.cudnn.deterministic = False 
    torch.backends.cudnn.benchmark = True