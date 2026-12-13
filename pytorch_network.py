import os 
import torch 
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
print(f'Using {device} device')

import torch
print(torch.__version__)          # a "+cpu" suffix means a CPU-only build
print(torch.cuda.is_available())  # NVIDIA, and AMD through ROCm