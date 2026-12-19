import torch
from torch import nn
from torch import Tensor
import matplotlib.pyplot as plt
import helpers

class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        
