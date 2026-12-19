import torch
from torch import Tensor

def sample(mus, log_vars) -> Tensor:
    epsilon = torch.randn_like(mus)
    return mus + torch.exp(0.5 * log_vars) * epsilon

def kl(mus, vars) -> Tensor:
    return -0.5 * torch.sum(1 + vars - mus**2 - torch.exp(vars), dim=1)

mus = torch.zeros(10, 20)
log_vars = torch.zeros(10, 20)
