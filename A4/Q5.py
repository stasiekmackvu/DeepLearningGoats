import torch
from torch import nn
from torch import Tensor
import matplotlib.pyplot as plt
import helpers
from Q1 import Decoder
from Q2 import Encoder
from Q4 import sample, kl

class VAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = Encoder
        self.decoder = Decoder
        self.latent_dim = latent_dim

    def forward(self, x):
        mu, logvar = self.encoder(x)      
        z = sample(mu, logvar)            
        x_out = self.decoder(z)           
        return x_out, mu, logvar

    @torch.no_grad()
    def sample(self, n):
        z = torch.randn(n, self.latent_dim, device=next(self.parameters()).device)
        probs = self.decoder(z)                   
        return torch.bernoulli(probs)             