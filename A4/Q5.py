import torch
from torch import nn
from torch import Tensor
import matplotlib.pyplot as plt
import helpers
from Q1 import Decoder
from Q2 import Encoder
from Q4 import sample, kl

class VAE(nn.Module):
    def __init__(self, latent_dim, dist_type="bernoulli"):
        super().__init__()
        self.encoder = Encoder(latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim, dist_type=dist_type)
        self.latent_dim = latent_dim

    def forward(self, x):
        mu, logvar = self.encoder(x)      
        z = sample(mu, logvar)            
        x_out = self.decoder(z)           
        return x_out, mu, logvar

    @torch.no_grad()
    def sample(self, n):
        z = torch.randn(n, self.latent_dim, device=next(self.parameters()).device)
        return self.decoder(z).sample()             
    
if __name__ == "__main__":
    vae = VAE(latent_dim=20)
    x = torch.randint(0, 2, (10, 1, 28, 28)).float()

    x_out, mu, logvar = vae(x)
    kl_div = kl(mu, logvar)
    samples = vae.sample(8)

    print("x_out:", type(x_out).__name__, x_out.batch_shape)
    print("mu:", mu.shape)
    print("logvar:", logvar.shape)
    print("log_prob:", x_out.log_prob(x).shape)
    print("kl:", kl_div.shape)
    print("samples:", samples.shape, samples.min().item(), samples.max().item())