import torch
from torch import nn
from torch import Tensor

class Encoder(nn.Module):
    def __init__(self, latent_dim=20, hidden_dim=256, input_dim: int = 28 * 28):
        super().__init__()

        self.linear1 = nn.Linear(input_dim,hidden_dim)
        self.relu = nn.ReLU()
        self.linear_mu = nn.Linear(hidden_dim,latent_dim)
        self.linear_logvar = nn.Linear(hidden_dim,latent_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.reshape(x.size(0), -1)

        x = self.linear1(x)
        x = self.relu(x)
        mu = self.linear_mu(x)
        log_var = self.linear_logvar(x)

        return mu, log_var

if __name__ == "__main__":
    encoder = Encoder()

    x = torch.rand(10, 1, 28, 28)
    mu, log_var = encoder(x)

    print(mu.shape)
    print(log_var.shape)
