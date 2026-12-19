import torch
from torch import nn
from torch import Tensor
import matplotlib.pyplot as plt

class Decoder(nn.Module):
    def __init__(self, latent_dim=20, hidden_dim=256):
        super().__init__()

        self.linear1 = nn.Linear(latent_dim,hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim,784)
        self.sigmoid = nn.Sigmoid()

    def forward(self, z: Tensor) -> Tensor:
        x = self.linear1(z)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.sigmoid(x)

        x = x.reshape(-1, 1, 28, 28)

        return x

if __name__ == "__main__":
    decoder = Decoder()
    decoder.eval()

    with torch.no_grad():
        z = torch.randn(10, 20)
        x = decoder(z)
        images = torch.bernoulli(x)

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))

    for i, ax in enumerate(axes.flat):
        image = images[i].squeeze().numpy()
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("bernoulli_samples.png", dpi=300)
    plt.show()