import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.distributions import Bernoulli, Categorical, Normal

class Decoder(nn.Module):
    def __init__(self, latent_dim=20, hidden_dim=256, dist_type="bernoulli"):
        super().__init__()
        out_dim = 28*28 if dist_type == "bernoulli" else 28*28*256
        self.dist_type = dist_type
        self.linear1 = nn.Linear(latent_dim,hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear3 =nn.Linear(hidden_dim, out_dim)

    def forward(self, z):
        h = self.relu(self.linear1(z))
        h = self.relu(self.linear2(h))
        h = self.linear3(h)
        if self.dist_type == "bernoulli":
            probs = torch.sigmoid(h).view(-1, 1, 28, 28)
            return Bernoulli(probs=probs)
        probs = F.softmax(h.view(-1, 28, 28, 256), dim=-1)
        return Categorical(probs=probs)

torch.manual_seed(0)
z = Normal(0, 1).sample((8, 20))

dec_bern = Decoder(dist_type="bernoulli")
dec_cat = Decoder(dist_type="categorical")

with torch.no_grad():
    x_bern = dec_bern(z).sample().squeeze(1)
    x_cat = dec_cat(z).sample().float() / 255.0

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(8):
    axes[0, i].imshow(x_bern[i], cmap="gray", vmin=0, vmax=1)
    axes[0, i].axis("on")
    axes[1, i].imshow(x_cat[i], cmap="gray", vmin=0, vmax=1)
    axes[1, i].axis("on")

axes[0, 0].set_ylabel("Bernoulli")
axes[1, 0].set_ylabel("Categorical")
plt.tight_layout()
plt.savefig("q1.png", dpi=300)