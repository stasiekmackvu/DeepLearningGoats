import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from helpers import log_bernoulli
from Q1 import Decoder
from Q2 import Encoder
from Q4 import sample
from Q7 import train_loader, val_loader
from Q8 import encode_dataset, plot_latent_images


def kl_multivariate(mu, logvar, mu_p, L_p):
    """
    KL(N(mu, diag(exp(logvar))) || N(mu_p, L_p @ L_p.T)), returns shape (B,).
    """
    d = mu.size(1)
    var_q = logvar.exp()
    log_det_q = logvar.sum(dim=1)
    log_det_p = 2.0 * torch.log(torch.diagonal(L_p)).sum()

    sigma_p_inv_diag = torch.cholesky_inverse(L_p).diagonal()
    trace_term = (var_q * sigma_p_inv_diag).sum(dim=1)

    diff = (mu - mu_p).T  # (d, B)
    sol = torch.linalg.solve_triangular(L_p, diff, upper=False)
    quad_term = sol.pow(2).sum(dim=0)

    return 0.5 * (log_det_p - log_det_q - d + trace_term + quad_term)


class MVGaussianVAE(nn.Module):
    def __init__(self, latent_dim, mu_p, sigma_p, dist_type="bernoulli"):
        super().__init__()
        self.encoder = Encoder(latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim, dist_type=dist_type)
        self.latent_dim = latent_dim

        # Registered as buffers so .to(device) moves them with the model
        self.register_buffer("mu_p", torch.as_tensor(mu_p, dtype=torch.float32))
        self.register_buffer(
            "L_p", torch.linalg.cholesky(torch.as_tensor(sigma_p, dtype=torch.float32))
        )

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = sample(mu, logvar)
        x_out = self.decoder(z)
        return x_out, mu, logvar

    @torch.no_grad()
    def sample(self, n):
        eps = torch.randn(n, self.latent_dim, device=self.mu_p.device)
        z = self.mu_p + eps @ self.L_p.T
        return self.decoder(z).sample()


def elbo_loss_q9(x, dist, mu, logvar, mu_p, L_p):
    rec = -log_bernoulli(x, dist.probs, reduction="sum", dim=(1, 2, 3))
    kl_div = kl_multivariate(mu, logvar, mu_p, L_p)
    loss = (rec + kl_div).mean()
    return loss, rec.mean(), kl_div.mean()


def train_q9(model, train_loader, val_loader, epochs=100, lr=1e-3, device="cpu"):
    model.to(device)
    print(f"Training on: {device}")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total, n = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            x_out, mu, logvar = model(x)
            loss, _, _ = elbo_loss_q9(x, x_out, mu, logvar, model.mu_p, model.L_p)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item() * x.size(0)
            n += x.size(0)
        train_losses.append(total / n)

        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(device)
                x_out, mu, logvar = model(x)
                loss, _, _ = elbo_loss_q9(x, x_out, mu, logvar, model.mu_p, model.L_p)
                total += loss.item() * x.size(0)
                n += x.size(0)
        val_losses.append(total / n)

        print(f"----Epoch {epoch + 1}: train {train_losses[-1]:.2f}  val {val_losses[-1]:.2f}")

    return train_losses, val_losses


def plot_latent_scatter_q9(zs, labels, mu_p, sigma_p, save_path="q9_scatter.png"):
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(zs[:, 0], zs[:, 1], c=labels, cmap="tab10", s=6, alpha=0.7)
    cbar = fig.colorbar(sc, ax=ax, ticks=range(10))
    cbar.set_label("Class")

    # overlay priors
    eigvals, eigvecs = np.linalg.eigh(sigma_p)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    for n_std, ls in ((1, "-"), (2, "--")):
        ellipse = Ellipse(
            xy=mu_p,
            width=2 * n_std * np.sqrt(eigvals[0]),
            height=2 * n_std * np.sqrt(eigvals[1]),
            angle=angle,
            fill=False,
            edgecolor="black",
            linestyle=ls,
            linewidth=1.5,
            label=rf"${n_std}\sigma$ prior contour",
        )
        ax.add_patch(ellipse)

    ax.scatter(
        mu_p[0], mu_p[1], marker="x", c="black", s=80, linewidths=2, label=r"Prior mean $\mu_p$"
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_title("Latent Space with Multivariate Gaussian Prior")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.show()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Using device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
    )

    mu_p = np.array([2.0, -1.0])
    sigma_p = np.array([[3.0, 2.0], [2.0, 2.0]])  # SPD: det = 2 > 0

    model = MVGaussianVAE(latent_dim=2, mu_p=mu_p, sigma_p=sigma_p)

    train_losses, val_losses = train_q9(
        model,
        train_loader,
        val_loader,
        epochs=100,
        lr=1e-3,
        device=device,
    )

    torch.save(model.state_dict(), "vae_q9_trained.pt")

    zs, labels, images = encode_dataset(model, val_loader, device)
    plot_latent_scatter_q9(zs, labels, mu_p, sigma_p, save_path="q9_scatter.png")
    plot_latent_images(zs, images, save_path="q9_images.png")