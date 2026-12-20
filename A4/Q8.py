import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

from Q5 import VAE
from Q6 import train
from Q7 import train_loader, val_loader


@torch.no_grad()
def encode_dataset(model, val_loader, device):
    """
    Encode the validation set into 2D latent vectors along with labels and images.
    """
    model.eval()
    zs, labels, images = [], [], []

    for x, y in val_loader:
        x = x.to(device)
        mu, logvar = model.encoder(x) #now deterministic
        #swap to sample(mu, logvar)
        zs.append(mu.cpu().numpy())
        labels.append(y.cpu().numpy())
        images.append(x.cpu().squeeze(1).numpy())

    return (
        np.concatenate(zs, axis=0),
        np.concatenate(labels, axis=0),
        np.concatenate(images, axis=0),
    )


def plot_latent_scatter(zs, labels, save_path="q8_scatter.png"):
    """
    Scatter plot of 2D latent vectors colored by class label.
    """
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(zs[:, 0], zs[:, 1], c=labels, cmap="tab10", s=6, alpha=0.7)
    cbar = plt.colorbar(sc, ticks=range(10))
    cbar.set_label("Class")

    plt.xlabel("$z_1$")
    plt.ylabel("$z_2$")
    plt.title("Latent Space (latent_dim = 2)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


def plot_latent_images(zs, images, n_images=150, zoom=0.5, save_path="q8_images.png"):
    """
    Plot a random subset of data images at their 2D latent coordinates.
    """
    rng = np.random.default_rng(42)
    idx = rng.choice(len(zs), size=min(n_images, len(zs)), replace=False)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(zs[idx, 0], zs[idx, 1], alpha=0)  # auto-scales axes

    for i in idx:
        ab = AnnotationBbox(
            OffsetImage(images[i], zoom=zoom, cmap="gray"),
            zs[i],
            frameon=False,
        )
        ax.add_artist(ab)

    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_title("Latent Space with Data Images (latent_dim = 2)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = VAE(latent_dim=2)

    train_losses, val_losses = train(
        model,
        train_loader,
        val_loader,
        epochs=100,
        lr=1e-3,
        device=device,
    )

    torch.save(model.state_dict(), "vae_q8_trained.pt")

    zs, labels, images = encode_dataset(model, val_loader, device)
    plot_latent_scatter(zs, labels)
    plot_latent_images(zs, images)