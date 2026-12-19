import torch
from torch import nn
from torch import Tensor
import matplotlib.pyplot as plt
from helpers import log_bernoulli
from Q1 import Decoder
from Q2 import Encoder
from Q4 import sample, kl
from Q5 import VAE

def elbo_loss(x, probs, mu, logvar):
    rec = -log_bernoulli(x, probs, reduction='sum', dim=(1, 2, 3))  
    kl_div = kl(mu, logvar)                                        
    loss = (rec + kl_div).mean()
    return loss, rec.mean(), kl_div.mean()

def train(model, train_loader, val_loader, epochs=20, lr=1e-3, device='cpu'):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []

    for epoch in range(epochs):

        model.train()
        total, n = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            x_out, mu, logvar = model(x)
            loss, rec, kl_div = elbo_loss(x, x_out, mu, logvar)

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
                loss, _, _ = elbo_loss(x, x_out, mu, logvar)
                total += loss.item() * x.size(0)
                n += x.size(0)
        val_losses.append(total / n)

        print(f"----Epoch {epoch+1}: train {train_losses[-1]:.2f}  val {val_losses[-1]:.2f}")

    return train_losses, val_losses