import os
import torch
from torch import nn
from torch.distributions import Categorical
from petercode import load_toy
from q11 import AutoregressiveModel

from q10 import sample_batch
from q12 import validate
import matplotlib.pyplot as plt
import math


# skips autograd graph best for memory and inference (not fully comprehended)
@torch.no_grad()
def generate(
    model: nn.Module,
    prompt: str,
    c2i: dict,
    i2c: list,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> str:
    # wraps the sequential autoregressive feedback loop to build text one token at a time
    model.eval()

    tokens = [c2i[ch] for ch in prompt]
    seq = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        
        cond = seq[:, -model.pos_embeddings.num_embeddings:]

        #extracts only the final timesteps logit
        logits = model(cond)[:, -1, :]
        probs = torch.softmax(logits / temperature, dim=-1)
        next_token = Categorical(probs=probs).sample().unsqueeze(1)  # (1, 1)
        seq = torch.cat([seq, next_token], dim=1)#append to next step --> autoregression

    return "".join(i2c[idx] for idx in seq[0].tolist())

def run_training(
    model, train_data, val_data, i2c, c2i,
    batch_size, learning_rate, device,
    L=256, num_batches=50000, eval_interval=10000
):
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    training_losses = []
    validation_losses = []
    validation_steps = []
    gradient_norms = []

    # Sample a random 16-character seed from validation data
    seed_tokens = sample_batch(val_data, 1, 16)
    seed = "".join(i2c[idx] for idx in seed_tokens[0].tolist())

    print(f"Seed: {repr(seed)}")

    for i in range(num_batches):

        batch = sample_batch(train_data, batch_size, L+1)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]

        optimizer.zero_grad()

        predictions = model(inputs)
        predictions = predictions.transpose(1, 2)

        loss = criterion(predictions, targets)
        loss.backward()

        # Measure gradient norm and apply gradient clipping
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        # Store training statistics
        training_losses.append(loss.item() / math.log(2))
        gradient_norms.append(grad_norm.item())

        if (i + 1) % 100 == 0:
            print(
                f"Batch {i+1}/{num_batches}"
                f" | Loss: {training_losses[-1]:.4f} bits"
                f" | Gradient norm: {gradient_norms[-1]:.4f}"
            )

        # Evaluate and generate text every 10,000 batches
        if (i + 1) % eval_interval == 0:

            val_loss = validate(
                model, val_data, batch_size, L,
                num_batches=10
            )

            validation_losses.append(val_loss)
            validation_steps.append(i + 1)

            generated_text = generate(
                model,
                prompt=seed,
                c2i=c2i,
                i2c=i2c,
                max_new_tokens=150,
                temperature=1.0,
                device=device
            )

            print(f"\nEvaluation at batch {i+1}")
            print(f"Validation loss: {val_loss:.4f} bits")
            print(f"Generated text:\n{generated_text}\n")

            # Save model checkpoint
            torch.save(
                model.state_dict(),
                f"q13_checkpoints/q13_checkpoint_{i+1}.pt" # make sure that you q13_checkpoint folder under DeepLearningGoats/A3
            )

            # Return to training mode after evaluation
            model.train()

    return (
        training_losses,
        validation_losses,
        validation_steps,
        gradient_norms
    )

def plot_results(
    training_losses,
    validation_losses,
    validation_steps,
    gradient_norms
):
    plt.figure(figsize=(10, 5))
    plt.plot(training_losses, label="Training loss")
    plt.xlabel("Training batch")
    plt.ylabel("Loss (bits)")
    plt.title("Training loss")
    plt.legend()
    plt.savefig("q13_graphs/q13_training_loss.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(validation_steps, validation_losses, marker="o")
    plt.xlabel("Training batch")
    plt.ylabel("Validation loss (bits)")
    plt.title("Validation loss")
    plt.savefig("q13_graphs/q13_validation_loss.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(gradient_norms)
    plt.xlabel("Training batch")
    plt.ylabel("Gradient norm")
    plt.title("Gradient norms")
    plt.savefig("q13_graphs/q13_gradient_norms.png")
    plt.close()

if __name__ == "__main__":
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    (train_data, val_data), (i2c, c2i) = load_toy(final=False)

    train_data = train_data.to(dtype=torch.long, device=device)
    val_data = val_data.to(dtype=torch.long, device=device)

    # Hyperparameters
    batch_size = 10
    learning_rate = 0.0003
    L = 256
    num_batches = 20
    eval_interval = 20

    model = AutoregressiveModel(
        vocab_size=len(i2c),
        heads=6,
        emb_dim=300,
        max_len=L
    ).to(device)

    results = run_training(
        model,
        train_data,
        val_data,
        i2c,
        c2i,
        batch_size,
        learning_rate,
        device,
        L,
        num_batches,
        eval_interval
    )

    plot_results(*results)