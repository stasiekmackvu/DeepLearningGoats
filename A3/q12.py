import torch
from torch import nn
import math

from q10 import sample_batch
from q11 import AutoregressiveModel
from petercode import load_toy

def validate(model, val_data, batch_size, L=256, num_batches=1000):
    model.eval()
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for _ in range(num_batches):
            batch = sample_batch(val_data, batch_size, L+1)
            inputs = batch[:,:-1]
            targets = batch[:, 1:]

            x = model(inputs)
            predictions = x[:, -1, :]
            last_targets = targets[:, -1]

            loss = criterion(predictions, last_targets)
            total_loss += loss.item()

    final_loss = total_loss/num_batches
    final_loss = final_loss/math.log(2)
    return final_loss

def run_training(model, train_data, batch_size, learning_rate, L=256, num_batches=5000):
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    running_loss = 0.0

    for i in range(num_batches):
        batch = sample_batch(train_data, batch_size, L+1)

        inputs = batch[:, :-1]
        targets = batch[:, 1:]

        optimizer.zero_grad()

        predictions = model(inputs)

        # CrossEntropyLoss expects (batch, vocab_size, time)
        predictions = predictions.transpose(1, 2)

        loss = criterion(predictions, targets)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if (i + 1) % 100 == 0:
            print(
                f"Batch {i+1}/{num_batches}"
                f" | Batch loss: {loss.item():.4f}"
                f" | Running loss: {running_loss/(i+1):.4f}"
            )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    (train_data, val_data), (i2c, c2i) = load_toy(final=False)

    train_data = train_data.to(dtype=torch.long, device=device)
    val_data = val_data.to(dtype=torch.long, device=device)

    # Hyperparameters
    batch_size = 100
    learning_rate = 0.0003
    L = 256
    num_batches = 5000

    # Initialise model
    model = AutoregressiveModel(
        vocab_size=len(i2c),
        heads=6,
        emb_dim=300,
        max_len=L
    ).to(device)

    # Validation before training
    initial_loss = validate(model, val_data, batch_size, L)

    print(f"Initial validation loss: {initial_loss:.4f} bits")

    # Train model
    run_training(
        model,
        train_data,
        batch_size,
        learning_rate,
        L,
        num_batches
    )

    # Validation after training
    final_loss = validate(model, val_data, batch_size, L)

    print("\nFinal results:")
    print(f"Initial validation loss: {initial_loss:.4f} bits")
    print(f"Final validation loss: {final_loss:.4f} bits")
    print(f"Loss reduction: {initial_loss-final_loss:.4f} bits")