
from start import padding, BaselineModel
from petercode import load_imdb, load_imdb_synth, load_xor
import torch
from torch import nn

def validate(model, x_val, y_val, Batch_size, pad_idx):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for i in range(0, len(x_val), Batch_size):
            x_batch = x_val[i : i + Batch_size]
            y_batch = y_val[i : i + Batch_size]

            x_batch = padding(x_batch, pad_idx).to(device)
            y_batch = torch.tensor(y_batch, dtype=torch.long).to(device)

            predictions = model(x_batch)
            predicted_classes = predictions.argmax(dim=1)

            correct += (predicted_classes == y_batch).sum().item()
            total += len(y_batch)

    return correct / total


def run_training(Batch_size, Epochs, Learning_rate, pooling, pad_idx):
    model = BaselineModel(
        vocab_size=len(i2w),
        numcls=numcls,
        pooling=pooling
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Learning_rate)

    max_accuracy = 0.0

    print(f"\nStarting training...")
    print(f"Epochs: {Epochs}")
    print(f"Batch size: {Batch_size}")
    print(f"Learning rate: {Learning_rate}")
    print(f"Pooling: {pooling}")

    for epoch in range(Epochs):
        model.train()

        print(f"\nRunning epoch {epoch + 1}/{Epochs}")

        running_loss = 0.0
        num_batches = 0

        for i in range(0, len(x_train), Batch_size):
            x_batch = x_train[i : i + Batch_size]
            y_batch = y_train[i : i + Batch_size]

            x_batch = padding(x_batch, pad_idx).to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            predictions = model(x_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

            if num_batches % 100 == 0:
                print(
                    f"Processed {i + len(x_batch)}/{len(x_train)} instances"
                    f" | Batch loss: {loss.item():.4f}"
                    f" | Running loss: {running_loss / num_batches:.4f}"
                )

        accuracy = validate(model, x_val, y_val, Batch_size, pad_idx)

        if accuracy > max_accuracy:
            max_accuracy = accuracy

        print(f"\nAverage epoch loss: {running_loss / num_batches:.4f}")
        print(f"Validation accuracy: {accuracy:.2%}")

    print(f"\nPooling method: {pooling}")
    print(f"Final accuracy: {accuracy:.2%}")
    print(f"Best validation accuracy: {max_accuracy:.2%}")


if __name__ == "__main__":
    #(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=True)        ### IMDB 
    #(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb_synth()   ### IMDB Synth
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_xor()         ### XOR

    y_train = torch.tensor(y_train, dtype=torch.long)
    pad_idx = w2i[".pad"]

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device:{device}")

    poolings = ["max", "mean", "select"]

    for pooling in poolings:
        run_training(
            Batch_size=10,
            Epochs=1,
            Learning_rate=0.001,
            pooling=pooling,
            pad_idx=pad_idx
        )
