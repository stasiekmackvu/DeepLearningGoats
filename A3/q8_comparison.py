from start import padding, SelfAttentionModel
from petercode import load_xor
import torch
from torch import nn


def validate(model, x_val, y_val, Batch_size, pad_idx):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for i in range(0, len(x_val), Batch_size):
            x_batch = padding(x_val[i : i + Batch_size], pad_idx, max_len=256).to(device)
            y_batch = torch.tensor(y_val[i : i + Batch_size], dtype=torch.long).to(device)

            preds = model(x_batch).argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

    return correct / total


def run_training(Batch_size, Epochs, Learning_rate, pad_idx, use_pos_emb=False):
    model = SelfAttentionModel(
        vocab_size=len(i2w),
        numcls=numcls,
        pooling="select",
        use_pos_emb=use_pos_emb,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Learning_rate)
    max_accuracy = 0.0

    for epoch in range(Epochs):
        model.train()
        perm = torch.randperm(len(x_train))

        for i in range(0, len(x_train), Batch_size):
            batch_idx = perm[i : i + Batch_size]
            x_batch = padding([x_train[j] for j in batch_idx], pad_idx, max_len=256).to(device)
            y_batch = y_train[batch_idx].to(device)

            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()

        accuracy = validate(model, x_val, y_val, Batch_size, pad_idx)
        max_accuracy = max(max_accuracy, accuracy)

        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == Epochs:
            print(f"[pos_emb={use_pos_emb}] Epoch {epoch + 1}/{Epochs} | Val acc: {accuracy:.2%}")

    return max_accuracy


if __name__ == "__main__":
    (x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_xor()
    y_train = torch.tensor(y_train, dtype=torch.long)
    pad_idx = w2i[".pad"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    acc_without = run_training(Batch_size=16, Epochs=60, Learning_rate=0.001, pad_idx=pad_idx, use_pos_emb=False)
    acc_with    = run_training(Batch_size=16, Epochs=60, Learning_rate=0.001, pad_idx=pad_idx, use_pos_emb=True)

    print("\n=== Q8 XOR Results (Simple Self-Attention + Select Pool) ===")
    print(f"Without position embeddings: {acc_without:.2%}")
    print(f"With position embeddings:    {acc_with:.2%}")