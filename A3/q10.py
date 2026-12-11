import torch
from torch import Tensor

from petercode import load_toy


def sample_batch(data: Tensor, batch_size: int, length: int) -> Tensor:
    """
    Samples `batch_size` random slices of `length` from a 1D integer tensor `data`.
    Returns a tensor of shape (batch_size, length).
    """
    n = data.size(0)
    # Random start indices in [0, n - length] so start + length <= n
    starts = torch.randint(0, n - length + 1, (batch_size, 1), device=data.device)
    offsets = torch.arange(length, device=data.device).unsqueeze(0)  # (1, length)
    indices = starts + offsets                                       # (batch_size, length)

    return data[indices]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train_data, test_data), (i2c, c2i) = load_toy(final=False)
    train_data = train_data.to(dtype=torch.long, device=device)
    test_data = test_data.to(dtype=torch.long, device=device)
    
    batch_size = 32  # outside the computation graph
    L = 256

    with torch.no_grad():
        batch = sample_batch(train_data, batch_size=batch_size, length=L + 1)

    inputs = batch[:, :-1]   # (batch_size, L)# Split into input (0..L-1) and shifted target (1..L)
    targets = batch[:, 1:]   # (batch_size, L)

    assert batch.shape == (batch_size, L + 1)
    assert inputs.shape == (batch_size, L)
    assert targets.shape == (batch_size, L)
    assert not batch.requires_grad

    print("batch shape", batch.shape)
    print("Input text[0]: ", "".join(i2c[idx] for idx in inputs[0, :20].tolist()))
    print("Target text[0]:", "".join(i2c[idx] for idx in targets[0, :20].tolist()))