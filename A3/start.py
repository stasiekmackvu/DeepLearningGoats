from petercode import load_imdb, load_imdb_synth , load_xor
from torch import nn, Tensor 
import torch 
import torchvision
from typing import List

BATCH_SIZE = 10

(x_train, y_train), (x_val, y_val), (i2w, w2i), numcls = load_imdb(final=False)

print([i2w[w] for w in x_train[141]])

print(w2i[".pad"])

def padding(batch: List[List[int]]) -> torch.Tensor:
    pad_idx = w2i[".pad"]

    max_length = max(len(seq) for seq in batch)

    padded_batch = []

    for seq in batch:
        padded_seq = seq + [pad_idx] * (max_length - len(seq))
        padded_batch.append(padded_seq)

    return torch.tensor(padded_batch, dtype=torch.long)

class BaselineModel(nn.Module):
    """
    the simplest sequence-to-sequence model: a linear layer applied to each token in the sequence separately.
    """
    def __init__(self, vocab_size: int, numcls: int, emb_dim: int = 300) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.linear = nn.Linear(emb_dim, numcls)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)       # shape: 