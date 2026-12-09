from petercode import load_imdb, load_imdb_synth , load_xor
from torch import nn, Tensor 
import torch 
import torchvision
from typing import List

BATCH_SIZE = 10

# the datasets are now being loaded in the training file

def padding(batch: List[List[int]], pad_idx) -> torch.Tensor:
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
    def __init__(self, vocab_size: int, numcls: int, emb_dim: int = 300, pooling:str = "mean") -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.linear = nn.Linear(emb_dim, numcls)
        self.pooling = pooling

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)       # shape: 
        
        if self.pooling == "mean":
            x = x.mean(dim=1)       # apply mean pooling along the time dimension (dim=1)
        elif self.pooling == "max":
            x = x.max(dim=1).values      # apply max pooling along the time dimension (dim=1)
        elif self.pooling == "select":
            x = x[:,0,:]               # slice out and use the first vector along the time dimension, drop the rest
        else:
            print(f"[Baseline Model] unsupported pooling parameter used:{self.pooling}")
            return None
        
        x = self.linear(x)
        return x
