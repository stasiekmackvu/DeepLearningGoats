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

class SelfAttention(nn.Module):
    """
    self attention module for the model
    
        x: (batch, time, emb)
    """
    def forward(self, x: Tensor ) -> Tensor:
        raw_w = torch.bmm(x, x.transpose(1,2))      # (b, t, e) @ (b, e, t) -> (b, t, t)

        w = torch.softmax(raw_w, dim=2)           # (b, t, t)

        y = torch.bmm(w, x)     # (b, t, t) @ (b, t, e) -> (b, t, e)

        return y 



class SelfAttentionModel(nn.Module):
    """
    the simple self attention model
    """
    def __init__(self, vocab_size: int, numcls: int, emb_dim: int = 300, pooling:str = "mean") -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.linear = nn.Linear(emb_dim, numcls)
        self.pooling = pooling
        self.attention = SelfAttention()

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)       # shape: (batch, time, emb)
        x = self.attention(x)
        x = x.max(dim=1).values      # apply max pooling along the time dimension (dim=1)
        x = self.linear(x)
        return x


x = torch.randn(4, 10, 300)
raw = torch.bmm(x, x.transpose(1, 2))
w = torch.softmax(raw, dim=2)
print(w.shape)         # torch.Size([4, 10, 10])
print(w.sum(dim=2))    # all ones
print(torch.bmm(w, x).shape)  # torch.Size([4, 10, 300])