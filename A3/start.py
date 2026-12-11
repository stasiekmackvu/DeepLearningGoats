from petercode import load_imdb, load_imdb_synth , load_xor
from torch import nn, Tensor 
import torch 
#import torchvision
from typing import List
import math

BATCH_SIZE = 10

# the datasets are now being loaded in the training file

def padding(batch: List[List[int]], pad_idx, max_len=None) -> torch.Tensor:
    """
    Apply padding and optionally truncation to input data. 
    Recommended max sequence length for q4 is 256.
    """
    if max_len is not None: # Apply truncation if max_len is assigned
        batch = [seq[:max_len] for seq in batch]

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
            print(f"[Self-Attention Model] unsupported pooling parameter used:{self.pooling}")
            return None
        
        x = self.linear(x)
        return x

class SelfAttentionModel(nn.Module):
    """
    self-attention model built on the baseline model.
    """
    def __init__(self, vocab_size: int, numcls: int, emb_dim: int = 300, pooling:str = "max", heads: int = 6,use_pos_emb: bool = False,
        max_len: int = 256,) -> None: # default to max pooling as stated in question 4
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.linear = nn.Linear(emb_dim, numcls)
        self.pooling = pooling
        self.use_pos_emb = use_pos_emb

        if use_pos_emb:
            self.pos_embedding = nn.Embedding(max_len, emb_dim)


    def forward(self, x: Tensor) -> Tensor:
        batch, time = x.size() #needs to unpack time for pos_embeddings
        x = self.embedding(x)

        if self.use_pos_emb:
            positions = torch.arange(time, device=x.device)  # (time,) [0, 1, ..., time - 1] build a 1D tensor of positional indices so pos_embedding knows where each vector is
            x = x + self.pos_embedding(positions)            # broadcasts to (batch, time, emb)

        A = x @ (x.transpose(1,2)) # self-attention: embedding matrix multiplied by its transpose
        A = torch.softmax(A, dim=-1) # self-attention: softmax the weight matrix
        x = A @ x # self-attention: multiply the original embedding matrix by the attention matrix we just computed

        if self.pooling == "mean":
            x = x.mean(dim=1)       # apply mean pooling along the time dimension (dim=1)
        elif self.pooling == "max":
            x = x.max(dim=1).values      # apply max pooling along the time dimension (dim=1)
        elif self.pooling == "select":
            x = x[:,0,:]               # slice out and use the first vector along the time dimension, drop the rest
        else:
            print(f"[Self-Attention Model] unsupported pooling parameter used:{self.pooling}")
            return None
        
        x = self.linear(x)
        return x


### Q6
class UP_SelfAttention(nn.Module): 
    """
    Self attention module with bells and whistles
    """
    def __init__(self, emb: int, heads: int =6):
        super().__init__()
        self.emb = emb
        self.heads = heads

        self.tokeys     = nn.Linear(emb, emb, bias=False)
        self.toqueries  = nn.Linear(emb, emb, bias=False)
        self.tovalues   = nn.Linear(emb, emb, bias=False)
        self.unifyheads = nn.Linear(emb, emb)

    def forward(self, x: Tensor) -> Tensor:
        batch, time, emb = x.size()
        h = self.heads
        hemb = emb // h

        keys    = self.tokeys(x)        # (batch, time, emb)
        queries = self.toqueries(x)
        values  = self.tovalues(x)

        #reshape k, q and v to (batch, time, hemb, k)
        #reorder k, q and v's dims to (batch, k, time, hemb)
        keys = keys.reshape(batch, time, hemb, h).permute(0, 3, 1, 2)
        queries = queries.view(batch, time, hemb, h).permute(0, 3, 1, 2)
        values  = values.view(batch, time, hemb, h).permute(0, 3, 1, 2)

        #y <- compute the SA weights from dimensions 3 and 4 (or -2 and -1) of x
        raw_w = queries @ keys.transpose(-2, -1) / math.sqrt(hemb) 

        y = torch.softmax(raw_w, dim=-1)
        assert y.size() == (batch, h, time, time)

        z = y @ values
        assert z.size() == (batch, h ,time, hemb)

        #reordering z to (batch, time , hemb, h) and rehsaping it to (batch, time ,emb)
        z = z.permute(0, 2, 3, 1).contiguous().view(batch, time, emb)

        return self.unifyheads(z)

#x = torch.randn(2, 5, 12)
#UP_SelfAttention(12, heads=6)(x)   # should run without errors (it returns None for now)

x = torch.randn(2, 5, 300)

out = UP_SelfAttention(emb=300, heads=6)(x)
assert out.shape == (2, 5, 300)
out.sum().backward()
print(out.shape)