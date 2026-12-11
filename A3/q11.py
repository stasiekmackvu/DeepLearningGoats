import torch
from torch import Tensor, nn
import math

from petercode import load_toy
from q10 import sample_batch

class x2UP_SelfAttention(nn.Module):
    """
    Self attention module with even more bells and whistles
        (mask added)
    """
    def __init__(self, emb: int, heads: int =6, mask: bool = False):
            super().__init__()
            self.emb = emb
            self.heads = heads
            self.mask = mask
    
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

            if self.mask == True:
                i = torch.triu_indices(time, time, offset=1)
                raw_w[..., i[0], i[1]] = float('-inf')

            y = torch.softmax(raw_w, dim=-1)
            assert y.size() == (batch, h, time, time)
    
            z = y @ values
            assert z.size() == (batch, h ,time, hemb)
    
            #reordering z to (batch, time , hemb, h) and rehsaping it to (batch, time ,emb)
            z = z.permute(0, 2, 3, 1).contiguous().view(batch, time, emb)
    
            return self.unifyheads(z)

class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, heads, mask: bool):
        super().__init__()
        self.emb_dim = emb_dim
        self.heads = heads
        self.attention = x2UP_SelfAttention(emb=emb_dim, heads=heads, mask=mask)

        self.Normal1 = nn.LayerNorm(emb_dim)
        self.Normal2 = nn.LayerNorm(emb_dim)
        self.Linear1 = nn.Linear(emb_dim, 4 * emb_dim)
        self.ReLU = nn.ReLU()
        self.Linear2 = nn.Linear(4 * emb_dim, emb_dim)
        
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x: Tensor) -> Tensor:
        y = self.Normal1(x)     # Apply first layer normalisation
        y = self.attention(y)   # Apply self-attention that we made :)
        x = x + self.dropout(y) # Apply dropout with probability of 10% and add residula connection

        y = self.Normal2(x)     # Apply second layer normalisation
        y = self.Linear1(y)     # Expand from emb_dim to 4*emb_dim
        y = self.ReLU(y)        # Introduce non-linearity with ReLU           
        y = self.Linear2(y)     # Project back to emb_dim

        return x + self.dropout(y)


class AutoregressiveModel(nn.Module):
    def __init__(self, vocab_size:int, heads:int=6, emb_dim:int=300, max_len=256, num_blocks: int = 3):
        super().__init__()
        self.emb_dim = emb_dim
        self.heads = heads
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size,emb_dim)

        
        self.TransformerBlock1 = TransformerBlock(emb_dim,heads, mask=True)
        self.TransformerBlock2 = TransformerBlock(emb_dim,heads, mask=True)
        self.TransformerBlock3 = TransformerBlock(emb_dim,heads, mask=True)
        
        self.linear = nn.Linear(emb_dim, vocab_size)
        self.pos_embeddings = nn.Embedding(max_len, emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch,time = x.size()

        x = self.embedding(x)
        positions = torch.arange(time,device=x.device)
        x = x + self.pos_embeddings(positions)

        x = self.TransformerBlock1(x)
        x = self.TransformerBlock2(x)
        x = self.TransformerBlock3(x)
        x = self.linear(x)

        return x

<<<<<<< Updated upstream
    
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (train_data, test_data), (i2c, c2i) = load_toy(final=False)

    train_data = train_data.to(dtype=torch.long, device=device)
    test_data  = test_data.to(dtype=torch.long, device=device)

    vocab_size = len(i2c)
    batch_size = 32
    L = 256

    with torch.no_grad():
        batch = sample_batch(train_data, batch_size=batch_size, length=L + 1)

    model = AutoregressiveModel(vocab_size=vocab_size, max_len=L)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
=======
>>>>>>> Stashed changes


    