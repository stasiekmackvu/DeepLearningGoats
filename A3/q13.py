import os
import torch
from torch import nn
from torch.distributions import Categorical
from petercode import load_toy
from q11 import AutoregressiveModel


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
        
        cond = seq[:, -model.max_len:]# crop context to model.max_len so positional embeddings stay within bounds

        #extracts only the final timesteps logit
        logits = model(cond)[:, -1, :]
        probs = torch.softmax(logits / temperature, dim=-1)
        next_token = Categorical(probs=probs).sample().unsqueeze(1)  # (1, 1)
        seq = torch.cat([seq, next_token], dim=1)#append to next step --> autoregression

    return " ".join(i2c[idx] for idx in seq[0].tolist())


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (_, _), (i2c, c2i) = load_toy(final=False)

    model = AutoregressiveModel(
        vocab_size=len(i2c),
        heads=6,
        emb_dim=300,
        max_len=256,
        num_blocks=3,
    ).to(device)

    # loaded from q12 if exists
    checkpoint_path = "gpt_toy.pt"
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaaded from: {checkpoint_path}")
    else:
        print("no checkpoints ppl.")

    seed = "the "

    for temp in [0.2, 0.7, 1.0, 1.5]:
        print(f"\n temp: {temp}")
        print(generate(model, prompt=seed, c2i=c2i, i2c=i2c, max_new_tokens=150, temperature=temp, device=device))