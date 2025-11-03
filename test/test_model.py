import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from slm_model import SLMModel

vocab_size = 50257
model = SLMModel(vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=8)

x = torch.randint(0, vocab_size, (2, 8))
logits, loss = model(x, x)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())
