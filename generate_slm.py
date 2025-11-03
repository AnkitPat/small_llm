import torch
import tiktoken
from slm_model import SLMModel

# --- Hyperparameters ----
vocab_size = 50257
n_embd = 256
n_head = 8
n_layer = 6
block_size = 256
dropout = 0.1
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Load tokenizer ---
enc = tiktoken.get_encoding("gpt2")

# --- Load trained model ---
model = SLMModel(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
model.load_state_dict(torch.load("slm_model.pt", map_location=device))
model.eval()

# --- Generation function ---
@torch.no_grad()
def generate(prompt, max_new_tokens=50, temperature=1.0, top_k=10):
    model.eval()
    idx = torch.tensor(enc.encode(prompt), dtype=torch.long, device=device)[None, :]  # (1, T)
    
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]  # crop context
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        
        # Top-k filtering
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float('Inf')
        
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)
    
    return enc.decode(idx[0].tolist())

# --- Example ---
prompt = "Once upon a time"
story = generate(prompt, max_new_tokens=100, temperature=0.8, top_k=20)
print("Generated Story:\n")
print(story)
