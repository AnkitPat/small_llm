# train_slm.py
import torch
from slm_data_loader import SLMDataLoader
from slm_model import SLMModel

# 🧠 Hyperparameters
# Training hyperparameters
batch_size = 32        # keep same if GPU limited
block_size = 256       # longer context for stories
n_embd = 256           # larger embedding dimension
n_head = 8             # more attention heads
n_layer = 6            # deeper transformer
dropout = 0.1
vocab_size = 50257     # GPT-2 vocab
max_iters = 3000       # longer training
eval_interval = 100
learning_rate = 3e-4    

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 🧰 Data loaders
train_loader = SLMDataLoader("train.bin", batch_size, block_size, device)
val_loader = SLMDataLoader("validation.bin", batch_size, block_size, device)

# 🧠 Model
model = SLMModel(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)

# ⚙️ Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# 📉 Evaluate loss
@torch.no_grad()
def estimate_loss(loader, eval_iters=20):
    model.eval()
    total_loss = 0
    for _ in range(eval_iters):
        x, y = loader.get_batch()
        _, loss = model(x, y)
        total_loss += loss.item()
    model.train()
    return total_loss / eval_iters

# 🚀 Training loop
for step in range(max_iters):
    # evaluate
    if step % eval_interval == 0:
        train_loss = estimate_loss(train_loader)
        val_loss = estimate_loss(val_loader)
        print(f"Step {step}: train loss = {train_loss:.4f}, val loss = {val_loss:.4f}")

    # batch
    x, y = train_loader.get_batch()
    logits, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# 💾 Save the trained model
torch.save(model.state_dict(), "slm_model.pt")
print("✅ Training complete! Model saved as slm_model.pt")
