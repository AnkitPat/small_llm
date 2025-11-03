# test_loader.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from slm_data_loader import SLMDataLoader

loader = SLMDataLoader("./train.bin", batch_size=4, block_size=8)

x, y = loader.get_batch()

print("x shape:", x.shape)
print("y shape:", y.shape)
print("x[0]:", x[0])
print("y[0]:", y[0])
