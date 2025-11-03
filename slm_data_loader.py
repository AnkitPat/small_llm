# slm_data_loader.py
import numpy as np
import torch

class SLMDataLoader:
    def __init__(self, file_path, batch_size=32, block_size=128, device='cpu'):
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.max_index = len(self.data) - block_size - 1

    def get_batch(self):
        """
        Returns a batch of (x, y) pairs:
        x: [batch_size, block_size]
        y: [batch_size, block_size] (next tokens)
        """
        idx = np.random.randint(0, self.max_index, size=self.batch_size)
        x = np.stack([self.data[i : i + self.block_size] for i in idx])
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in idx])
        # convert to torch tensors
        x = torch.tensor(x, dtype=torch.long, device=self.device)
        y = torch.tensor(y, dtype=torch.long, device=self.device)
        return x, y
