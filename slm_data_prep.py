# slm_data_prep.py
# Step 1 + 2: Dataset + Tokenization + Preprocessing

from datasets import load_dataset
import tiktoken
import numpy as np
from tqdm import tqdm

def load_tinystories():
    """Load TinyStories dataset from HuggingFace."""
    ds = load_dataset("roneneldan/TinyStories")
    return ds  # dict with 'train' and 'validation'

def init_tokenizer():
    """Initialize GPT-2 tokenizer."""
    enc = tiktoken.get_encoding("gpt2")
    return enc

def process_example(example, enc):
    """Convert one text example into token IDs."""
    ids = enc.encode_ordinary(example["text"])
    return {"ids": ids, "len": len(ids)}

def tokenize_and_save(ds, enc, out_file):
    """Tokenize a dataset split and save into .bin file."""
    tokenized = ds.map(
        lambda ex: process_example(ex, enc),
        remove_columns=["text"],
        num_proc=4,  # parallelize
        desc=f"Tokenizing {out_file}"
    )

    # total number of tokens
    total_len = sum(tokenized["len"])

    # use uint16 since GPT-2 vocab < 65536
    arr = np.memmap(out_file, dtype=np.uint16, mode="w+", shape=(total_len,))
    idx = 0

    # write in chunks for safety
    for batch in tqdm(tokenized["ids"], desc=f"Writing {out_file}"):
        batch = np.array(batch, dtype=np.uint16)
        arr[idx: idx + len(batch)] = batch
        idx += len(batch)

    arr.flush()

def prepare_data():
    ds = load_tinystories()
    enc = init_tokenizer()
    tokenize_and_save(ds["train"], enc, "train.bin")
    tokenize_and_save(ds["validation"], enc, "validation.bin")

if __name__ == "__main__":
    prepare_data()
