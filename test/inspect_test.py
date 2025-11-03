# inspect_data.py
import numpy as np
import tiktoken

def inspect_bin(file_path, num_tokens=100):
    # load tokenizer
    enc = tiktoken.get_encoding("gpt2")

    # read from binary file
    data = np.memmap(file_path, dtype=np.uint16, mode="r")

    print(f"File: {file_path}")
    print(f"Total tokens: {len(data)}")

    # sample first few tokens
    sample = data[:num_tokens]
    print("\nFirst 20 token IDs:", sample[:20])

    # decode back to text
    text = enc.decode(sample.tolist())
    print("\nDecoded text sample:\n")
    print(text)

if __name__ == "__main__":
    inspect_bin("./train.bin", num_tokens=200)
