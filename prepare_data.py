import os
import argparse
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Download and Tokenize TinyStories Dataset")
    parser.add_argument("--num_proc", type=int, default=8, help="Number of processes to use for tokenization")
    args = parser.parse_args()

    print("Loading Hugging Face 'roneneldan/TinyStories' dataset...")
    # This downloads the dataset. Note: TinyStories contains ~460M tokens.
    dataset = load_dataset("roneneldan/TinyStories")

    # Get the GPT-2 tokenizer encoding
    enc = tiktoken.get_encoding("gpt2")

    def process(example):
        # encode_ordinary ignores any special tokens
        ids = enc.encode_ordinary(example['text'])
        # Append end of text token (50256 is <|endoftext|> in GPT-2)
        # Adding this allows the model to learn the boundary between stories
        ids.append(enc.eot_token)
        return {'ids': ids, 'len': len(ids)}

    print("Tokenizing the splits...")
    tokenized = dataset.map(
        process,
        remove_columns=['text'],
        desc="Tokenizing",
        num_proc=args.num_proc
    )

    # Write splits to binary files
    for split, dset in tokenized.items():
        arr_len = np.sum(dset['len'], dtype=np.uint64)
        filename = f'{split}.bin'
        print(f"Writing {filename} (Total tokens: {arr_len:,})...")
        
        dtype = np.uint16  # GPT-2 max token value (50256) fits comfortably in uint16 (up to 65535)
        # Create a memory-mapped file on disk
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        
        # Write batches to disk
        total_batches = 1024
        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f"Writing {filename}"):
            # Batch samples together for faster writing
            batch = dset.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            # Write to disk
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        
        arr.flush()
        print(f"Finished writing {filename} successfully.")

if __name__ == "__main__":
    main()
