import os
import argparse
import sys
from huggingface_hub import HfApi

def main():
    parser = argparse.ArgumentParser(description="Upload storyGPT model and code to Hugging Face Hub")
    parser.add_argument("--repo_id", type=str, required=True, help="Hugging Face repository ID (e.g., 'username/storyGPT')")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face Write Token (optional)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/storyGPT_best.pt", help="Path to the local checkpoint to upload")
    args = parser.parse_args()

    # 1. Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found at '{args.checkpoint}'.")
        print("Please make sure you have run training and the file exists.")
        sys.exit(1)

    # 2. Check for other essential files
    required_files = ["model.py", "config.py"]
    for f in required_files:
        if not os.path.exists(f):
            print(f"Error: Required file '{f}' not found in the current directory.")
            sys.exit(1)

    # 3. Determine the token to use
    token = args.token or os.environ.get("HF_TOKEN")
    
    # 4. Initialize HfApi
    api = HfApi(token=token)
    
    # Verify authentication
    try:
        user_info = api.whoami()
        print(f"Authenticated successfully as: {user_info['name']} ({user_info.get('email', 'N/A')})")
    except Exception as e:
        print("Authentication failed. If you haven't logged in, please provide a token using --token or HF_TOKEN env var.")
        print(f"Error details: {e}")
        sys.exit(1)

    # 5. Create repository on Hugging Face Hub
    print(f"Creating/verifying Hugging Face repository: {args.repo_id}...")
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    print(f"Repository {args.repo_id} is ready.")

    # 6. Upload files
    # We will upload model.py, config.py, and the checkpoint file
    print("Uploading model architecture files...")
    api.upload_file(
        path_or_fileobj="model.py",
        path_in_repo="model.py",
        repo_id=args.repo_id
    )
    api.upload_file(
        path_or_fileobj="config.py",
        path_in_repo="config.py",
        repo_id=args.repo_id
    )

    print(f"Uploading checkpoint weights '{args.checkpoint}' to repo path 'checkpoints/storyGPT_best.pt'...")
    api.upload_file(
        path_or_fileobj=args.checkpoint,
        path_in_repo="checkpoints/storyGPT_best.pt",
        repo_id=args.repo_id
    )

    # 7. Generate and upload a model card (README.md)
    model_card = f"""---
language: en
license: mit
tags:
- text-generation
- gpt2
- storygpt
- pytorch
---

# storyGPT: Small Language Model (SLM) for Story Generation

This model is a decoder-only Transformer (~57M parameters) pretrained from scratch on the `roneneldan/TinyStories` dataset. It is designed to generate coherent, grammatically correct short stories.

## Model Configuration
- **Embedding Dimension (`n_embd`)**: 512
- **Attention Heads (`n_head`)**: 8
- **Transformer Layers (`n_layer`)**: 10
- **Context Length**: 256
- **Vocabulary Size**: 50,257 (GPT-2 encoding)

## How to Download and Use Programmatically

You can load this model programmatically anywhere without cloning the entire repository manually.

```python
import os
import sys
import torch
import tiktoken
from huggingface_hub import hf_hub_download

# Define repository and destination
repo_id = "{args.repo_id}"
local_dir = "./storyGPT_model"
os.makedirs(local_dir, exist_ok=True)

# 1. Download model definition, config, and weights
hf_hub_download(repo_id=repo_id, filename="model.py", local_dir=local_dir)
hf_hub_download(repo_id=repo_id, filename="config.py", local_dir=local_dir)
checkpoint_path = hf_hub_download(repo_id=repo_id, filename="checkpoints/storyGPT_best.pt", local_dir=local_dir)

# 2. Dynamically import model definition from downloaded directory
sys.path.append(local_dir)
from model import GPT
from config import GPTConfig

# 3. Load model weights
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
config = checkpoint['gpt_config']
if isinstance(config, dict):  # train.py saves the config as a plain dict
    config = GPTConfig(**config)
model = GPT(config)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# 4. Generate story
enc = tiktoken.get_encoding("gpt2")
prompt = "Once upon a time, there was a little boy named Timmy who found a magic key."
context = torch.tensor(enc.encode_ordinary(prompt), dtype=torch.long, device=device).unsqueeze(0)

print("Generating...")
with torch.no_grad():
    out = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=100)
    print(enc.decode(out[0].tolist()))
```
"""

    print("Uploading model card README.md...")
    api.upload_file(
        path_or_fileobj=model_card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id
    )

    print(f"\nSuccess! Your model is now available at: https://huggingface.co/{args.repo_id}")

if __name__ == "__main__":
    main()
