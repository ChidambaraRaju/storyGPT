# storyGPT: Pretraining a Small Language Model (SLM) from Scratch

![StoryGPT: a 57M-parameter language model pretrained from scratch on TinyStories](docs/assets/cover.png)

Read the full write-up: **[StoryGPT: Pretraining a Small Language Model from Scratch on TinyStories](https://chidambararaju.github.io/storyGPT/)**

This repository contains clean, modular, and optimized Python scripts to pretrain a Small Language Model (`storyGPT`) from scratch on the `roneneldan/TinyStories` dataset. 

It is designed as a simple, high-performance, and educational codebase for academic research, utilizing native PyTorch configurations optimized for training on a cloud GPU (e.g., NVIDIA A100). The model trains on ~0.82 billion tokens (~1.7 passes over the 474M-token training split) to learn grammar, coherence, and storytelling structure while avoiding overfitting and memorization.

---

## 📊 Model Architecture & Training Config

The pretraining configurations are optimized to achieve exceptional coherence and rich narrative structure in 3 to 4 hours on a single A100:

| Configuration Attribute | Value | Description |
| :--- | :---: | :--- |
| **Model Parameter Count** | **~57 Million** | Sweet spot for vocabulary representing simple stories |
| **Embedding Dimension (`n_embd`)**| 512 | Width of the transformer representation layers |
| **Attention Heads (`n_head`)** | 8 | Number of parallel attention heads |
| **Transformer Layers (`n_layer`)** | 10 | Depth of the causal decoder network |
| **Context Length (`context_length`)** | 256 | Maximum sequence length (fits average story length) |
| **Vocab Size (`vocab_size`)** | 50,257 | Standard GPT-2 token vocabulary |
| **Batch Size per GPU** | 64 | Micro-batch size per training step (64 × 256 = 16,384 tokens) |
| **Gradient Accumulation Steps** | 4 | Simulates larger batches without OOM errors |
| **Effective Batch Size** | 256 sequences | $256 \text{ sequences} \times 256 \text{ tokens} = 65,536 \text{ tokens per optimizer update}$ |
| **Total Training Steps** | 50,000 | Training-loop steps (12,500 optimizer updates) |
| **Total Tokens Processed** | **~0.82 Billion** | 50,000 × 16,384 tokens, ~1.7 passes over the 474M-token training split |
| **Estimated A100 Train Time** | **~3 to 4 hours** | Leveraging native `bfloat16` and Flash Attention |

---

## 🛠️ Repository File Structure

```
storyGPT/
├── config.py         # Global hyperparameters & configurations
├── prepare_data.py   # Dataset downloading & tokenization (Hugging Face -> .bin)
├── model.py          # Causal GPT architecture (Attention, MLP, Blocks)
├── train.py          # Pretraining loop, validation loops, checkpointing & loss plotting
├── generate.py       # Inference script (story generation from prompt)
├── upload_to_hf.py   # Helper script to create HF repository and upload model weights
├── requirements.txt  # Python package dependencies
├── Agents.md         # Scaling and migration planning document
└── README.md         # Main project documentation
```

### File Breakdown:
- [config.py](file:///D:/Claude%20Code%20Projects/storyGPT/config.py): Configuration class defining hyperparameters for model architecture and training schedules.
- [prepare_data.py](file:///D:/Claude%20Code%20Projects/storyGPT/prepare_data.py): Downloads the TinyStories dataset, tokenizes it using the `tiktoken` GPT-2 encoder, and saves memory-mapped binary files.
- [model.py](file:///D:/Claude%20Code%20Projects/storyGPT/model.py): Implements the `GPT` model architecture (Decoder-only Transformer with optional Flash Attention and tied embeddings).
- [train.py](file:///D:/Claude%20Code%20Projects/storyGPT/train.py): Standard pretraining script featuring cosine decay scheduler, validation loops, checkpointing, and automatic loss plotting at the end of training.
- [generate.py](file:///D:/Claude%20Code%20Projects/storyGPT/generate.py): Loads trained model checkpoints and generates text conditioned on custom prompts.
- [upload_to_hf.py](file:///D:/Claude%20Code%20Projects/storyGPT/upload_to_hf.py): Script to upload model weights, architecture code, and an auto-generated model card to the Hugging Face Hub.
- [requirements.txt](file:///D:/Claude%20Code%20Projects/storyGPT/requirements.txt): List of dependency libraries required for data processing, training, and hub upload.

---

## 🚀 Execution Workflow

Follow these steps to run data tokenization, pretraining, and inference:

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Preprocess and Tokenize Data
Run the dataset builder script to fetch and prepare the dataset. This generates `train.bin` and `validation.bin` in the current directory:
```bash
python prepare_data.py --num_proc 8
```

### 3. Launch Pretraining
Run the training script. It automatically uses CUDA (with `bfloat16` mixed precision and Flash Attention if supported):
```bash
python train.py
```
Upon completion, the script automatically saves `loss_plot.png` in the directory.

### 4. Run Inference (Generate Stories)
Load the best saved checkpoint (`checkpoints/storyGPT_best.pt`) and generate short stories from a custom prompt:
```bash
python generate.py --checkpoint checkpoints/storyGPT_best.pt --prompt "Once upon a time, there was a little boy named Timmy who found a magic key."
```

Optional arguments:
- `--temperature`: Control creativity (e.g., `0.7` for focused stories, `1.0` for creative).
- `--top_k`: Limits sampling vocabulary (default `100`).
- `--max_new_tokens`: Number of tokens to generate.

### 5. Upload to Hugging Face Hub
To publish your best model weights and code files to the Hugging Face Hub, run the upload script. Provide your Hugging Face write token using `--token` or the `HF_TOKEN` environment variable:

```bash
python upload_to_hf.py --repo_id "your-username/storyGPT" --token "your_hf_write_token"
```

This will automatically create the repository if it doesn't exist, upload the model architecture code (`model.py`, `config.py`), save the best checkpoint, and generate a formatted model card on the hub.

### 6. Programmatic Download & Inference
Anyone can load and run your model programmatically anywhere without manually cloning the repository:

```python
import os
import sys
import torch
import tiktoken
from huggingface_hub import hf_hub_download

# Define repository and destination
repo_id = "justjuu/story-gpt"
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
