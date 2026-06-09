# storyGPT: Pretraining a Small Language Model (SLM) from Scratch

This repository contains clean, modular, and optimized Python scripts to pretrain a Small Language Model (`storyGPT`) from scratch on the `roneneldan/TinyStories` dataset. 

It is designed as a simple, high-performance, and educational codebase for academic research, utilizing native PyTorch configurations optimized for training on a cloud GPU (e.g., NVIDIA A100). The model trains for ~7 epochs (~3.28 Billion tokens seen) to learn grammar, coherence, and storytelling structure while avoiding overfitting and memorization.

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
| **Batch Size per GPU** | 64 | Micro-batch size per optimization step |
| **Gradient Accumulation Steps** | 4 | Simulates larger batches without OOM errors |
| **Effective Batch Size** | 256 sequences | $256 \text{ sequences} \times 256 \text{ tokens} = 65,536 \text{ tokens/step}$ |
| **Total Training Steps** | 50,000 | Total optimization step iterations |
| **Total Tokens Processed** | **3.28 Billion** | ~7.1 full passes (epochs) over the dataset |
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
├── Agents.md         # Scaling and migration planning document
└── README.md         # Main project documentation
```

### File Breakdown:
- [config.py](file:///D:/Claude%20Code%20Projects/storyGPT/config.py): Configuration class defining hyperparameters for model architecture and training schedules.
- [prepare_data.py](file:///D:/Claude%20Code%20Projects/storyGPT/prepare_data.py): Downloads the TinyStories dataset, tokenizes it using the `tiktoken` GPT-2 encoder, and saves memory-mapped binary files.
- [model.py](file:///D:/Claude%20Code%20Projects/storyGPT/model.py): Implements the `GPT` model architecture (Decoder-only Transformer with optional Flash Attention and tied embeddings).
- [train.py](file:///D:/Claude%20Code%20Projects/storyGPT/train.py): Standard pretraining script featuring cosine decay scheduler, validation loops, checkpointing, and automatic loss plotting at the end of training.
- [generate.py](file:///D:/Claude%20Code%20Projects/storyGPT/generate.py): Loads trained model checkpoints and generates text conditioned on custom prompts.

---

## 🚀 Execution Workflow

Follow these steps to run data tokenization, pretraining, and inference:

### 1. Install Dependencies
```bash
pip install torch datasets tiktoken tqdm matplotlib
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
