import os
import torch
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 50257     # GPT-2 tokenizer vocabulary size
    context_length: int = 256   # Context length (matches seq_len in diffusion notebook)
    n_layer: int = 10           # Number of transformer layers
    n_head: int = 8             # Number of attention heads
    n_embd: int = 512           # Embedding dimension
    dropout: float = 0.1        # Dropout rate for regularization (prevents memorization)
    bias: bool = True           # Use bias in Linears and LayerNorms (like GPT-2)

@dataclass
class TrainingConfig:
    # Hyperparameters
    learning_rate: float = 3e-4  # Peak learning rate
    max_iters: int = 50000       # Total training steps (50,000 x 16,384 tokens = ~0.82B tokens seen)
    warmup_steps: int = 1000     # Linear warmup steps
    min_lr: float = 3e-5         # Minimum learning rate (cosine decay target, 10% of peak)
    eval_iters: int = 200        # How many iterations to average loss over in evaluation
    eval_interval: int = 500     # Evaluate validation loss every N steps
    log_interval: int = 10       # Print training loss every N steps
    
    batch_size: int = 64
    gradient_accumulation_steps: int = 4 # (batch_size * grad_accum * context_length) = 65,536 tokens per optimizer update
    
    # Optimizer settings
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0       # Clip gradients at this value, or 0.0 to disable
    
    # File Paths
    checkpoint_dir: str = "checkpoints"
    best_model_path: str = "checkpoints/storyGPT_best.pt"
    last_model_path: str = "checkpoints/storyGPT_last.pt"
    
    # System settings
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # A100 supports bfloat16 natively, otherwise fall back to float16 (or float32 on CPU)
    dtype: str = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"

    def __post_init__(self):
        os.makedirs(self.checkpoint_dir, exist_ok=True)

def get_configs():
    """Returns the optimized model and training configurations for storyGPT."""
    return GPTConfig(), TrainingConfig()
