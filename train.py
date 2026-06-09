import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from contextlib import nullcontext
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR

from config import get_configs, GPTConfig
from model import GPT

# 1. Load configuration parameters
model_cfg, train_cfg = get_configs()

learning_rate = train_cfg.learning_rate
max_iters = train_cfg.max_iters
warmup_steps = train_cfg.warmup_steps
min_lr = train_cfg.min_lr
eval_iters = train_cfg.eval_iters
eval_interval = train_cfg.eval_interval
batch_size = train_cfg.batch_size
context_length = model_cfg.context_length
gradient_accumulation_steps = train_cfg.gradient_accumulation_steps

device = train_cfg.device
device_type = 'cuda' if 'cuda' in device else 'cpu'

# Configure mixed precision context
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[train_cfg.dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

# 2. Load the tokenized datasets
print("Loading train.bin and validation.bin datasets...")
train_data = np.memmap('train.bin', dtype=np.uint16, mode='r')
val_data = np.memmap('validation.bin', dtype=np.uint16, mode='r')

# Helper function to get random batches
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - context_length, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+context_length]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+context_length]).astype(np.int64)) for i in ix])
    
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# Helper function to estimate evaluation loss
def estimate_loss(model):
    out = {}
    model.eval()
    with torch.inference_mode():
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                with ctx:
                    _, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
    model.train()
    return out

# 3. Define the GPT Model
print("Initializing model...")
config = GPTConfig(
    vocab_size=model_cfg.vocab_size,
    context_length=model_cfg.context_length,
    n_layer=model_cfg.n_layer,
    n_head=model_cfg.n_head,
    n_embd=model_cfg.n_embd,
    dropout=model_cfg.dropout,
    bias=model_cfg.bias
)
model = GPT(config)
model = model.to(device)

# 4. Define Optimizer and Learning Rate Scheduler
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(train_cfg.beta1, train_cfg.beta2), weight_decay=train_cfg.weight_decay, eps=1e-9)

scheduler_warmup = LinearLR(optimizer, start_factor=0.001, total_iters=warmup_steps)
scheduler_decay = CosineAnnealingLR(optimizer, T_max=max_iters - warmup_steps, eta_min=min_lr)
scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_decay], milestones=[warmup_steps])

scaler = torch.cuda.amp.GradScaler(enabled=(train_cfg.dtype == 'float16'))

# 5. Training Loop
best_val_loss = float('inf')
best_model_path = train_cfg.best_model_path
train_loss_list, validation_loss_list = [], []

print(f"Starting training on {device}...")
print(f"Total steps: {max_iters:,} | Batch size: {batch_size} | Gradient accumulation: {gradient_accumulation_steps}")

for epoch in tqdm(range(max_iters)):
    # Run evaluation periodically
    if epoch % eval_interval == 0 and epoch != 0:
        losses = estimate_loss(model)
        train_loss = losses['train'].item()
        val_loss = losses['val'].item()
        
        print(f"\nStep {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        print(f"Current learning rate: {optimizer.param_groups[0]['lr']:.2e}")
        
        train_loss_list.append(train_loss)
        validation_loss_list.append(val_loss)

        # Save best model checkpoints
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"Saving new best model state to {best_model_path}")
            torch.save({
                'model_state_dict': model.state_dict(),
                'gpt_config': config,
            }, best_model_path)

    # Get next training batch
    X, y = get_batch("train")

    with ctx:
        logits, loss = model(X, y)
        loss = loss / gradient_accumulation_steps
        scaler.scale(loss).backward()

    # Parameter update step
    if ((epoch + 1) % gradient_accumulation_steps == 0) or (epoch + 1 == max_iters):
        if train_cfg.grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        
    scheduler.step()

# Save final model state
print(f"\nTraining completed! Saving final checkpoint to checkpoints/storyGPT_final.pt")
torch.save({
    'model_state_dict': model.state_dict(),
    'gpt_config': config,
}, "checkpoints/storyGPT_final.pt")

# 6. Plot Loss Curves
if train_loss_list and validation_loss_list:
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_list, 'g-', label='train_loss')
    plt.plot(validation_loss_list, 'r-', label='validation_loss')
    plt.xlabel(f"Eval Steps (Every {eval_interval} steps)")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Save the plot image (safe for headless cloud servers)
    plt.savefig("loss_plot.png", dpi=300, bbox_inches='tight')
    print("Loss curve plot saved as loss_plot.png")
