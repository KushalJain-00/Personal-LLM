# Chapter 09 — Training

---

## 9.1 The Full Training Pipeline

```
Raw text corpus
      ↓
Tokenize (tiktoken)
      ↓
Shard into train/val splits
      ↓
DataLoader (random batch sampling)
      ↓
Training loop:
  ① Sample batch
  ② Forward pass → logits + loss
  ③ zero_grad
  ④ loss.backward()
  ⑤ Gradient clipping
  ⑥ optimizer.step()
  ⑦ lr_scheduler.step()
      ↓
Periodic evaluation on val set
      ↓
Checkpoint saving
```

---

## 9.2 Learning Rate Scheduling

Constant LR is suboptimal. Standard practice:

1. **Warmup** — linearly ramp LR from 0 to max over first N steps
2. **Cosine decay** — smoothly decay from max to min over training

$$\eta(t) = \begin{cases}
\eta_{\max} \cdot \frac{t}{T_{\text{warm}}} & t < T_{\text{warm}} \\
\eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\frac{(t - T_{\text{warm}})\pi}{T - T_{\text{warm}}}\right) & t \geq T_{\text{warm}}
\end{cases}$$

**Why warmup?** Early training has large, chaotic gradients. Starting with high LR causes divergence. Warmup lets weights settle before aggressive updates.

**Why cosine decay?** Smooth reduction in LR near the end of training allows fine-grained convergence. Sharp cutoff can leave the model at a non-optimal point.

---

## 9.3 Gradient Clipping

Exploding gradients can destroy training. Clip global gradient norm to a maximum value:

$$\text{if } \|\nabla\|_2 > \text{clip\_val}: \quad \nabla \leftarrow \nabla \cdot \frac{\text{clip\_val}}{\|\nabla\|_2}$$

In PyTorch: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`

Standard clip value: 1.0. If you see loss spikes during training, check if gradient norms are large.

---

## 9.4 Gradient Accumulation

If you can't fit a large batch in memory, accumulate gradients over multiple smaller batches:

```python
accum_steps = 8  # effective_batch = batch_size * accum_steps

optimizer.zero_grad()
for micro_step in range(accum_steps):
    x, y = get_batch(...)
    logits, loss = model(x, y)
    loss = loss / accum_steps   # normalize
    loss.backward()             # gradients accumulate

torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

This is mathematically equivalent to a larger batch but uses less memory.

---

## 9.5 Code: Complete Training Script

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import numpy as np
import os
import math
import time

# ------------------------------------------------------------------ #
# Config
# ------------------------------------------------------------------ #

class TrainConfig:
    # Model
    block_size    = 256
    vocab_size    = 50257
    n_layer       = 6
    n_head        = 6
    n_embd        = 384
    dropout       = 0.1
    bias          = False

    # Training
    batch_size        = 16
    grad_accum_steps  = 4        # effective batch = 64
    max_iters         = 5000
    warmup_iters      = 100
    
    # Optimizer
    learning_rate = 3e-4
    min_lr        = 3e-5         # cosine decay floor
    weight_decay  = 0.1
    beta1         = 0.9
    beta2         = 0.95
    grad_clip     = 1.0
    
    # Eval
    eval_interval = 250
    eval_iters    = 100
    
    # Saving
    out_dir       = "checkpoints"
    
    # Device
    device        = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype         = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float32'

cfg = TrainConfig()


# ------------------------------------------------------------------ #
# Learning rate scheduler
# ------------------------------------------------------------------ #

def get_lr(it: int, cfg: TrainConfig) -> float:
    # 1. Linear warmup
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    
    # 2. After max_iters → min LR
    if it > cfg.max_iters:
        return cfg.min_lr
    
    # 3. Cosine decay
    decay_ratio = (it - cfg.warmup_iters) / (cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


# ------------------------------------------------------------------ #
# Data loading
# ------------------------------------------------------------------ #

def prepare_data(text_path: str, enc) -> tuple:
    """Tokenize text file and split train/val."""
    with open(text_path, 'r') as f:
        text = f.read()
    
    tokens = enc.encode(text)
    data = np.array(tokens, dtype=np.uint16)
    
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    return train_data, val_data


def get_batch(data: np.ndarray, cfg: TrainConfig) -> tuple:
    ix = np.random.randint(0, len(data) - cfg.block_size, size=(cfg.batch_size,))
    x = np.stack([data[i:i+cfg.block_size] for i in ix])
    y = np.stack([data[i+1:i+cfg.block_size+1] for i in ix])
    
    x = torch.tensor(x, dtype=torch.long, device=cfg.device)
    y = torch.tensor(y, dtype=torch.long, device=cfg.device)
    return x, y


# ------------------------------------------------------------------ #
# Evaluation
# ------------------------------------------------------------------ #

@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg: TrainConfig) -> dict:
    model.eval()
    out = {}
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg)
            with torch.autocast(device_type='cuda' if 'cuda' in cfg.device else 'cpu',
                                dtype=torch.bfloat16 if cfg.dtype == 'bfloat16' else torch.float32):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# ------------------------------------------------------------------ #
# Training loop
# ------------------------------------------------------------------ #

def train(text_path: str):
    os.makedirs(cfg.out_dir, exist_ok=True)
    
    enc = tiktoken.get_encoding("gpt2")
    train_data, val_data = prepare_data(text_path, enc)
    print(f"Train: {len(train_data):,} tokens | Val: {len(val_data):,} tokens")
    
    # Model
    from chapter_08 import GPT, GPTConfig  # import from chapter 8
    model_cfg = GPTConfig(
        block_size=cfg.block_size,
        vocab_size=cfg.vocab_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
        bias=cfg.bias,
    )
    model = GPT(model_cfg).to(cfg.device)
    
    # torch.compile speeds up training ~20-30% on PyTorch 2.x
    if hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)
    
    # Optimizer
    optimizer = model.configure_optimizers(
        weight_decay=cfg.weight_decay,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        device=cfg.device,
    )
    
    # Mixed precision scaler (for float16; not needed for bfloat16)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.dtype == 'float16'))
    
    # Autocast context
    ctx = torch.autocast(
        device_type='cuda' if 'cuda' in cfg.device else 'cpu',
        dtype=torch.bfloat16 if cfg.dtype == 'bfloat16' else torch.float32,
    )
    
    best_val_loss = float('inf')
    train_losses = []
    
    print(f"\nStarting training on {cfg.device}")
    print(f"Parameters: {model.get_num_params()/1e6:.1f}M")
    print("-" * 60)
    
    t0 = time.time()
    
    for iteration in range(cfg.max_iters + 1):
        
        # Set LR
        lr = get_lr(iteration, cfg)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Evaluate
        if iteration % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg)
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            
            print(f"iter {iteration:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | "
                  f"lr {lr:.2e} | {dt*1000/cfg.eval_interval:.1f}ms/iter")
            
            # Save best checkpoint
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'config': model_cfg,
                    'iter': iteration,
                    'val_loss': best_val_loss,
                }
                torch.save(checkpoint, os.path.join(cfg.out_dir, 'best_model.pt'))
                print(f"  → Saved checkpoint (val_loss={best_val_loss:.4f})")
        
        if iteration == cfg.max_iters:
            break
        
        # Gradient accumulation loop
        optimizer.zero_grad(set_to_none=True)
        
        for micro_step in range(cfg.grad_accum_steps):
            x, y = get_batch(train_data, cfg)
            
            with ctx:
                _, loss = model(x, y)
                loss = loss / cfg.grad_accum_steps
            
            scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        
        scaler.step(optimizer)
        scaler.update()
        
        train_losses.append(loss.item() * cfg.grad_accum_steps)
    
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    return model, enc


# ------------------------------------------------------------------ #
# Run
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import urllib.request
    
    # Download Shakespeare dataset
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    if not os.path.exists("shakespeare.txt"):
        print("Downloading Shakespeare...")
        urllib.request.urlretrieve(url, "shakespeare.txt")
    
    model, enc = train("shakespeare.txt")
```

---

## 9.6 Monitoring Training: What to Watch

```python
import matplotlib.pyplot as plt

def plot_training(train_losses, val_losses, val_steps, lr_history):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Loss curves
    axes[0].plot(train_losses, alpha=0.4, label='train (per step)')
    axes[0].plot(val_steps, val_losses, 'r-o', label='val', linewidth=2)
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    
    # Smoothed train loss
    window = 50
    smoothed = np.convolve(train_losses, np.ones(window)/window, mode='valid')
    axes[1].plot(smoothed)
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Loss')
    axes[1].set_title(f'Train Loss (smoothed, window={window})')
    
    # Learning rate
    axes[2].plot(lr_history)
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('LR Schedule (warmup + cosine decay)')
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.show()
```

### Healthy Training Signs
- Train and val loss both decrease together initially
- Val loss levels off before train loss → slight overfitting is OK
- No sudden spikes (indicates exploding gradients)
- Gradient norm stays below clip value most of the time

### Warning Signs
- Val loss increases while train loss decreases → overfitting (increase dropout, get more data)
- Loss is NaN → LR too high, reduce by 10x
- Loss stuck immediately → LR too low or bad initialization
- Loss spikes then recovers → LR slightly too high

---

## 9.7 Tokens Per Second Benchmark

```python
def benchmark_throughput(model, cfg, n_iters=20):
    """Measure training tokens per second."""
    x = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), device=cfg.device)
    y = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.block_size), device=cfg.device)
    
    # Warmup
    for _ in range(3):
        _, loss = model(x, y)
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    t0 = time.time()
    for _ in range(n_iters):
        _, loss = model(x, y)
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    dt = time.time() - t0
    tokens_per_sec = n_iters * cfg.batch_size * cfg.block_size / dt
    
    print(f"Throughput: {tokens_per_sec:,.0f} tokens/sec")
    print(f"Per step:   {tokens_per_sec * (dt/n_iters):,.0f} tokens/step")
```

---

## Summary

| Concept | Key Idea |
|---------|----------|
| LR warmup | Ramp from 0 → max over first 100–1000 steps |
| Cosine decay | Smooth LR reduction to 10% of max |
| Gradient clipping | Cap gradient norm at 1.0 — prevents explosions |
| Gradient accumulation | Simulate large batch with small memory |
| Mixed precision | bfloat16 on A100, float16 + scaler on older GPUs |
| torch.compile | ~20–30% free speedup on PyTorch 2.x |
| Checkpointing | Save best val loss model during training |

---

**Next:** [Chapter 10 — Inference & Sampling](./10_inference_sampling.md)
