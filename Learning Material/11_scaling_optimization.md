# Chapter 11 — Scaling & Optimization

---

## 11.1 Why Scaling Matters

Kaplan et al. (2020) — "Scaling Laws for Neural Language Models" — showed:

$$\mathcal{L}(N, D, C) \propto N^{-0.076} \cdot D^{-0.095} \cdot C^{-0.050}$$

Where $N$ = parameters, $D$ = dataset tokens, $C$ = compute. Loss improves **predictably** as you scale any of these axes.

**Key insight (Chinchilla, Hoffmann et al. 2022):** For optimal compute efficiency:

$$D_{\text{optimal}} \approx 20 \times N$$

A 1B parameter model should train on ~20B tokens. Most original models were undertrained — too many parameters for too few tokens.

---

## 11.2 Mixed Precision Training

Full float32 weights use 4 bytes per parameter. bfloat16 uses 2 bytes — half the memory, near-identical results for LLMs.

| Format | Bits | Range | Precision | LLM Use |
|--------|------|-------|-----------|---------|
| float32 | 32 | ±3.4e38 | 7 decimal digits | Optimizer states |
| float16 | 16 | ±65504 | 3 decimal digits | Activations (A100) |
| bfloat16 | 16 | ±3.4e38 | 2 decimal digits | Weights + activations (preferred) |

bfloat16 has the same exponent range as float32 (avoids overflow) but fewer mantissa bits. For language model weights, this 2-bit mantissa precision loss is negligible.

**AMP (Automatic Mixed Precision) strategy:**
- Weights stored in float32
- Forward/backward in bfloat16
- Optimizer states in float32
- Net: ~2x memory savings with ~0 quality loss

```python
# PyTorch AMP — three lines to enable
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()  # only needed for float16, not bfloat16

with autocast(dtype=torch.bfloat16):
    logits, loss = model(x, y)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## 11.3 Gradient Checkpointing

Normal backward pass stores all intermediate activations — $O(N \cdot T \cdot C)$ memory.

Gradient checkpointing recomputes activations during backward instead of storing them:
- Memory: $O(\sqrt{N \cdot T})$ — dramatic reduction
- Speed: ~30% slower (recomputation cost)

Worthwhile when GPU OOM is the bottleneck:

```python
from torch.utils.checkpoint import checkpoint

class Block(nn.Module):
    def forward_impl(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
    
    def forward(self, x):
        # Use gradient checkpointing during training
        if self.training:
            return checkpoint(self.forward_impl, x, use_reentrant=False)
        return self.forward_impl(x)
```

---

## 11.4 torch.compile

PyTorch 2.0+ can compile your model to optimized kernels:

```python
model = GPT(config)
model = torch.compile(model)  # ~20-40% faster, ~30s compilation overhead
```

Under the hood:
- Fuses element-wise ops (no intermediate tensors)
- Generates optimized CUDA/CPU kernels via TorchInductor
- Eliminates Python interpreter overhead in the forward pass

Works well for transformer training. Not recommended for models with dynamic shapes.

---

## 11.5 Flash Attention

Standard attention: $O(T^2)$ memory — stores full $T \times T$ attention matrix.

Flash Attention (Dao et al. 2022): Fused CUDA kernel that tiles the computation to never materialize the full attention matrix:
- $O(T)$ memory
- Same mathematical result
- 2–4x faster on A100

Already used in our code via `F.scaled_dot_product_attention(is_causal=True)` — PyTorch automatically uses Flash Attention when available.

---

## 11.6 Batch Size Tuning

Larger batches → more stable gradients → can use higher LR → faster convergence per step. But too large → worse generalization.

**Linear scaling rule (approximate):** If you multiply batch size by $k$, multiply LR by $k$.

```python
# Profile optimal batch size for your GPU
def find_max_batch_size(model, block_size, device):
    for batch_size in [4, 8, 16, 32, 64, 128]:
        try:
            x = torch.randint(0, 50257, (batch_size, block_size), device=device)
            y = torch.randint(0, 50257, (batch_size, block_size), device=device)
            _, loss = model(x, y)
            loss.backward()
            print(f"batch_size={batch_size:4d} ✓ | "
                  f"GPU mem: {torch.cuda.memory_allocated()/1e9:.2f}GB")
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"batch_size={batch_size:4d} ✗ OOM")
                return batch_size // 2
        finally:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
```

---

## 11.7 Data Pipeline Optimization

The GPU should never wait for data. Profile and optimize:

```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class TokenDataset(Dataset):
    def __init__(self, data: np.ndarray, block_size: int):
        self.data = data
        self.block_size = block_size
    
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
        y = torch.from_numpy(self.data[idx+1:idx+self.block_size+1].astype(np.int64))
        return x, y

# Use multiple workers + pin_memory for GPU training
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,          # parallel data loading
    pin_memory=True,        # faster CPU→GPU transfer
    prefetch_factor=2,      # prefetch 2 batches per worker
    persistent_workers=True # keep workers alive between epochs
)
```

---

## 11.8 Model Architecture Scaling Recommendations

For your 1–3B target model, reference configs:

```python
# ~1B parameters
config_1b = GPTConfig(
    block_size = 2048,
    vocab_size = 32000,    # LLaMA-style tokenizer
    n_layer    = 32,
    n_head     = 32,
    n_embd     = 2048,
    dropout    = 0.0,      # no dropout at scale (data is the regularizer)
)
# Params: ~1.1B

# ~3B parameters  
config_3b = GPTConfig(
    block_size = 2048,
    vocab_size = 32000,
    n_layer    = 32,
    n_head     = 32,
    n_embd     = 3200,
    dropout    = 0.0,
)
# Params: ~3.1B

# Training budget for 1B (Chinchilla-optimal):
# Tokens: ~20B
# A100 hours: ~200 hrs (single A100)
# Rough cost: ~$200-400 on cloud
```

---

## 11.9 Quantization for Pi Deployment

After training, quantize to run efficiently on CPU/Pi:

```bash
# Convert to GGUF format for llama.cpp
pip install llama-cpp-python

# Using llama.cpp tools:
# 1. Export model to GGUF
python convert.py --outtype f16 ./checkpoint/ --outfile model.gguf

# 2. Quantize to Q4_K_M (best quality/size tradeoff for small models)
./quantize model.gguf model_q4km.gguf Q4_K_M

# 3. Run on Pi
./main -m model_q4km.gguf -p "def fibonacci" -n 200
```

**Quantization formats:**
| Format | Size (1B model) | Quality | Pi 5 Speed |
|--------|----------------|---------|------------|
| f32 | 4GB | Reference | 0.2 tok/s |
| f16 | 2GB | ≈ f32 | 0.4 tok/s |
| Q8_0 | 1GB | ~f16 | 0.8 tok/s |
| Q4_K_M | 700MB | Good | 2–3 tok/s |
| Q2_K | 400MB | Degraded | 4–5 tok/s |

**Q4_K_M is the sweet spot** — minimal quality loss, maximum speed on Pi.

---

## 11.10 Profiling Bottlenecks

```python
# PyTorch profiler
from torch.profiler import profile, record_function, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with record_function("model_forward"):
        _, loss = model(x, y)
    with record_function("backward"):
        loss.backward()

print(prof.key_averages().table(
    sort_by="cuda_time_total",
    row_limit=15
))

# Export for Chrome trace viewer
prof.export_chrome_trace("trace.json")
# Open chrome://tracing and load the file
```

---

## Summary

| Technique | Memory Saving | Speed Gain | When |
|-----------|--------------|------------|------|
| bfloat16 | 2x | 1.5–2x | Always on modern GPU |
| Flash Attention | 10–100x (attn) | 2–4x | Always (use SDPA) |
| Gradient checkpointing | 4–8x | -1.3x | When OOM |
| torch.compile | — | 1.2–1.4x | PyTorch 2.x |
| Gradient accumulation | linear | neutral | Small GPU |
| Q4 quantization | 8x vs f32 | 5–10x on CPU | Pi deployment |

---

**Next:** [Chapter 12 — Fine-Tuning with LoRA](./12_finetuning_lora.md)
