# Chapter 12 — Fine-Tuning with LoRA

---

## 12.1 Why LoRA?

Full fine-tuning a 1B+ model requires:
- Storing all gradients: same memory as model
- Optimizer states (AdamW): 2× more (m + v per parameter)
- For 1B model: ~12GB just for optimizer states

**LoRA (Low-Rank Adaptation, Hu et al. 2021):** Instead of updating all weights, inject small trainable rank-decomposition matrices into each layer. Only these are updated — 99%+ of the model stays frozen.

---

## 12.2 Math: Low-Rank Decomposition

A weight matrix $W \in \mathbb{R}^{m \times n}$ has rank up to $\min(m, n)$.

**Key insight:** The fine-tuning update $\Delta W$ tends to be low-rank in practice. Instead of learning $\Delta W$ directly ($m \times n$ parameters), we decompose it:

$$\Delta W = B A$$

Where:
- $A \in \mathbb{R}^{r \times n}$ — initialized with random Gaussian
- $B \in \mathbb{R}^{m \times r}$ — initialized with zeros
- $r \ll \min(m, n)$ — the rank

Modified forward pass:

$$h = W x + \Delta W x = W x + B A x$$

$W$ is frozen. Only $A$ and $B$ are trained.

**Parameter count comparison:**

| Method | Parameters (1B model) |
|--------|----------------------|
| Full fine-tune | ~1B |
| LoRA rank 8 | ~2–4M |
| LoRA rank 64 | ~16–32M |

At rank 8, LoRA is **250x more parameter-efficient** than full fine-tuning.

### Why Zeros for B?

At initialization, $B = 0 \Rightarrow \Delta W = BA = 0 \Rightarrow h = Wx$.

The fine-tuned model starts as identical to the pretrained model. This ensures training starts from a stable point.

### LoRA Scaling Factor

In practice, a scaling factor $\alpha$ is applied:

$$\Delta W = \frac{\alpha}{r} B A$$

$\alpha$ is typically set to $r$ (cancels out) or to a fixed value like 16 or 32. Higher $\alpha$ = larger LoRA contribution relative to frozen weights.

---

## 12.3 Which Layers to Apply LoRA To?

Empirically, applying LoRA to the attention Q and V projections is most effective:

```
Attention block:
  W_q ← W_q + B_q A_q   (LoRA applied ✓)
  W_k ← W_k             (frozen)
  W_v ← W_v + B_v A_v   (LoRA applied ✓)
  W_o ← W_o             (frozen)

Optional (improves quality, more params):
  W_k ← W_k + B_k A_k
  W_o ← W_o + B_o A_o
  FFN W1, W2
```

---

## 12.4 Code: LoRA Implementation from Scratch

```python
import torch
import torch.nn as nn
import math
from typing import Optional


class LoRALinear(nn.Module):
    """Linear layer with LoRA adaptation."""
    
    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        in_features = base_layer.in_features
        out_features = base_layer.out_features
        
        # LoRA matrices
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Initialize A with Kaiming uniform (standard for linear layers)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        
        # Freeze base layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base computation (frozen)
        base_out = self.base_layer(x)
        
        # LoRA computation (trainable)
        # x: (..., in_features)
        # lora_A: (rank, in_features) → x @ lora_A.T: (..., rank)
        # lora_B: (out_features, rank) → * lora_B.T: (..., out_features)
        lora_out = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        
        return base_out + lora_out * self.scaling
    
    def merge_weights(self) -> nn.Linear:
        """Merge LoRA weights into base for deployment (no inference overhead)."""
        merged = nn.Linear(
            self.base_layer.in_features,
            self.base_layer.out_features,
            bias=self.base_layer.bias is not None,
        )
        
        # W_merged = W_base + scaling * B @ A
        delta = self.scaling * (self.lora_B @ self.lora_A)
        merged.weight.data = self.base_layer.weight.data + delta
        
        if self.base_layer.bias is not None:
            merged.bias.data = self.base_layer.bias.data.clone()
        
        return merged


def apply_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0,
               target_modules: list = None, dropout: float = 0.05) -> nn.Module:
    """Replace target linear layers with LoRA versions."""
    
    if target_modules is None:
        target_modules = ['c_attn', 'c_proj']  # Q,K,V and output proj in our GPT
    
    replaced = 0
    for name, module in model.named_modules():
        for target in target_modules:
            if name.endswith(target) and isinstance(module, nn.Linear):
                # Get parent module and attribute name
                parent_name = '.'.join(name.split('.')[:-1])
                attr_name = name.split('.')[-1]
                
                parent = model
                for part in parent_name.split('.'):
                    if part:
                        parent = getattr(parent, part)
                
                # Replace with LoRA version
                lora_layer = LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, attr_name, lora_layer)
                replaced += 1
    
    print(f"Applied LoRA to {replaced} layers")
    return model


def get_lora_params(model: nn.Module) -> list:
    """Get only the trainable LoRA parameters."""
    return [p for n, p in model.named_parameters() if 'lora_' in n and p.requires_grad]


def count_parameters(model: nn.Module) -> dict:
    """Count total vs trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable,
        'trainable_pct': 100 * trainable / total,
    }


def merge_lora_weights(model: nn.Module) -> nn.Module:
    """Merge all LoRA weights into base layers for deployment."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name = '.'.join(name.split('.')[:-1])
            attr_name = name.split('.')[-1]
            
            parent = model
            for part in parent_name.split('.'):
                if part:
                    parent = getattr(parent, part)
            
            merged = module.merge_weights()
            setattr(parent, attr_name, merged)
    
    return model
```

---

## 12.5 Fine-Tuning Training Script

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import json
from torch.utils.data import Dataset, DataLoader

# ------------------------------------------------------------------ #
# Instruction Dataset
# ------------------------------------------------------------------ #

class InstructionDataset(Dataset):
    """Dataset for instruction fine-tuning (Alpaca format)."""
    
    PROMPT_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""
    
    def __init__(self, data_path: str, enc, max_length: int = 512):
        with open(data_path) as f:
            self.data = json.load(f)
        
        self.enc = enc
        self.max_length = max_length
        self.eos_token = enc.encode("<|endoftext|>")[0]
        
        # Pre-tokenize
        self.examples = []
        for item in self.data:
            text = self.PROMPT_TEMPLATE.format(
                instruction=item.get('instruction', ''),
                input=item.get('input', ''),
                output=item.get('output', ''),
            ) + "<|endoftext|>"
            
            tokens = enc.encode(text)[:max_length]
            
            if len(tokens) > 10:
                self.examples.append(tokens)
        
        print(f"Loaded {len(self.examples)} examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        tokens = self.examples[idx]
        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)
        return x, y


def collate_fn(batch, pad_id: int = 0):
    """Pad sequences to same length in batch."""
    xs, ys = zip(*batch)
    max_len = max(len(x) for x in xs)
    
    x_padded = torch.zeros(len(xs), max_len, dtype=torch.long)
    y_padded = torch.full((len(ys), max_len), fill_value=-1, dtype=torch.long)  # -1 = ignore
    
    for i, (x, y) in enumerate(zip(xs, ys)):
        x_padded[i, :len(x)] = x
        y_padded[i, :len(y)] = y
    
    return x_padded, y_padded


# ------------------------------------------------------------------ #
# Fine-tuning loop
# ------------------------------------------------------------------ #

def finetune(
    model_checkpoint: str,
    data_path: str,
    output_dir: str = "finetuned",
    rank: int = 8,
    alpha: float = 16.0,
    lr: float = 2e-4,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_length: int = 512,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    enc = tiktoken.get_encoding("gpt2")
    
    # Load pretrained model
    checkpoint = torch.load(model_checkpoint, map_location=device)
    from chapter_08 import GPT
    model = GPT(checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model'])
    
    print(f"Loaded model: {model.get_num_params()/1e6:.1f}M params")
    
    # Apply LoRA
    model = apply_lora(model, rank=rank, alpha=alpha, target_modules=['c_attn'])
    
    stats = count_parameters(model)
    print(f"Trainable:  {stats['trainable']:,} ({stats['trainable_pct']:.2f}%)")
    print(f"Frozen:     {stats['frozen']:,}")
    
    # Data
    dataset = InstructionDataset(data_path, enc, max_length)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id=0),
        num_workers=2,
    )
    
    # Optimizer — only train LoRA params
    lora_params = get_lora_params(model)
    optimizer = torch.optim.AdamW(lora_params, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    
    total_steps = len(loader) * epochs // grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr/10)
    
    model.train()
    global_step = 0
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            
            with torch.autocast(device_type='cuda' if 'cuda' in device else 'cpu',
                                dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / grad_accum
            
            loss.backward()
            epoch_loss += loss.item() * grad_accum
            
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                
                if global_step % 50 == 0:
                    print(f"Epoch {epoch+1} | Step {global_step} | Loss {loss.item()*grad_accum:.4f} | "
                          f"LR {scheduler.get_last_lr()[0]:.2e}")
        
        avg_loss = epoch_loss / len(loader)
        print(f"\nEpoch {epoch+1} complete | Avg Loss: {avg_loss:.4f}")
        
        # Save LoRA weights only (much smaller than full model)
        lora_state = {k: v for k, v in model.state_dict().items() if 'lora_' in k}
        torch.save({
            'lora_state': lora_state,
            'config': checkpoint['config'],
            'rank': rank,
            'alpha': alpha,
            'epoch': epoch + 1,
            'loss': avg_loss,
        }, os.path.join(output_dir, f'lora_epoch{epoch+1}.pt'))
    
    print(f"\nFine-tuning complete. LoRA weights saved to {output_dir}/")
    
    # Optional: merge for deployment
    model = merge_lora_weights(model)
    torch.save({
        'model': model.state_dict(),
        'config': checkpoint['config'],
    }, os.path.join(output_dir, 'merged_model.pt'))
    print("Merged model saved.")
    
    return model
```

---

## 12.6 LoRA Rank Selection Guide

| Rank | Params (1B model) | Use Case |
|------|------------------|---------|
| 4 | ~1M | Style transfer, small domain shift |
| 8 | ~2M | General instruction following |
| 16 | ~4M | Complex domain adaptation |
| 32 | ~8M | Strong task specialization |
| 64 | ~16M | Approaches full fine-tune quality |

**Rule of thumb:** Start with rank 8. If val loss is not decreasing enough, try rank 16. More than 64 rarely helps — at that point, full fine-tuning is often better.

---

## 12.7 QLoRA: 4-bit Quantization + LoRA

QLoRA (Dettmers et al. 2023) combines:
1. **NF4 quantization** — quantize base model weights to 4-bit
2. **Double quantization** — quantize the quantization constants too
3. **Paged optimizers** — handle memory spikes

Result: Fine-tune 7B model on a single 24GB GPU (or with Colab T4).

For your use case (1.5B → Pi):

```python
# Using unsloth (easiest QLoRA setup)
# pip install unsloth

from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-Coder-1.5B-Instruct",
    max_seq_length=2048,
    dtype=None,              # Auto-detect
    load_in_4bit=True,       # QLoRA
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,                    # LoRA rank
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)
```

Training speed: ~2–3x faster than standard transformers, fits in Colab free tier (T4 16GB).

---

## 12.8 After Fine-Tuning: Export Pipeline

```bash
# 1. Merge LoRA weights
python merge_lora.py --base Qwen2.5-Coder-1.5B --lora ./finetuned/lora_best.pt --out ./merged/

# 2. Convert to GGUF
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && make

python convert_hf_to_gguf.py ../merged/ --outtype f16 --outfile model_f16.gguf

# 3. Quantize for Pi 5
./llama-quantize model_f16.gguf model_q4km.gguf Q4_K_M

# 4. Test on local machine
./llama-cli -m model_q4km.gguf -p "def fibonacci(n):" -n 100

# 5. Copy to Pi and serve
scp model_q4km.gguf pi@raspberrypi.local:~/models/
ssh pi@raspberrypi.local "./llama-server -m models/model_q4km.gguf --port 8080"
```

---

## 12.9 Complete LoRA Mental Model

```
Pretrained W (frozen):
┌──────────────────────┐
│  W (m × n)           │  ← 1B+ params, never updated
└──────────────────────┘
          +
LoRA delta ΔW = B @ A:
┌──────┐  ┌──────────────┐
│ B    │  │ A            │
│(m×r) │×│ (r×n)        │  ← only ~0.1% of params, all trainable
└──────┘  └──────────────┘

r=8: ΔW has at most rank 8
     captures "direction of change" not full weight update

At inference: W_effective = W + (α/r) * B @ A
              (or merge beforehand — zero overhead)
```

---

## Summary

| Concept | Key Idea |
|---------|----------|
| LoRA | $\Delta W = BA$, low-rank update to frozen weights |
| Rank $r$ | Controls capacity — 8–16 is typical |
| $\alpha$ | Scaling factor, usually = rank |
| Target modules | Apply to Q, V projections minimum |
| Weight merging | Merge before deployment — no inference overhead |
| QLoRA | 4-bit base + LoRA adapters — fits on consumer GPU |
| Param efficiency | 0.1–1% of parameters, 80–95% of full fine-tune quality |

---

## What's Next

You now have the complete foundation:

1. **Pretrain** a small GPT from scratch — understand every line
2. **Scale up** using an open base model (Qwen2.5-Coder-1.5B)
3. **Fine-tune** with QLoRA on your domain data
4. **Export** to GGUF → quantize → deploy on Pi

**Further topics to explore:**
- RLHF / PPO / DPO — alignment training
- RoPE positional embeddings — used in modern models
- Grouped Query Attention (GQA) — LLaMA-2 efficiency trick
- Mixture of Experts (MoE) — Mixtral, GPT-4 architecture
- Speculative decoding — 2–3x inference speedup
- RAG — retrieval-augmented generation for your projects

---

*End of Curriculum*
