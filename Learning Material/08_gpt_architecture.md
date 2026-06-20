# Chapter 08 — Full GPT Architecture

> We now assemble all components into a complete, trainable GPT-style model.

---

## 8.1 Architecture Overview

```
Input tokens (B, T)
       ↓
Token Embedding (V, C)  +  Positional Embedding (T_max, C)
       ↓
Input Dropout
       ↓
┌─────────────────────┐
│  Transformer Block  │  ×N
│  ┌─────────────┐    │
│  │  LayerNorm  │    │
│  │  MHA        │    │  +residual
│  └─────────────┘    │
│  ┌─────────────┐    │
│  │  LayerNorm  │    │
│  │  FFN        │    │  +residual
│  └─────────────┘    │
└─────────────────────┘
       ↓
Final LayerNorm (C,)
       ↓
LM Head: Linear (C → V)
       ↓
Logits (B, T, V)
       ↓
Cross-Entropy Loss
```

---

## 8.2 Weight Tying

The token embedding matrix $(V, C)$ and LM head $(C, V)$ are transposes of each other.  
GPT-2 **ties these weights** — they share the same parameters.

**Why:**
1. Saves $V \times C$ parameters (~39M for GPT-2 small)
2. Forces embedding and unembedding to use consistent representations
3. Empirically improves performance — the model can't learn conflicting notions of token similarity

**How:** After creating both, set `lm_head.weight = token_embedding.weight`

---

## 8.3 Parameter Count Formula

For a GPT with:
- Vocab size $V$
- Embedding dim $C$
- Number of layers $N$
- Context length $T_{\max}$

| Component | Parameters |
|-----------|-----------|
| Token embedding | $V \times C$ |
| Position embedding | $T_{\max} \times C$ |
| Each transformer block | $\approx 12C^2$ |
| N blocks | $12NC^2$ |
| Final LayerNorm | $2C$ |
| LM head | $C \times V$ (or 0 if tied) |
| **Total (tied)** | $\approx V \cdot C + T_{\max} \cdot C + 12NC^2$ |

**GPT-2 small verification:**
$$117M \approx 50257 \times 768 + 1024 \times 768 + 12 \times 12 \times 768^2$$
$$= 38.6M + 0.8M + 81.0M = 120.4M ✓$$

---

## 8.4 Code: Full GPT

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass
import math
import inspect

@dataclass
class GPTConfig:
    block_size: int = 1024      # max context length
    vocab_size: int = 50257     # GPT-2 BPE vocabulary
    n_layer: int = 12           # number of transformer blocks
    n_head: int = 12            # number of attention heads
    n_embd: int = 768           # embedding dimension
    dropout: float = 0.1
    bias: bool = False          # use bias in Linear and LayerNorm?


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        B, T, C = x.shape
        
        Q, K, V = self.c_attn(x).split(self.n_embd, dim=2)
        
        def split_heads(t):
            return t.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)
        
        # Flash Attention (PyTorch 2.0+)
        y = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True
        )
        
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp  = MLP(config)
    
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),       # token emb
            wpe = nn.Embedding(config.block_size, config.n_embd),       # position emb
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd, bias=config.bias),
        ))
        
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Weight tying: token embedding = LM head (transposed)
        self.transformer.wte.weight = self.lm_head.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Scale residual projections by 1/sqrt(N) for stability
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        
        print(f"GPT initialized: {self.get_num_params()/1e6:.1f}M parameters")
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def get_num_params(self, non_embedding=True):
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"
        
        # Token + position embeddings
        tok_emb = self.transformer.wte(idx)   # (B, T, C)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.transformer.wpe(pos)   # (T, C)
        
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # Transformer blocks
        for block in self.transformer.h:
            x = block(x)
        
        # Final layer norm
        x = self.transformer.ln_f(x)
        
        # LM head
        if targets is not None:
            # Training: compute loss at all positions
            logits = self.lm_head(x)  # (B, T, V)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        else:
            # Inference: only need last position
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, V)
            loss = None
        
        return logits, loss
    
    def configure_optimizers(self, weight_decay: float, lr: float, betas: tuple, device: str):
        """AdamW with weight decay applied only to weight matrices (not embeddings, biases, layernorms)."""
        
        # Separate parameters into decay vs no-decay groups
        decay_params = []
        nodecay_params = []
        
        for pn, p in self.named_parameters():
            if p.requires_grad:
                if p.dim() >= 2:
                    decay_params.append(p)     # weight matrices → apply decay
                else:
                    nodecay_params.append(p)   # biases, norms → no decay
        
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0},
        ]
        
        n_decay = sum(p.numel() for p in decay_params)
        n_nodecay = sum(p.numel() for p in nodecay_params)
        print(f"Decay params: {n_decay:,} | No-decay: {n_nodecay:,}")
        
        # Use fused AdamW if available (faster on CUDA)
        use_fused = 'fused' in inspect.signature(torch.optim.AdamW).parameters and 'cuda' in device
        optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=betas, fused=use_fused)
        
        return optimizer
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
        """Autoregressive text generation."""
        for _ in range(max_new_tokens):
            # Crop to block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            # Forward
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # (B, V)
            
            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # Remove tokens with cumulative prob above threshold
                sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_indices_to_remove] = float('-inf')
                logits = torch.zeros_like(logits).scatter_(1, sorted_indices, sorted_logits)
            
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx
    
    @classmethod
    def from_pretrained(cls, model_type: str):
        """Load pretrained GPT-2 weights from HuggingFace."""
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        
        from transformers import GPT2LMHeadModel
        
        config_args = {
            'gpt2':        dict(n_layer=12, n_head=12, n_embd=768),   # 117M
            'gpt2-medium': dict(n_layer=24, n_head=16, n_embd=1024),  # 345M
            'gpt2-large':  dict(n_layer=36, n_head=20, n_embd=1280),  # 762M
            'gpt2-xl':     dict(n_layer=48, n_head=25, n_embd=1600),  # 1.5B
        }[model_type]
        
        config_args.update({'block_size': 1024, 'vocab_size': 50257, 'bias': True})
        config = GPTConfig(**config_args)
        model = cls(config)
        
        # Load HuggingFace weights and copy
        hf_model = GPT2LMHeadModel.from_pretrained(model_type)
        hf_sd = hf_model.state_dict()
        
        # Map HuggingFace parameter names to our names
        # (HuggingFace uses Conv1D which is transposed Linear)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        
        our_sd = model.state_dict()
        for k in our_sd:
            if any(k.endswith(t) for t in transposed):
                our_sd[k].copy_(hf_sd[f'transformer.{k}'].T)
            else:
                hf_key = f'transformer.{k}' if not k.startswith('lm_head') else k
                if hf_key in hf_sd:
                    our_sd[k].copy_(hf_sd[hf_key])
        
        return model
```

---

## 8.5 Model Size Configs

```python
# Tiny — for experimentation, trains in minutes on CPU
tiny_config = GPTConfig(
    block_size=256,
    vocab_size=50257,
    n_layer=4,
    n_head=4,
    n_embd=128,
    dropout=0.1,
)
# Params: ~5M

# Small — trains in hours on single GPU
small_config = GPTConfig(
    block_size=512,
    vocab_size=50257,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.1,
)
# Params: ~25M

# GPT-2 Small — reference
gpt2_config = GPTConfig(
    block_size=1024,
    vocab_size=50257,
    n_layer=12,
    n_head=12,
    n_embd=768,
    dropout=0.1,
)
# Params: ~117M
```

---

## 8.6 Weight Initialization

Proper initialization matters. GPT-2 uses:

- Embedding weights: $\mathcal{N}(0, 0.02)$
- Linear weights: $\mathcal{N}(0, 0.02)$
- Linear biases: 0
- LayerNorm $\gamma$: 1, $\beta$: 0

**Residual projection scaling:**
Residuals accumulate over $N$ layers. Without scaling, variance grows as $O(N)$. To keep variance constant:

$$W_{\text{proj}} \sim \mathcal{N}\left(0, \frac{0.02}{\sqrt{2N}}\right)$$

The factor of 2 accounts for two residual connections per block (attention + FFN).

---

## Summary

| Concept | Key Idea |
|---------|----------|
| GPT architecture | Embeddings → N Blocks → LayerNorm → LM Head |
| Weight tying | Embedding = LM head weights — saves ~39M params |
| Parameter count | $\approx VC + 12NC^2$ |
| Initialization | Small normal weights, scaled residual projections |
| `configure_optimizers` | Decay weights only, not embeddings/biases/norms |

---

**Next:** [Chapter 09 — Training](./09_training.md)
