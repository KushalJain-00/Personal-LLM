# Chapter 06 — Multi-Head Attention

---

## 6.1 Why Multiple Heads?

Single-head attention computes one attention distribution — one way of aggregating context. But text has multiple simultaneous structures:

- **Syntactic:** subject-verb agreement, pronoun resolution
- **Semantic:** topic tracking, coreference
- **Local:** n-gram patterns
- **Global:** document-level context

A single attention head can only learn one pattern. Multiple heads run attention in **parallel**, each in a lower-dimensional subspace, learning different relationship types simultaneously.

---

## 6.2 Architecture

With $h$ heads and embedding dimension $C$:

- Each head operates in dimension $d_k = C / h$
- Each head has its own $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)} \in \mathbb{R}^{C \times d_k}$
- All heads run in parallel
- Outputs concatenated → projected back to $C$

$$\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$

where:

$$\text{head}_i = \text{Attention}(X W_Q^{(i)}, X W_K^{(i)}, X W_V^{(i)})$$

$W_O \in \mathbb{R}^{hd_v \times C}$ is the output projection.

---

## 6.3 Math: Why $d_k = C / h$?

Total parameters for attention projections:

| | Single head ($d_k = C$) | Multi-head ($d_k = C/h$, $h$ heads) |
|-|------------------------|--------------------------------------|
| $W_Q$ | $C \times C$ | $h \times C \times (C/h) = C^2$ |
| $W_K$ | $C \times C$ | $C^2$ |
| $W_V$ | $C \times C$ | $C^2$ |
| $W_O$ | $C \times C$ | $(h \cdot C/h) \times C = C^2$ |
| **Total** | $4C^2$ | $4C^2$ |

**Same parameter count** — but split across $h$ independent attention computations. More expressive, same cost.

---

## 6.4 Efficient Implementation: Batch the Heads

Instead of a Python loop over heads, we reshape tensors to process all heads in parallel:

```
Input X:  (B, T, C)
            ↓
Reshape:  (B, T, h, d_k)
Transpose: (B, h, T, d_k)
            ↓
Batched attention across h dimension
            ↓
Output:   (B, h, T, d_k)
Transpose: (B, T, h, d_k)
Reshape:  (B, T, C)          ← C = h * d_k
            ↓
Output projection W_O: (B, T, C)
```

---

## 6.5 Code: Multi-Head Attention

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class MultiHeadAttention(nn.Module):
    """Efficient multi-head causal self-attention."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads  # d_k = C / h
        
        # Single matrix for all Q, K, V projections — more efficient
        # Projects C → 3*C (splits into Q, K, V later)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        # ① Project to Q, K, V all at once
        qkv = self.qkv_proj(x)  # (B, T, 3*C)
        
        # ② Split into Q, K, V — each (B, T, C)
        Q, K, V = qkv.split(self.embed_dim, dim=2)
        
        # ③ Reshape for multi-head: (B, T, C) → (B, h, T, d_k)
        def reshape_for_heads(t):
            # t: (B, T, C)
            B, T, C = t.shape
            t = t.view(B, T, self.num_heads, self.head_dim)  # (B, T, h, d_k)
            return t.transpose(1, 2)  # (B, h, T, d_k)
        
        Q = reshape_for_heads(Q)  # (B, h, T, d_k)
        K = reshape_for_heads(K)  # (B, h, T, d_k)
        V = reshape_for_heads(V)  # (B, h, T, d_k)
        
        # ④ Attention scores: (B, h, T, d_k) @ (B, h, d_k, T) → (B, h, T, T)
        scores = Q @ K.transpose(-2, -1)
        scores = scores * (self.head_dim ** -0.5)  # scale
        
        # ⑤ Causal mask
        # Create lower-triangular mask once
        causal_mask = torch.tril(torch.ones(T, T, device=x.device))
        causal_mask = causal_mask.view(1, 1, T, T)  # broadcast over B, h
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))
        
        # ⑥ Softmax
        weights = F.softmax(scores, dim=-1)  # (B, h, T, T)
        weights = self.attn_dropout(weights)
        
        # ⑦ Weighted sum: (B, h, T, T) @ (B, h, T, d_k) → (B, h, T, d_k)
        out = weights @ V
        
        # ⑧ Reshape back: (B, h, T, d_k) → (B, T, C)
        out = out.transpose(1, 2)         # (B, T, h, d_k)
        out = out.contiguous().view(B, T, C)  # (B, T, C)
        
        # ⑨ Output projection
        out = self.resid_dropout(self.out_proj(out))  # (B, T, C)
        
        return out


# ------------------------------------------------------------------ #
# PyTorch 2.x Flash Attention alternative (optional, much faster)
# ------------------------------------------------------------------ #

class MultiHeadAttentionFlash(nn.Module):
    """Same as above but uses PyTorch's scaled_dot_product_attention
    which uses Flash Attention kernel when available."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout_p = dropout
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        qkv = self.qkv_proj(x)
        Q, K, V = qkv.split(self.embed_dim, dim=2)
        
        def reshape(t):
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        Q, K, V = reshape(Q), reshape(K), reshape(V)
        
        # PyTorch 2.0+ — handles causal masking, scaling, Flash Attention automatically
        out = F.scaled_dot_product_attention(
            Q, K, V,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True  # automatically applies causal mask
        )
        
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        
        return out


# ------------------------------------------------------------------ #
# Demo
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    B, T, C = 2, 32, 256
    num_heads = 8
    
    x = torch.randn(B, T, C)
    
    # Manual implementation
    mha = MultiHeadAttention(C, num_heads)
    out = mha(x)
    print(f"MultiHeadAttention: {x.shape} → {out.shape}")
    
    # Flash attention version
    mha_flash = MultiHeadAttentionFlash(C, num_heads)
    out_flash = mha_flash(x)
    print(f"MultiHeadAttentionFlash: {x.shape} → {out_flash.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in mha.parameters())
    print(f"Parameters: {params:,}")
    # Should be: 3*C*C (qkv_proj) + C*C (out_proj) = 4*C^2
    print(f"Expected:   {4 * C * C:,}")
```

---

## 6.6 Head Analysis: What Do Different Heads Learn?

```python
def analyze_attention_heads(model, tokens, enc, layer_idx=0):
    """Extract and visualize all attention heads for a given layer."""
    import matplotlib.pyplot as plt
    
    model.eval()
    with torch.no_grad():
        x = model.embed(tokens.unsqueeze(0))  # (1, T, C)
        
        # Get to the target layer
        for i, block in enumerate(model.blocks):
            if i == layer_idx:
                # Hook into the attention weights
                attn = block.attention
                B, T, C = x.shape
                
                qkv = attn.qkv_proj(x)
                Q, K, V = qkv.split(C, dim=2)
                
                def reshape(t):
                    return t.view(1, T, attn.num_heads, attn.head_dim).transpose(1, 2)
                
                Q, K, V = reshape(Q), reshape(K), reshape(V)
                
                scores = Q @ K.transpose(-2, -1) * (attn.head_dim ** -0.5)
                causal_mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T)
                scores = scores.masked_fill(causal_mask == 0, float('-inf'))
                weights = F.softmax(scores, dim=-1)
                
                break
            x = block(x)
    
    # Plot all heads
    h = attn.num_heads
    fig, axes = plt.subplots(2, h//2, figsize=(3*h//2, 6))
    axes = axes.flatten()
    
    token_strs = [enc.decode([t.item()]) for t in tokens]
    
    for head_idx in range(h):
        ax = axes[head_idx]
        w = weights[0, head_idx].cpu().numpy()  # (T, T)
        im = ax.imshow(w, cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'Head {head_idx}')
        ax.set_xticks(range(T))
        ax.set_xticklabels(token_strs, rotation=90, fontsize=6)
        ax.set_yticks(range(T))
        ax.set_yticklabels(token_strs, fontsize=6)
    
    plt.suptitle(f'Layer {layer_idx} — All Attention Heads')
    plt.tight_layout()
    plt.savefig(f'attention_heads_layer{layer_idx}.png', dpi=150)
    plt.show()
```

---

## 6.7 Typical Hyperparameters

| Model | $C$ | $h$ | $d_k = C/h$ |
|-------|-----|-----|-------------|
| GPT-2 small | 768 | 12 | 64 |
| GPT-2 medium | 1024 | 16 | 64 |
| GPT-2 large | 1280 | 20 | 64 |
| LLaMA-2 7B | 4096 | 32 | 128 |
| Our toy model | 128 | 4 | 32 |

Notice: $d_k = 64$ or $128$ is standard. Making $d_k$ too small loses expressivity; too large and softmax saturates.

---

## 6.8 Experiment: Head Redundancy

Not all heads are equally useful. Some heads can be pruned with minimal loss:

```python
def measure_head_importance(model, val_data, cfg):
    """Measure how much each head contributes by zeroing them out."""
    base_loss = estimate_loss(model, val_data, cfg)
    
    importances = {}
    
    for layer_idx, block in enumerate(model.blocks):
        for head_idx in range(block.attention.num_heads):
            # Zero out this head
            with torch.no_grad():
                # Save original
                orig = block.attention.out_proj.weight.data.clone()
                
                # Zero the columns corresponding to this head
                d_k = block.attention.head_dim
                start = head_idx * d_k
                end = (head_idx + 1) * d_k
                block.attention.out_proj.weight.data[:, start:end] = 0
                
                ablated_loss = estimate_loss(model, val_data, cfg)
                block.attention.out_proj.weight.data = orig
            
            importance = ablated_loss - base_loss
            importances[(layer_idx, head_idx)] = importance
            print(f"Layer {layer_idx}, Head {head_idx}: Δloss = {importance:.4f}")
    
    return importances
```

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Multiple heads | Each head attends to different relationship types |
| $d_k = C/h$ | Same total params, more expressivity |
| Batched computation | Reshape to $(B, h, T, d_k)$ — one matmul for all heads |
| Output projection $W_O$ | Combines all heads' outputs |
| Flash Attention | Fused kernel — $O(T)$ memory instead of $O(T^2)$ |

---

**Next:** [Chapter 07 — Transformer Block](./07_transformer_block.md)
