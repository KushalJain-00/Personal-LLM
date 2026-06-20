# Chapter 07 — Transformer Block

> Attention alone isn't a transformer. This chapter adds the remaining pieces: LayerNorm, Feed-Forward Network, and residual connections.

---

## 7.1 The Full Block

A transformer block consists of two sub-layers, each wrapped in a residual connection:

```
x → LayerNorm → Multi-Head Attention → + → LayerNorm → FFN → + → output
↑_____________________________________|   ↑___________________|
       residual connection                  residual connection
```

Mathematically:

$$x' = x + \text{MHA}(\text{LayerNorm}(x))$$
$$x'' = x' + \text{FFN}(\text{LayerNorm}(x'))$$

This is the **Pre-LN** variant (LayerNorm before the sub-layer). GPT-2 uses this. The original 2017 Transformer used Post-LN (norm after residual) which is harder to train.

---

## 7.2 Residual Connections

**Why residuals?**

Without them, gradients vanish in deep networks. A signal passing through $N$ layers is multiplied by $N$ Jacobians — small values compound exponentially.

With residuals, the gradient shortcut path:

$$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial x''} \cdot \frac{\partial x''}{\partial x} = \frac{\partial \mathcal{L}}{\partial x''} \cdot \left(1 + \frac{\partial \text{FFN}}{\partial x'}\right) \cdot \left(1 + \frac{\partial \text{MHA}}{\partial x}\right)$$

The $+1$ terms ensure gradients can flow directly through without vanishing, regardless of network depth.

**Intuition:** Residuals let each block learn a **refinement** (delta) to the current representation, rather than a full transformation. Early layers build the base; later layers refine. If a block learns nothing useful, it can represent the identity function $f(x) = 0$, and the residual passes $x$ through unchanged.

---

## 7.3 Layer Normalization

**Problem LayerNorm solves:** Internal covariate shift — as training progresses, the distribution of activations shifts, destabilizing later layers.

**LayerNorm** normalizes activations across the feature dimension (not batch):

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sigma + \epsilon} + \beta$$

Where:
- $\mu = \frac{1}{C}\sum_{j=1}^C x_j$ — mean over embedding dim
- $\sigma^2 = \frac{1}{C}\sum_{j=1}^C (x_j - \mu)^2$ — variance over embedding dim
- $\gamma, \beta \in \mathbb{R}^C$ — learned scale and shift (initialized to 1 and 0)
- $\epsilon$ — small constant for numerical stability ($10^{-5}$)

**LayerNorm vs BatchNorm:**

| | BatchNorm | LayerNorm |
|-|-----------|-----------|
| Normalizes over | Batch dim | Feature dim |
| Batch dependency | Yes (train) / stored stats (eval) | No |
| Variable seq length | Problematic | Works fine |
| RNN/Transformer fit | Poor | Natural |

For sequences of variable length with different batch sizes, LayerNorm is the natural choice.

### Math: Why Normalization Helps Training

Consider a linear layer $y = Wx + b$. If $x$ has large values in some dimensions, gradients w.r.t. $W$ are also large (proportional to $x$). This causes unstable training.

After LayerNorm, $x$ has unit variance across features, so gradients are approximately constant magnitude regardless of input scale. This allows higher learning rates and faster convergence.

---

## 7.4 Feed-Forward Network (FFN)

Each attention output gets passed through a position-wise FFN — independently at each token position:

$$\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x + b_1) + b_2$$

Where:
- $W_1 \in \mathbb{R}^{C \times 4C}$ — expand to $4\times$ hidden dim
- $W_2 \in \mathbb{R}^{4C \times C}$ — project back

The expansion factor of 4 is empirical — works well in practice. Each token is processed identically and independently.

**Why FFN after attention?**

Attention aggregates information across positions. FFN processes that aggregated information per-token. They serve complementary roles:
- Attention: **where** to gather information
- FFN: **what** to do with the gathered information

Recent interpretability research suggests FFN layers act as **key-value memories** — certain neurons activate for specific patterns and contribute specific facts.

### GELU Activation

GPT-2 uses **GELU** (Gaussian Error Linear Unit) instead of ReLU:

$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]$$

Where $\Phi$ is the CDF of the standard normal distribution.

Approximation (fast):
$$\text{GELU}(x) \approx 0.5x\left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}\left(x + 0.044715x^3\right)\right]\right)$$

**GELU vs ReLU:**

| | ReLU | GELU |
|-|------|------|
| Formula | $\max(0, x)$ | $x\Phi(x)$ |
| Hard zero | Yes (below 0) | No (smooth) |
| Gradient at 0 | Undefined | Well-defined |
| GPT uses | No | Yes |

GELU is smoother than ReLU — small negative values contribute small negative outputs rather than being completely zeroed.

---

## 7.5 Code: Transformer Block

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network."""
    
    def __init__(self, embed_dim: int, ffn_dim: int = None, dropout: float = 0.1):
        super().__init__()
        if ffn_dim is None:
            ffn_dim = 4 * embed_dim  # standard 4x expansion
        
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        # x: (B, T, C) — applied independently at each position
        return self.net(x)  # (B, T, C)


class TransformerBlock(nn.Module):
    """Single transformer block: MHA + FFN with residuals and LayerNorm."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttentionFlash(embed_dim, num_heads, dropout)
        
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, dropout=dropout)
    
    def forward(self, x):
        # x: (B, T, C)
        
        # Attention sub-layer with residual
        x = x + self.attention(self.ln1(x))
        
        # FFN sub-layer with residual
        x = x + self.ffn(self.ln2(x))
        
        return x  # (B, T, C)


# ------------------------------------------------------------------ #
# Demo: Count parameters in each component
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    C = 256
    h = 8
    
    block = TransformerBlock(C, h)
    
    # Count params per component
    def count(module):
        return sum(p.numel() for p in module.parameters())
    
    print(f"TransformerBlock total: {count(block):,}")
    print(f"  LayerNorm 1:          {count(block.ln1):,}")
    print(f"  Multi-Head Attention: {count(block.attention):,}")
    print(f"    qkv_proj:           {count(block.attention.qkv_proj):,}")
    print(f"    out_proj:           {count(block.attention.out_proj):,}")
    print(f"  LayerNorm 2:          {count(block.ln2):,}")
    print(f"  FFN:                  {count(block.ffn):,}")
    
    # Expected:
    # Attention: 4 * C^2 = 4 * 65536 = 262,144
    # FFN: C*(4C) + (4C)*C = 8*C^2 = 524,288
    # LayerNorms: 2 * 2*C = 1024
    # Total: ~786,560 per block
    
    # Test forward pass
    B, T = 2, 64
    x = torch.randn(B, T, C)
    out = block(x)
    print(f"\nInput:  {x.shape}")   # (2, 64, 256)
    print(f"Output: {out.shape}")  # (2, 64, 256)
```

---

## 7.6 Parameter Count Per Block

For a block with embed_dim $C$ and $h$ heads:

| Component | Parameters |
|-----------|-----------|
| LayerNorm 1 | $2C$ ($\gamma$ + $\beta$) |
| QKV projection | $3C^2$ |
| Output projection | $C^2$ |
| LayerNorm 2 | $2C$ |
| FFN W1 | $C \times 4C = 4C^2$ |
| FFN W2 | $4C \times C = 4C^2$ |
| **Total** | $\approx 12C^2 + 4C$ |

For $C = 768$ (GPT-2 small): $12 \times 768^2 \approx 7.1M$ per block × 12 blocks = ~85M (out of 117M total, rest is embeddings).

---

## 7.7 Gradient Flow Analysis

Let's trace gradients through a block to understand residuals:

```python
import torch

def trace_gradients(block, x):
    """Track gradient magnitude through block components."""
    x = x.clone().requires_grad_(True)
    
    # Pre-LN path
    normed = block.ln1(x)
    attn_out = block.attention(normed)
    residual1 = x + attn_out   # residual connection
    
    normed2 = block.ln2(residual1)
    ffn_out = block.ffn(normed2)
    residual2 = residual1 + ffn_out
    
    # Backprop from output
    loss = residual2.sum()
    loss.backward()
    
    # Gradient at input
    grad_norm = x.grad.norm().item()
    print(f"Input gradient norm: {grad_norm:.4f}")
    
    # Without residuals
    x2 = x.detach().clone().requires_grad_(True)
    normed = block.ln1(x2)
    out = block.attention(normed)
    out = block.ln2(out)
    out = block.ffn(out)
    out.sum().backward()
    
    grad_norm_no_residual = x2.grad.norm().item()
    print(f"Without residuals:   {grad_norm_no_residual:.4f}")

B, T, C = 1, 32, 256
x = torch.randn(B, T, C)
block = TransformerBlock(C, 8)
trace_gradients(block, x)
```

---

## 7.8 Experiment: Effect of Depth

Stack multiple transformer blocks and observe how loss scales:

```python
class TinyGPT(nn.Module):
    """Minimal GPT with N transformer blocks."""
    
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, block_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        
        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B*T, V), targets.view(B*T))
        
        return logits, loss


# Compare 1, 2, 4, 6 layer models — train each, plot val loss
configs = [
    {"num_layers": 1, "embed_dim": 128, "num_heads": 4},
    {"num_layers": 2, "embed_dim": 128, "num_heads": 4},
    {"num_layers": 4, "embed_dim": 128, "num_heads": 4},
    {"num_layers": 6, "embed_dim": 128, "num_heads": 4},
]
# More layers → better loss until diminishing returns + overfitting
```

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Transformer block | MHA + FFN each wrapped in residual + LayerNorm |
| Pre-LN | LayerNorm before sub-layer — more stable than Post-LN |
| Residual connections | Gradient highway — enables deep networks |
| LayerNorm | Normalize over feature dim — stable for sequences |
| FFN | $4\times$ expand → GELU → project back |
| GELU | Smooth activation, better than ReLU for transformers |
| Params per block | $\approx 12C^2$ |

---

**Next:** [Chapter 08 — Full GPT Architecture](./08_gpt_architecture.md)
