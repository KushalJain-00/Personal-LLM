# Chapter 05 — Attention Mechanism

> The single most important idea in modern deep learning. Everything else in the transformer is scaffolding around this.

---

## 5.1 The Problem Attention Solves

In the bigram model, each token makes predictions independently. But meaning is contextual:

```python
# Token "it" needs to attend back to find its referent
x = model.forward(input_ids)  # what does "it" refer to?

# Token "return" needs to know the function signature
def add(a, b):
    return a + b   # "return" must know about a, b
```

We need each position to **gather information from all other positions**.

The naive approach: concatenate all previous token embeddings. Problem: fixed-size input, can't generalize to variable context lengths.

The attention approach: **compute a weighted average** of all previous token embeddings, where the weights depend on the content of the query token.

---

## 5.2 Intuition: Queries, Keys, Values

Think of attention like a **soft database lookup**:

| Database concept | Attention analog |
|-----------------|------------------|
| Query | What am I looking for? |
| Keys | What does each entry advertise? |
| Values | What information does each entry actually contain? |
| Lookup result | Weighted sum of values |

For each position $t$:
1. Form a **query** $q_t$ — "what information do I need?"
2. Compare against **keys** $k_1, \ldots, k_t$ — how relevant is each past token?
3. Compute attention weights — softmax over similarities
4. Return weighted sum of **values** $v_1, \ldots, v_t$ — actual information

---

## 5.3 Math: Scaled Dot-Product Attention

**Inputs:**
- $Q \in \mathbb{R}^{T \times d_k}$ — queries (one per position)
- $K \in \mathbb{R}^{T \times d_k}$ — keys (one per position)
- $V \in \mathbb{R}^{T \times d_v}$ — values (one per position)

**Formula:**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

Let's break each part down:

### Step 1: $QK^T$ — Attention Scores

$$QK^T \in \mathbb{R}^{T \times T}$$

Entry $(i, j)$ = dot product of query at position $i$ with key at position $j$:

$$\text{score}_{ij} = q_i \cdot k_j$$

High score = high relevance of position $j$ for position $i$.

### Step 2: Scaling by $\frac{1}{\sqrt{d_k}}$

Without scaling, dot products grow large when $d_k$ is large, pushing softmax into saturation (near-zero gradients).

**Why $\sqrt{d_k}$?**

If $q_i$ and $k_j$ are random vectors with unit variance components, their dot product has variance $d_k$. Dividing by $\sqrt{d_k}$ normalizes variance to 1.

$$\text{Var}(q \cdot k) = \sum_{l=1}^{d_k} \text{Var}(q_l k_l) = d_k \cdot \text{Var}(q_l)\text{Var}(k_l) \approx d_k$$

After scaling: $\text{Var}\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1$

### Step 3: Softmax — Attention Weights

$$A_{ij} = \frac{e^{\text{score}_{ij}}}{\sum_{j'} e^{\text{score}_{ij'}}}$$

Each row sums to 1. $A_{ij}$ is how much position $i$ attends to position $j$.

### Step 4: $AV$ — Weighted Sum of Values

$$\text{output}_i = \sum_j A_{ij} v_j$$

Each output is a weighted combination of all value vectors.

---

## 5.4 Causal Masking

For language modeling, position $t$ must NOT attend to future positions $t' > t$ — we'd be cheating by looking at what we're trying to predict.

Solution: **mask out** future positions before softmax by setting them to $-\infty$:

$$\text{mask}_{ij} = \begin{cases} 0 & \text{if } j \leq i \\ -\infty & \text{if } j > i \end{cases}$$

After adding the mask:
$$\text{masked\_score}_{ij} = \text{score}_{ij} + \text{mask}_{ij}$$

$e^{-\infty} = 0$, so masked positions get zero attention weight after softmax.

This creates a **lower-triangular** attention pattern:

```
Position:  0  1  2  3  4
      0: [ 1  0  0  0  0 ]
      1: [ .  .  0  0  0 ]
      2: [ .  .  .  0  0 ]
      3: [ .  .  .  .  0 ]
      4: [ .  .  .  .  . ]
```

Position 0 can only attend to itself. Position 4 can attend to all positions.

---

## 5.5 From Tokens to Q, K, V: Linear Projections

The input $X \in \mathbb{R}^{T \times C}$ is the same for Q, K, and V. We project it with learned weight matrices:

$$Q = X W_Q, \quad W_Q \in \mathbb{R}^{C \times d_k}$$
$$K = X W_K, \quad W_K \in \mathbb{R}^{C \times d_k}$$
$$V = X W_V, \quad W_V \in \mathbb{R}^{C \times d_v}$$

Typically $d_k = d_v = C$ (or $C / \text{num\_heads}$ in multi-head attention).

These projections let the model learn **what** to use as queries, keys, and values — not just dot-product the raw embeddings.

---

## 5.6 Complexity

| Dimension | Complexity |
|-----------|-----------|
| Time | $O(T^2 \cdot C)$ — quadratic in sequence length |
| Memory | $O(T^2)$ — must store full $T \times T$ attention matrix |

This quadratic scaling is the main limitation of vanilla attention. For $T = 1024$: $1024^2 \approx 1M$ entries per attention head per layer. At $T = 32768$ (LLaMA-2 context): $\sim 1B$ entries.

This is why efficient attention variants (FlashAttention, sparse attention, Mamba) exist.

---

## 5.7 Code: Self-Attention from Scratch

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class SelfAttention(nn.Module):
    """Single-head causal self-attention."""
    
    def __init__(self, embed_dim: int, head_dim: int, dropout: float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        
        # Linear projections for Q, K, V
        self.W_q = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, head_dim, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        
        # Causal mask — register as buffer (not a parameter, but saved with model)
        # Will be created lazily on first forward pass
        self.register_buffer('mask', None)
    
    def _get_causal_mask(self, T: int, device) -> torch.Tensor:
        """Create lower-triangular causal mask of shape (T, T)."""
        # torch.tril returns lower triangular matrix
        mask = torch.tril(torch.ones(T, T, device=device))
        # Convert 0→-inf, 1→0
        mask = mask.masked_fill(mask == 0, float('-inf'))
        mask = mask.masked_fill(mask == 1, 0.0)
        return mask
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) — batch, sequence length, embedding dim
        B, T, C = x.shape
        
        # Project to Q, K, V — each (B, T, head_dim)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Attention scores: (B, T, T)
        # Q @ K^T: (B, T, head_dim) @ (B, head_dim, T) → (B, T, T)
        scores = Q @ K.transpose(-2, -1)
        
        # Scale
        scores = scores / math.sqrt(self.head_dim)
        
        # Apply causal mask
        causal_mask = self._get_causal_mask(T, x.device)
        scores = scores + causal_mask  # broadcast over batch dim
        
        # Softmax over key dimension (dim=-1)
        weights = F.softmax(scores, dim=-1)  # (B, T, T)
        weights = self.dropout(weights)
        
        # Weighted sum of values: (B, T, T) @ (B, T, head_dim) → (B, T, head_dim)
        out = weights @ V
        
        return out


# ------------------------------------------------------------------ #
# Demo: Visualize attention weights
# ------------------------------------------------------------------ #

def visualize_attention(model_component, x):
    """Extract and visualize attention weights."""
    import matplotlib.pyplot as plt
    
    B, T, C = x.shape
    
    with torch.no_grad():
        Q = model_component.W_q(x)
        K = model_component.W_k(x)
        
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(model_component.head_dim)
        
        causal_mask = model_component._get_causal_mask(T, x.device)
        scores = scores + causal_mask
        
        weights = F.softmax(scores, dim=-1)
    
    # Plot for first item in batch
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(weights[0].cpu().numpy(), cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_title('Attention Weights (causal mask applied)')
    ax.set_xlabel('Key position (source)')
    ax.set_ylabel('Query position (target)')
    plt.tight_layout()
    plt.savefig('attention_weights.png', dpi=150)
    plt.show()
    
    return weights


if __name__ == "__main__":
    embed_dim = 64
    head_dim = 32
    B, T = 2, 16
    
    attn = SelfAttention(embed_dim, head_dim)
    x = torch.randn(B, T, embed_dim)
    
    out = attn(x)
    print(f"Input:  {x.shape}")   # (2, 16, 64)
    print(f"Output: {out.shape}") # (2, 16, 32)
    
    visualize_attention(attn, x[:1])  # visualize first batch item
```

---

## 5.8 The Averaging Interpretation

Before learning projections, let's build intuition with a simpler version:

**Uniform attention** (ignores content, just averages all previous tokens):

```python
def uniform_attention(x):
    """Average all previous tokens — no learned weights."""
    B, T, C = x.shape
    
    # Create lower-triangular averaging matrix
    # mask[i, j] = 1/(i+1) if j <= i, else 0
    mask = torch.tril(torch.ones(T, T))
    mask = mask / mask.sum(dim=-1, keepdim=True)  # normalize rows
    
    # mask: (T, T), x: (B, T, C)
    # output[b, i, :] = sum over j of mask[i,j] * x[b,j,:]
    out = mask @ x  # (B, T, C) via broadcasting
    
    return out

# This is equivalent to:
# output[i] = (x[0] + x[1] + ... + x[i]) / (i+1)
# Just a running average — no learned parameters
```

Self-attention is the content-aware generalization of this.

---

## 5.9 Attention Patterns — What Does the Model Learn?

Different attention heads learn different patterns:

| Pattern Type | Description | Example |
|-------------|-------------|---------|
| Diagonal | Attend to immediate previous token | n-gram like |
| Previous token | Strongly attend to t-1 | Syntax |
| Broad | Attend to many past tokens | Semantic context |
| Specific | Attend to specific syntactic role | Subject-verb agreement |
| Copy | Find same token in context | Coreference |

After training, you can visualize attention heads to understand what patterns emerged.

---

## 5.10 Mathematical Properties

**Attention is permutation-equivariant** (without positional embeddings):

$$\text{Attention}(PQ, PK, PV) = P \cdot \text{Attention}(Q, K, V)$$

Permuting inputs permutes outputs the same way. This is why positional embeddings are essential — the model has no other way to distinguish position from content.

**Attention is differentiable everywhere:**

Softmax is smooth and differentiable. The entire attention computation is differentiable w.r.t. $W_Q, W_K, W_V$ — gradients flow through cleanly.

---

## 5.11 Experiment: Attention Collapse

A common issue: after scaling, if all scores are very similar, softmax produces near-uniform weights (attention entropy is high → model looks at everything equally, learns nothing specific).

```python
import torch
import torch.nn.functional as F
import math

def entropy(weights):
    """Compute entropy of attention distribution."""
    # weights: (T,) — one row of attention matrix
    H = -(weights * weights.log()).sum()
    return H.item()

# Simulate before vs after scaling
T = 16
d_k = 64

# Random logits (before softmax)
scores_unscaled = torch.randn(T, T)
scores_scaled = scores_unscaled / math.sqrt(d_k)

weights_unscaled = F.softmax(scores_unscaled, dim=-1)
weights_scaled = F.softmax(scores_scaled, dim=-1)

print(f"Max attention weight (unscaled): {weights_unscaled[0].max():.4f}")
print(f"Max attention weight (scaled):   {weights_scaled[0].max():.4f}")
print(f"Entropy (unscaled): {entropy(weights_unscaled[0]):.4f}")
print(f"Entropy (scaled):   {entropy(weights_scaled[0]):.4f}")
print(f"Max possible entropy: {math.log(T):.4f}")
```

Without scaling, large $d_k$ causes scores to be large → softmax is peaky → gradients vanish.  
With scaling, softmax is moderate → gradients flow → model can learn.

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Self-attention | Each token attends to all previous tokens |
| Q, K, V | Learned projections — what to look for, advertise, share |
| Dot-product similarity | $q_i \cdot k_j$ = relevance of j to i |
| Scaling $\sqrt{d_k}$ | Prevents softmax saturation |
| Causal mask | Future positions → $-\infty$ before softmax |
| Attention weights | Softmax output, row-wise sums to 1 |
| Output | Weighted sum of value vectors |

---

**Next:** [Chapter 06 — Multi-Head Attention](./06_multihead_attention.md)
