# Chapter 03 — Embeddings

---

## 3.1 The Problem: Tokens Are Just Integers

After tokenization, text is a sequence of integers:

```
"def add(a, b):" → [4299, 751, 7, 64, 11, 275, 2599, 25]
```

These integers have no mathematical relationship to each other. Token 4299 (`def`) and token 4300 are adjacent integers but semantically unrelated. You can't do math on them meaningfully.

We need to map each token ID to a **dense vector** in a continuous space where:
- Similar tokens are nearby
- Operations like addition have semantic meaning
- The model can learn rich relationships

This is an **embedding**.

---

## 3.2 What Is an Embedding?

An embedding is a **lookup table**: a matrix of shape $(V, C)$ where:
- $V$ = vocabulary size (e.g., 50,257)
- $C$ = embedding dimension (e.g., 768)

Each row is a learned vector representing one token.

$$E \in \mathbb{R}^{V \times C}$$

To embed token $i$, we retrieve row $i$:

$$\mathbf{e}_i = E[i] \in \mathbb{R}^C$$

For a sequence of T tokens:

$$X = E[\text{idx}] \in \mathbb{R}^{T \times C}$$

This is just indexing — no matrix multiplication. Fast and simple.

---

## 3.3 Why Dense Vectors?

**One-hot encoding** is the naive alternative: represent token $i$ as a vector of zeros with a 1 at position $i$.

$$\text{one-hot}(i) \in \{0,1\}^V, \quad |\text{one-hot}(i)|_1 = 1$$

Problems:
- Size $V$ (50,257 dimensions) — huge
- All tokens are equidistant — no relationships
- Orthogonal — dot product of any two = 0

**Dense embeddings** solve this:
- Size $C$ (128–2048 dimensions) — compact
- Learned — similar tokens cluster together
- Dot products are meaningful — measure similarity

---

## 3.4 Math: Vector Spaces and Similarity

### Dot Product

$$\mathbf{a} \cdot \mathbf{b} = \sum_{i=1}^{C} a_i b_i$$

Geometric interpretation: $\mathbf{a} \cdot \mathbf{b} = |\mathbf{a}||\mathbf{b}|\cos\theta$

- High dot product → vectors point in same direction → semantically similar
- Zero → orthogonal → unrelated
- Negative → opposite directions → dissimilar

### Cosine Similarity

Normalized dot product — ignores magnitude, only direction:

$$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{|\mathbf{a}||\mathbf{b}|}$$

Range: $[-1, 1]$. We use this to measure embedding similarity.

### The Famous Analogy

Trained word embeddings show:

$$\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$$

This isn't hardcoded — it **emerges** from training. The model learns that the "royalty" direction and "gender" direction are separable in embedding space.

---

## 3.5 Positional Encoding: Where Are We in the Sequence?

Token embeddings encode **what** a token is. But the transformer processes all tokens in parallel — it has no inherent notion of order. Token at position 0 and position 5 look identical to the model if they're the same token.

We need to inject **positional information**.

### Learned Positional Embeddings (GPT-2 style)

Add a second lookup table — same structure as token embeddings but indexed by position:

$$\mathbf{p}_t = P[t] \in \mathbb{R}^C, \quad t \in \{0, 1, \dots, T_{\max}-1\}$$

Final input to the transformer:

$$\mathbf{x}_t = \mathbf{e}_{i_t} + \mathbf{p}_t$$

Simple addition. The model learns both token and position embeddings jointly.

### Sinusoidal Positional Encoding (original Transformer)

The original 2017 "Attention is All You Need" paper used fixed (non-learned) sinusoids:

$$PE_{(t, 2k)} = \sin\left(\frac{t}{10000^{2k/C}}\right)$$
$$PE_{(t, 2k+1)} = \cos\left(\frac{t}{10000^{2k/C}}\right)$$

Where $t$ is position, $k$ is dimension index, $C$ is embedding dim.

**Why this works:**
- Different frequencies for different dimensions
- Low dimensions change fast (track short-range position), high dimensions change slowly (track long-range)
- The dot product $PE_t \cdot PE_{t'}$ depends only on the offset $t - t'$ — relative position is encoded

**Why GPT-2 uses learned instead:**
- Learned embeddings can specialize to the specific data
- Empirically perform slightly better on fixed-length contexts
- Simpler to implement

**Modern alternative — RoPE (Rotary Position Embedding):**
Used in LLaMA, Qwen, Mistral. Encodes relative position directly into the attention computation via rotation matrices. We'll cover this when we extend the model.

---

## 3.6 Code: Token + Positional Embeddings

```python
import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        # Lookup table: (vocab_size, embed_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embed_dim = embed_dim
    
    def forward(self, x):
        # x: (B, T) token indices
        # output: (B, T, C)
        return self.embedding(x)


class PositionalEmbedding(nn.Module):
    def __init__(self, max_seq_len: int, embed_dim: int):
        super().__init__()
        # Lookup table: (max_seq_len, embed_dim)
        self.embedding = nn.Embedding(max_seq_len, embed_dim)
    
    def forward(self, x):
        # x: (B, T)
        B, T = x.shape
        # Create position indices: [0, 1, 2, ..., T-1]
        positions = torch.arange(T, device=x.device)  # (T,)
        return self.embedding(positions)  # (T, C) — broadcasts over batch


class InputEmbedding(nn.Module):
    """Combine token + positional embeddings."""
    def __init__(self, vocab_size: int, max_seq_len: int, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.token_emb = TokenEmbedding(vocab_size, embed_dim)
        self.pos_emb = PositionalEmbedding(max_seq_len, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.embed_dim = embed_dim
    
    def forward(self, x):
        # x: (B, T)
        tok = self.token_emb(x)   # (B, T, C)
        pos = self.pos_emb(x)     # (T, C) — broadcasts to (B, T, C)
        
        # Sum and apply dropout
        return self.dropout(tok + pos)  # (B, T, C)


# ------------------------------------------------------------------ #
# Demo
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    VOCAB_SIZE = 50257
    MAX_SEQ_LEN = 1024
    EMBED_DIM = 128  # small for demo; GPT-2 uses 768

    emb = InputEmbedding(VOCAB_SIZE, MAX_SEQ_LEN, EMBED_DIM)

    # Simulate a batch of 4 sequences, each 16 tokens long
    x = torch.randint(0, VOCAB_SIZE, (4, 16))  # (B=4, T=16)
    out = emb(x)

    print(f"Input shape:  {x.shape}")           # (4, 16)
    print(f"Output shape: {out.shape}")          # (4, 16, 128)
    
    # Parameter count
    tok_params = VOCAB_SIZE * EMBED_DIM
    pos_params = MAX_SEQ_LEN * EMBED_DIM
    print(f"\nToken embedding params:    {tok_params:,}")   # ~6.4M
    print(f"Position embedding params: {pos_params:,}")    # ~131K
    print(f"Total embedding params:    {tok_params + pos_params:,}")
```

---

## 3.7 Visualizing Embedding Space

After training, we can inspect what the model learned:

```python
import torch
import torch.nn.functional as F
import tiktoken

def find_similar_tokens(embedding_matrix, token_id, top_k=10, enc=None):
    """Find tokens with most similar embeddings."""
    target = embedding_matrix[token_id]  # (C,)
    
    # Compute cosine similarity with all tokens
    # Normalize all embeddings
    normed = F.normalize(embedding_matrix, dim=-1)  # (V, C)
    target_normed = F.normalize(target.unsqueeze(0), dim=-1)  # (1, C)
    
    similarities = (normed @ target_normed.T).squeeze()  # (V,)
    
    # Get top-k (excluding self)
    values, indices = similarities.topk(top_k + 1)
    
    print(f"\nTokens similar to token {token_id}:")
    for val, idx in zip(values[1:], indices[1:]):  # Skip self (similarity=1)
        token_str = enc.decode([idx.item()]) if enc else str(idx.item())
        print(f"  {idx.item():6d} | {repr(token_str):<20} | sim={val.item():.4f}")


# After training a model, call this:
# enc = tiktoken.get_encoding("gpt2")
# find_similar_tokens(model.token_embedding.weight, enc.encode("def")[0], enc=enc)
```

In a well-trained code model, you'd expect `def` to be similar to `function`, `fn`, `func`, `class`, etc.

---

## 3.8 Embedding Dimension — How to Choose?

| Model | Params | Embed Dim ($C$) |
|-------|--------|----------------|
| GPT-2 small | 117M | 768 |
| GPT-2 medium | 345M | 1024 |
| GPT-2 large | 762M | 1280 |
| GPT-2 XL | 1.5B | 1600 |
| LLaMA-2 7B | 7B | 4096 |
| LLaMA-2 70B | 70B | 8192 |

Rule of thumb: $C$ scales roughly with $\sqrt{\text{parameters}}$. For our 10M toy model we'll use $C = 64$ or $C = 128$.

The embedding layer is a **significant** fraction of total parameters:

$$\text{embedding params} = V \times C = 50257 \times 768 = 38.6M$$

This is why some models **tie** the input embedding weights with the output projection (Chapter 8).

---

## 3.9 Experiment: Visualize Positional Embeddings

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

def sinusoidal_encoding(max_seq_len, embed_dim):
    """Compute fixed sinusoidal positional encodings."""
    pe = torch.zeros(max_seq_len, embed_dim)
    position = torch.arange(0, max_seq_len).unsqueeze(1).float()
    
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim)
    )
    
    pe[:, 0::2] = torch.sin(position * div_term)  # even dims
    pe[:, 1::2] = torch.cos(position * div_term)  # odd dims
    
    return pe

pe = sinusoidal_encoding(100, 64)  # 100 positions, 64 dims

# Plot: each row is a position, each col is a dimension
plt.figure(figsize=(12, 6))
plt.imshow(pe.numpy(), aspect='auto', cmap='RdBu')
plt.colorbar()
plt.title('Sinusoidal Positional Encoding\n(rows=positions, cols=dimensions)')
plt.xlabel('Embedding Dimension')
plt.ylabel('Position in Sequence')
plt.tight_layout()
plt.savefig('positional_encoding.png', dpi=150)
plt.show()

# Also visualize the dot-product similarity between positions
similarity = pe @ pe.T  # (100, 100)
plt.figure(figsize=(8, 7))
plt.imshow(similarity.numpy(), cmap='RdBu')
plt.colorbar()
plt.title('Positional Similarity (pe[i] · pe[j])\nShould depend only on |i-j|')
plt.xlabel('Position j')
plt.ylabel('Position i')
plt.tight_layout()
plt.savefig('positional_similarity.png', dpi=150)
plt.show()
```

The similarity matrix should show a banded pattern — positions close to each other are more similar, regardless of their absolute position.

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Embedding | Lookup table mapping token IDs → dense vectors |
| Token embedding | $(V, C)$ matrix, indexed by token ID |
| Positional embedding | $(T_{\max}, C)$ matrix, indexed by position |
| Input = tok + pos | Element-wise sum of both |
| Cosine similarity | Measures direction alignment between vectors |
| Embed dim $C$ | Scales with model size; 768 for GPT-2 small |

---

**Next:** [Chapter 04 — Bigram Model](./04_bigram_model.md)
