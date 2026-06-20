# Chapter 04 — Bigram Model

> Our first working language model. Trains in minutes, generates text, and teaches the full training loop before we add complexity.

---

## 4.1 What Is a Bigram Model?

A bigram model predicts the next token using **only the current token** — context window of 1.

$$P(x_t \mid x_1, \dots, x_{t-1}) \approx P(x_t \mid x_{t-1})$$

It's the simplest possible neural LM. Results are terrible — but:
- The entire training pipeline is identical to GPT
- Loss, backprop, optimizer, generation loop — all the same
- No attention, no complexity — just embeddings → logits

---

## 4.2 Architecture

```
Token x_t (integer)
      ↓
Token Embedding   (V, C) — each token has a learned vector
      ↓
Linear Projection (C, V) — project back to vocab size
      ↓
Logits            (V,)   — raw scores over vocabulary
      ↓
Softmax           (V,)   — probabilities
      ↓
Cross-entropy loss (comparing to target x_{t+1})
```

The embedding row for token $i$ directly becomes the logit vector. Since we're only conditioning on the current token, the embedding IS the prediction.

---

## 4.3 Math: The Forward Pass

For a batch of sequences $X \in \mathbb{Z}^{B \times T}$:

**Step 1 — Token embedding:**
$$E = \text{Embedding}(X) \in \mathbb{R}^{B \times T \times C}$$

**Step 2 — Project to vocab (linear, no bias):**
$$\text{logits} = E W^T \in \mathbb{R}^{B \times T \times V}$$

where $W \in \mathbb{R}^{V \times C}$ is the output projection weight.

(In the simplest bigram model, $W = $ embedding table itself — we tie weights.)

**Step 3 — Cross-entropy loss:**

For each position $t$, the target is $x_{t+1}$. The loss:

$$\mathcal{L} = -\frac{1}{BT} \sum_{b,t} \log \text{softmax}(\text{logits}_{b,t})_{x_{b,t+1}}$$

In PyTorch, `F.cross_entropy` handles the softmax + log + indexing internally. Pass in raw logits — don't softmax first.

---

## 4.4 Data Loading

For language modeling, inputs and targets are the same sequence, offset by 1:

```
text:   [d, e, f,  ,  a, d, d]
input:  [d, e, f,  ,  a, d]       → predict →
target: [e, f,  ,  a, d, d]
```

Every token predicts the next token. One sequence gives $T$ training examples.

---

## 4.5 Code: Complete Bigram Model

```python
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import urllib.request

# ------------------------------------------------------------------ #
# Config
# ------------------------------------------------------------------ #

class Config:
    vocab_size = 50257      # GPT-2 BPE vocabulary
    block_size = 1          # context length (1 for bigram)
    embed_dim = 64          # embedding dimension
    batch_size = 32
    learning_rate = 1e-3
    max_iters = 5000
    eval_interval = 500
    eval_iters = 200
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

cfg = Config()


# ------------------------------------------------------------------ #
# Data
# ------------------------------------------------------------------ #

def load_data(url: str, enc) -> torch.Tensor:
    """Download text, tokenize, return as tensor."""
    print(f"Downloading data from {url}...")
    with urllib.request.urlopen(url) as f:
        text = f.read().decode('utf-8')
    
    print(f"Dataset: {len(text):,} characters")
    tokens = enc.encode(text)
    print(f"Tokens:  {len(tokens):,}")
    
    data = torch.tensor(tokens, dtype=torch.long)
    return data


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    """Sample a random batch of (input, target) sequences."""
    # Random starting positions
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # Input: tokens at positions ix to ix+block_size
    x = torch.stack([data[i:i+block_size] for i in ix])
    
    # Target: tokens shifted by 1
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    return x.to(device), y.to(device)


# ------------------------------------------------------------------ #
# Model
# ------------------------------------------------------------------ #

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        # This single table IS the entire model
        # Row i = "when I see token i, predict these logits"
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)
        # Note: embed_dim = vocab_size here (most direct bigram)
        # We can also use embed_dim < vocab_size + projection for efficiency
    
    def forward(self, idx, targets=None):
        # idx:     (B, T)
        # targets: (B, T) or None
        
        logits = self.token_embedding(idx)  # (B, T, V)
        
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            # Reshape for cross_entropy: needs (N, V) and (N,)
            logits_2d = logits.view(B * T, V)
            targets_1d = targets.view(B * T)
            loss = F.cross_entropy(logits_2d, targets_1d)
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # idx: (B, T) — starting context
        for _ in range(max_new_tokens):
            logits, _ = self(idx)           # (B, T, V)
            logits = logits[:, -1, :]       # (B, V) — last position only
            probs = F.softmax(logits, dim=-1)  # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


# ------------------------------------------------------------------ #
# Training Loop
# ------------------------------------------------------------------ #

@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    """Estimate loss on train and val sets without gradients."""
    out = {}
    model.eval()
    
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, cfg.device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    
    model.train()
    return out


def train():
    enc = tiktoken.get_encoding("gpt2")
    
    # Use a small public dataset for quick experimentation
    # Shakespeare — classic for LM demos
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    
    data = load_data(url, enc)
    
    # Train/val split (90/10)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    print(f"\nTrain tokens: {len(train_data):,}")
    print(f"Val tokens:   {len(val_data):,}")
    
    # Model
    model = BigramLanguageModel(cfg.vocab_size, cfg.embed_dim).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    
    # Training loop
    for iteration in range(cfg.max_iters):
        
        # Evaluate periodically
        if iteration % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg)
            print(f"Step {iteration:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")
        
        # Sample batch
        x, y = get_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
        
        # Forward pass
        logits, loss = model(x, y)
        
        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    
    print(f"\nFinal loss: {loss.item():.4f}")
    return model, enc


# ------------------------------------------------------------------ #
# Generation Demo
# ------------------------------------------------------------------ #

def generate_sample(model, enc, prompt="def ", max_tokens=100):
    model.eval()
    context = torch.tensor(enc.encode(prompt), dtype=torch.long).unsqueeze(0)
    context = context.to(cfg.device)
    
    output_ids = model.generate(context, max_new_tokens=max_tokens)
    output_ids = output_ids[0].tolist()
    
    print(f"\nPrompt: {repr(prompt)}")
    print(f"Generated:\n{enc.decode(output_ids)}")


if __name__ == "__main__":
    model, enc = train()
    generate_sample(model, enc)
```

---

## 4.6 Understanding the Training Loop

The training loop has exactly 5 steps that never change, regardless of model complexity:

```python
# ①  Sample a batch
x, y = get_batch(...)

# ②  Forward pass — compute predictions and loss
logits, loss = model(x, y)

# ③  Clear gradients from previous step
optimizer.zero_grad(set_to_none=True)

# ④  Backward pass — compute gradients via backprop
loss.backward()

# ⑤  Update weights using gradients
optimizer.step()
```

This loop is identical whether you're training a bigram model or GPT-4.

---

## 4.7 Math: Backpropagation

Backprop is the chain rule applied to a computation graph.

For the bigram model, the computation is:

$$\text{idx} \xrightarrow{E} \text{logits} \xrightarrow{\text{softmax}} P \xrightarrow{-\log} \mathcal{L}$$

**Chain rule:**

$$\frac{\partial \mathcal{L}}{\partial E_{ij}} = \frac{\partial \mathcal{L}}{\partial P} \cdot \frac{\partial P}{\partial \text{logits}} \cdot \frac{\partial \text{logits}}{\partial E_{ij}}$$

For cross-entropy + softmax, the gradient w.r.t. logits has a beautiful closed form:

$$\frac{\partial \mathcal{L}}{\partial \text{logit}_k} = P_k - \mathbb{1}[k = \text{target}]$$

**Intuition:** Gradient = predicted probability minus true probability. If model predicts 0.9 for the wrong class, gradient pushes that score down by 0.9. If correct class has probability 0.1, gradient pushes it up by $1 - 0.1 = 0.9$.

PyTorch's autograd computes all of this automatically when you call `loss.backward()`.

---

## 4.8 Math: AdamW Optimizer

Vanilla gradient descent: $\theta \leftarrow \theta - \eta \nabla \mathcal{L}$

**Problems:**
- Same learning rate for all parameters
- Sensitive to gradient scale
- Slow convergence in ravines

**Adam** (Adaptive Moment Estimation) maintains per-parameter statistics:

First moment (mean of gradients):
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$

Second moment (mean of squared gradients):
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

Bias correction (early steps: $m_0 = v_0 = 0$):
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

Parameter update:
$$\theta_t = \theta_{t-1} - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**AdamW** adds decoupled weight decay (L2 regularization):
$$\theta_t = \theta_{t-1} - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$

Typical hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\lambda = 0.01$

**Why AdamW over Adam?**
In plain Adam, weight decay is folded into the gradient and adapted per-parameter — this has wrong behavior. AdamW applies weight decay directly to weights, independent of gradient adaptation.

---

## 4.9 Interpreting the Loss

```python
import math

# Initial random loss (uniform over vocab)
vocab_size = 50257
random_loss = math.log(vocab_size)
print(f"Random baseline: {random_loss:.2f}")  # ~10.82

# What loss means:
for loss in [10.82, 7.0, 5.0, 4.0, 3.5, 3.0]:
    ppl = math.exp(loss)
    bits_per_token = loss / math.log(2)
    print(f"Loss {loss:.2f} | PPL {ppl:8.1f} | bits/token {bits_per_token:.2f}")
```

Output:
```
Random baseline: 10.82
Loss 10.82 | PPL  50257.0 | bits/token 15.61
Loss 7.00  | PPL   1096.6 | bits/token 10.10
Loss 5.00  | PPL    148.4 | bits/token  7.21
Loss 4.00  | PPL     54.6 | bits/token  5.77
Loss 3.50  | PPL     33.1 | bits/token  5.05
Loss 3.00  | PPL     20.1 | bits/token  4.33
```

A bigram model trained on Shakespeare typically reaches loss ~5–6. GPT-2 (117M) reaches ~3.3 on WebText.

---

## 4.10 Experiment: Watch Training Dynamics

```python
import matplotlib.pyplot as plt

train_losses = []
val_losses = []
steps = []

# Modify training loop to collect losses, then plot:
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(steps, train_losses, label='train')
plt.plot(steps, val_losses, label='val')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Training Curves')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(steps, [math.exp(l) for l in val_losses])
plt.xlabel('Step')
plt.ylabel('Perplexity')
plt.title('Validation Perplexity')

plt.tight_layout()
plt.savefig('bigram_training.png', dpi=150)
```

**Things to observe:**
- Does train loss keep decreasing after val loss plateaus? → Overfitting
- Is there a gap between train and val? → Overfitting
- Does loss decrease smoothly? → Learning rate might be too high if it's noisy

---

## 4.11 Limitations — Why We Need Attention

The bigram model fails because:

1. **Context of 1** — "def " → next token ignores the function name seen 3 tokens ago
2. **No composition** — can't combine information from multiple positions
3. **No long-range dependencies** — `if` and `return` can be many tokens apart

The entire rest of this curriculum is solving these problems.

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Bigram model | Predict next token from current token only |
| Training loop | Sample → forward → zero_grad → backward → step |
| Cross-entropy | $-\log P(\text{correct token})$ |
| AdamW | Adaptive per-parameter LR + decoupled weight decay |
| Perplexity | $e^{\text{loss}}$ — interpretable quality metric |
| Overfitting | Train loss << val loss → model memorizing, not learning |

---

**Next:** [Chapter 05 — Attention Mechanism](./05_attention.md)
