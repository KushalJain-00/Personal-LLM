# Chapter 10 — Inference & Sampling

---

## 10.1 From Logits to Text

The model outputs **logits** — raw unnormalized scores over the vocabulary at each position. To generate text, we convert logits to a probability distribution and sample from it.

The choice of *how* to sample dramatically affects output quality.

---

## 10.2 Greedy Decoding

Always pick the highest-probability token:

$$x_{t+1} = \arg\max_v P(v \mid x_{1:t})$$

**Problem:** Locally optimal choices lead to globally bad sequences. Once the model commits to a slightly wrong path, it can't recover.

```python
# Greedy
idx_next = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
```

Output tends to be repetitive and degenerate ("the the the...").

---

## 10.3 Temperature Sampling

Divide logits by temperature $\tau$ before softmax:

$$P_\tau(v) = \frac{e^{z_v / \tau}}{\sum_j e^{z_j / \tau}}$$

- $\tau \to 0$: approaches greedy (peaks sharper)
- $\tau = 1$: original distribution
- $\tau > 1$: flatter distribution, more random
- $\tau \to \infty$: uniform distribution

**Math:** Temperature scales the entropy of the distribution.

$$H(P_\tau) = -\sum_v P_\tau(v) \log P_\tau(v)$$

As $\tau$ increases, entropy increases — more surprising token choices.

---

## 10.4 Top-k Sampling

Keep only the top-$k$ tokens, redistribute probability mass:

$$P_k(v) = \begin{cases}
\frac{P(v)}{\sum_{v' \in \text{Top}k} P(v')} & v \in \text{Top-}k \\
0 & \text{otherwise}
\end{cases}$$

**Effect:** Prevents sampling from the long tail of unlikely tokens. GPT-2 paper used $k=40$.

**Problem:** Fixed $k$ doesn't adapt to context. When the model is very uncertain (flat distribution), top-40 might still include many bad tokens. When very confident (one obvious next token), top-40 includes many bad alternatives.

---

## 10.5 Top-p (Nucleus) Sampling

Instead of fixed $k$, keep the smallest set of tokens whose cumulative probability exceeds $p$:

$$\text{Top-}p = \{v : \sum_{v' : P(v') \geq P(v)} P(v') \leq p\}$$

- When model is confident: nucleus is small (few tokens needed to reach $p$)
- When model is uncertain: nucleus is large (many tokens needed)

This adapts the effective vocabulary to the model's certainty. $p = 0.9$ or $p = 0.95$ are common values.

---

## 10.6 Repetition Penalty

Models often repeat phrases. Apply a penalty to already-generated tokens:

$$z_v' = \begin{cases}
z_v / \text{penalty} & v \in \text{generated tokens} \\
z_v & \text{otherwise}
\end{cases}$$

Typical penalty: 1.1–1.3.

---

## 10.7 Code: Complete Inference Engine

```python
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional
import tiktoken

@dataclass
class SamplingConfig:
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: Optional[int] = 50
    top_p: Optional[float] = 0.9
    repetition_penalty: float = 1.0
    stop_tokens: Optional[list] = None  # stop generation at these token IDs


class InferenceEngine:
    def __init__(self, model, enc, device='cpu'):
        self.model = model
        self.enc = enc
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def generate(self, prompt: str, cfg: SamplingConfig) -> str:
        # Encode prompt
        input_ids = self.enc.encode(prompt)
        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
        generated = list(input_ids)
        
        for step in range(cfg.max_new_tokens):
            # Crop to model's context window
            context = idx if idx.size(1) <= self.model.config.block_size else idx[:, -self.model.config.block_size:]
            
            # Forward pass — only need last position logits
            logits, _ = self.model(context)
            logits = logits[:, -1, :]  # (1, V)
            
            # Apply repetition penalty
            if cfg.repetition_penalty != 1.0:
                for token_id in set(generated):
                    if logits[0, token_id] < 0:
                        logits[0, token_id] *= cfg.repetition_penalty
                    else:
                        logits[0, token_id] /= cfg.repetition_penalty
            
            # Apply temperature
            logits = logits / max(cfg.temperature, 1e-8)
            
            # Top-k filtering
            if cfg.top_k is not None and cfg.top_k > 0:
                k = min(cfg.top_k, logits.size(-1))
                top_k_values, _ = torch.topk(logits, k)
                threshold = top_k_values[:, -1:].expand_as(logits)
                logits = logits.masked_fill(logits < threshold, float('-inf'))
            
            # Top-p (nucleus) filtering
            if cfg.top_p is not None and cfg.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                # Remove tokens where cumulative prob exceeds top_p
                # Shift right to keep at least one token above threshold
                sorted_remove = cumulative_probs - sorted_probs > cfg.top_p
                sorted_logits[sorted_remove] = float('-inf')
                
                # Scatter back to original indexing
                logits = torch.zeros_like(logits).scatter_(1, sorted_indices, sorted_logits)
            
            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            
            token_id = next_token.item()
            generated.append(token_id)
            
            # Check stop tokens
            if cfg.stop_tokens and token_id in cfg.stop_tokens:
                break
            
            idx = torch.cat([idx, next_token], dim=1)
        
        return self.enc.decode(generated)
    
    def interactive(self):
        """REPL for interactive generation."""
        print("Interactive generation (Ctrl+C to exit)")
        print("=" * 50)
        
        while True:
            try:
                prompt = input("\nPrompt: ")
                cfg = SamplingConfig(
                    max_new_tokens=200,
                    temperature=0.8,
                    top_k=50,
                    top_p=0.9,
                )
                output = self.generate(prompt, cfg)
                print(f"\nOutput:\n{output}")
            except KeyboardInterrupt:
                break


# ------------------------------------------------------------------ #
# Sampling strategy comparison
# ------------------------------------------------------------------ #

def compare_sampling_strategies(engine: InferenceEngine, prompt: str):
    """Generate with multiple strategies and compare."""
    
    strategies = {
        "Greedy (T=0.01)":    SamplingConfig(temperature=0.01, top_k=None, top_p=None),
        "Temp=0.5":           SamplingConfig(temperature=0.5,  top_k=None, top_p=None),
        "Temp=1.0":           SamplingConfig(temperature=1.0,  top_k=None, top_p=None),
        "Temp=1.5":           SamplingConfig(temperature=1.5,  top_k=None, top_p=None),
        "Top-k=10":           SamplingConfig(temperature=1.0,  top_k=10,   top_p=None),
        "Top-k=50":           SamplingConfig(temperature=1.0,  top_k=50,   top_p=None),
        "Top-p=0.9":          SamplingConfig(temperature=1.0,  top_k=None, top_p=0.9),
        "Top-k=50 + T=0.8":   SamplingConfig(temperature=0.8,  top_k=50,   top_p=None),
    }
    
    print(f"Prompt: {repr(prompt)}\n{'='*60}")
    
    for name, cfg in strategies.items():
        cfg.max_new_tokens = 80
        output = engine.generate(prompt, cfg)
        continuation = output[len(prompt):]
        print(f"\n[{name}]")
        print(continuation[:200])
        print("-" * 40)


# ------------------------------------------------------------------ #
# Perplexity on a reference text
# ------------------------------------------------------------------ #

@torch.no_grad()
def compute_perplexity(model, text: str, enc, device: str, block_size: int = 512) -> float:
    """Compute perplexity of model on a given text."""
    model.eval()
    
    tokens = enc.encode(text)
    total_loss = 0.0
    total_tokens = 0
    
    for i in range(0, len(tokens) - 1, block_size):
        chunk = tokens[i:i + block_size + 1]
        if len(chunk) < 2:
            break
        
        x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([chunk[1:]],  dtype=torch.long, device=device)
        
        _, loss = model(x, y)
        
        n = x.size(1)
        total_loss += loss.item() * n
        total_tokens += n
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return perplexity


# ------------------------------------------------------------------ #
# Token probability visualization
# ------------------------------------------------------------------ #

def show_token_probabilities(model, enc, prompt: str, top_n: int = 10, device: str = 'cpu'):
    """Show top-N next token probabilities for a given prompt."""
    model.eval()
    
    input_ids = enc.encode(prompt)
    x = torch.tensor([input_ids], dtype=torch.long, device=device)
    
    with torch.no_grad():
        logits, _ = model(x)
    
    logits = logits[0, -1, :]  # (V,)
    probs = F.softmax(logits, dim=-1)
    
    top_probs, top_ids = torch.topk(probs, top_n)
    
    print(f"\nTop {top_n} predictions after: {repr(prompt)}")
    print(f"{'Token':<20} {'Prob':>8} {'Logit':>8}")
    print("-" * 40)
    
    for prob, token_id in zip(top_probs.tolist(), top_ids.tolist()):
        token_str = enc.decode([token_id])
        logit = logits[token_id].item()
        print(f"{repr(token_str):<20} {prob:>8.4f} {logit:>8.3f}")


if __name__ == "__main__":
    import math
    
    # Load trained model
    checkpoint = torch.load("checkpoints/best_model.pt", map_location='cpu')
    
    from chapter_08 import GPT
    model = GPT(checkpoint['config'])
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    enc = tiktoken.get_encoding("gpt2")
    engine = InferenceEngine(model, enc)
    
    # Show probabilities
    show_token_probabilities(model, enc, "def fibonacci(")
    
    # Compare strategies
    compare_sampling_strategies(engine, "def fibonacci(n):")
    
    # Compute perplexity on held-out text
    test_text = "To be or not to be, that is the question"
    ppl = compute_perplexity(model, test_text, enc, 'cpu')
    print(f"\nPerplexity on test text: {ppl:.2f}")
```

---

## 10.8 Effect of Sampling Parameters — Visual Guide

```
Temperature effect on distribution:
         τ = 0.5              τ = 1.0              τ = 2.0
P  ████                  ██                   █
r  ███                   █                    █
o  ██                    █                    █
b  █                     █                    █
s  █                     █                    █
   def fn class var ...   def fn class var ...  def fn class var ...
   (very peaked)          (balanced)           (very flat)

Top-k effect (k=3):
Before:  [0.5, 0.3, 0.1, 0.05, 0.03, 0.02, ...]
After:   [0.56, 0.33, 0.11, 0.0, 0.0, 0.0, ...]  ← renormalized

Top-p effect (p=0.9):
Sorted:  [0.5, 0.3, 0.15, 0.03, 0.01, ...]
Cumsum:  [0.5, 0.8, 0.95, ...]
Nucleus: first 3 tokens (cumsum reaches 0.9 at token 3)
```

---

## 10.9 KV Cache — Fast Inference

During generation, we compute attention for the same tokens repeatedly. The KV cache stores key/value pairs so we only compute new tokens:

```
Without cache:
  Step 1: attend over [t1]             → compute K,V for t1
  Step 2: attend over [t1, t2]         → recompute K,V for t1, compute for t2
  Step 3: attend over [t1, t2, t3]     → recompute all...
  O(T²) total computation

With KV cache:
  Step 1: compute K,V for t1, store
  Step 2: compute K,V for t2, append to cache, attend
  Step 3: compute K,V for t3, append to cache, attend
  O(T) total computation
```

KV cache implementation is straightforward but requires careful tensor management. For production inference (serving a model on Pi), implement this — it gives 10–50x speedup for long contexts.

---

## Summary

| Technique | When to Use | Typical Value |
|-----------|-------------|---------------|
| Temperature | Always | 0.7–1.0 |
| Top-k | General use | 40–100 |
| Top-p | Preferred over top-k | 0.9–0.95 |
| Repetition penalty | If output repeats | 1.1–1.3 |
| Greedy | When determinism needed | — |
| KV cache | Production inference | Always |

---

**Next:** [Chapter 11 — Scaling & Optimization](./11_scaling_optimization.md)
