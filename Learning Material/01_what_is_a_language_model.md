# Chapter 01 — What Is a Language Model?

---

## 1.1 The Core Idea

A language model answers exactly one question:

> **Given everything said so far, what comes next?**

That's the entire job. GPT-4, Gemini, Claude — all of them are sophisticated versions of this single idea. The differences are scale, data, and architectural refinements — not the fundamental task.

Formally, a language model learns the **probability distribution** over sequences of tokens:

$$P(x_1, x_2, x_3, \dots, x_T)$$

Using the **chain rule of probability**, this decomposes into:

$$P(x_1, x_2, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

So the model's job at each step $t$ is:

$$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

> **Read:** Probability of the next token $x_t$, given all previous tokens as context.

---

## 1.2 Why This Formulation is Powerful

This is called **autoregressive modeling**. It's powerful because:

1. **No labels needed** — the next token in any text IS the label. Every book, website, codebase is free training data.
2. **Generation is natural** — sample $x_t$, append it to context, predict $x_{t+1}$, repeat.
3. **Compression = understanding** — to predict text well, the model must learn grammar, facts, reasoning, style. Prediction forces representation.

---

## 1.3 The Generation Loop

At inference time, text is generated as follows:

```
context = [x_1, x_2, ..., x_t]
          ↓
  model outputs logits over vocabulary
          ↓
  apply softmax → probability distribution
          ↓
  sample next token x_{t+1}
          ↓
  append to context → repeat
```

**Logits** are raw unnormalized scores — one per vocabulary token. Softmax converts them to probabilities.

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

The output is a vector where each value is the probability of that token being next.

---

## 1.4 Math: Probability Foundations

### Joint vs Conditional Probability

- **Joint:** $P(A \cap B)$ — probability that both A and B occur
- **Conditional:** $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ — probability of A given B already happened

### Chain Rule

For a sequence of 3 tokens:

$$P(x_1, x_2, x_3) = P(x_1) \cdot P(x_2 \mid x_1) \cdot P(x_3 \mid x_1, x_2)$$

Generalizing to T tokens:

$$P(x_{1:T}) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

This is exactly what a GPT-style model computes — for every position in parallel during training.

### Why Log Probabilities?

Products of many small probabilities underflow to zero numerically. We use **log probabilities** instead:

$$\log P(x_{1:T}) = \sum_{t=1}^{T} \log P(x_t \mid x_{<t})$$

Products become sums. This is numerically stable and also maps naturally to the **cross-entropy loss**.

---

## 1.5 The Loss Function: Cross-Entropy

During training, we want the model's predicted distribution to match the true distribution (i.e., the actual next token).

**Cross-entropy loss** for a single prediction:

$$\mathcal{L} = -\log P(x_t^{\text{true}} \mid x_{<t})$$

For a sequence of T tokens:

$$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P(x_t \mid x_{<t})$$

**Intuition:** We're penalizing the model for assigning low probability to the correct token. If the model is very confident and correct, $P \approx 1$, $\log P \approx 0$, loss ≈ 0. If wrong or uncertain, loss is high.

### Perplexity

Perplexity is the standard metric for language models:

$$\text{PPL} = e^{\mathcal{L}} = e^{-\frac{1}{T}\sum \log P(x_t \mid x_{<t})}$$

- PPL = 1: perfect model (impossible)
- PPL = V (vocab size): model is guessing randomly
- GPT-2 on WebText: ~18–35 depending on model size
- Lower is better

---

## 1.6 N-gram Models — The Predecessor

Before neural LMs, people used **n-gram models**: count co-occurrences in a corpus and estimate probabilities by frequency.

**Bigram model:**

$$P(x_t \mid x_{t-1}) \approx \frac{\text{count}(x_{t-1}, x_t)}{\text{count}(x_{t-1})}$$

**Problems:**
- Can only see $n-1$ tokens of context (typically 2–5)
- Sparse: most n-grams never appear in training data
- No generalization across similar words

Neural LMs solve all three. We'll build a bigram model in Chapter 4 as our baseline.

---

## 1.7 What a Neural LM Actually Does

Instead of counting, a neural LM learns a **function** $f_\theta$:

$$f_\theta(x_1, x_2, \dots, x_{t-1}) \rightarrow \text{logits} \in \mathbb{R}^{|V|}$$

Where $|V|$ is vocabulary size. The function is parameterized by weights $\theta$ (all the numbers in the model). Training adjusts $\theta$ to minimize cross-entropy loss over the training corpus.

The transformer architecture — which we build from scratch — is a specific design of this function $f_\theta$ that:
- Can attend to any position in the context (not just n-1 tokens back)
- Processes all positions **in parallel** (unlike RNNs)
- Scales efficiently with data and compute

---

## 1.8 Code: Minimal Language Model Interface

```python
import torch
import torch.nn as nn
from torch.nn import functional as F

# This is the abstract interface ALL our models will follow
class LanguageModel(nn.Module):
    def forward(self, idx, targets=None):
        """
        idx:     (B, T) tensor of token indices
        targets: (B, T) tensor of target token indices (optional, for training)
        
        Returns:
            logits: (B, T, V) — raw scores over vocabulary for each position
            loss:   scalar cross-entropy loss (None if targets not provided)
        """
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        idx: (B, T) conditioning context
        Autoregressively generates max_new_tokens new tokens.
        """
        for _ in range(max_new_tokens):
            # Crop context if needed (model has fixed context length)
            idx_cond = idx[:, -self.config.block_size:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            
            # Take logits at the last time step only
            logits = logits[:, -1, :]  # (B, V)
            
            # Apply temperature
            logits = logits / temperature
            
            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Softmax → probabilities
            probs = F.softmax(logits, dim=-1)  # (B, V)
            
            # Sample
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        
        return idx
```

**Shapes matter.** Throughout this curriculum, every tensor has explicit shape comments:
- `B` = batch size (number of sequences processed in parallel)
- `T` = sequence length (number of tokens)
- `V` = vocabulary size
- `C` = embedding dimension (channels)

---

## 1.9 Experiment: Estimate Your Random Baseline

Before training anything, compute the random baseline loss:

```python
import math

vocab_size = 50257  # GPT-2 vocab size

# A random model assigns equal probability to all tokens
random_loss = math.log(vocab_size)
random_ppl = math.exp(random_loss)

print(f"Random baseline loss: {random_loss:.4f}")   # ~10.82
print(f"Random baseline PPL:  {random_ppl:.1f}")    # ~50257

# A character-level model over ASCII
char_vocab = 65  # a-z, A-Z, digits, punctuation
char_random_loss = math.log(char_vocab)
print(f"Char random loss: {char_random_loss:.4f}")  # ~4.17
```

Any model we train must beat these numbers to have learned anything.

---

## Summary

| Concept | Key Idea |
|---------|----------|
| Language model | Predict $P(x_t \mid x_{<t})$ |
| Autoregressive | Generate by sampling, appending, repeating |
| Cross-entropy loss | $-\log P(\text{correct token})$ |
| Perplexity | $e^{\text{loss}}$ — interpretable metric |
| Logits | Raw scores before softmax |
| Chain rule | Joint probability = product of conditionals |

---

**Next:** [Chapter 02 — Tokenization & BPE](./02_tokenization_bpe.md)
