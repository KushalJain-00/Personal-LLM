# Chapter 02 — Tokenization & BPE

---

## 2.1 Why Tokenization Exists

Models operate on fixed-size integer vocabularies. Raw text is variable-length Unicode. Tokenization is the bridge.

Three options:

| Method | Vocab Size | Sequence Length | Problems |
|--------|-----------|-----------------|----------|
| Character-level | ~100 | Very long | Poor word-level patterns |
| Word-level | 100k–1M+ | Short | OOV words, morphology missed |
| Subword (BPE) | 30k–100k | Medium | Best of both |

BPE (Byte Pair Encoding) is used by GPT-2, GPT-4, LLaMA, and most modern LLMs.

---

## 2.2 Byte Pair Encoding — The Algorithm

BPE was originally a data compression algorithm. Applied to text:

**Core idea:** Repeatedly merge the most frequent pair of adjacent tokens until vocabulary is full.

### Algorithm

```
Input: corpus of text, desired vocab size V

1. Start with character vocabulary (every byte = one token)
2. Count frequency of all adjacent token pairs in corpus
3. Merge the most frequent pair → new token
4. Update corpus with merged token
5. Repeat steps 2–4 until vocab size = V
```

### Worked Example

Corpus: `"low low low lowest newest"`

Initial tokens (characters + special end-of-word `</w>`):
```
l o w </w>    (×3)
l o w e s t </w>    (×1)
n e w e s t </w>    (×1)
```

**Iteration 1:** Most frequent pair = `(e, s)` → merge to `es`
```
l o w </w>    (×3)
l o w es t </w>    (×1)
n e w es t </w>    (×1)
```

**Iteration 2:** Most frequent pair = `(es, t)` → merge to `est`
```
l o w </w>    (×3)
l o w est </w>    (×1)
n e w est </w>    (×1)
```

**Iteration 3:** Most frequent pair = `(l, o)` → merge to `lo`
```
lo w </w>    (×3)
lo w est </w>    (×1)
n e w est </w>    (×1)
```

And so on. The algorithm builds a **merge table** — an ordered list of all merges. Encoding new text applies these merges in order.

---

## 2.3 Math: Information Theory View

Why does BPE work? It's connected to **entropy**.

**Shannon Entropy** of a distribution:

$$H = -\sum_i p_i \log_2 p_i$$

Higher entropy = more uncertainty = more bits needed to encode.

BPE greedily reduces the entropy of the token sequence by merging frequent pairs. Frequent co-occurrences carry less information per merge than rare ones — so merging them compresses the sequence efficiently.

The optimal tokenization minimizes:

$$\text{avg tokens per character} = \frac{\text{tokens in encoded corpus}}{\text{characters in raw corpus}}$$

GPT-4's tokenizer (cl100k_base) achieves ~0.25–0.35 tokens per character on English text.

---

## 2.4 Byte-Level BPE

GPT-2 uses **byte-level BPE** — start from raw bytes (0–255) instead of characters. This means:

- No unknown tokens — every possible byte sequence can be encoded
- Works on any language, any script, any binary data
- Vocab starts at 256 bytes, merges build up to 50,257

This is why GPT-2/GPT-4 never fail to tokenize any input.

---

## 2.5 Code: Build a BPE Tokenizer from Scratch

```python
import re
from collections import defaultdict, Counter

class BPETokenizer:
    def __init__(self):
        self.merges = {}       # (pair) -> merged_token
        self.vocab = {}        # token_str -> token_id
        self.inverse_vocab = {}  # token_id -> token_str

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def _get_word_freqs(self, corpus: str) -> dict:
        """Split corpus into space-separated words, count frequencies.
        Each word is stored as tuple of characters + '</w>' end marker."""
        word_freqs = defaultdict(int)
        for word in corpus.split():
            word_freqs[' '.join(list(word)) + ' </w>'] += 1
        return dict(word_freqs)

    def _get_pair_freqs(self, word_freqs: dict) -> Counter:
        """Count frequency of every adjacent pair across all words."""
        pairs = Counter()
        for word, freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs

    def _merge_pair(self, pair: tuple, word_freqs: dict) -> dict:
        """Apply one merge operation to the entire word_freqs dict."""
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)
        
        for word, freq in word_freqs.items():
            new_word = word.replace(bigram, replacement)
            new_word_freqs[new_word] = freq
        
        return new_word_freqs

    def train(self, corpus: str, vocab_size: int, verbose: bool = False):
        """Train BPE on corpus until vocab reaches vocab_size."""
        
        # Initialize with all unique characters
        all_chars = set(corpus) | {'</w>'}
        self.vocab = {ch: i for i, ch in enumerate(sorted(all_chars))}
        self.inverse_vocab = {i: ch for ch, i in self.vocab.items()}
        
        word_freqs = self._get_word_freqs(corpus)
        
        num_merges = vocab_size - len(self.vocab)
        
        for merge_idx in range(num_merges):
            pairs = self._get_pair_freqs(word_freqs)
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            best_freq = pairs[best_pair]
            
            # Merge
            word_freqs = self._merge_pair(best_pair, word_freqs)
            merged = ''.join(best_pair)
            
            # Add to vocab
            new_id = len(self.vocab)
            self.vocab[merged] = new_id
            self.inverse_vocab[new_id] = merged
            self.merges[best_pair] = merged
            
            if verbose:
                print(f"Merge {merge_idx+1:4d}: {best_pair} → '{merged}' (freq={best_freq})")
        
        print(f"Final vocab size: {len(self.vocab)}")

    # ------------------------------------------------------------------ #
    # Encoding
    # ------------------------------------------------------------------ #

    def _tokenize_word(self, word: str) -> list:
        """Apply learned merges to a single word."""
        symbols = list(word) + ['</w>']
        
        # Apply merges in order they were learned
        for pair, merged in self.merges.items():
            i = 0
            while i < len(symbols) - 1:
                if symbols[i] == pair[0] and symbols[i+1] == pair[1]:
                    symbols = symbols[:i] + [merged] + symbols[i+2:]
                else:
                    i += 1
        
        return symbols

    def encode(self, text: str) -> list[int]:
        """Encode text to list of token IDs."""
        tokens = []
        for word in text.split():
            word_tokens = self._tokenize_word(word)
            for t in word_tokens:
                if t in self.vocab:
                    tokens.append(self.vocab[t])
                else:
                    # Fall back to character-by-character
                    for ch in t:
                        if ch in self.vocab:
                            tokens.append(self.vocab[ch])
        return tokens

    def decode(self, ids: list[int]) -> str:
        """Decode list of token IDs back to text."""
        tokens = [self.inverse_vocab[i] for i in ids]
        text = ' '.join(tokens)
        # Remove end-of-word markers and clean up spaces
        text = text.replace(' </w>', ' ').replace('</w>', '').strip()
        return text


# ------------------------------------------------------------------ #
# Demo
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    corpus = """
    low lower lowest new newer newest
    help helper helpful helping helped
    run runner running runs
    code coder coding coded codes
    learn learner learning learned
    """
    
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=100, verbose=True)
    
    test = "lower newest helper"
    ids = tokenizer.encode(test)
    decoded = tokenizer.decode(ids)
    
    print(f"\nInput:   '{test}'")
    print(f"Encoded: {ids}")
    print(f"Tokens:  {[tokenizer.inverse_vocab[i] for i in ids]}")
    print(f"Decoded: '{decoded}'")
```

---

## 2.6 Using tiktoken (GPT-2/4 Tokenizer)

For the actual GPT-2 tokenizer used in our training experiments:

```python
import tiktoken

# Load GPT-2 tokenizer (50,257 tokens)
enc = tiktoken.get_encoding("gpt2")

text = "def fibonacci(n):\n    if n <= 1:\n        return n"

tokens = enc.encode(text)
print(f"Token IDs: {tokens}")
print(f"Num tokens: {len(tokens)}")

# Decode individual tokens to see what they represent
for token_id in tokens:
    token_str = enc.decode([token_id])
    print(f"  {token_id:6d} → {repr(token_str)}")

# Decode back
decoded = enc.decode(tokens)
print(f"\nDecoded: {decoded}")
assert decoded == text  # Lossless
```

**Sample output for Python code:**
```
   4299 → 'def'
    24936 → ' fibonacci'
    7  → '('
    77 → 'n'
    ...
```

Notice: spaces are part of tokens. `' fibonacci'` (with leading space) is one token.

---

## 2.7 Positional Implications of Tokenization

Different tokenizations affect model behavior:

```python
# These tokenize VERY differently
enc.encode("100")      # [1, 0, 0] or [100]? → [3064]  (one token)
enc.encode("1000")     # → [one thousand] ?  → [a thousand]? → [12825] (one token)  
enc.encode("10000")    # → [22186] (one token)
enc.encode("999999")   # → [4089, 3534] (TWO tokens — splits at 999|999)

# Arithmetic is harder when numbers split oddly
enc.encode("12345678") # → [1234, 5678] — model must carry across token boundary
```

This is a real limitation — arithmetic in transformers is partly hard because of tokenization, not just architecture.

---

## 2.8 Experiment: Tokenization Statistics

```python
import tiktoken
import matplotlib.pyplot as plt

enc = tiktoken.get_encoding("gpt2")

samples = {
    "English prose": "The quick brown fox jumps over the lazy dog",
    "Python code": "def add(a, b):\n    return a + b",
    "JSON": '{"name": "kushal", "age": 25, "city": "surat"}',
    "Markdown": "## Chapter 1\n\n- Item one\n- Item two",
    "Numbers": "1 2 3 100 1000 12345 999999",
    "Hindi (transliterated)": "namaste aap kaise hain",
}

print(f"{'Sample':<30} {'Chars':>6} {'Tokens':>7} {'Ratio':>7}")
print("-" * 55)
for name, text in samples.items():
    chars = len(text)
    tokens = len(enc.encode(text))
    ratio = chars / tokens
    print(f"{name:<30} {chars:>6} {tokens:>7} {ratio:>7.2f}")
```

Run this. Notice code tokenizes more efficiently than prose — GPT-2 was trained on web text, not code. GPT-4's tokenizer is much more efficient for code.

---

## 2.9 Special Tokens

Most tokenizers include special tokens beyond regular text:

| Token | ID (GPT-2) | Purpose |
|-------|------------|---------|
| `<\|endoftext\|>` | 50256 | Marks document boundaries |
| `<\|im_start\|>` | — | Chat format start (added in fine-tuning) |
| `<\|im_end\|>` | — | Chat format end |
| `[PAD]` | — | Padding (batch alignment) |

For our training, we'll use `<|endoftext|>` between documents.

---

## Summary

| Concept | Key Idea |
|---------|----------|
| BPE | Iteratively merge most frequent adjacent pairs |
| Byte-level BPE | Start from bytes — no unknown tokens |
| Merge table | Ordered list of learned merges |
| Tokenization ratio | Chars per token — efficiency metric |
| tiktoken | Fast Rust-based GPT tokenizer |

---

**Next:** [Chapter 03 — Embeddings](./03_embeddings.md)
