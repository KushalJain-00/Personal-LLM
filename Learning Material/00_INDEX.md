# LLM From Scratch — Complete Curriculum

> Build a GPT-style language model from zero. Every concept explained, every equation derived, every line of code written by hand.

---

## Structure

Each chapter follows: **Concept → Math → Code → Experiment**

| # | Chapter | Topics |
|---|---------|--------|
| 01 | [What is a Language Model](./01_what_is_a_language_model.md) | Probability, next-token prediction, generation loop |
| 02 | [Tokenization & BPE](./02_tokenization_bpe.md) | Characters vs tokens, BPE algorithm, build your own tokenizer |
| 03 | [Embeddings](./03_embeddings.md) | Vector spaces, lookup tables, positional encoding |
| 04 | [Bigram Model](./04_bigram_model.md) | Simplest LM, training loop, cross-entropy loss |
| 05 | [Attention Mechanism](./05_attention.md) | Scaled dot-product attention, keys/queries/values, masking |
| 06 | [Multi-Head Attention](./06_multihead_attention.md) | Why multiple heads, concatenation, projection |
| 07 | [Transformer Block](./07_transformer_block.md) | LayerNorm, Feed-forward network, residual connections |
| 08 | [Full GPT Architecture](./08_gpt_architecture.md) | Stacking blocks, weight tying, parameter count |
| 09 | [Training](./09_training.md) | Backprop, AdamW, learning rate scheduling, overfitting |
| 10 | [Inference & Sampling](./10_inference_sampling.md) | Temperature, top-k, top-p, greedy vs sampling |
| 11 | [Scaling & Optimization](./11_scaling_optimization.md) | Mixed precision, gradient checkpointing, batch size |
| 12 | [Fine-Tuning with LoRA](./12_finetuning_lora.md) | LoRA math, adapters, training on domain data |

---

## Prerequisites

- Python 3.10+
- PyTorch 2.x
- Basic Python fluency

```bash
pip install torch numpy matplotlib tiktoken
```

---

## Philosophy

> We don't use HuggingFace Transformers. We don't import pre-built attention layers.  
> Every tensor operation is written and understood before we move on.

---

## Final Output

By Chapter 10 you will have:
- A working GPT (~10M params) trained on real text
- Full understanding of every architectural decision
- A launchpad to fine-tune any open model with LoRA
