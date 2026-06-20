import tiktoken
import matplotlib.pyplot as plt

# Load GPT-2 tokenizer (50,257 tokens)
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