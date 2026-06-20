import math

vocab_size = 50257
random_loss = math.log(vocab_size)
random_ppl = math.exp(random_loss)

print(f"Random loss: {random_loss:.4f}")
print(f"Random perplexity: {random_ppl:.4f}")

char_vovab_size = 65
char_random_loss = math.log(char_vovab_size)
char_random_ppl = math.exp(char_random_loss)

print(f"Random loss (char-level): {char_random_loss:.4f}")
print(f"Random perplexity (char-level): {char_random_ppl:.4f}")