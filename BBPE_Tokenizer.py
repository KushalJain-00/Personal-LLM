import re
from collections import Counter , defaultdict
import matplotlib.pyplot as plt
import numpy as np

class BBPE_Tokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}
        self.inverse_vocab = {}
        self.byte_encode = {i: f"0x{i:02x}" for i in range(256)}
        self.byte_decode = {v: k for k, v in self.byte_encode.items()}
    
    def _get_word_freq(self , corpus : str) -> dict:
        word_freqs = defaultdict(int)
        for word in corpus.split():
            byte_tokens = []
            for byte in word.encode('utf-8'):
                byte_tokens.append(self.byte_encode[byte])
            word_freqs[' '.join(byte_tokens) + ' </w>'] += 1
        return dict(word_freqs)
    
    def _get_pair_freqs(self , word_freqs : dict) -> Counter:
        pairs = Counter()
        for word , freq in word_freqs.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs
    
    def _merge_pair(self , pair : tuple , word_freqs : dict) -> dict:
        new_word_freqs = {}
        bigram = ' '.join(pair)
        replacement = ''.join(pair)

        for word , freq in word_freqs.items():
            new_word = word.replace(bigram , replacement)
            new_word_freqs[new_word] = freq
        return new_word_freqs
    
    def train(self , corpus : str , vocab_size : int , verbose : bool = False):
        self.vocab = {v: i for i, v in self.byte_encode.items()}
        self.vocab['</w>'] = 256
        self.inverse_vocab = {i: ch for ch, i in self.vocab.items()}
        word_freqs = self._get_word_freq(corpus)
        num_merges = vocab_size - len(self.vocab)

        for merge_idx in range(num_merges):
            pairs = self._get_pair_freqs(word_freqs)
            if not pairs:
                break
            best_pair = max(pairs , key=pairs.get)
            best_freq = pairs[best_pair]
            word_freqs = self._merge_pair(best_pair , word_freqs)
            merged = ''.join(best_pair)

            new_id = len(self.vocab)
            self.vocab[merged] = new_id
            self.inverse_vocab[new_id] = merged
            self.merges[best_pair] = merged

            if verbose:
                print(f"Merge {merge_idx+1:4d}: {best_pair} -> '{merged}' (freq: {best_freq})")
        print(f"Final Vocab Size: {len(self.vocab)}")
    
    def _tokenize_word(self, word: str) -> list:
        symbols = [self.byte_encode[b] for b in word.encode('utf-8')] + ['</w>']

        for pair, merged in self.merges.items():
            i = 0
            while i < len(symbols) - 1:
                if symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                    symbols = symbols[:i] + [merged] + symbols[i + 2:]
                else:
                    i += 1
        return symbols
    
    def encode(self, text: str) -> list[int]:
        tokens = []
        for word in text.split():
            word_tokens = self._tokenize_word(word)
            for t in word_tokens:
                if t in self.vocab:
                    tokens.append(self.vocab[t])
                else:
                    # Token not in vocab — parse out individual byte chunks
                    i = 0
                    while i < len(t):
                        # Check for </w> marker first
                        if t[i:i+5] == '</w>':
                            if '</w>' in self.vocab:
                                tokens.append(self.vocab['</w>'])
                            i += 5
                        # Check for byte token "0x??"
                        elif t[i:i+2] == '0x' and i + 4 <= len(t):
                            byte_str = t[i:i+4]
                            if byte_str in self.vocab:
                                tokens.append(self.vocab[byte_str])
                            i += 4
                        else:
                            i += 1
        return tokens
    
    def decode(self, ids: list[int]) -> str:
        raw_tokens = [self.inverse_vocab[i] for i in ids]
        all_bytes = []

        for token in raw_tokens:
            # Parse each token string into individual byte values
            i = 0
            t = token
            while i < len(t):
                if t[i:i+5] == '</w>':
                    all_bytes.append(32)  # </w> = word boundary = space
                    i += 5
                elif t[i:i+2] == '0x' and i + 4 <= len(t):
                    byte_val = int(t[i:i+4], 16)
                    all_bytes.append(byte_val)
                    i += 4
                else:
                    i += 1
        # Convert byte list back to string
        result = bytes(all_bytes).decode('utf-8', errors='replace')
        return ' '.join(result.split()).strip()

def Plot_Merge_History(tokenizer):
    """
    Bar chart of every merge operation in order.
    Shows merge priority — tall bars = high frequency pairs merged first.
    """
    # Re-train capturing frequencies at each step
    merges_list = []
    word_freqs = tokenizer._get_word_freq(corpus)
    
    temp = BBPE_Tokenizer()
    all_chars = set(corpus) | {'</w>'}
    temp.vocab = {ch: i for i, ch in enumerate(sorted(all_chars))}
    word_freqs = temp._get_word_freq(corpus)

    for step in range(50):
        pairs = temp._get_pair_freqs(word_freqs)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        freq = pairs[best]
        merges_list.append((''.join(best), freq))
        word_freqs = temp._merge_pair(best, word_freqs)

    labels  = [m[0] for m in merges_list]
    freqs   = [m[1] for m in merges_list]
    colors  = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(labels)))

    fig, ax = plt.subplots(figsize=(16, 5))
    bars = ax.bar(range(len(labels)), freqs, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_xlabel('Merged Token')
    ax.set_ylabel('Frequency at Time of Merge')
    ax.set_title('BPE Merge History — Order and Frequency of Every Merge')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('merge_history.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Vocab_Growth(tokenizer):
    """
    Line chart showing vocab size at each merge step.
    Helps you decide where vocab_size should be set.
    """
    temp = BBPE_Tokenizer()
    all_chars = set(corpus) | {'</w>'}
    temp.vocab = {ch: i for i, ch in enumerate(sorted(all_chars))}
    word_freqs = temp._get_word_freq(corpus)

    base_size   = len(temp.vocab)
    vocab_sizes = [base_size]
    pair_freqs  = []

    for step in range(60):
        pairs = temp._get_pair_freqs(word_freqs)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        pair_freqs.append(pairs[best])
        word_freqs = temp._merge_pair(best, word_freqs)
        vocab_sizes.append(base_size + step + 1)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Top — vocab size growth
    ax1.plot(vocab_sizes, color='steelblue', linewidth=2, marker='o', markersize=3)
    ax1.axhline(100, color='tomato', linestyle='--', linewidth=1.2, label='vocab_size=100')
    ax1.set_ylabel('Vocabulary Size')
    ax1.set_title('Vocabulary Growth vs Merge Steps')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Bottom — frequency of best pair at each step (diminishing returns)
    ax2.plot(pair_freqs, color='seagreen', linewidth=2, marker='o', markersize=3)
    ax2.set_xlabel('Merge Step')
    ax2.set_ylabel('Best Pair Frequency')
    ax2.set_title('Best Pair Frequency per Step — Diminishing Returns')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('vocab_growth.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Token_Length_Distribution(tokenizer):
    """
    Histogram of token lengths in the learned vocabulary.
    Single chars vs multi-char subwords vs full words.
    """
    tokens  = list(tokenizer.vocab.keys())
    lengths = [len(t.replace('</w>', '')) for t in tokens]

    # Categorize
    single   = [t for t in tokens if len(t.replace('</w>','')) == 1]
    subwords = [t for t in tokens if 1 < len(t.replace('</w>','')) < 6]
    words    = [t for t in tokens if len(t.replace('</w>','')) >= 6]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(lengths, bins=range(1, max(lengths)+2), color='steelblue',
             edgecolor='white', linewidth=0.8, align='left')
    ax1.set_xlabel('Token Length (characters)')
    ax1.set_ylabel('Count')
    ax1.set_title('Token Length Distribution')
    ax1.grid(True, alpha=0.3, axis='y')

    # Pie — category breakdown
    sizes  = [len(single), len(subwords), len(words)]
    labels = [f'Single char\n({len(single)})',
              f'Subword 2-5\n({len(subwords)})',
              f'Full word 6+\n({len(words)})']
    colors = ['#5b9bd5', '#70ad47', '#ed7d31']
    ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 11})
    ax2.set_title('Vocabulary Composition')

    plt.suptitle('Learned Vocabulary — Token Length Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig('token_lengths.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Word_Segmentation(tokenizer, words=None):
    """
    For each word, shows the token segments as colored blocks.
    The most intuitive plot — directly shows what BPE does.
    """
    if words is None:
        words = ['lowest', 'helper', 'running', 'coded',
                 'learning', 'newer', 'runner', 'helpful']

    fig, axes = plt.subplots(len(words), 1, figsize=(14, len(words) * 0.9 + 1))
    cmap = plt.cm.tab20

    for ax, word in zip(axes, words):
        tokens  = tokenizer._tokenize_word(word)
        n       = len(tokens)
        colors  = [cmap(i / max(n, 1)) for i in range(n)]
        x_start = 0

        for i, (tok, col) in enumerate(zip(tokens, colors)):
            display = tok.replace('</w>', '▪')   # mark word-end token
            width   = max(len(display) * 0.12, 0.15)
            ax.barh(0, width, left=x_start, color=col,
                    edgecolor='white', linewidth=1.5, height=0.6)
            ax.text(x_start + width/2, 0, display,
                    ha='center', va='center', fontsize=11, fontweight='bold',
                    color='white')
            x_start += width

        ax.set_xlim(0, x_start + 0.05)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.set_ylabel(word, rotation=0, labelpad=60,
                      fontsize=11, va='center')
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.suptitle('BPE Word Segmentation — How Each Word Gets Tokenized',
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig('word_segmentation.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Compression(tokenizer, corpus):
    """
    Compares token count at character level vs BPE level per word.
    Higher compression = BPE learned meaningful subwords.
    """
    words = list(set(corpus.split()))
    char_counts = []
    bpe_counts  = []

    for word in words:
        char_counts.append(len(word) + 1)          # +1 for </w>
        bpe_counts.append(len(tokenizer._tokenize_word(word)))

    ratios = [c/b for c, b in zip(char_counts, bpe_counts)]

    x = np.arange(len(words))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9))

    # Grouped bar — char vs BPE token count
    ax1.bar(x - width/2, char_counts, width, label='Char-level tokens',
            color='tomato', alpha=0.85, edgecolor='white')
    ax1.bar(x + width/2, bpe_counts,  width, label='BPE tokens',
            color='steelblue', alpha=0.85, edgecolor='white')
    ax1.set_xticks(x)
    ax1.set_xticklabels(words, rotation=45, ha='right')
    ax1.set_ylabel('Token Count')
    ax1.set_title('Character-level vs BPE Token Count per Word')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Compression ratio
    bar_colors = ['seagreen' if r > 1.5 else 'steelblue' for r in ratios]
    ax2.bar(words, ratios, color=bar_colors, edgecolor='white', linewidth=0.8)
    ax2.axhline(1.0, color='tomato', linestyle='--', linewidth=1.2,
                label='No compression (ratio = 1)')
    ax2.set_xticklabels(words, rotation=45, ha='right')
    ax2.set_ylabel('Compression Ratio (char / BPE)')
    ax2.set_title('Compression Ratio per Word — Green = High Compression')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle('BPE Compression Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig('compression.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Token_Cooccurrence(tokenizer, corpus):
    """
    Heatmap of which tokens appear next to each other.
    Reveals the bigram structure BPE learned to exploit.
    """
    from collections import Counter

    # Get top N most frequent tokens (excluding single chars for clarity)
    all_tokens = []
    for word in corpus.split():
        all_tokens.extend(tokenizer._tokenize_word(word))

    freq      = Counter(all_tokens)
    top_toks  = [t for t, _ in freq.most_common(20)
                 if len(t.replace('</w>','')) > 1][:15]

    matrix = np.zeros((len(top_toks), len(top_toks)))

    for word in corpus.split():
        toks = tokenizer._tokenize_word(word)
        for i in range(len(toks) - 1):
            if toks[i] in top_toks and toks[i+1] in top_toks:
                a = top_toks.index(toks[i])
                b = top_toks.index(toks[i+1])
                matrix[a][b] += 1
                matrix[b][a] += 1

    labels = [t.replace('</w>', '▪') for t in top_toks]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, ax=ax, label='Co-occurrence Count')
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i][j] > 0:
                ax.text(j, i, int(matrix[i][j]),
                        ha='center', va='center', fontsize=9,
                        color='black' if matrix[i][j] < matrix.max()*0.6 else 'white')

    ax.set_title('Token Co-occurrence Matrix — Which Tokens Appear Together?')
    plt.tight_layout()
    plt.savefig('cooccurrence.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Suffix_Patterns(tokenizer):
    """
    Groups learned tokens by suffix pattern.
    If BPE is working well, it should discover 'er', 'ing', 'ed', 'est' etc.
    as standalone tokens — real English morphemes.
    """
    suffixes = ['er', 'ing', 'ed', 'est', 'en', 'ly', 'ful', 'help',
                'run', 'cod', 'learn', 'new', 'low']
    
    groups   = {s: [] for s in suffixes}
    other    = []

    for token in tokenizer.vocab.keys():
        clean = token.replace('</w>', '')
        matched = False
        for suf in suffixes:
            if suf in clean and len(clean) > 1:
                groups[suf].append(token)
                matched = True
                break
        if not matched and len(clean) > 1:
            other.append(token)

    labels = [s for s in suffixes if groups[s]]
    sizes  = [len(groups[s]) for s in labels]
    labels.append('other')
    sizes.append(len(other))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Bar chart
    colors = plt.cm.tab20(np.linspace(0, 1, len(labels)))
    ax1.barh(labels, sizes, color=colors, edgecolor='white')
    ax1.set_xlabel('Number of Tokens')
    ax1.set_title('Tokens Grouped by Linguistic Pattern')
    ax1.grid(True, alpha=0.3, axis='x')

    for i, (label, size) in enumerate(zip(labels, sizes)):
        if label != 'other' and groups.get(label):
            sample = ', '.join(groups[label][:4])
            ax1.text(size + 0.1, i, sample, va='center', fontsize=8,
                     color='gray')

    # Pie
    ax2.pie(sizes, labels=labels, colors=colors,
            autopct='%1.1f%%', startangle=90,
            textprops={'fontsize': 9})
    ax2.set_title('Vocabulary Share by Linguistic Root')

    plt.suptitle('Did BPE Learn Real Morphemes?', fontsize=13)
    plt.tight_layout()
    plt.savefig('suffix_patterns.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    corpus = """
    low lower lowest new newer newest
    help helper helpful helping helped
    run runner running runs
    code coder coding coded codes
    learn learner learning learned
    """

    tokenizer = BBPE_Tokenizer()
    tokenizer.train(corpus , vocab_size = 1000 , verbose = True)
    test_text = "lowest helper running coded"
    ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(ids)
    
    print(f"\nInput:   '{test_text}'")
    print(f"Encoded: {ids}")
    print(f"Tokens:  {[tokenizer.inverse_vocab[i] for i in ids]}")
    print(f"Decoded: '{decoded}'")

    Plot_Merge_History(tokenizer)
    Plot_Vocab_Growth(tokenizer)
    Plot_Token_Length_Distribution(tokenizer)
    Plot_Word_Segmentation(tokenizer)
    Plot_Compression(tokenizer, corpus)
    Plot_Token_Cooccurrence(tokenizer, corpus)
    Plot_Suffix_Patterns(tokenizer)