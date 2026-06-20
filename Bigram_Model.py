import torch
import torch.nn as nn
from torch.nn import functional as F
import urllib.request
import tiktoken
import BBPE_Tokenizer
import matplotlib.pyplot as plt
import numpy as np

class Config:
    vocab_size = 50257
    block_size = 1
    embed_dim = 64
    batch_size = 32
    learning_rate = 3e-3
    max_iters = 10000
    eval_interval = 500
    eval_iters = 200
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dropout = 0.0
    seed = 42
    save_ckpt = False
    ckpt_path = "bigram_model.pt"
    temperature = 1.0
    top_k = 0

cfg = Config()

def load_data(url: str, enc) -> np.ndarray:
    print(f"Downloading data from {url}...")
    with urllib.request.urlopen(url) as f:
        text = f.read().decode('utf-8')
    
    print(f"Dataset: {len(text):,} characters")
    tokens = enc.encode(text)
    print(f"Tokens:  {len(tokens):,}")
    
    data = np.array(tokens, dtype=np.int32)
    return data

def load_data_from_text(text: str, enc) -> np.ndarray:
    print(f"Dataset: {len(text):,} characters")
    tokens = enc.encode(text)
    print(f"Tokens:  {len(tokens):,}")
    return np.array(tokens, dtype=np.int32)

_SHARD = {"data": None, "start": 0}  # module-level shard state

def get_batch(data, block_size, batch_size, device, shard_size=500_000):
    global _SHARD
    if _SHARD["data"] is None or _SHARD["start"] >= len(data):
        _SHARD["start"] = 0                             
    end = min(_SHARD["start"] + shard_size, len(data))
    _SHARD["data"]  = data[_SHARD["start"]:end]
    _SHARD["start"] = end
    shard = _SHARD["data"]
    max_idx = len(shard) - block_size - 1  
    ix = np.random.randint(0, max_idx, size=(batch_size,))
    x  = np.stack([shard[i:i+block_size]   for i in ix])
    y  = np.stack([shard[i+1:i+block_size+1] for i in ix])
    return (torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device))

class Bigram_Language_Model(nn.Module):
    def __init__(self , vocab_size: int , embed_dim: int):
        super().__init__()
        # This single table IS the entire model
        # Row i = "when I see token i, predict these logits"
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        # Note: embed_dim = vocab_size here (most direct bigram)
        # We can also use embed_dim < vocab_size + projection for efficiency
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        # embedding and lm_head share weights — halves parameters,
        # often improves performance because input/output space is same
        self.lm_head.weight = self.token_embedding.weight
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
    
    def forward(self , idx , target = None):
        x = self.token_embedding(idx)
        logits = self.lm_head(x)
        loss = None
        if target is not None:
            B , T , V = logits.shape
            logits_2D = logits.view(B * T , V)
            targets_1D = target.view(B * T)
            loss = F.cross_entropy(logits_2D, targets_1D)
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                # FIX — clamp k to actual vocab size AND filter out -inf logits first
                k = min(top_k, logits.size(-1))
                # Also make sure we don't topk on all -inf values
                valid_count = (logits > float('-inf')).sum(dim=-1).min().item()
                k = min(k, max(1, int(valid_count)))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float('-inf')
            probs    = F.softmax(logits, dim=-1)
            # FIX — guard against NaN probs after softmax
            # happens if all logits were -inf
            if torch.isnan(probs).any() or (probs.sum(dim=-1) == 0).any():
                probs = torch.ones_like(probs) / probs.size(-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx      = torch.cat((idx, idx_next), dim=1)
        return idx

@torch.no_grad()
def estimate_loss(model , train_data  , val_data , cfg):
    out = {}
    model.eval()
    for split , data in [('train' , train_data) , ('val' , val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            X , Y = get_batch(data , cfg.block_size , cfg.batch_size , cfg.device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

def train():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    with urllib.request.urlopen(url) as f:
        raw_text = f.read().decode('utf-8')                           
    print("Choose Tokenizer:")
    print("1. Tiktoken (GPT-2)")
    print("2. BBPE_Tokenizer (Self-Implemented)")
    choice = input("Enter your choice (1 or 2): ")
    
    if choice == "1":
        enc = tiktoken.get_encoding("gpt2")
    elif choice == "2":
        cfg.vocab_size = 50257
        enc = BBPE_Tokenizer.BBPE_Tokenizer()
        print("Training BBPE tokenizer on corpus...")
        enc.train(raw_text, vocab_size=50257)
    else:
        print("Invalid choice. Using GPT-2 tokenizer.")
        enc = tiktoken.get_encoding("gpt2")
    
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    data = load_data_from_text(raw_text, enc)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    print(f"\nTrain tokens: {len(train_data):,}")
    print(f"Val tokens:   {len(val_data):,}")

    model = Bigram_Language_Model(cfg.vocab_size, cfg.embed_dim).to(cfg.device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    
    # Training loop
    train_losses = []
    val_losses   = []
    best_val_loss = float('inf')
    for iteration in range(cfg.max_iters):
        if iteration % cfg.eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data, cfg)
            train_losses.append((iteration, losses['train']))
            val_losses.append((iteration, losses['val']))
            print(f"Step {iteration:5d} | train {losses['train']:.4f} | val {losses['val']:.4f}")
            # save best checkpoint
            if cfg.save_ckpt and losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                torch.save(model.state_dict(), cfg.ckpt_path)
                print(f"  ✓ Saved checkpoint (val loss: {best_val_loss:.4f})")
        x, y    = get_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model, enc, train_losses, val_losses , train_data

def generate_sample(model, enc, prompt="To be or not", max_tokens=100, temperature=1.0, top_k=50):
    model.eval()
    ids     = enc.encode(prompt)
    context = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(cfg.device)
    output_ids = model.generate(
        context, 
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k                  # now safely clamped inside generate
    )
    output_ids = output_ids[0].tolist()
    try:
        generated = enc.decode(output_ids)
    except Exception as e:
        # Fallback — decode token by token skipping bad ones
        generated = ''
        for i in output_ids:
            try:    generated += enc.decode([i])
            except: generated += f'[{i}]'
    print(f"\nPrompt:    {repr(prompt)}")
    print(f"Temp:      {temperature}  |  Top-k: {top_k}")
    print(f"Generated:\n{generated}")
    return generated

def Plot_Loss_Curves(train_losses, val_losses):
    steps_t, loss_t = zip(*train_losses)
    steps_v, loss_v = zip(*val_losses)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps_t, loss_t, label='Train Loss', color='steelblue', linewidth=2)
    ax.plot(steps_v, loss_v, label='Val Loss',   color='tomato',    linewidth=2)
    ax.fill_between(steps_t, loss_t, loss_v,     alpha=0.1,         color='purple',
                    label='Generalization Gap')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Cross Entropy Loss')
    ax.set_title('Training Dynamics — Bigram Language Model')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('loss_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Bigram_Matrix(model, enc, top_n=50):
    """
    Extract the learned bigram probability matrix.
    Row i = given token i, color = probability of each next token.
    """
    # Get the full probability matrix from the model
    with torch.no_grad():
        all_idx   = torch.arange(cfg.vocab_size, device=cfg.device).unsqueeze(1)
        logits, _ = model(all_idx)
        probs     = F.softmax(logits[:, -1, :], dim=-1).cpu().numpy()

    # Take top_n most common tokens for readability
    token_freqs = probs.sum(axis=0)
    top_ids     = token_freqs.argsort()[-top_n:][::-1]
    sub_matrix  = probs[np.ix_(top_ids, top_ids)]

    # Decode token labels
    labels = []
    for i in top_ids:
        try:
            t = enc.decode([i])
            labels.append(repr(t)[:6])
        except:
            labels.append(f'[{i}]')

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(sub_matrix, cmap='YlOrRd', aspect='auto')
    plt.colorbar(im, ax=ax, label='Next Token Probability')
    ax.set_xticks(range(top_n)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(top_n)); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Next Token')
    ax.set_ylabel('Current Token')
    ax.set_title(f'Bigram Probability Matrix — Top {top_n} Tokens\n(Row = current token, Col = predicted next token)')
    plt.tight_layout()
    plt.savefig('bigram_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Embedding_Space(model, enc, n_tokens=200):
    """
    Project token embeddings to 2D and 3D with PCA.
    Tokens that appear in similar contexts cluster together.
    """
    from sklearn.decomposition import PCA

    weights = model.token_embedding.weight.detach().cpu().numpy()

    # Pick n_tokens most "active" embeddings by L2 norm
    norms   = np.linalg.norm(weights, axis=1)
    top_ids = norms.argsort()[-n_tokens:][::-1]
    vecs    = weights[top_ids]

    # Decode labels
    labels = []
    for i in top_ids:
        try:    labels.append(repr(enc.decode([i]))[:8])
        except: labels.append(f'[{i}]')

    pca2 = PCA(n_components=2).fit_transform(vecs)
    pca3 = PCA(n_components=3).fit_transform(vecs)

    fig = plt.figure(figsize=(18, 7))

    # 2D
    ax1 = fig.add_subplot(121)
    sc  = ax1.scatter(pca2[:, 0], pca2[:, 1],
                      c=norms[top_ids], cmap='plasma', s=20, alpha=0.7)
    plt.colorbar(sc, ax=ax1, label='Embedding Norm')
    for i, label in enumerate(labels[::5]):          # label every 5th
        ax1.annotate(label, pca2[i*5], fontsize=6, alpha=0.7)
    ax1.set_title('Token Embedding Space — PCA 2D')
    ax1.set_xlabel('PC 1'); ax1.set_ylabel('PC 2')

    # 3D
    ax2  = fig.add_subplot(122, projection='3d')
    sc2  = ax2.scatter(pca3[:, 0], pca3[:, 1], pca3[:, 2],
                       c=norms[top_ids], cmap='plasma', s=15, alpha=0.7)
    plt.colorbar(sc2, ax=ax2, label='Embedding Norm')
    ax2.set_title('Token Embedding Space — PCA 3D')
    ax2.set_xlabel('PC 1'); ax2.set_ylabel('PC 2'); ax2.set_zlabel('PC 3')

    plt.suptitle('What the Model Learned — Token Embedding Geometry', fontsize=13)
    plt.tight_layout()
    plt.savefig('embedding_space.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Token_Distribution(model, enc, prompt_tokens=None):
    """
    For specific tokens show full next-token probability distribution.
    Makes the model's "thinking" visible.
    """
    if prompt_tokens is None:
        prompt_tokens = [198, 250, 1169, 262]    # some GPT-2 token IDs

    fig, axes = plt.subplots(len(prompt_tokens), 1,
                              figsize=(14, 4 * len(prompt_tokens)))

    for ax, tok_id in zip(axes, prompt_tokens):
        with torch.no_grad():
            idx    = torch.tensor([[tok_id]], device=cfg.device)
            logits, _ = model(idx)
            probs  = F.softmax(logits[0, -1], dim=-1).cpu().numpy()

        top_k   = 30
        top_ids = probs.argsort()[-top_k:][::-1]
        top_p   = probs[top_ids]

        try:    current = repr(enc.decode([tok_id]))
        except: current = f'[{tok_id}]'

        labels = []
        for i in top_ids:
            try:    labels.append(repr(enc.decode([i]))[:8])
            except: labels.append(f'[{i}]')

        colors = ['tomato' if i == 0 else 'steelblue' for i in range(top_k)]
        ax.bar(range(top_k), top_p, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_xticks(range(top_k))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)
        ax.set_ylabel('Probability')
        ax.set_title(f'Next Token Distribution given: {current}')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Model Probability Distributions — What Follows Each Token?', fontsize=13)
    plt.tight_layout()
    plt.savefig('token_distributions.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Perplexity_Trace(model, enc, text_sample):
    """
    For each token in a text, compute how surprised the model was.
    Spikes = model had no idea that token was coming.
    """
    ids = enc.encode(text_sample)
    if len(ids) < 2:
        print("Text too short"); return

    perplexities = []
    tokens_str   = []

    for i in range(1, len(ids)):
        with torch.no_grad():
            idx      = torch.tensor([[ids[i-1]]], device=cfg.device)
            logits, _ = model(idx)
            probs    = F.softmax(logits[0, -1], dim=-1)
            p        = probs[ids[i]].item()
            perplexities.append(np.exp(-np.log(p + 1e-10)))
        try:    tokens_str.append(repr(enc.decode([ids[i]]))[:6])
        except: tokens_str.append(f'[{ids[i]}]')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8))

    # Bar chart
    colors = plt.cm.RdYlGn_r(
        np.array(perplexities) / max(perplexities))
    ax1.bar(range(len(perplexities)), perplexities,
            color=colors, edgecolor='white', linewidth=0.3)
    ax1.set_xticks(range(len(tokens_str)))
    ax1.set_xticklabels(tokens_str, rotation=90, fontsize=7)
    ax1.set_ylabel('Perplexity')
    ax1.set_title('Per-Token Perplexity — Red = Model was Surprised')
    ax1.grid(True, alpha=0.3, axis='y')

    # Running average
    window = 10
    running_avg = np.convolve(perplexities,
                               np.ones(window)/window, mode='valid')
    ax2.plot(running_avg, color='steelblue', linewidth=2)
    ax2.fill_between(range(len(running_avg)), running_avg, alpha=0.3)
    ax2.set_xlabel('Token Position')
    ax2.set_ylabel(f'Perplexity (rolling {window}-token avg)')
    ax2.set_title('Smoothed Perplexity Curve')
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Model Surprise Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig('perplexity_trace.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Loss_Landscape(model, train_data):
    """
    Perturb model weights in 2 random directions and plot loss surface.
    Shows whether training found a sharp or flat minimum.
    """
    from copy import deepcopy

    original_params = {k: v.clone() for k, v in model.state_dict().items()}

    # Two random perturbation directions
    dir1 = {k: torch.randn_like(v) for k, v in model.named_parameters()}
    dir2 = {k: torch.randn_like(v) for k, v in model.named_parameters()}

    # Normalize directions
    norm1 = sum(v.norm()**2 for v in dir1.values())**0.5
    norm2 = sum(v.norm()**2 for v in dir2.values())**0.5
    dir1  = {k: v/norm1 for k, v in dir1.items()}
    dir2  = {k: v/norm2 for k, v in dir2.items()}

    alphas = np.linspace(-0.5, 0.5, 15)
    betas  = np.linspace(-0.5, 0.5, 15)
    Z      = np.zeros((len(alphas), len(betas)))

    print("Computing loss landscape (this takes a minute)...")
    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            # Perturb weights
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.data = (original_params[name]
                                  + a * dir1[name]
                                  + b * dir2[name])
            # Estimate loss
            x, y = get_batch(train_data, cfg.block_size,
                             cfg.batch_size, cfg.device)
            _, loss = model(x, y)
            Z[i, j] = loss.item()

    # Restore original weights
    model.load_state_dict(original_params)

    A, B = np.meshgrid(alphas, betas)

    fig = plt.figure(figsize=(16, 6))

    # 3D surface
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(A, B, Z.T, cmap='RdYlGn_r',
                             linewidth=0, antialiased=True, alpha=0.9)
    ax1.scatter([0], [0], [Z[len(alphas)//2, len(betas)//2]],
                color='blue', s=100, zorder=5, label='Trained minimum')
    fig.colorbar(surf, ax=ax1, shrink=0.4, label='Loss')
    ax1.set_xlabel('Direction 1'); ax1.set_ylabel('Direction 2')
    ax1.set_zlabel('Loss')
    ax1.set_title('Loss Landscape — 3D Surface')
    ax1.legend()

    # 2D contour
    ax2 = fig.add_subplot(122)
    ct  = ax2.contourf(A, B, Z.T, levels=20, cmap='RdYlGn_r')
    ax2.scatter([0], [0], color='blue', s=100, zorder=5,
                label='Trained minimum')
    plt.colorbar(ct, ax=ax2, label='Loss')
    ax2.set_xlabel('Direction 1'); ax2.set_ylabel('Direction 2')
    ax2.set_title('Loss Landscape — Contour Map')
    ax2.legend()

    plt.suptitle('Loss Landscape Around Trained Minimum', fontsize=13)
    plt.tight_layout()
    plt.savefig('loss_landscape.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_4D_Embedding(model, enc, data, n_tokens=300):
    """
    4 dimensions simultaneously:
    X, Y, Z  = first 3 PCA components of embedding
    Size     = token frequency in training data (4th dimension)
    Color    = embedding L2 norm
    """
    from sklearn.decomposition import PCA
    from collections import Counter

    # Token frequencies from data
    token_counts = Counter(data.tolist())
    weights      = model.token_embedding.weight.detach().cpu().numpy()

    # Top n_tokens by frequency
    top_ids  = [tok for tok, _ in token_counts.most_common(n_tokens)]
    vecs     = weights[top_ids]
    freqs    = np.array([token_counts[i] for i in top_ids], dtype=float)
    norms    = np.linalg.norm(vecs, axis=1)

    pca3 = PCA(n_components=3).fit_transform(vecs)

    # Normalize size for plotting
    sizes  = 10 + 200 * (freqs / freqs.max())

    labels = []
    for i in top_ids:
        try:    labels.append(repr(enc.decode([i]))[:6])
        except: labels.append(f'[{i}]')

    fig = plt.figure(figsize=(14, 10))
    ax  = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(pca3[:, 0], pca3[:, 1], pca3[:, 2],
                    c=norms,           # color = embedding norm
                    s=sizes,           # size  = token frequency (4th dim)
                    cmap='plasma',
                    alpha=0.7,
                    edgecolors='white',
                    linewidths=0.3)

    plt.colorbar(sc, ax=ax, label='Embedding L2 Norm', shrink=0.5)

    # Label the top 20 most frequent
    for i in range(20):
        ax.text(pca3[i, 0], pca3[i, 1], pca3[i, 2],
                labels[i], fontsize=7, alpha=0.9)

    ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2'); ax.set_zlabel('PC 3')
    ax.set_title('4D Token Embedding Visualization\n'
                 'X/Y/Z = PCA components   |   Size = Frequency   |   Color = Embedding Norm',
                 fontsize=12)

    # Custom legend for size
    for freq_pct, label in [(0.25, '25% max freq'),
                             (0.5,  '50% max freq'),
                             (1.0,  '100% max freq')]:
        ax.scatter([], [], [], s=10 + 200 * freq_pct,
                   c='gray', alpha=0.7, label=label)
    ax.legend(title='Point Size = Frequency', loc='upper left', fontsize=8)

    plt.tight_layout()
    plt.savefig('4d_embedding.png', dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    model, enc, train_losses, val_losses, train_data = train()
    generate_sample(model, enc)
    # Plot_Loss_Curves(train_losses, val_losses)
    # Plot_Bigram_Matrix(model, enc, top_n=50)
    # Plot_Token_Distribution(model, enc)
    # Plot_Perplexity_Trace(model, enc, "To be or not to be that is the question")
    # Plot_Embedding_Space(model, enc, n_tokens=200)
    # Plot_Loss_Landscape(model, train_data)
    # Plot_4D_Embedding(model, enc, train_data, n_tokens=300)
