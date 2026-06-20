import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import numpy as np
import tiktoken
import matplotlib.pyplot as plt
import plotly.graph_objects as go

class Multi_Head_Attention(nn.Module):
    def __init__(self , embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias = False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        QKV = self.qkv_proj(x)
        Q, K, V = QKV.split(self.embed_dim, dim=2)

        def reshape_for_heads(tensor):
            B, T, C = tensor.shape
            tensor = tensor.view(B, T, self.num_heads, self.head_dim)
            return tensor.transpose(1, 2)

        Q = reshape_for_heads(Q)
        K = reshape_for_heads(K)
        V = reshape_for_heads(V)

        attn_scores = Q @ K.transpose(-2 , -1)
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        causal_mask = torch.tril(torch.ones(T, T, device = x.device))
        causal_mask = causal_mask.view(1, 1, T, T)
        attn_scores = attn_scores.masked_fill(causal_mask == 0, float('-inf'))

        weights = F.softmax(attn_scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ V
        out = out.transpose(1, 2)
        out = out.contiguous().view(B, T, C)
        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out

class Multi_Head_Attention_Flash(nn.Module):
    """Same as above but uses PyTorch's scaled_dot_product_attention
    which uses Flash Attention kernel when available."""
    
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout_p = dropout
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        QKV = self.qkv_proj(x)
        Q, K, V = QKV.split(self.embed_dim, dim=2)
        
        def reshape(t):
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        Q, K, V = reshape(Q), reshape(K), reshape(V)
        
        # PyTorch 2.0+ — handles causal masking, scaling, Flash Attention automatically
        out = F.scaled_dot_product_attention(Q, K, V, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True)  # automatically applies causal mask
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return out

def Analyze_Attention_Heads(attn, x, tokens, enc):
    """Extract and visualize all attention heads for the given attention layer."""   
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        
        qkv = attn.qkv_proj(x)
        Q, K, V = qkv.split(C, dim=2)
        
        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
        
        Q, K, V = reshape(Q), reshape(K), reshape(V)
        
        scores = Q @ K.transpose(-2, -1) * (attn.head_dim ** -0.5)
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
    
    # Plot all heads
    h = attn.num_heads
    fig, axes = plt.subplots(2, h//2, figsize=(3*h//2, 6))
    axes = axes.flatten()
    
    token_strs = [enc.decode([t.item()]) for t in tokens]
    
    for head_idx in range(h):
        ax = axes[head_idx]
        w = weights[0, head_idx].cpu().numpy()  # (T, T)
        im = ax.imshow(w, cmap='Blues', vmin=0, vmax=1)
        ax.set_title(f'Head {head_idx}')
        ax.set_xticks(range(T))
        ax.set_xticklabels(token_strs, rotation=90, fontsize=6)
        ax.set_yticks(range(T))
        ax.set_yticklabels(token_strs, fontsize=6)
    
    plt.suptitle('Attention Heads')
    plt.tight_layout()
    # plt.savefig('attention_heads.png', dpi=150)
    plt.show()

def plot_qkv_norms(attn, x):
    """
    For each head, plot the average L2 norm of Q, K, V vectors.
    High norm = head is doing meaningful work.
    Low norm  = head is potentially redundant.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)

        # Average norm per head — shape (num_heads,)
        q_norms = Q.norm(dim=-1).mean(dim=(0, 2)).cpu().numpy()
        k_norms = K.norm(dim=-1).mean(dim=(0, 2)).cpu().numpy()
        v_norms = V.norm(dim=-1).mean(dim=(0, 2)).cpu().numpy()

    heads  = np.arange(attn.num_heads)
    width  = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(heads - width, q_norms, width, label='Q norms',
           color='steelblue', alpha=0.85, edgecolor='white')
    ax.bar(heads,          k_norms, width, label='K norms',
           color='tomato',    alpha=0.85, edgecolor='white')
    ax.bar(heads + width, v_norms, width, label='V norms',
           color='seagreen',  alpha=0.85, edgecolor='white')

    ax.set_xticks(heads)
    ax.set_xticklabels([f'Head {i}' for i in heads])
    ax.set_ylabel('Average L2 Norm')
    ax.set_title('Q / K / V Vector Norms per Head\nLow norm = potentially redundant head')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    # plt.savefig('qkv_norms.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_attention_entropy(attn, x, token_labels=None):
    """
    Entropy of each head's attention distribution per position.
    Sharp heads (low entropy) = specific pattern detectors.
    Broad heads (high entropy) = global context gatherers.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask   = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)

        # Entropy: -sum(p * log(p))  shape: (B, num_heads, T)
        eps     = 1e-9
        entropy = -(weights * (weights + eps).log()).sum(dim=-1)
        entropy = entropy[0].cpu().numpy()   # (num_heads, T)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Heatmap — entropy per head per position
    im = axes[0].imshow(entropy, aspect='auto', cmap='YlOrRd')
    plt.colorbar(im, ax=axes[0], label='Entropy (nats)')
    axes[0].set_xlabel('Token Position')
    axes[0].set_ylabel('Attention Head')
    axes[0].set_yticks(range(attn.num_heads))
    axes[0].set_yticklabels([f'Head {i}' for i in range(attn.num_heads)])
    if token_labels:
        axes[0].set_xticks(range(T))
        axes[0].set_xticklabels(token_labels, rotation=90, fontsize=7)
    axes[0].set_title('Attention Entropy Heatmap — Red = Sharp Focus, Yellow = Broad Attention')

    # Mean entropy per head — bar chart
    mean_entropy = entropy.mean(axis=1)
    colors = plt.cm.YlOrRd(mean_entropy / mean_entropy.max())
    axes[1].bar(range(attn.num_heads), mean_entropy,
                color=colors, edgecolor='white')
    axes[1].set_xticks(range(attn.num_heads))
    axes[1].set_xticklabels([f'Head {i}' for i in range(attn.num_heads)])
    axes[1].set_ylabel('Mean Entropy')
    axes[1].set_title('Average Entropy per Head — Which Heads are Sharp vs Broad?')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Attention Head Entropy Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig('attention_entropy.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_attention_distance(attn, x):
    """
    For each head, compute the average distance between attending
    and attended positions. 
    Short distance = local head (syntax).
    Long distance  = global head (semantics).
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask    = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)    # (B, heads, T, T)

        # Weighted average attention distance per position
        positions = torch.arange(T, device=x.device).float()
        # For position i, distance to position j = i - j
        dist_matrix = positions.unsqueeze(1) - positions.unsqueeze(0)  # (T, T)
        dist_matrix = dist_matrix.clamp(min=0)

        # avg_dist[head, pos] = sum over j of weights[head,pos,j] * dist[pos,j]
        avg_dist = (weights[0] * dist_matrix.unsqueeze(0)).sum(dim=-1)  # (heads, T)
        avg_dist = avg_dist.cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Box plot per head
    axes[0].boxplot([avg_dist[h] for h in range(attn.num_heads)],
                    labels=[f'H{i}' for i in range(attn.num_heads)],
                    patch_artist=True,
                    boxprops=dict(facecolor='steelblue', alpha=0.6),
                    medianprops=dict(color='tomato', linewidth=2))
    axes[0].set_xlabel('Attention Head')
    axes[0].set_ylabel('Average Attention Distance (tokens)')
    axes[0].set_title('Attention Distance Distribution per Head\nLow = Local, High = Global')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Heatmap of avg distance over sequence
    im = axes[1].imshow(avg_dist, aspect='auto', cmap='viridis')
    plt.colorbar(im, ax=axes[1], label='Avg Distance')
    axes[1].set_xlabel('Token Position')
    axes[1].set_ylabel('Head')
    axes[1].set_yticks(range(attn.num_heads))
    axes[1].set_yticklabels([f'Head {i}' for i in range(attn.num_heads)])
    axes[1].set_title('Attention Distance Heatmap per Position')

    plt.suptitle('How Far Back Does Each Head Look?', fontsize=13)
    plt.tight_layout()
    # plt.savefig('attention_distance.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_raw_score_distributions(attn, x):
    """
    Histogram of raw Q·K scores before softmax for each head.
    Wide spread = head makes strong distinctions between tokens.
    Narrow spread = head is nearly uniform, not very selective.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = (Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim))
        scores  = scores[0].cpu().numpy()   # (heads, T, T)

    h   = attn.num_heads
    fig, axes = plt.subplots(2, h//2, figsize=(14, 6))
    axes = axes.flatten()

    for head_idx in range(h):
        # Only lower triangle (causal) — valid scores
        valid = np.tril(scores[head_idx])
        valid = valid[valid != 0].flatten()

        axes[head_idx].hist(valid, bins=30, color='steelblue',
                            edgecolor='white', linewidth=0.5, alpha=0.85)
        axes[head_idx].axvline(valid.mean(), color='tomato',
                               linestyle='--', linewidth=1.5,
                               label=f'mean={valid.mean():.2f}')
        axes[head_idx].set_title(f'Head {head_idx}\nstd={valid.std():.2f}',
                                  fontsize=10)
        axes[head_idx].legend(fontsize=7)
        axes[head_idx].grid(True, alpha=0.3)

    plt.suptitle('Raw Q·K Score Distributions per Head\nWide = Selective, Narrow = Uniform',
                 fontsize=13)
    plt.tight_layout()
    # plt.savefig('score_distributions.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_aggregated_attention(attn, x, token_labels=None):
    """
    Average attention matrix across all heads.
    Also plots variance — high variance = heads strongly disagree
    about what to attend to.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask    = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)   # (B, heads, T, T)

        mean_w = weights[0].mean(dim=0).cpu().numpy()   # (T, T)
        var_w  = weights[0].var(dim=0).cpu().numpy()    # (T, T)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Mean attention
    im1 = axes[0].imshow(mean_w, cmap='Blues', vmin=0, vmax=mean_w.max())
    plt.colorbar(im1, ax=axes[0], label='Mean Attention')
    axes[0].set_title('Mean Attention Across All Heads')
    axes[0].set_xlabel('Key Position')
    axes[0].set_ylabel('Query Position')

    # Variance
    im2 = axes[1].imshow(var_w, cmap='Reds')
    plt.colorbar(im2, ax=axes[1], label='Variance')
    axes[1].set_title('Attention Variance Across Heads\nRed = Heads Strongly Disagree')
    axes[1].set_xlabel('Key Position')

    # Coefficient of variation — normalized disagreement
    cv = np.where(mean_w > 1e-6, var_w / (mean_w + 1e-9), 0)
    im3 = axes[2].imshow(cv, cmap='plasma')
    plt.colorbar(im3, ax=axes[2], label='Coeff of Variation')
    axes[2].set_title('Coefficient of Variation\nHigh = Heads Specializing Differently')
    axes[2].set_xlabel('Key Position')

    if token_labels:
        for ax in axes:
            ax.set_xticks(range(T))
            ax.set_xticklabels(token_labels, rotation=90, fontsize=7)
            ax.set_yticks(range(T))
            ax.set_yticklabels(token_labels, fontsize=7)

    plt.suptitle('Aggregated Attention — Consensus vs Specialization', fontsize=13)
    plt.tight_layout()
    # plt.savefig('aggregated_attention.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_3d_attention_plotly(attn, x, token_labels=None):
    """
    All attention heads in one 3D plot.
    Each head is a surface at a different Z level.
    Rotate to compare head patterns simultaneously.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask    = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)[0].cpu().numpy()  # (heads, T, T)

    pos    = np.arange(T)
    labels = token_labels if token_labels else [str(i) for i in pos]
    fig    = go.Figure()

    colorscales = ['Blues', 'Reds', 'Greens', 'Purples',
                   'Oranges', 'YlOrRd', 'Teal', 'RdPu']

    for h in range(attn.num_heads):
        w = weights[h]   # (T, T)

        fig.add_trace(go.Surface(
            x=pos,
            y=pos,
            z=w + h * 1.2,     # offset each head vertically
            colorscale=colorscales[h % len(colorscales)],
            showscale=False,
            opacity=0.75,
            name=f'Head {h}',
            hovertemplate=(
                f'<b>Head {h}</b><br>'
                'Query pos: %{y}<br>'
                'Key pos: %{x}<br>'
                'Weight: %{customdata:.3f}<extra></extra>'
            ),
            customdata=w
        ))

    fig.update_layout(
        title=dict(
            text='3D Multi-Head Attention — All Heads Simultaneously<br>'
                 '<sup>Each layer = one head | Rotate to compare patterns</sup>',
            font=dict(size=15)
        ),
        scene=dict(
            xaxis_title='Key Position',
            yaxis_title='Query Position',
            zaxis_title='Head Index (offset)',
            camera=dict(eye=dict(x=1.8, y=-1.8, z=1.2)),
            bgcolor='rgba(10,10,20,1)',
            xaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)'),
            yaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)'),
            zaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)')
        ),
        paper_bgcolor='rgba(15,15,25,1)',
        font=dict(color='white'),
        width=1000,
        height=750,
        margin=dict(l=0, r=0, t=80, b=0)
    )

    # fig.write_html('3d_attention_heads.html')
    fig.show()
    print("Saved → 3d_attention_heads.html")

def plot_4d_qkv_space_plotly(attn, x, head_idx=0, token_labels=None):
    """
    4 dimensions:
    X, Y, Z  = first 3 PCA dims of Q or K vectors
    Size     = how much this token is attended to (sum of attention column)
    Color    = token position
    Shows which tokens become important keys / active queries.
    """
    import plotly.graph_objects as go
    from sklearn.decomposition import PCA

    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask    = torch.tril(torch.ones(T, T, device=x.device)).view(1,1,T,T)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)  # (B, heads, T, T)

        # How much each position is attended TO — sum over queries
        attended_to = weights[0, head_idx].sum(dim=0).cpu().numpy()  # (T,)

        q_vecs = Q[0, head_idx].cpu().numpy()   # (T, head_dim)
        k_vecs = K[0, head_idx].cpu().numpy()
        v_vecs = V[0, head_idx].cpu().numpy()

    pca   = PCA(n_components=3)
    all_v = np.concatenate([q_vecs, k_vecs, v_vecs], axis=0)
    pca.fit(all_v)
    q3    = pca.transform(q_vecs)
    k3    = pca.transform(k_vecs)
    v3    = pca.transform(v_vecs)

    labels = token_labels if token_labels else [str(i) for i in range(T)]
    sizes  = 5 + 25 * (attended_to / attended_to.max())
    colors = np.arange(T)

    fig = go.Figure()

    # Queries
    fig.add_trace(go.Scatter3d(
        x=q3[:, 0], y=q3[:, 1], z=q3[:, 2],
        mode='markers+text',
        marker=dict(size=6, color=colors, colorscale='Blues',
                    opacity=0.8, symbol='circle'),
        text=labels, textfont=dict(size=8),
        name='Queries (Q)',
        hovertemplate='Q pos %{text}<br>PC1:%{x:.2f} PC2:%{y:.2f} PC3:%{z:.2f}<extra></extra>'
    ))

    # Keys — size = how much attended to (4th dimension)
    fig.add_trace(go.Scatter3d(
        x=k3[:, 0], y=k3[:, 1], z=k3[:, 2],
        mode='markers',
        marker=dict(size=sizes, color=colors, colorscale='Reds',
                    opacity=0.8, symbol='diamond',
                    colorbar=dict(title='Position', x=1.02, thickness=15)),
        name='Keys (K) — size = attended-to amount',
        hovertemplate='K pos %{text}<br>Attended: %{marker.size:.2f}<extra></extra>',
        text=labels
    ))

    # Values
    fig.add_trace(go.Scatter3d(
        x=v3[:, 0], y=v3[:, 1], z=v3[:, 2],
        mode='markers',
        marker=dict(size=5, color=colors, colorscale='Greens',
                    opacity=0.5, symbol='square'),
        name='Values (V)',
        hovertemplate='V pos %{text}<extra></extra>',
        text=labels
    ))

    var_exp = pca.explained_variance_ratio_ * 100

    fig.update_layout(
        title=dict(
            text=f'4D Q/K/V Space — Head {head_idx}<br>'
                 '<sup>'
                 'X/Y/Z = PCA of vectors   |   '
                 'Key size = how much token is attended to   |   '
                 'Color = token position'
                 '</sup>',
            font=dict(size=14)
        ),
        scene=dict(
            xaxis_title=f'PC1 ({var_exp[0]:.1f}%)',
            yaxis_title=f'PC2 ({var_exp[1]:.1f}%)',
            zaxis_title=f'PC3 ({var_exp[2]:.1f}%)',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
            bgcolor='rgba(10,10,20,1)',
            xaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)'),
            yaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)'),
            zaxis=dict(backgroundcolor='rgba(20,20,40,1)',
                       gridcolor='rgba(100,100,100,0.3)')
        ),
        paper_bgcolor='rgba(15,15,25,1)',
        font=dict(color='white'),
        width=1100, height=750,
        margin=dict(l=0, r=0, t=80, b=0),
        legend=dict(
            bgcolor='rgba(30,30,50,0.8)',
            bordercolor='rgba(100,100,100,0.5)',
            borderwidth=1
        )
    )

    # fig.write_html(f'4d_qkv_head{head_idx}.html')
    fig.show()
    print(f"Saved → 4d_qkv_head{head_idx}.html")

def plot_head_specialization_radar(attn, x):
    """
    Scores each head on 5 properties:
    - Locality     (attends nearby)
    - Sharpness    (low entropy)
    - Recency bias (attends recent tokens)
    - Uniformity   (flat distribution)
    - Self-attention (attends to itself)
    Radar chart makes head personalities immediately visible.
    """
    attn.eval()
    with torch.no_grad():
        B, T, C = x.shape
        QKV     = attn.qkv_proj(x)
        Q, K, V = QKV.split(C, dim=2)

        def reshape(t):
            return t.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)

        Q, K, V = reshape(Q), reshape(K), reshape(V)
        scores  = Q @ K.transpose(-2, -1) / math.sqrt(attn.head_dim)
        mask    = torch.tril(torch.ones(T, T, device=x.device)).view(1,1,T,T)
        scores  = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)[0].cpu().numpy()  # (heads, T, T)

    positions   = np.arange(T)
    properties  = ['Locality', 'Sharpness', 'Recency\nBias',
                   'Uniformity', 'Self\nAttention']
    head_scores = []

    for h in range(attn.num_heads):
        w = weights[h]    # (T, T)

        # Locality — inverse of avg attention distance
        dist_matrix = np.abs(positions[:, None] - positions[None, :])
        avg_dist    = (w * dist_matrix).sum(axis=1).mean()
        locality    = 1.0 / (1.0 + avg_dist)

        # Sharpness — inverse entropy
        eps      = 1e-9
        entropy  = -(w * np.log(w + eps)).sum(axis=1).mean()
        sharpness = 1.0 / (1.0 + entropy)

        # Recency bias — avg attention to recent tokens
        recency_w  = np.exp(-0.1 * dist_matrix)
        recency    = (w * recency_w).sum(axis=1).mean()

        # Uniformity — how close to uniform distribution
        uniform   = 1.0 / T * np.ones_like(w)
        uniformity = 1.0 - np.abs(w - uniform).mean() * T

        # Self-attention — diagonal weight
        self_attn = np.diag(w).mean()

        head_scores.append([locality, sharpness, recency,
                            uniformity, self_attn])

    head_scores = np.array(head_scores)

    # Normalize each property to [0, 1]
    for col in range(head_scores.shape[1]):
        mn, mx = head_scores[:, col].min(), head_scores[:, col].max()
        if mx > mn:
            head_scores[:, col] = (head_scores[:, col] - mn) / (mx - mn)

    N    = len(properties)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    h    = attn.num_heads
    cols = min(4, h)
    rows = math.ceil(h / cols)
    fig, axes = plt.subplots(rows, cols,
                              figsize=(4 * cols, 4 * rows),
                              subplot_kw=dict(polar=True))
    axes = np.array(axes).flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, h))

    for head_idx, (scores_h, color) in enumerate(zip(head_scores, colors)):
        vals   = scores_h.tolist() + scores_h[:1].tolist()
        ax     = axes[head_idx]
        ax.plot(angles, vals, color=color, linewidth=2)
        ax.fill(angles, vals, color=color, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(properties, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f'Head {head_idx}', fontsize=11, pad=12)
        ax.grid(True, alpha=0.4)

    # Hide unused subplots
    for i in range(h, len(axes)):
        axes[i].set_visible(False)

    plt.suptitle('Head Specialization Radar — Personality of Each Attention Head',
                 fontsize=13)
    plt.tight_layout()
    # plt.savefig('head_specialization.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    B, T, C = 2, 32, 256
    num_heads = 8
    
    x = torch.randn(B, T, C)
    
    # Manual implementation
    mha = Multi_Head_Attention(C, num_heads)
    out = mha(x)
    print(f"Multi_Head_Attention: {x.shape} → {out.shape}")
    
    # Flash attention version
    mha_flash = Multi_Head_Attention_Flash(C, num_heads)
    out_flash = mha_flash(x)
    print(f"Multi_Head_Attention_Flash: {x.shape} → {out_flash.shape}")
    
    # Parameter count
    params = sum(p.numel() for p in mha.parameters())
    print(f"Parameters: {params:,}")
    # Should be: 3*C*C (qkv_proj) + C*C (out_proj) = 4*C^2
    print(f"Expected:   {4 * C * C:,}")

    plot_qkv_norms(mha, x)
    plot_attention_entropy(mha, x)
    plot_attention_distance(mha, x)
    plot_raw_score_distributions(mha, x)
    plot_aggregated_attention(mha, x)
    plot_head_specialization_radar(mha, x)
    plot_3d_attention_plotly(mha, x)
    plot_4d_qkv_space_plotly(mha, x, head_idx=0)

    