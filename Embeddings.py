import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from BPE_Tokenizer import BPE_Tokenizer
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import numpy as np

class TokenEmbedding(nn.Module):
    def __init__(self , vocab_size : int , embedding_dim : int):    
        super().__init__()
        self.embedding = nn.Embedding(vocab_size , embedding_dim)
        self.embedding_dim = embedding_dim
    
    def forward(self, x):
        # x shape: (B , T)
        # output shape: (B , T , C)
        return self.embedding(x)

class Positional_Embbeding(nn.Module):
    def __init__(self , max_sequence_length : int , embedding_dim : int):
        super().__init__()
        self.embedding = nn.Embedding(max_sequence_length , embedding_dim)
    
    def forward(self , x):
        B , T = x.shape
        positions = torch.arange(T , device = x.device)
        return self.embedding(positions)

class Input_Embedding(nn.Module):
    """Combines token and positional embeddings."""
    def __init__(self , vocab_size : int , max_sequence_length : int , embedding_dim : int , dropout : float = 0.1):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size , embedding_dim)
        self.positional_embedding = Positional_Embbeding(max_sequence_length , embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.embedding_dim = embedding_dim
    
    def forward(self , x):
        token = self.token_embedding(x)
        position = self.positional_embedding(x)
        return self.dropout(token + position)

def Find_Similar_Tokens(embedding_matrix , token_id , top_k = 10 , enc = None):
    """Finds tokens with most similar embeddings."""
    target = embedding_matrix[token_id]
    normalized = F.normalize(embedding_matrix , dim = 1)
    target_normalized = F.normalize(target.unsqueeze(0) , dim = 1)
    similarities = (normalized @ target_normalized.T).squeeze()
    values , indices = similarities.topk(top_k + 1)

    print(f"\nTokens most similar to token {token_id}: ")
    for val, idx in zip(values[1:], indices[1:]):  # Skip self (similarity=1)
        token_str = enc.decode([idx.item()]) if enc else str(idx.item())
        print(f"  {idx.item():6d} | {repr(token_str):<20} | sim={val.item():.4f}")

def Sinusoidal_Encoding(max_seq_len, embed_dim):
    """Compute fixed sinusoidal positional encodings."""
    pe = torch.zeros(max_seq_len, embed_dim)
    position = torch.arange(0, max_seq_len).unsqueeze(1).float()
    
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim)
    )
    
    pe[:, 0::2] = torch.sin(position * div_term)  # even dims
    pe[:, 1::2] = torch.cos(position * div_term)  # odd dims
    
    return pe

def Plot_3D_Encoding_Matplotlib(pe):
    fig = plt.figure(figsize = (14 , 7))
    ax = fig.add_subplot(111 , projection = '3d')
    positions = np.arange(pe.shape[0])
    dimensions = np.arange(pe.shape[1])
    D, P = np.meshgrid(dimensions , positions)

    surface = ax.plot_surface(D , P , pe , cmap = 'RdBu' , linewidth = 0 , antialiased = True , alpha = 0.95)
    fig.colorbar(surface , ax = ax , shrink = 0.45 , label = "Encoding Value")
    ax.set_xlabel("Embedding Dimension" , labelpad=10)
    ax.set_ylabel("Position in Sequence" , labelpad=10)
    ax.set_zlabel("Encoding Value" , labelpad=10)
    ax.set_title("Sinusoidal Positional Encoding\n(3D Surface Plot)" , fontsize = 14 ,pad = 15)
    ax.view_init(elev = 30 , azim = 60)
    plt.tight_layout()
    plt.savefig('3d_encoding_matplotlib.png', dpi=150)
    plt.show()

def Plot_3D_Encoding_Plotly(pe):
    positions = np.arange(pe.shape[0])
    dims      = np.arange(pe.shape[1])

    fig = go.Figure(data=[go.Surface(
        x=dims,
        y=positions,
        z=pe,
        colorscale='RdBu',
        colorbar=dict(title='Value', thickness=15),
        hovertemplate=(
            'Dimension: %{x}<br>'
            'Position: %{y}<br>'
            'Value: %{z:.3f}<extra></extra>'
        )
    )])

    fig.update_layout(
        title='3D Sinusoidal Positional Encoding (Interactive)',
        scene=dict(
            xaxis_title='Embedding Dimension',
            yaxis_title='Position in Sequence',
            zaxis_title='Encoding Value',
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8))
        ),
        width=900,
        height=600,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    fig.write_html('3d_encoding_plotly.html')
    fig.show()

def Plot_3D_Similarity_Plotly(pe):
    """
    Computes pe[i] · pe[j] dot product matrix and plots as 3D surface.
    The diagonal ridge = self-similarity peak.
    Parallel ridges = relative distance structure.
    """

    sim = pe @ pe.T
    positions = np.arange(sim.shape[0])

    fig = go.Figure(data=[go.Surface(
        x=positions,
        y=positions,
        z=sim,
        colorscale='RdBu',
        colorbar=dict(title='Dot Product', thickness=15),
        hovertemplate=(
            'Position i: %{y}<br>'
            'Position j: %{x}<br>'
            'Similarity: %{z:.2f}<extra></extra>'
        )
    )])

    fig.update_layout(
        title='3D Positional Similarity  pe[i] · pe[j]  (Interactive)',
        scene=dict(
            xaxis_title='Position j',
            yaxis_title='Position i',
            zaxis_title='Dot Product',
            camera=dict(eye=dict(x=1.8, y=-1.8, z=1.0))
        ),
        width=900,
        height=600,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    fig.write_html('3d_similarity_plotly.html')
    fig.show()

def Plot_Single_Dimensions_Waves(pe, dims_to_show=[0, 1, 6, 7, 20, 21]):
    """
    Plot how specific dimensions oscillate across positions.
    Even dims = sine waves, Odd dims = cosine waves.
    Shows the frequency difference clearly.
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, dim in enumerate(dims_to_show):
        ax = axes[idx]
        ax.plot(pe[:, dim], color='steelblue' if dim % 2 == 0 else 'tomato', linewidth=1.8)
        ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
        ax.set_title(f'Dimension {dim}  →  {"sine" if dim % 2 == 0 else "cosine"}  |  '
                     f'freq = 1/10000^({dim//2*2}/{64})', fontsize=10)
        ax.set_xlabel('Position')
        ax.set_ylabel('Value')
        ax.set_ylim(-1.1, 1.1)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Individual Dimension Waves — Low → High Frequency', fontsize=13)
    plt.tight_layout()
    plt.savefig('single_dimension_waves.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Frequency_Spectrum(pe):
    """
    Shows the theoretical wavelength assigned to each dimension pair.
    Reveals the exponential spacing of frequencies.
    """
    D_MODEL = pe.shape[1]
    dim_pairs = np.arange(0, D_MODEL // 2)
    wavelengths = 2 * np.pi * np.power(10000.0, 2 * dim_pairs / D_MODEL)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Linear scale
    ax1.bar(dim_pairs, wavelengths, color='steelblue', alpha=0.8, width=0.8)
    ax1.set_xlabel('Dimension Pair Index (i)')
    ax1.set_ylabel('Wavelength')
    ax1.set_title('Wavelengths — Linear Scale')
    ax1.grid(True, alpha=0.3, axis='y')

    # Log scale — reveals exponential growth clearly
    ax2.bar(dim_pairs, wavelengths, color='tomato', alpha=0.8, width=0.8)
    ax2.set_yscale('log')
    ax2.set_xlabel('Dimension Pair Index (i)')
    ax2.set_ylabel('Wavelength (log scale)')
    ax2.set_title('Wavelengths — Log Scale (exponential spacing)')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Frequency Spectrum of Positional Encoding Dimensions', fontsize=13)
    plt.tight_layout()
    plt.savefig('frequency_spectrum.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Position_Radar(pe, positions_to_show=[0, 5, 10, 25, 50]):
    """
    Each position becomes a radar chart showing its values across dims.
    Visually distinct shapes = the model can tell positions apart.
    """
    import matplotlib.patches as mpatches

    dims_subset = list(range(0, 32, 2))   # Use 16 even dims for clarity
    N = len(dims_subset)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]                   # Close the polygon

    fig, axes = plt.subplots(1, len(positions_to_show),
                              figsize=(4 * len(positions_to_show), 4),
                              subplot_kw=dict(polar=True))

    colors = plt.cm.tab10(np.linspace(0, 1, len(positions_to_show)))

    for ax, pos, color in zip(axes, positions_to_show, colors):
        values = pe[pos, dims_subset].tolist()
        values += values[:1]
        ax.plot(angles, values, color=color, linewidth=1.8)
        ax.fill(angles, values, color=color, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f'd{d}' for d in dims_subset], fontsize=7)
        ax.set_ylim(-1, 1)
        ax.set_title(f'Position {pos}', fontsize=11, pad=12)

    plt.suptitle('Polar Fingerprint of Each Position Vector', fontsize=13)
    plt.tight_layout()
    plt.savefig('position_radar.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Position_Comparison(pe, positions=[0, 1, 2, 10, 50, 99]):
    """
    Stacked heatmap rows — each row is one position's full encoding vector.
    Side-by-side comparison of how different positions' vectors look.
    """
    subset = pe[positions, :]

    fig, ax = plt.subplots(figsize=(14, 4))
    im = ax.imshow(subset, aspect='auto', cmap='RdBu', vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='Value')

    ax.set_yticks(range(len(positions)))
    ax.set_yticklabels([f'Position {p}' for p in positions], fontsize=11)
    ax.set_xlabel('Embedding Dimension')
    ax.set_title('Encoding Vectors for Selected Positions — Side by Side')

    plt.tight_layout()
    plt.savefig('position_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Distance_Decay(pe):
    anchors = [10, 30, 60]
    colors  = ['steelblue', 'tomato', 'seagreen']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for anchor, color in zip(anchors, colors):
        sims    = pe @ pe[anchor]
        offsets = np.arange(len(sims)) - anchor
        ax1.plot(offsets, sims, label=f'Anchor = pos {anchor}',
                 color=color, linewidth=1.8, alpha=0.85)

    ax1.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    ax1.set_xlabel('Offset from Anchor (j - anchor)')
    ax1.set_ylabel('Dot Product Similarity')
    ax1.set_title('Similarity vs Distance from Anchor')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- FIXED: build decay over valid offsets only ---
    SEQ_LEN = len(pe)
    max_offset = SEQ_LEN - 1          # offsets range: -(SEQ_LEN-1) to +(SEQ_LEN-1)
    decay_sum   = np.zeros(2 * SEQ_LEN - 1)
    decay_count = np.zeros(2 * SEQ_LEN - 1)

    for i in range(SEQ_LEN):
        sims = pe @ pe[i]
        for j in range(SEQ_LEN):
            offset_idx = (j - i) + (SEQ_LEN - 1)   # shift so index 0 = most negative offset
            decay_sum[offset_idx]   += sims[j]
            decay_count[offset_idx] += 1

    avg_decay = np.where(decay_count > 0, decay_sum / decay_count, 0)
    offsets   = np.arange(-max_offset, max_offset + 1)

    # Trim to a readable window
    half = min(60, max_offset)
    center = SEQ_LEN - 1              # index of offset=0 in avg_decay

    ax2.plot(offsets[center - half : center + half],
             avg_decay[center - half : center + half],
             color='purple', linewidth=2)
    ax2.axvline(0, color='gray', linestyle='--', linewidth=0.8)
    ax2.set_xlabel('Relative Distance (j - i)')
    ax2.set_ylabel('Average Similarity')
    ax2.set_title('Average Similarity vs Relative Distance')
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Translation Invariance of Positional Encoding', fontsize=13)
    plt.tight_layout()
    plt.savefig('distance_decay.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Cosine_Vs_Dot(pe):
    """
    Dot product conflates magnitude + angle.
    Cosine similarity isolates angle only.
    Comparing both shows what the model actually uses in attention.
    """
    from numpy.linalg import norm

    dot_sim    = pe @ pe.T
    norms      = norm(pe, axis=1, keepdims=True)
    cosine_sim = (pe @ pe.T) / (norms @ norms.T)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, data, title, vmin, vmax in zip(
        axes,
        [dot_sim, cosine_sim],
        ['Dot Product Similarity  pe[i]·pe[j]',
         'Cosine Similarity  (normalized)'],
        [dot_sim.min(), -1],
        [dot_sim.max(),  1]
    ):
        im = ax.imshow(data, cmap='RdBu', aspect='auto', vmin=vmin, vmax=vmax)
        plt.colorbar(im, ax=ax)
        ax.set_xlabel('Position j')
        ax.set_ylabel('Position i')
        ax.set_title(title)

    plt.suptitle('Dot Product vs Cosine Similarity — What Changes?', fontsize=13)
    plt.tight_layout()
    plt.savefig('cosine_vs_dot.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_PCA_Positions(pe):
    """
    Compress 64-dim position vectors down to 2D and 3D using PCA.
    If positions form a smooth curve → the encoding has geometric structure.
    """
    from sklearn.decomposition import PCA

    pca2 = PCA(n_components=2).fit_transform(pe)
    pca3 = PCA(n_components=3).fit_transform(pe)

    fig = plt.figure(figsize=(14, 6))

    # 2D
    ax1 = fig.add_subplot(121)
    sc = ax1.scatter(pca2[:, 0], pca2[:, 1],
                     c=np.arange(len(pe)), cmap='plasma', s=30)
    plt.colorbar(sc, ax=ax1, label='Position')
    ax1.set_xlabel('PC 1'); ax1.set_ylabel('PC 2')
    ax1.set_title('PCA 2D — Positions as Points')

    # 3D
    ax2 = fig.add_subplot(122, projection='3d')
    sc2 = ax2.scatter(pca3[:, 0], pca3[:, 1], pca3[:, 2],
                      c=np.arange(len(pe)), cmap='plasma', s=30)
    plt.colorbar(sc2, ax=ax2, label='Position')
    ax2.set_xlabel('PC 1'); ax2.set_ylabel('PC 2'); ax2.set_zlabel('PC 3')
    ax2.set_title('PCA 3D — Spiral Structure')

    plt.suptitle('PCA of Position Vectors — Geometric Structure', fontsize=13)
    plt.tight_layout()
    plt.savefig('pca_positions.png', dpi=150, bbox_inches='tight')
    plt.show()

def Plot_Dimension_Contributions(pe):
    """
    For each pair of positions (i, j), which dimensions contribute most
    to their dot product similarity?
    Breaks down WHERE the similarity signal comes from.
    """
    # Pick a few interesting position pairs
    pairs = [(0, 1), (0, 5), (0, 20), (0, 50), (10, 11), (10, 30)]

    contributions = np.array([pe[i] * pe[j] for i, j in pairs])

    fig, ax = plt.subplots(figsize=(15, 5))
    im = ax.imshow(contributions, aspect='auto', cmap='RdBu',
                   vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label='pe[i][d] × pe[j][d]')

    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f'pos {i} vs {j}  (Δ={abs(j-i)})' for i,j in pairs])
    ax.set_xlabel('Embedding Dimension')
    ax.set_title('Per-Dimension Contribution to Similarity\n'
                 'Positive (blue) = dims that agree,  Negative (red) = dims that disagree')

    plt.tight_layout()
    plt.savefig('dimension_contributions.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    VOCAB_SIZE = 50257
    MAX_SEQUENCE_LENGTH = 1024
    EMBEDDING_DIM = 128

    emb = Input_Embedding(VOCAB_SIZE , MAX_SEQUENCE_LENGTH , EMBEDDING_DIM)
    x = torch.randint(0 , VOCAB_SIZE , (4 , 16))  # (B , T)
    output = emb(x)

    print(f"Input shape:  {x.shape}")           # (4, 16)
    print(f"Output shape: {output.shape}")          # (4, 16, 128)
    
    # Parameter count
    tok_params = VOCAB_SIZE * EMBEDDING_DIM
    pos_params = MAX_SEQUENCE_LENGTH * EMBEDDING_DIM
    print(f"\nToken embedding params:    {tok_params:,}")   # ~6.4M
    print(f"Position embedding params: {pos_params:,}")    # ~131K
    print(f"Total embedding params:    {tok_params + pos_params:,}")

    pe = Sinusoidal_Encoding(100, 64)  # 100 positions, 64 dims

    # Plot_3D_Encoding_Matplotlib(pe)
    # Plot_3D_Encoding_Plotly(pe)
    # Plot_3D_Similarity_Plotly(pe)
    # Plot_Single_Dimensions_Waves(pe)
    # Plot_Frequency_Spectrum(pe)
    # Plot_Position_Radar(pe)
    # Plot_Position_Comparison(pe)
    # Plot_Distance_Decay(pe)
    # Plot_Cosine_Vs_Dot(pe)
    # Plot_PCA_Positions(pe)
    # Plot_Dimension_Contributions(pe)

    # Plot: each row is a position, each col is a dimension
    """ 
    plt.figure(figsize=(12, 6))
    plt.imshow(pe.numpy(), aspect='auto', cmap='RdBu')
    plt.colorbar()
    plt.title('Sinusoidal Positional Encoding\n(rows=positions, cols=dimensions)')
    plt.xlabel('Embedding Dimension')
    plt.ylabel('Position in Sequence')
    plt.tight_layout()
    plt.savefig('positional_encoding.png', dpi=150)
    plt.show()
    """
    # Also visualize the dot-product similarity between positions
    """
    similarity = pe @ pe.T  # (100, 100)
    plt.figure(figsize=(8, 7))
    plt.imshow(similarity.numpy(), cmap='RdBu')
    plt.colorbar()
    plt.title('Positional Similarity (pe[i] · pe[j])\nShould depend only on |i-j|')
    plt.xlabel('Position j')
    plt.ylabel('Position i')
    plt.tight_layout()
    plt.savefig('positional_similarity.png', dpi=150)
    plt.show()
    """
