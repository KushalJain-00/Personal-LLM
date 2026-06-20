import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class Self_Attention(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, dropout: float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        self.W_q = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_k = nn.Linear(embed_dim, head_dim, bias=False)
        self.W_v = nn.Linear(embed_dim, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask' , None)
    
    def _get_causal_mask(self , T: int, device) -> torch.Tensor:
        """Create lower-triangular causal mask of shape (T, T)."""
        # torch.tril returns lower triangular matrix of ones, which allows each position to attend to itself and all previous positions
        mask = torch.tril(torch.ones(T, T, device = device))
        mask = mask.masked_fill(mask == 0, float('-inf')) # Mask out future positions with -inf, so that after softmax they will have zero attention weight
        mask = mask.masked_fill(mask == 1 , 0.0) # Keep allowed positions with 0, so that they are unaffected in the scores 
        return mask

    def forward(self , x: torch.tensor) -> torch.tensor:
        """ x: (B, T, C) -> out: (B, T, head_dim)
            B: batch size
            T: sequence length
            C: embedding dimension 
        """
        B, T, C = x.shape

        #Project input to Q, K, V - each of shape (B, T, head_dim)
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Attention scores: (B, T, T)
        # Q @ K^T: (B, T, head_dim) @ (B, head_dim, T) → (B, T, T)
        # Scale by sqrt(head_dim) to prevent large values that can lead to small gradients after softmax
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)

        # Add causal mask to scores to prevent attending to future positions
        causal_mask = self._get_causal_mask(T, x.device)
        scores = scores + causal_mask

        weights = F.softmax(scores, dim = -1) # (B, T, T)
        weights = self.dropout(weights) # Apply dropout to attention weights for regularization
        out = weights @ V # (B, T, T) @ (B, T, head_dim) → (B, T, head_dim) weighted sum of values
        return out

def visualize_attention(model_component, x):
    import matplotlib.pyplot as plt
    B, T, C = x.shape
    with torch.no_grad():
        Q = model_component.W_q(x)
        K = model_component.W_k(x)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(model_component.head_dim)
        causal_mask = model_component._get_causal_mask(T, x.device)
        scores = scores + causal_mask
        weights = F.softmax(scores, dim=-1)

    # Plot for first item in batch
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(weights[0].cpu().numpy(), cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    ax.set_title('Attention Weights (causal mask applied)')
    ax.set_xlabel('Key position (source)')
    ax.set_ylabel('Query position (target)')
    plt.tight_layout()
    # plt.savefig('attention_weights.png', dpi=150)
    plt.show()
    
    return weights

def entropy(weights):
    """Compute entropy of attention distribution."""
    # weights: (T,) — one row of attention matrix
    H = -(weights * weights.log()).sum()
    return H.item()

if __name__ == "__main__":
    embed_dim = 64
    head_dim = 32
    B, T = 4, 32
    
    attn = Self_Attention(embed_dim, head_dim)
    x = torch.randn(B, T, embed_dim)
    
    out = attn(x)
    print(f"Input:  {x.shape}")   # (2, 16, 64)
    print(f"Output: {out.shape}") # (2, 16, 32)
    visualize_attention(attn, x[:1])  # visualize first batch item

    T = 16
    d_k = 64
    # Random logits (before softmax)
    scores_unscaled = torch.randn(T, T)
    scores_scaled = scores_unscaled / math.sqrt(d_k)
    weights_unscaled = F.softmax(scores_unscaled, dim=-1)
    weights_scaled = F.softmax(scores_scaled, dim=-1)

    print(f"Max attention weight (unscaled): {weights_unscaled[0].max():.4f}")
    print(f"Max attention weight (scaled):   {weights_scaled[0].max():.4f}")
    print(f"Entropy (unscaled): {entropy(weights_unscaled[0]):.4f}")
    print(f"Entropy (scaled):   {entropy(weights_scaled[0]):.4f}")
    print(f"Max possible entropy: {math.log(T):.4f}")

