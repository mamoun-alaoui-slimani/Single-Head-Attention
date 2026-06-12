import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SingleHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_k: int, d_v: int, dropout: float = 0.0):
        """
        Args:
            d_model : dimension of input tokens
            d_k     : dimension of query/key projections
            d_v     : dimension of value projection (= output dim)
            dropout : applied to attention weights (regularisation)
        """
        super().__init__()
        self.d_k = d_k

        # Learned linear projections (no bias is common in transformers)
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_v, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        Args:
            x    : (B, T, d_model)  — batch of token sequences
            mask : (B, T, T) bool   — True where attention is FORBIDDEN
                   e.g. causal mask or padding mask
        Returns:
            out     : (B, T, d_v)
            weights : (B, T, T)  — attention weight matrix (useful for viz)
        """
        Q = self.W_q(x)   # (B, T, d_k)
        K = self.W_k(x)   # (B, T, d_k)
        V = self.W_v(x)   # (B, T, d_v)

        # Scaled dot-product scores
        scale = math.sqrt(self.d_k)
        scores = torch.bmm(Q, K.transpose(1, 2)) / scale  # (B, T, T)

        # Optional mask: fill forbidden positions with -inf → softmax → 0
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        weights = F.softmax(scores, dim=-1)   # (B, T, T)
        weights = self.dropout(weights)

        out = torch.bmm(weights, V)           # (B, T, d_v)
        return out, weights, scores
    
    
def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
