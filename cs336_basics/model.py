import torch.nn as nn
import torch
import math


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        norm_std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(
            self.weights,
            std=norm_std,
            a=-3 * norm_std,
            b=3 * norm_std,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weights.T


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weights, a=-3, b=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights[x]
