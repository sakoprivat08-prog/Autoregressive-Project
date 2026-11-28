import torch
import torch.nn as nn


class FamilyHead(nn.Module):
    """Family logits from a frozen GRU's hidden states: (B, T, H) -> (B, T, num_families)."""

    def __init__(self, hidden_dim=256, num_families=3):
        super().__init__()
        self.head = nn.Linear(hidden_dim, num_families)

    def forward(self, states):
        return self.head(states)

    def log_prob(self, states, family):
        """log p(family | prefix) - the term classifier guidance adds to the generator."""
        return torch.log_softmax(self.head(states), dim=-1)[..., family]
