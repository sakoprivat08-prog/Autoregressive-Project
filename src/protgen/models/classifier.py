import torch
import torch.nn as nn


class FamilyHead(nn.Module):

    def __init__(self, hidden_dim=256, num_families=3):
        super().__init__()
        self.head = nn.Linear(hidden_dim, num_families)

    def forward(self, states):
        return self.head(states)

    def log_prob(self, states, family):
        return torch.log_softmax(self.head(states), dim=-1)[..., family]
