import torch
import torch.nn as nn
import torch.nn.functional as F


class ProteinMLP(nn.Module):

    def __init__(
        self,
        vocab_size=23,
        embedding_dim=32,
        hidden_dim=128,
        context_size=3
    ):
        super().__init__()

        self.context_size = context_size

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.network = nn.Sequential(
            nn.Linear(context_size * embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, vocab_size)
        )

    def forward(self, x):

        batch_size, seq_len = x.shape

        # Add padding to the beginning of each sequence
        x = F.pad(
            x,
            (self.context_size - 1, 0),
            value=0
        )

        # Extract windows of 3 tokens
        windows = x.unfold(
            dimension=1,
            size=self.context_size,
            step=1
        )

        # Convert token IDs into embedding vectors
        embedded = self.embedding(windows)

        # Concatenate the embeddings
        embedded = embedded.reshape(
            batch_size,
            seq_len,
            -1
        )

        # Predict the next token
        logits = self.network(embedded)

        return logits
