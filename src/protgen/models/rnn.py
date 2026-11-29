import torch
import torch.nn as nn

class ProteinGRU(nn.Module):

    def __init__(self, vocab_size = 23, embedding_dim = 32, hidden_dim = 256, num_layers = 1, dropout = 0.1):

        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.gru = nn.GRU(input_size = embedding_dim, hidden_size = hidden_dim, num_layers = num_layers, batch_first = True, dropout = dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        states, _hidden = self.gru(self.embedding(x))
        return self.output(self.dropout(states))

    def encode(self, x):
        states, _hidden = self.gru(self.embedding(x))
        return states

    def step(self, tokens, hidden=None):
        embedded = self.embedding(tokens).unsqueeze(1) # Add sequence dimension
        states, hidden = self.gru(embedded, hidden)
        return self.output(states[:,-1]), hidden

class ProteinRNN(nn.Module):

    def __init__(self, vocab_size = 23, embedding_dim = 32, hidden_dim = 256, num_layers = 2, dropout = 0.1):

        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.rnn = nn.LSTM(input_size = embedding_dim, hidden_size = hidden_dim, num_layers = num_layers, batch_first = True, dropout = dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        states, _hidden = self.rnn(self.embedding(x))
        return self.head(self.dropout(states))

    def encode(self, x):
        states, _hidden = self.rnn(self.embedding(x))
        return states

    def step(self, tokens, hidden=None):
        embedded = self.embedding(tokens).unsqueeze(1)
        states, hidden = self.rnn(embedded, hidden)
        return self.head(states[:,-1]), hidden

# TEST
# m = ProteinGRU()
# print(sum(p.numel() for p in m.parameters()))   # ~229k
# print(m(torch.tensor([[1, 4, 8, 12, 6]])).shape)   # (1, 5, 23)
