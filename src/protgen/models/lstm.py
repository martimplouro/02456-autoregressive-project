import torch
import torch.nn as nn


class LSTMLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size=23,
        embedding_dim=64,
        hidden_dim=256,
        num_layers=3,
        dropout=0.30
    ):
        super().__init__()  

        # Amino acid embedding
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        # Recurrent layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Predict next amino acid
        self.l_out = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, x):

        x = self.embedding(x)

        # LSTM returns the output at every step and the last hidden state
        output, (h, c) = self.lstm(x)

        logits = self.l_out(output)

        return logits