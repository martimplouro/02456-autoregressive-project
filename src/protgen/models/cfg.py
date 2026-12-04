import torch
import torch.nn as nn


class LSTM_ClassifierFree(nn.Module):

    def __init__(
        self,
        vocab_size=23,
        embedding_dim=64,
        num_families=3,
        fam_embedding_dim=16,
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

        self.family_embedding = nn.Embedding(
            num_families + 1, fam_embedding_dim
        )

        # Recurrent layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim + fam_embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Predict next amino acid
        self.l_out = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, x, y):

        x = self.embedding(x)
    
        family_emb = self.family_embedding(y)

        family_emb = family_emb.unsqueeze(1).expand(
            -1, x.size(1), -1
        )

        x = torch.cat([x, family_emb], dim=-1)

        output, hidden = self.lstm(x)

        logits = self.l_out(output)

        return logits