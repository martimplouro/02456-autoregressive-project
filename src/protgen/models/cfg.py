import torch
import torch.nn as nn


class LSTM_ClassifierFree(nn.Module): #igual ao LSTM mas com a possibilidade de usar ou nao as familias como input

    def __init__(
        self,
        vocab_size=23,
        embedding_dim=64,
        num_families=3, #isto adiciona o numero de familias que temos
        fam_embedding_dim=16, #bem como o embeding
        hidden_dim=256,
        num_layers=3,
        dropout=0.30
    ):
        super().__init__()  

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.family_embedding = nn.Embedding(
            num_families + 1, fam_embedding_dim #somar mais 1 porque tambem podemos dar o null label como input
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim + fam_embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.l_out = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, x, y):

        x = self.embedding(x)
    
        family_emb = self.family_embedding(y)

        family_emb = family_emb.unsqueeze(1).expand(-1, x.size(1), -1) #isto faz com que o embeding da familia seja expandido para que tenha as mesmas dimensioes de x, para que possamos concatenar os dois


        x = torch.cat([x, family_emb], dim=-1)

        output, hidden = self.lstm(x)

        logits = self.l_out(output)

        return logits