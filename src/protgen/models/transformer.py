import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=129):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)  

class TransformerLanguageModel(nn.Module):

    def __init__(self, vocab_size=23, embedding_dim=64, max_lenght=129):
       super().__init__()

       self.embedding = nn.Embedding(vocab_size, embedding_dim)
       self.positional_encoding = PositionalEncoding(d_model=embedding_dim, dropout=0, max_len=max_lenght)

       encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=8, dim_feedforward=128, batch_first=True)  # acho que d_model está certo mas ainda não tenho certeza; podemos alterar nhead e dim_feedforward como hiperparametro
       self.transformer = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=2) # ver se é preciso adicionar mais uma layer


       self.l_out = nn.Linear(in_features=embedding_dim, out_features=vocab_size, bias=False) # o output do transformer tem dimensão final 32

    def forward(self, x):

        x = self.embedding(x) # tensores com shape (n_batch, n_sequence, embedding_dim)
        x = self.positional_encoding(x)

        l_protein = x.size(1) # dá-nos o tamanho da sequência
        mask = torch.triu(torch.ones(l_protein, l_protein, device=x.device), diagonal=1) # os ignorados são os True; aqui podemos a diagonal principal está ativa mas temos de confirmar se é mesmo para ser assim
        mask = torch.where(mask == 0, 0, -math.inf)

        x = self.transformer(x, mask=mask)
        return self.l_out(x)

