import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):

    def __init__(self, pretrained_model, hidden_dim=256, num_families=3):
        super().__init__()

        self.embedding = pretrained_model.embedding
        self.lstm = pretrained_model.lstm # returns only the gru, withouth the forward layer

        for parameter in self.embedding.parameters():
            parameter.requires_grad = False
        for parameter in self.lstm.parameters():
            parameter.requires_grad = False

        self.linear = nn.Linear(hidden_dim, num_families)

    def forward(self, x, lenght):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        batch_indices = torch.arange(output.size(0), device=output.device)
        output = output[batch_indices, lenght - 1] # retorna apenas uma representação para cada proteina em vez de uma representação para cada aminoácido

        logits = self.linear(output)

        return logits


