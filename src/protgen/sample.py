import torch
import torch.nn as nn
from protgen.models.mlp_w3 import MLP_nofam
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader


def sample_proteins(model, train_dataset): # temos de ver se é necessário especificar as probabilidades de BOS e padding
    max_lenght = 129 # ver melhor se está correto por causa do padding e BOS
    sampled_sequence = [0, 0, 1] # começa sempre com dois paddings e um BOS
    for i in range(max_lenght):
        context = torch.tensor([sampled_sequence[-3:]])
        logits = model(context)
        output = torch.distributions.Categorical(logits=logits).sample().item()
        if output == 2:
                    break
        
        sampled_sequence.append(output)
    sampled_sequence = sampled_sequence[3:]
    return train_dataset.decode(torch.tensor(sampled_sequence))

if __name__ == "__main__":

    train_dataset = ProteinDataset(
        r"C:\Users\vasco\Desktop\Masters\Fall_26\Deep learning\Projeto\02456-autoregressive-project\data\train.csv"
    )

    model = MLP_nofam(
        vocab_size=23,
        embedding_dim=32,
        context_size=3,
        hidden_dim=128
    )

    model.load_state_dict(
        torch.load("mlp_nofamily.pth", map_location='cpu')
    )

    model.eval()

    with torch.no_grad():
        protein = sample_proteins(model, train_dataset)

    print("Generated protein:")
    print(protein)