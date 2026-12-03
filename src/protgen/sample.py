import pandas as pd
import torch

from protgen.models.mlp_w3 import MLP_nofam
from protgen.models.lstm import LSTMLanguageModel
from protgen.data import ProteinDataset

# Este ficheiro dá sample do MLP e do lstm, basta definir qual em MODEL e o numero de samples a gerar em N_SAMPLES
MODEL = "lstm" # "mlp_w3" ou "lstm"
N_SAMPLES = 500


# MLP: 3 previous tokens -> predict next 
def sample_proteins(model, train_dataset):
    sampled_sequence = [0, 0, 1]  # <PAD>, <PAD>, <BOS>
    max_lenght = 127 # maior comprimento dos samples = maior comprimento real 
    for i in range(max_lenght):
        context = torch.tensor([sampled_sequence[-3:]])
        logits = model(context)
        logits[0, 0] = -float("inf")  # para não fazer sample do <PAD>
        logits[0, 1] = -float("inf")  # para não fazer sample do <BOS>
        output = torch.distributions.Categorical(logits=logits).sample().item()
        if output == 2:  # <EOS>
            break
        sampled_sequence.append(output)
    return train_dataset.decode(torch.tensor(sampled_sequence[3:]))


# LSTM: whole sequence -> from the last position predict the next one
def sample_proteins_lstm(model, train_dataset):
    sampled_sequence = [1]  # <BOS>
    max_lenght = 127
    for i in range(max_lenght):
        context = torch.tensor([sampled_sequence])
        logits = model(context)[0, -1]  # last position only
        logits[0] = -float("inf")  # para não fazer sample do <PAD>
        logits[1] = -float("inf")  # para não fazer sample do <BOS>
        output = torch.distributions.Categorical(logits=logits).sample().item()
        if output == 2:  # <EOS>
            break
        sampled_sequence.append(output)
    return train_dataset.decode(torch.tensor(sampled_sequence[1:]))


if __name__ == "__main__":

    train_dataset = ProteinDataset("data/train.csv")

    if MODEL == "mlp":
        model = MLP_nofam(
            vocab_size=23,
            embedding_dim=32,
            context_size=3,
            hidden_dim=128
        )
        model.load_state_dict(torch.load("mlp_nofamily.pth", map_location="cpu"))
        sample_fn = sample_proteins

    elif MODEL == "lstm":
        model = LSTMLanguageModel(
            vocab_size=23,
            embedding_dim=64,
            hidden_dim=256,
            num_layers=3,
            dropout=0.30
        )
        model.load_state_dict(torch.load("lstm_s2_h256_l3_d030.pth", map_location="cpu"))
        sample_fn = sample_proteins_lstm

    else:
        raise ValueError(f"unknown model: {MODEL}")

    model.eval()

    with torch.no_grad():
        proteins = [sample_fn(model, train_dataset) for _ in range(N_SAMPLES)] # gerar 

    pd.DataFrame({"sequence": proteins}).to_csv(f"results/sequences/{MODEL}_unguided.csv", index=False)
    print(pd.Series([len(p) for p in proteins]).describe())