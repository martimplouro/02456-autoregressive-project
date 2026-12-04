import torch
import pandas as pd

from protgen.data import ProteinDataset
from protgen.models.lstm import LSTMLanguageModel
from protgen.models.predictive_model import LSTMClassifier


DEVICE = torch.device("cpu")

# Carregar dataset
train_dataset = ProteinDataset("data/train.csv")

# Carregar modelos
generative_model = LSTMLanguageModel()
generative_model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu"))

predictive_model = LSTMClassifier(generative_model)
predictive_model.load_state_dict(torch.load("predictive_model.pth", map_location="cpu"))

predictive_model.to(DEVICE).eval()

# Ler sequências geradas
lambda_values = [0, 1, 2, 3]
weight_values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

for l in lambda_values:

    df = pd.read_csv(f"results/sequences/guided_lam{l}.0.csv")

    sequences = torch.stack([train_dataset.encode(protein) for protein in df["sequence"]]).to(DEVICE)
    lengths = torch.tensor([len(protein) for protein in df["sequence"]], dtype=torch.int64, device=DEVICE)
    complete = torch.ones(len(df), dtype=torch.bool, device=DEVICE)

    with torch.no_grad():
        logits = predictive_model(sequences, lengths, complete)
        predicted_families = logits.argmax(dim=1)
        accuracy = (predicted_families == 1).float().mean().item()

    print(f"Lambda = {l}")
    print(f"Number of proteins: {len(df)}")
    print(f"Target family: 1")
    print(f"{accuracy:.2%} of the generetade sequences are classified as family 1")
    print("-" * 65)

for w in weight_values:

    df = pd.read_csv(f"results/sequences/cfg_generated_proteins_weight_{w}.csv")

    sequences = torch.stack([train_dataset.encode(protein) for protein in df["sequence"]]).to(DEVICE)
    lengths = torch.tensor([len(protein) for protein in df["sequence"]], dtype=torch.int64, device=DEVICE)
    complete = torch.ones(len(df), dtype=torch.bool, device=DEVICE)

    with torch.no_grad():
            logits = predictive_model(sequences, lengths, complete)
            predicted_families = logits.argmax(dim=1)
            accuracy = (predicted_families == 1).float().mean().item()
    
    print(f"Weight = {w}")
    print(f"Number of proteins: {len(df)}")
    print(f"Target family: 1")
    print(f"{accuracy:.2%} of the generetade sequences are classified as family 1")
    print("-" * 65)


