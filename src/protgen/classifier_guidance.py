import os

import torch
import torch.nn.functional as F
import pandas as pd

from protgen.data import ProteinDataset
from protgen.models.lstm import LSTMLanguageModel
from protgen.models.predictive_model import LSTMClassifier

N_SAMPLES = int(os.environ.get("N_SAMPLES", 200))
LAMBDA = float(os.environ.get("LAMBDA", 3))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def guided_sample_protein(train_dataset, generative_model, predictive_model, target_family, lambda_guidance, max_length=127): # checkar o max length
    sampled_sequence = [1] # <BOS>
    valid_tokens = list(range(2, 23))

    for i in range(max_length):
        context = torch.tensor([sampled_sequence], device=DEVICE)

        with torch.no_grad():

            generative_logits = generative_model(context)[0, -1]
            log_prog_generative = F.log_softmax(generative_logits[valid_tokens], dim=0)

            
            candidate_sequences = []
            candidate_lengths = []
            candidate_complete = []
            
            for token in valid_tokens:
                candidate_sequence = sampled_sequence + [token]
                candidate_sequences.append(candidate_sequence)

                if token == 2:
                    candidate_lengths.append(len(sampled_sequence) - 1)
                    candidate_complete.append(True)
                else:
                    candidate_lengths.append(len(sampled_sequence))
                    candidate_complete.append(False)
            
            candidates = torch.tensor(candidate_sequences, device=DEVICE)
            lengths = torch.tensor(candidate_lengths, dtype=torch.int64, device=DEVICE)
            complete = torch.tensor(candidate_complete, dtype=torch.bool, device=DEVICE)

            predictor_logits = predictive_model(candidates, lengths, complete)
            log_progs_predictor = F.log_softmax(predictor_logits, dim=1)[:, target_family] # selects only the prob of the family we want to generate

            guided_logits = log_prog_generative + lambda_guidance * log_progs_predictor
            next_token_idx = torch.distributions.Categorical(logits=guided_logits).sample().item() # gives us the index of the next token in the valid_token list
            next_token = valid_tokens[next_token_idx]

        if next_token == 2:
            break

        sampled_sequence.append(next_token)

    return train_dataset.decode(torch.tensor(sampled_sequence[1:]))


if __name__ == "__main__":

    print(f"lambda={LAMBDA} n={N_SAMPLES} device={DEVICE}")

    train_dataset = ProteinDataset("data/train.csv")

    generative_model = LSTMLanguageModel()
    generative_model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu"))

    predictive_model = LSTMClassifier(generative_model)
    predictive_model.load_state_dict(torch.load("predictive_model.pth", map_location="cpu"))

    generative_model.to(DEVICE).eval()
    predictive_model.to(DEVICE).eval()

    with torch.no_grad():
        proteins = [guided_sample_protein(train_dataset, generative_model, predictive_model, target_family=1, lambda_guidance=LAMBDA) for _ in range(N_SAMPLES)]

proteins_sampled = pd.DataFrame({"sequence": proteins})

proteins_sampled.to_csv(f"results/sequences/guided_lam{LAMBDA}.csv", index=False)
print(f"{N_SAMPLES} sequences to results/sequences/guided_lam{LAMBDA}.csv")

'''
print(proteins)

with torch.no_grad():

    for protein in proteins:

        # Codificar a sequência
        x = train_dataset.encode(protein).unsqueeze(0)

        length = torch.tensor([len(protein)], dtype=torch.int64)

        complete = torch.tensor([True])

        # Previsão do classificador
        logits = predictive_model(x, length, complete)

        probabilities = torch.softmax(logits, dim=1)

        predicted_family = probabilities.argmax(dim=1).item()

        print(
            f"Proteína: {protein[:30]}... | "
            f"Família prevista: {predicted_family} | "
            f"Probabilidade da família pretendida: "
            f"{probabilities[0, 1].item():.4f}"
        )
'''
