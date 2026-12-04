
import pandas as pd
import torch
import torch.nn.functional as F

from protgen.models.cfg import LSTM_ClassifierFree
from protgen.data import ProteinDataset
from protgen.models.predictive_model import LSTMClassifier
from protgen.models.lstm import LSTMLanguageModel


# Configuration
N_SAMPLES = 200

NUM_FAMILIES = 3

MAX_LENGTH = 127

NULL_LABEL = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generative_model = LSTMLanguageModel()
generative_model.load_state_dict(torch.load("lstm_model.pth", map_location="cpu"))

predictive_model = LSTMClassifier(generative_model)
predictive_model.load_state_dict(torch.load("predictive_model.pth", map_location="cpu"))

generative_model.to(DEVICE).eval()
predictive_model.to(DEVICE).eval()
# LSTM with Classifier-Free Guidance
accuracy_list = []
for weight in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:  # Different guidance weights to test

    def sample_proteins_cfg(model, train_dataset, family):

        sampled_sequence = [1]  # <BOS>

        for i in range(MAX_LENGTH):

            context = torch.tensor(
                [sampled_sequence],
                dtype=torch.long,
                device=DEVICE
            )

            # Conditional prediction
            family_label = torch.tensor(
                [family],
                dtype=torch.long,
                device=DEVICE
            )

            cond_logits = model(context, family_label)[0, -1]

            # Unconditional prediction
            null_label = torch.tensor(
                [NULL_LABEL],
                dtype=torch.long,
                device=DEVICE
            )

            uncond_logits = model(context, null_label)[0, -1]

            # Convert logits to log probabilities
            log_cond = F.log_softmax(cond_logits, dim=-1)
            log_uncond = F.log_softmax(uncond_logits, dim=-1)

            # Classifier-Free Guidance
            guided_logits = (
                (1 + weight) * log_cond
                - weight * log_uncond
            )

            # Prevent sampling PAD and BOS
            guided_logits[0] = -float("inf")
            guided_logits[1] = -float("inf")

            # Sample next amino acid
            output = torch.distributions.Categorical(
                logits=guided_logits
            ).sample().item()

            # Stop at EOS
            if output == 2:
                break

            sampled_sequence.append(output)

        return sampled_sequence


    if __name__ == "__main__":

        train_dataset = ProteinDataset("data/train.csv")

        # Load model (use the same architecture as during training)
        model = LSTM_ClassifierFree().to(DEVICE)

        checkpoint = torch.load(
            "protein_lstm_cfg_best.pth",
            map_location=DEVICE
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        model.eval()

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")

        # Generate approximately equally many sequences per family
        family_labels = [1] * N_SAMPLES #change here to generate sequences guided towards a specific family

        # Shuffle family order
        import random
        random.shuffle(family_labels)

        with torch.no_grad():

            tokens = []

            for i, family in enumerate(family_labels):

                id_s = sample_proteins_cfg(
                    model,
                    train_dataset,
                    family
                )

                
                tokens.append(id_s)


                if (i + 1) % 50 == 0:
                    print(f"Generated {i + 1}/{N_SAMPLES}")


        lengths = [len(seq)-1 for seq in tokens]
        tokens = [tokens + [2] for tokens in tokens]
        tokens = [
        seq + [0] * (129 - len(seq)) if len(seq) < 129 else seq
        for seq in tokens
    ]

        results_as_tokens = pd.DataFrame({
            "tokens": tokens,
            "length": lengths,
            "complete": True
        })
        
        results_as_tokens.to_csv(
            f"results/sequences/cfg_generated_tokens_weight_{weight}.csv",
            index=False
        )

        print("\nGeneration completed!")
    generated_df = results_as_tokens.copy()

    generated = torch.tensor(
    generated_df["tokens"].tolist(),
        dtype=torch.long
    ).to(DEVICE)

    lengths = torch.tensor(
        generated_df["length"].values,
        dtype=torch.long
    ).to(DEVICE)

    complete = torch.tensor(
        generated_df["complete"].values,
        dtype=torch.bool
    ).to(DEVICE)

    classifier = predictive_model.to(DEVICE)
    classifier.eval()

    with torch.no_grad():
        logits = classifier(generated, lengths, complete)
        predictions = logits.argmax(dim=1)

    generated_df["predicted_family"] = predictions.cpu().numpy()

    accuracy = generated_df[generated_df["predicted_family"] == 1].shape[0] / generated_df.shape[0]
    accuracy_list.append(accuracy)
    print(
        generated_df["predicted_family"]
        .value_counts()
        .sort_index()
    )
    print(f"Accuracy for weight {weight}: {accuracy:.4f}")
print("\nSummary of accuracies for different guidance weights:")
for weight, accuracy in zip([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0], accuracy_list):
    print(f"Weight {weight}: Accuracy {accuracy:.4f}")