
import pandas as pd
import torch
import torch.nn.functional as F

from protgen.models.cfg import LSTM_ClassifierFree
from protgen.data import ProteinDataset


# Configuration
N_SAMPLES = 100
NUM_FAMILIES = 3

GUIDANCE_WEIGHT = 0.0
MAX_LENGTH = 127

NULL_LABEL = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# LSTM with Classifier-Free Guidance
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
            (1 + GUIDANCE_WEIGHT) * log_cond
            - GUIDANCE_WEIGHT * log_uncond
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

    return train_dataset.decode(
        torch.tensor(sampled_sequence[1:])
    )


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
    family_labels = [
        i % NUM_FAMILIES for i in range(N_SAMPLES)
    ]

    # Shuffle family order
    import random
    random.shuffle(family_labels)

    with torch.no_grad():

        proteins = []
        families = []

        for i, family in enumerate(family_labels):

            protein = sample_proteins_cfg(
                model,
                train_dataset,
                family
            )

            proteins.append(protein)
            families.append(family)

            if (i + 1) % 50 == 0:
                print(f"Generated {i + 1}/{N_SAMPLES}")

    # Save results
    results = pd.DataFrame({
        "sequence": proteins,
        "family": families
    })

    results.to_csv(
        "results/sequences/cfg_generated.csv",
        index=False
    )

    print("\nGeneration completed!")
    print("\nFamily distribution:")
    print(results["family"].value_counts().sort_index())

    print("\nSequence length statistics:")
    print(pd.Series([len(p) for p in proteins]).describe())
