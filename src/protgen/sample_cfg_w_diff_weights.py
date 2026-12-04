
import pandas as pd
import torch
import torch.nn.functional as F

from protgen.models.cfg import LSTM_ClassifierFree
from protgen.data import ProteinDataset


# Configuration
N_SAMPLES = 200
NUM_FAMILIES = 3

MAX_LENGTH = 127

NULL_LABEL = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights_list = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

for weight in weights_list:
    print(f"\nSampling with guidance weight: {weight}")
    def sample_proteins_cfg(model, train_dataset, family):

        sampled_sequence = [1]  # <BOS>

        for i in range(MAX_LENGTH):

            context = torch.tensor(
                [sampled_sequence],
                dtype=torch.long,
                device=DEVICE
            )

            family_label = torch.tensor(
                [family],
                dtype=torch.long,
                device=DEVICE
            )

            cond_logits = model(context, family_label)[0, -1]

            null_label = torch.tensor(
                [NULL_LABEL],
                dtype=torch.long,
                device=DEVICE
            )

            uncond_logits = model(context, null_label)[0, -1]

            log_cond = F.log_softmax(cond_logits, dim=-1)
            log_uncond = F.log_softmax(uncond_logits, dim=-1)

            guided_logits = (
                (1 + weight) * log_cond
                - weight * log_uncond
            )

            guided_logits[0] = -float("inf")
            guided_logits[1] = -float("inf")

            output = torch.distributions.Categorical(
                logits=guided_logits
            ).sample().item()

            if output == 2:
                break

            sampled_sequence.append(output)

        return train_dataset.decode(torch.tensor(sampled_sequence[1:]))


    if __name__ == "__main__":

        train_dataset = ProteinDataset("data/train.csv")

        model = LSTM_ClassifierFree().to(DEVICE)

        checkpoint = torch.load(
            "protein_lstm_cfg_best.pth",
            map_location=DEVICE
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        model.eval()

        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")

        family_labels = [1] * N_SAMPLES
<<<<<<< HEAD
        import random
        random.shuffle(family_labels)
=======
>>>>>>> ca83a46 (cfg sampling script, model exports, train_lstm)

        with torch.no_grad():

            proteins = []

            for i, family in enumerate(family_labels):

                id_s = sample_proteins_cfg(
                    model,
                    train_dataset,
                    family
                )

                
                proteins.append(id_s)

                if (i + 1) % 50 == 0:
                    print(f"Generated {i + 1}/{N_SAMPLES}")


        results_as_tokens = pd.DataFrame({
            "sequence": proteins
        })
        
        results_as_tokens.to_csv(
            f"results/sequences/cfg_generated_proteins_weight_{weight}.csv",
            index=False
        )

        print("\nGeneration completed!")