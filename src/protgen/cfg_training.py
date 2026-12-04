import torch
import torch.nn as nn

import pandas as pd
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.cfg import LSTM_ClassifierFree

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

torch.manual_seed(0)

model = LSTM_ClassifierFree().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=-1)

null_label = 3
p_drop = 0.1
num_epochs = 30

BATCH_SIZE = 32
VOCAB_SIZE = 23
IGNORE_INDEX = -1

train_dataset = ProteinDataset("data/train.csv")
val_dataset = ProteinDataset("data/val.csv")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

best_val_loss = float("inf")

train_loss_save = []
val_conditional_loss_save = []
val_unconditional_loss_save = []

for epoch in range(num_epochs):

    model.train()

    total_loss = 0
    total_tokens = 0

    for x, x_shifted, label, length in train_loader:
        x = x.to(device)
        x_shifted = x_shifted.to(device)
        label = label.to(device)

        # Randomly replace family labels with null
        drop_mask = torch.rand(
            label.shape, device=device
        ) < p_drop

        training_labels = label.clone()
        training_labels[drop_mask] = null_label

        # Forward pass
        logits = model(x, training_labels)

        # Calculate loss, ignoring padding (-1)
        targets = x_shifted.reshape(-1)

        loss = criterion(
            logits.reshape(-1, VOCAB_SIZE),
            targets
        )

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        valid_tokens = (targets != IGNORE_INDEX).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    average_loss = total_loss / total_tokens

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Training Loss: {average_loss:.4f}"
    )

    # Validation
    model.eval()

    conditional_loss = 0
    unconditional_loss = 0
    val_tokens = 0

    with torch.no_grad():

        for x, x_shifted, label, length in val_loader:

            x = x.to(device)
            x_shifted = x_shifted.to(device)
            label = label.to(device)

            targets = x_shifted.reshape(-1)
            valid_tokens = (targets != IGNORE_INDEX).sum().item()

            # Conditional prediction
            cond_logits = model(x, label)

            cond_loss = criterion(
                cond_logits.reshape(-1, VOCAB_SIZE),
                targets
            )

            conditional_loss += cond_loss.item() * valid_tokens

            # Unconditional prediction
            null_labels = torch.full_like(label, null_label)

            uncond_logits = model(x, null_labels)

            uncond_loss = criterion(
                uncond_logits.reshape(-1, VOCAB_SIZE),
                targets
            )

            unconditional_loss += uncond_loss.item() * valid_tokens

            val_tokens += valid_tokens

    conditional_loss /= val_tokens
    unconditional_loss /= val_tokens

    train_loss_save.append(average_loss)
    val_conditional_loss_save.append(conditional_loss)
    val_unconditional_loss_save.append(unconditional_loss)

    # Save best checkpoint
    if conditional_loss < best_val_loss:
        best_val_loss = conditional_loss

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "best_val_loss": best_val_loss,
        }, "protein_lstm_cfg_best.pth")

        print(f"New best model saved! Loss: {best_val_loss:.4f}")

    print("-" * 50)

    print(f"Conditional Validation Loss: {conditional_loss:.4f}")
    print(f"Unconditional Validation Loss: {unconditional_loss:.4f}")
    print("-" * 50)


losses_df = pd.DataFrame({
    "epoch": range(1, num_epochs + 1),
    "train_loss": train_loss_save,
    "val_conditional_loss": val_conditional_loss_save,
    "val_unconditional_loss": val_unconditional_loss_save
})

losses_df.to_csv("cfg_training_losses.csv", index=False)

print(f"\nTraining finished. Best conditional val loss: {best_val_loss:.4f}")
print("Saved protein_lstm_cfg_best.pth and cfg_training_losses.csv")