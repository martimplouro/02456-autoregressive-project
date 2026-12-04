import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.mlp_w3 import MLP_nofam

# Configuration. Chosen by the hyperparameter sweep in mlp_hyperparameters_study/.
BATCH_SIZE = 32
NUM_EPOCHS = 40
LEARNING_RATE = 0.001

EMBEDDING_DIM = 32
CONTEXT_SIZE = 3
HIDDEN_DIM = 512

VOCAB_SIZE = 23
PAD_TOKEN = 0
IGNORE_INDEX = -1

torch.manual_seed(0)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# Load datasets
train_dataset = ProteinDataset("data/train.csv")
val_dataset = ProteinDataset("data/val.csv")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# Initialise model
model = MLP_nofam(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    context_size=CONTEXT_SIZE,
    hidden_dim=HIDDEN_DIM
).to(DEVICE)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


# Loss and optimiser
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


def prepare_batch(x, x_shifted):
    """Turn padded sequences into (context, next token) pairs for the MLP."""

    # Add padding to the left of each sequence
    x_padded = torch.nn.functional.pad(x, (CONTEXT_SIZE - 1, 0), value=PAD_TOKEN)

    # Extract sliding windows of tokens
    contexts = x_padded.unfold(dimension=1, size=CONTEXT_SIZE, step=1)

    # Flatten batch and sequence dimensions
    contexts = contexts.reshape(-1, CONTEXT_SIZE)
    targets = x_shifted.reshape(-1)

    # Drop positions without a valid target
    mask = targets != IGNORE_INDEX

    return contexts[mask], targets[mask]


# Store losses
train_loss_save = []
val_loss_save = []


# Training
for epoch in range(NUM_EPOCHS):

    model.train()

    total_train_loss = 0
    total_train_tokens = 0

    for x, x_shifted, _, length in train_loader:

        x = x.to(DEVICE)
        x_shifted = x_shifted.to(DEVICE)

        contexts, targets = prepare_batch(x, x_shifted)

        optimizer.zero_grad()

        logits = model(contexts)

        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * targets.numel()
        total_train_tokens += targets.numel()

    train_loss = total_train_loss / total_train_tokens
    train_loss_save.append(train_loss)


    # Validation
    model.eval()

    total_val_loss = 0
    total_val_tokens = 0

    with torch.no_grad():

        for x, x_shifted, _, length in val_loader:

            x = x.to(DEVICE)
            x_shifted = x_shifted.to(DEVICE)

            contexts, targets = prepare_batch(x, x_shifted)

            logits = model(contexts)

            loss = criterion(logits, targets)

            total_val_loss += loss.item() * targets.numel()
            total_val_tokens += targets.numel()

    val_loss = total_val_loss / total_val_tokens

    # Save the checkpoint only when validation improves
    if not val_loss_save or val_loss < min(val_loss_save):
        torch.save(model.state_dict(), "mlp_nofamily.pth")

    val_loss_save.append(val_loss)

    print(
        f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Validation Loss: {val_loss:.4f}"
    )


# Save loss history
losses_df = pd.DataFrame({
    "epoch": range(1, NUM_EPOCHS + 1),
    "train_loss": train_loss_save,
    "val_loss": val_loss_save
})

losses_df.to_csv("mlp_no_fam_training_losses.csv", index=False)

best = min(val_loss_save)

print("\nTraining finished. Model saved to mlp_nofamily.pth")
print(f"BEST val loss: {best:.4f} at epoch {val_loss_save.index(best) + 1}")