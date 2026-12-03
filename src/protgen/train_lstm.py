import os

import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.lstm import LSTMLanguageModel


RUN_NAME      = os.environ.get("RUN_NAME", "ref")
NUM_EPOCHS    = int(os.environ.get("NUM_EPOCHS", 40))
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", 64))
HIDDEN_DIM    = int(os.environ.get("HIDDEN_DIM", 128))
NUM_LAYERS    = int(os.environ.get("NUM_LAYERS", 2))
DROPOUT       = float(os.environ.get("DROPOUT", 0.15))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", 0.001))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))


VOCAB_SIZE = 23
IGNORE_INDEX = -1

torch.manual_seed(0)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIG = (f"emb={EMBEDDING_DIM} hidden={HIDDEN_DIM} layers={NUM_LAYERS} "
          f"dropout={DROPOUT} lr={LEARNING_RATE} epochs={NUM_EPOCHS}")

print(f"Run: {RUN_NAME} | device: {DEVICE}")
print(f"Config: {CONFIG}")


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
model = LSTMLanguageModel(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params:,}")


# Loss and optimiser
criterion = nn.CrossEntropyLoss(
    ignore_index=IGNORE_INDEX,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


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

        optimizer.zero_grad()

        logits = model(x)

        # Flatten predictions and targets
        logits = logits.reshape(-1, VOCAB_SIZE)
        targets = x_shifted.reshape(-1)

        loss = criterion(logits, targets)

        loss.backward()
        optimizer.step()

        valid_tokens = (targets != IGNORE_INDEX).sum().item()

        total_train_loss += loss.item() * valid_tokens
        total_train_tokens += valid_tokens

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

            logits = model(x)

            logits = logits.reshape(-1, VOCAB_SIZE)
            targets = x_shifted.reshape(-1)

            loss = criterion(logits, targets)

            valid_tokens = (targets != IGNORE_INDEX).sum().item()

            total_val_loss += loss.item() * valid_tokens
            total_val_tokens += valid_tokens

    val_loss = total_val_loss / total_val_tokens

    # Save the checkpoint only when validation improves
    if not val_loss_save or val_loss < min(val_loss_save):
        torch.save(model.state_dict(), f"lstm_{RUN_NAME}.pth")

    val_loss_save.append(val_loss)

    print(
        f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Validation Loss: {val_loss:.4f}"
    )


# Save loss history
losses_df = pd.DataFrame({
    "epoch": range(1, NUM_EPOCHS + 1),
    "train_loss": train_loss_save,
    "val_loss": val_loss_save
})

losses_df.to_csv(f"lstm_{RUN_NAME}_losses.csv", index=False)


# Summary. The config is read back out of the saved checkpoint rather than from
# the variables above, so this line cannot disagree with the weights on disk.
state = torch.load(f"lstm_{RUN_NAME}.pth", map_location="cpu")
saved_hidden = state["lstm.weight_hh_l0"].shape[0] // 4
saved_emb = state["embedding.weight"].shape[1]
saved_layers = sum(1 for k in state if k.startswith("lstm.weight_hh_l"))

best = min(val_loss_save)

print(f"\nRUN {RUN_NAME}")
print(f"  requested: {CONFIG}")
print(f"  in checkpoint: emb={saved_emb} hidden={saved_hidden} layers={saved_layers}")
print(f"  parameters: {n_params:,}")
print(f"  BEST val loss: {best:.4f} at epoch {val_loss_save.index(best) + 1}")