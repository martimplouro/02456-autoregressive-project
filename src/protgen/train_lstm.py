import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.lstm import LSTMLanguageModel

# Configuration. Chosen by the hyperparameter sweep in lstm_hyperparameters_study/.
BATCH_SIZE = 32
NUM_EPOCHS = 40
LEARNING_RATE = 0.001

EMBEDDING_DIM = 64
HIDDEN_DIM = 256
NUM_LAYERS = 3
DROPOUT = 0.30

VOCAB_SIZE = 23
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
model = LSTMLanguageModel(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    dropout=DROPOUT
).to(DEVICE)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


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
        torch.save(model.state_dict(), "lstm_model.pth")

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

losses_df.to_csv("lstm_training_losses.csv", index=False)

best = min(val_loss_save)

print("\nTraining finished. LSTM model saved to lstm_model.pth")
print(f"BEST val loss: {best:.4f} at epoch {val_loss_save.index(best) + 1}")