import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt

from protgen.data import ProteinDataset
from protgen.models.transformer import TransformerLanguageModel


BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
CONTEXT_SIZE = 3
VOCAB_SIZE = 23
IGNORE_INDEX = -1

train_dataset = ProteinDataset("data/train.csv")
val_dataset = ProteinDataset("data/val.csv")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

model = TransformerLanguageModel(vocab_size=VOCAB_SIZE, embedding_dim=64, max_lenght=129) # ver se max_lenght está bem

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

model = model.to(device)


criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # ver se é o melhor optimizer

step = 0
model.train()

train_loss = []
val_loss = []

for epoch in range(NUM_EPOCHS):

        epoch_train_loss = 0
        epoch_val_loss = 0

        model.train()
        for x, x_shifted, _, _ in train_loader:

                x = x.to(device)
                x_shifted = x_shifted.to(device)

                output = model(x)
                loss = criterion(output.reshape(-1, VOCAB_SIZE), x_shifted.reshape(-1)) # foi o chat que disse para dar reshape, tenho a certeza se é necessário mas deve ser

                optimizer.zero_grad()
                loss.backward()

                optimizer.step()
                step += 1

                epoch_train_loss += loss.item()

        train_loss.append(epoch_train_loss/len(train_loader)) # ver se é melhor mudar para média ponderada (contarem mais batches com mais numero de aminoácidos válidos)
        
        model.eval()

        with torch.no_grad():
                for x, x_shifted, _, _ in val_loader:

                        x = x.to(device)
                        x_shifted = x_shifted.to(device)
                        
                        output = model(x)
                        loss = criterion(output.reshape(-1, VOCAB_SIZE), x_shifted.reshape(-1))
                        
                        epoch_val_loss += loss.item()
                        
                val_loss.append(epoch_val_loss/len(val_loader))
       

        # print loss at every 10 epochs
        print(f"Epoch {epoch}, training loss = {train_loss[-1]} and validation loss = {val_loss[-1]}")

# Plot training and validation loss (chat que fez)
torch.save(model.state_dict(), "transformer_model.pth")
epochs = np.arange(1, len(train_loss) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, 'r', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation loss')

plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Cross Entropy Loss')
plt.title('Training and Validation Loss')
plt.grid()
plt.savefig("transformer_loss.png", dpi=200)
plt.close()

                

