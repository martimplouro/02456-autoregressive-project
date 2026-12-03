import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt

from protgen.data import ProteinDataset
from protgen.models.gru import GRULanguageModel
from protgen.models.classifier_with_gru import GruClassifier

BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
CONTEXT_SIZE = 3
VOCAB_SIZE = 23
IGNORE_INDEX = -1

train_dataset = ProteinDataset(r"data\train.csv")
val_dataset = ProteinDataset(r"data\val.csv")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

pretrained_model = GRULanguageModel()
pretrained_model.load_state_dict(torch.load("gru_model.pth", map_location="cpu"))

model = GruClassifier(pretrained_model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.linear.parameters(), lr=LEARNING_RATE) # ver se é o melhor optimizer

step = 0

train_loss = []
val_loss = []

for epoch in range(NUM_EPOCHS):

        epoch_train_loss = 0
        epoch_val_loss = 0

        model.train()
        model.embedding.eval()
        model.gru.eval()

        for x, x_shifted, y, lenght in train_loader:

                output = model(x, lenght)
                loss = criterion(output, y) # foi o chat que disse para dar reshape, tenho a certeza se é necessário mas deve ser

                optimizer.zero_grad()
                loss.backward()

                optimizer.step()
                step += 1

                epoch_train_loss += loss.item()

        train_loss.append(epoch_train_loss/len(train_loader)) # ver se é melhor mudar para média ponderada (contarem mais batches com mais numero de aminoácidos válidos)
        
        model.eval()

        with torch.no_grad():
                for x, x_shifted, y, lenght in val_loader:
                        
                        output = model(x, lenght)
                        loss = criterion(output, y)
                        
                        epoch_val_loss += loss.item()
                        
                val_loss.append(epoch_val_loss/len(val_loader))
       

        # print loss at every 10 epochs
        print(f"Epoch {epoch}, training loss = {train_loss[-1]} and validation loss = {val_loss[-1]}")

# Plot training and validation loss (chat que fez)
epochs = np.arange(1, len(train_loss) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_loss, 'r', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation loss')

plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Cross Entropy Loss')
plt.title('Training and Validation Loss')
plt.grid()
plt.show()

                

