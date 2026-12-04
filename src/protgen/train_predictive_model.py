import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd

import random

import numpy as np
import matplotlib.pyplot as plt

from protgen.data import ProteinDataset
from protgen.models.lstm import LSTMLanguageModel
from protgen.models.predictive_model import LSTMClassifier

BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
CONTEXT_SIZE = 3
VOCAB_SIZE = 23
IGNORE_INDEX = -1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

train_dataset = ProteinDataset("data/train.csv")
val_dataset = ProteinDataset("data/val.csv")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

pretrained_model = LSTMLanguageModel()
pretrained_model.load_state_dict(torch.load("lstm_model.pth", map_location=device))
pretrained_model = pretrained_model.to(device)

model = LSTMClassifier(pretrained_model).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.linear.parameters(), lr=LEARNING_RATE) # ver se é o melhor optimizer

step = 0

length_ratios = [0.25, 0.5, 0.75, 1]

train_loss = {ratio: [] for ratio in length_ratios}
val_loss = {ratio: [] for ratio in length_ratios}

for epoch in range(NUM_EPOCHS):

        epoch_train_loss = {ratio: 0.0 for ratio in length_ratios}
        train_count = {ratio: 0 for ratio in length_ratios}

        model.train()
        model.lstm.dropout = 0.0 # se for na cpu tirar isto e meter o que está em baixo; supostamente o resultado é o mesmo mas não tenho a certeza
        '''
        model.embedding.eval()
        model.gru.eval()
        '''

        for x, x_shifted, y, length in train_loader:

                x = x.to(device)
                y = y.to(device)
                length = length.to(device)

                ratio = random.choice(length_ratios)
                length = torch.ceil(length * ratio).to(torch.int64) # ceil arredonda para cima para não haver valores decimais nem menores que 1 e converte em int64 porque é o tipo dos indexs

                x_partial = x.clone()
                for i in range(x.size(0)):
                        n = length[i].item()
                        if ratio == 1:
                               x_partial[i, n + 2:] = 0 # keeps EOS
                        else:
                               x_partial[i, n + 1:] = 0 # removes EOS for partial sequences

                complete = torch.full((x.size(0),), ratio == 1, dtype=torch.bool, device=device)
                output = model(x_partial, length, complete)
                loss = criterion(output, y) 

                optimizer.zero_grad()
                loss.backward()

                optimizer.step()
                step += 1

                epoch_train_loss[ratio] += loss.item()
                train_count[ratio] += 1

        for ratio in length_ratios:
               if train_count[ratio] > 0: # podemos tirar se virmos que nunca é 0
                      train_loss[ratio].append(epoch_train_loss[ratio] / train_count[ratio])
        
        model.eval()

        with torch.no_grad():
                for ratio in length_ratios:

                    epoch_val_loss = 0
                        
                    for x, x_shifted, y, length in val_loader:

                            x = x.to(device)
                            y = y.to(device)
                            length = length.to(device)

                            length = torch.ceil(length * ratio).to(torch.int64)

                            x_partial = x.clone()
                            for i in range(x.size(0)):
                                n = length[i].item()
                                if ratio == 1:
                                        x_partial[i, n + 2:] = 0 # keeps EOS
                                else:
                                        x_partial[i, n + 1:] = 0 # removes EOS for partial sequences

                            complete = torch.full((x.size(0),), ratio == 1, dtype=torch.bool, device=device)
                            output = model(x_partial, length, complete)
                            loss = criterion(output, y)

                            epoch_val_loss += loss.item()
                    
                    val_loss[ratio].append(epoch_val_loss/len(val_loader))    


        print(f"Epoch {epoch + 1}, {train_count[0.25]} branches used 25%, {train_count[0.5]} branches used 50%, {train_count[0.75]} branches used 75% and {train_count[1]} branches used 100%")
        print(f"Epoch {epoch + 1}, training loss for 25% = {train_loss[0.25][-1]}, training loss for 50% = {train_loss[0.5][-1]}, training loss for 75% = {train_loss[0.75][-1]} and training loss for 100% = {train_loss[1][-1]}")
        print(f"Epoch {epoch + 1}, validation loss for 25% = {val_loss[0.25][-1]}, validation loss for 50% = {val_loss[0.5][-1]}, validation loss for 75% = {val_loss[0.75][-1]} and validation loss for 100% = {val_loss[1][-1]}")

torch.save(
    model.state_dict(),
    "predictive_model.pth"
)

losses_df = pd.DataFrame({
    "epoch": range(1, NUM_EPOCHS + 1),
    "train_loss_25": train_loss[0.25],
    "train_loss_50": train_loss[0.50],
    "train_loss_75": train_loss[0.75],
    "train_loss_100": train_loss[1],
    "val_loss_25": val_loss[0.25],
    "val_loss_50": val_loss[0.50],
    "val_loss_75": val_loss[0.75],
    "val_loss_100": val_loss[1],
})

losses_df.to_csv("predictive_model.csv", index=False)

# Plot das losses
plt.figure(figsize=(10, 5))

for ratio in length_ratios:
    plt.plot(range(1, NUM_EPOCHS + 1), train_loss[ratio],
             label=f"Train {ratio*100:.0f}%")
    plt.plot(range(1, NUM_EPOCHS + 1), val_loss[ratio],
             linestyle="--", label=f"Validation {ratio*100:.0f}%")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid()
plt.show()