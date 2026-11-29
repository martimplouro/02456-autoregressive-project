import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader

from protgen.data import ProteinDataset
from protgen.models.transformer import TransformerLanguageModel

BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
CONTEXT_SIZE = 3
VOCAB_SIZE = 23
IGNORE_INDEX = 0

train_dataset = ProteinDataset(r"C:\Users\vasco\Desktop\Masters\Fall_26\Deep learning\Projeto\02456-autoregressive-project\data\train.csv")
val_dataset = ProteinDataset(r"C:\Users\vasco\Desktop\Masters\Fall_26\Deep learning\Projeto\02456-autoregressive-project\data\val.csv")
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=True)

model = TransformerLanguageModel(vocab_size=VOCAB_SIZE, embedding_dim=32, max_lenght=129) # ver se max_lenght está bem

criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE) # ver se é o melhor optimizer

step = 0
model.train()

train_loss = []
val_loss = []

for epoch in range(NUM_EPOCHS):

        epoch_train_loss = []
        epoch_val_loss = []

        model.train()
        for x, x_shifted, _, length in train_loader:

                output = model(x)
                loss = criterion(x, x_shifted)

                

