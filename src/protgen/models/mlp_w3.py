import torch
import torch.nn as nn
import torch.nn.functional as F

#MLP sem familia - vamos ter uma cena com 4 classes em vez de 3 e a quarta classificação será "no family"
class MLP_nofam(nn.Module):

    def __init__(
        self,
        vocab_size=23, #numero de aminoacidos que podemos prever mais o start, end e o padding
        embedding_dim=32, #tem a ver com embedding
        context_size=3, #numero de aminoacidos que vamos usar para prever o proximo
        hidden_dim=512,  #numero de neuronios
        dropout=0.20
    ):
        
        super().__init__()

        self.context_size = context_size

        self.dropout = nn.Dropout(dropout)

        self.embedding = nn.Embedding( #o embedding faz com que a nn nao use relacoes numericas entre os tokens dos aminoacidos
            vocab_size,                #tipo 3(A) < 4(C)
            embedding_dim,
            padding_idx=0
        )

        input_dim = context_size * embedding_dim

        self.fc1 = nn.Linear(
            input_dim,
            hidden_dim
        )   

        self.fc2 = nn.Linear(
            hidden_dim, vocab_size
        )

    def forward(self, x):

        x = self.embedding(x)

        x = x.reshape(x.shape[0], -1)

        #family = self.family_embedding(family)

        #x = torch.cat((x, family), dim=1)

        x = F.relu(self.fc1(x))

        x = self.dropout(x)

        logits = self.fc2(x) # temos só de confirmar o numero de layers e ativation functions
        return logits

        

if __name__ == "__main__": # only prints the tensor shape when the file is run from here, not when imported
    model = MLP_nofam()
    x = torch.randint(1, 23, (4, 3))
    #family = torch.randint(0, 3, (4,))
    logits = model(x)
    print(logits.shape)  # expect torch.Size([4, 23])
