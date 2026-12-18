from dataset import DigitsDataset
from torch.utils.data import DataLoader
from model import DigitClassifier
import torch.nn as nn
import torch

digits = DigitsDataset()
dataloader_digits = DataLoader(digits, batch_size=30, shuffle = True)
model = DigitClassifier()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.CrossEntropyLoss()

for epoch in range(60): 
    losses = []
    for data, target in dataloader_digits:
        optimizer.zero_grad()
        outputs = model(data)
        loss = loss_function(outputs, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    avg_loss = sum(losses) / len(losses)         
    print(avg_loss)
    
