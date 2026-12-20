import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import DigitsDataset
from model import DigitClassifier
from torch.utils.data import random_split

def train(model, dataloader, optimizer, loss_fn):
    model.train()
    losses = []

    for data, target in dataloader:
        optimizer.zero_grad()
        loss = loss_fn(model(data), target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return sum(losses) / len(losses)

def split_dataset(dataset):
    train_dataset, val_dataset, test_dataset = random_split(dataset, [0.7, 0.15, 0.15])
    
    return train_dataset, val_dataset, test_dataset
    
    
def main():
    dataloader = DataLoader(DigitsDataset(), batch_size=30, shuffle=True)
    model = DigitClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    train_dataset, val_dataset, test_dataset = split_dataset(())    
    
    for epoch in range(60):
        avg_loss = train(model, dataloader, optimizer, loss_fn)
        print(f"Epoch {epoch:02d} - loss: {avg_loss:.4f}")
        
if __name__ == "__main__":
    main()