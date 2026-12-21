from dataset import DigitsDataset
from torch.utils.data import DataLoader
from torch.utils.data import random_split
import torch


def split_dataset(dataset):
    generator = torch.Generator().manual_seed(40)
    train_dataset, val_dataset, test_dataset = random_split(dataset, [0.7, 0.15, 0.15], generator=generator)
    
    return train_dataset, val_dataset, test_dataset


def get_dataloaders():  
    dataset = DigitsDataset()
    train_dataset, val_dataset, test_dataset = split_dataset(dataset)

    loaders = dict(
        batch_size=30,
    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loaders)
    val_loader = DataLoader(val_dataset, shuffle=False, **loaders)
    test_loader = DataLoader(test_dataset, shuffle=False, **loaders)

    return train_loader, val_loader, test_loader