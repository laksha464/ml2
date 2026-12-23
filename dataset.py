from sklearn.datasets import load_digits
from torch.utils.data import Dataset
import torch 

class DigitsDataset(Dataset):
 def __init__(self):
     super().__init__()
     data = load_digits()
     self.data = torch.tensor(data.data, dtype=torch.float32) / 16.0
     self.target = torch.tensor(data.target)
 
 def __len__(self):
      return self.data.shape[0]
     
 def __getitem__(self, idx):
          features = self.data[idx]
          label = self.target[idx]
          return features, label