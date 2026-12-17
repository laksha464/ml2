import torch.nn as nn
import torch 

class DigitClassifier(nn.Module):
  def __init__(self):  
   super().__init__()
   self.fc1 = nn.Linear(64,128)
   self.fc2 = nn.Linear(128,128)
   self.fc3 = nn.Linear(128,10)
  
  def forward(self, x):
        x = nn.functional.relu(self.fc1(x))
        x = nn.functional.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = DigitClassifier()

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)