import torch 
import torch.nn as nn 
class ECGNet(nn.Module): 
    def __init__(self, n_classes=10): 
        super().__init__() 
        self.net = nn.Sequential(nn.Conv1d(1,32,7,padding=3),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(64,128,3,padding=1),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(128,256,3,padding=1),nn.BatchNorm1d(256),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,n_classes)) 
    def forward(self,x): return self.net(x) 
m = ECGNet() 
m.load_state_dict(torch.load('models/saved/ecg_model_best.pt',map_location='cpu')) 
print('SUCCESS') 
