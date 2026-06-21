import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

class FraudSenseLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers=1):
        super(FraudSenseLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return self.sigmoid(out).squeeze()

def get_random_forest():
    return RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced', random_state=42)