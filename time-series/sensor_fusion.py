import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import xgboost as xgb


np.random.seed(42)
num_samples = 1000

camera_curve = np.sin(np.linspace(0, 20, num_samples)) * 30 + np.random.randn(num_samples) * 2
radar_dist = np.random.uniform(10, 150, num_samples)
speed = np.random.uniform(20, 80, num_samples)
prev_steering = np.roll(camera_curve, 1) # 简单模拟上一时刻状态
prev_steering[0] = 0

df_sensors = pd.DataFrame({
    'camera_curve': camera_curve,
    'radar_dist': radar_dist,
    'speed': speed,
    'prev_steering': prev_steering
})

target_steering = camera_curve * 0.8 - (speed / 100) * 2 + (50 / radar_dist) + np.random.randn(num_samples)

seq_length = 5
X_seq, y_target = [], []
for i in range(len(df_sensors) - seq_length):
    X_seq.append(df_sensors.iloc[i : i + seq_length].values)
    y_target.append(target_steering[i + seq_length])

X_seq = torch.tensor(np.array(X_seq), dtype=torch.float32) # [样本数, 5帧, 4个特征]
y_target = np.array(y_target)

class SensorLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(SensorLSTMEncoder, self).__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, batch_first=True)

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        return lstm_out[:, -1, :]


# Train only on the first 80% and compare with a current-frame baseline.
torch.manual_seed(42)
n = int(0.8*len(y_target))
mu, sd = X_seq[:n].mean((0,1)), X_seq[:n].std((0,1))
X_seq = (X_seq-mu)/sd
encoder = SensorLSTMEncoder(input_dim=4, hidden_dim=8)
net = nn.Sequential(encoder, nn.Linear(8, 1))
optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
y = torch.tensor(y_target[:n], dtype=torch.float32)
for _ in range(100):
    optimizer.zero_grad()
    loss = nn.functional.mse_loss(net(X_seq[:n]).flatten(), y)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    memory = encoder(X_seq).numpy()
current = df_sensors.iloc[seq_length:].reset_index(drop=True)
combined = pd.concat([current, pd.DataFrame(memory, columns=[f"memory{i}" for i in range(8)])], axis=1)
for features in (current, combined):
    model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    model.fit(features.iloc[:n], y_target[:n])
    pred = model.predict(features.iloc[n:])
    print(features.shape[1], "features, held-out MAE", abs(pred-y_target[n:]).mean())

if "--shap" in __import__("sys").argv:
    import shap
    import matplotlib.pyplot as plt
    explanation = shap.TreeExplainer(model)(combined.iloc[n:n+1])
    shap.plots.waterfall(explanation[0], show=False)
    plt.savefig("sensor_attribution.png", bbox_inches="tight")
