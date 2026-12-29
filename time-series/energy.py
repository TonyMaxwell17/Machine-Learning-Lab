import torch
import torch.nn as nn
import numpy as np

np.random.seed(42)
torch.manual_seed(42)

time_steps = np.arange(1000)
hour_of_day = time_steps % 24  # 0-23 的离散时间类别
temperature = 20 + 8 * np.sin(2 * np.pi * time_steps / 24) + np.random.randn(1000) * 0.5
energy_load = 100 + 5 * temperature + 30 * np.sin(2 * np.pi * (hour_of_day - 14) / 24) + np.random.randn(1000) * 2

cut = 800
def normalize(x):
    lo, hi = x[:cut].min(), x[:cut].max()
    return 2*(x-lo)/(hi-lo)-1, lo, hi

temperature_scaled, _, _ = normalize(temperature)
energy_scaled, lo, hi = normalize(energy_load)
seq_length = 24
X_temp, X_hour, y_target = [], [], []

for i in range(len(temperature_scaled) - seq_length):
    X_temp.append(temperature_scaled[i : i + seq_length])
    X_hour.append(hour_of_day[i : i + seq_length])
    y_target.append(energy_scaled[i + seq_length])

X_temp = torch.tensor(np.array(X_temp), dtype=torch.float32).unsqueeze(-1) # 增加特征维度 [样本数, 24, 1]
X_hour = torch.tensor(np.array(X_hour), dtype=torch.long)                  # 类别特征必须用 long 类型 [样本数, 24]
y_target = torch.tensor(y_target, dtype=torch.float32).unsqueeze(-1) # [样本数, 1]

class BuildingEnergyLSTM(nn.Module):
    def __init__(self, continuous_input_dim, cat_vocab_size, embedding_dim, hidden_size, num_layers):
        super(BuildingEnergyLSTM, self).__init__()

        self.hour_embedding = nn.Embedding(num_embeddings=cat_vocab_size, embedding_dim=embedding_dim)

        total_input_dim = continuous_input_dim + embedding_dim
        self.lstm = nn.LSTM(input_size=total_input_dim,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True) # batch_first=True 表示输入形状为 [batch, seq, feature]

        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x_cont, x_cat):
        hour_emb = self.hour_embedding(x_cat) # 形状变为 [batch, seq_length, embedding_dim]

        lstm_input = torch.cat((x_cont, hour_emb), dim=-1)

        lstm_out, (h_n, c_n) = self.lstm(lstm_input)

        last_step_output = lstm_out[:, -1, :]

        prediction = self.linear(last_step_output)
        return prediction

model = BuildingEnergyLSTM(continuous_input_dim=1, cat_vocab_size=24, embedding_dim=4, hidden_size=32, num_layers=2)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

n = cut - seq_length
epochs = 150
for epoch in range(epochs):
    model.train()

    outputs = model(X_temp[:n], X_hour[:n])

    loss = criterion(outputs, y_target[:n])

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

model.eval()
with torch.no_grad():
    pred = model(X_temp[n:], X_hour[n:]).flatten().numpy()
    pred = (pred+1)*(hi-lo)/2+lo
    truth = energy_load[cut:]
    assert pred.shape == truth.shape and np.isfinite(pred).all()
    print("Held-out MAE", np.mean(abs(truth-pred)))
    print("24-hour persistence MAE", np.mean(abs(truth-energy_load[cut-24:-24])))
