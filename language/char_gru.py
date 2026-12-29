"""Train a character GRU from a local UTF-8 corpus and sample from it."""
import argparse
from pathlib import Path
import torch
from torch import nn


class CharGRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(CharGRU, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embedding = nn.Embedding(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, hidden):
        x = self.embedding(x)
        out, hidden = self.gru(x, hidden)
        out = self.fc(out)
        return out, hidden

    def init_hidden(self, batch_size):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size)


def run(path, epochs, length):
    text = Path(path).read_text(encoding="utf8")
    chars = sorted(set(text))
    if len(text) < 2 or epochs < 1:
        raise ValueError("Need at least two characters and one epoch")
    torch.manual_seed(42)
    lookup = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([[lookup[c] for c in text]])
    model = CharGRU(len(chars), 256, len(chars))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for epoch in range(epochs):
        hidden = model.init_hidden(1)
        total = 0
        for start in range(0, len(text)-1, 100):
            batch = ids[:, start:start+101]
            logits, hidden = model(batch[:, :-1], hidden.detach())
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), batch[:, 1:])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * (batch.size(1)-1)
        print(epoch+1, total/(len(text)-1))
    torch.save({"model": model.state_dict(), "chars": chars}, "char_gru.pt")
    model.eval()
    with torch.no_grad():
        sample, hidden = ids[:, :1], model.init_hidden(1)
        for _ in range(length):
            logits, hidden = model(sample[:, -1:], hidden)
            token = torch.multinomial(logits[:, -1].softmax(-1), 1)
            sample = torch.cat((sample, token), dim=1)
        print("".join(chars[i] for i in sample[0]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--length", type=int, default=120)
    run(**vars(p.parse_args()))
