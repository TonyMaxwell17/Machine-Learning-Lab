from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

folder = Path(__file__).resolve().parent
epochs = pd.read_csv(folder / "epochs.csv")
scores = pd.read_csv(folder / "metrics.csv").query("split=='test' and target=='all'")
colors = {"MeanLSTM":"#04766c", "LSTM":"#204780", "MLP":"#ae5825", "Cubic":"#66558c"}
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
for (model, seed), group in epochs.groupby(["model", "seed"]):
    left.semilogy(group.epoch, group.dev, color=colors[model], lw=1.2, alpha=0.75,
                  label=model if seed == 17 else None)
left.set(title="Validation loss across three seeds", xlabel="Epoch", ylabel="Standardised MSE")
left.legend(frameon=False)
for row in scores.itertuples():
    if row.learner in colors:
        right.barh(row.learner, row.mae_g, height=.55, color=colors[row.learner])
        right.text(row.mae_g+.009, row.learner, f"{row.mae_g:.3f}", va="center")
right.set(title="October holdout · 359 flights", xlabel="Mean absolute error against simulation (g)", xlim=(0,.54))
for ax in (left, right):
    ax.spines[["top","right"]].set_visible(False)
    ax.title.set_fontweight("bold")

fig.savefig(folder.parent / "figures" / "learning.png", dpi=165)
