"""Recreate the three-model error figure from the saved metric tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
splits = ["val", "oct", "locked"]
labels = ["Validation", "October (retro)", "Locked cohort"]
names = ["Shared-potential MLP", "Shared-potential LSTM", "Shared-mass MLP ablation"]
colors = ["#087f78", "#235789", "#c47b35"]

results = root / "results" / "metrics"
source = results if all((results / f"v12_nowind_{s}.csv").is_file() for s in splits) else root / "reference"
frames = [pd.read_csv(source / f"v12_nowind_{s}.csv") for s in splits]

expected_tags = [
    "PI_FuelPot_MLP_NoWind_V12",
    "PI_FuelPot_LSTM_NoWind_V12",
    "Abl_FuelPot_MLP_SharedMass_V12",
]
frames = [frame.set_index("tag").loc[expected_tags] for frame in frames]
x = np.arange(len(labels))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
for ax, metric, title in zip(
    axes, ["mae_g", "med_g"], ["Mean absolute error", "Median absolute error"]
):
    for i, (name, color) in enumerate(zip(names, colors)):
        values = [frame.iloc[i][metric] for frame in frames]
        bars = ax.bar(x + (i - 1) * 0.23, values, 0.21, label=name, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(title=title, ylabel="Error against simulator (g)", xticks=x, xticklabels=labels)
    ax.set_ylim(0, max(frame[metric].max() for frame in frames) * 1.22)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
output = root / "figures" / "replayed_error_comparison.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=180, bbox_inches="tight")
plt.close(fig)
print(output.name)
