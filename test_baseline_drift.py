"""Investigate slow baseline changes in EEG channels."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.load_data import load_eeg


bdf = Path(
    "sample/CURATED/P001/"
    "P001_day-1_task-resting-state_multimodal.bdf"
)

raw = load_eeg(bdf)

sfreq = raw.info["sfreq"]
data = raw.get_data(picks="eeg") * 1e6

window_seconds = 5
window_samples = int(window_seconds * sfreq)
n_windows = data.shape[1] // window_samples

# Use complete windows for consistent variance decomposition.
trimmed = data[:, :n_windows * window_samples]

windows = trimmed.reshape(
    data.shape[0],
    n_windows,
    window_samples,
)

# Separate local variability from baseline changes.
window_means = windows.mean(axis=2)
window_variances = windows.var(axis=2)

total_variance = trimmed.var(axis=1)
within_variance = window_variances.mean(axis=1)
between_variance = window_means.var(axis=1)

baseline_fraction = np.divide(
    between_variance,
    total_variance,
    out=np.zeros_like(total_variance),
    where=total_variance > 0,
)

results = pd.DataFrame({
    "channel": raw.ch_names,
    "global_std_uV": np.sqrt(total_variance),
    "within_std_uV": np.sqrt(within_variance),
    "baseline_std_uV": np.sqrt(between_variance),
    "baseline_range_uV": np.ptp(window_means, axis=1),
    "baseline_variance_fraction": baseline_fraction,
})

results = results.sort_values(
    "baseline_std_uV",
    ascending=False,
)

print("\n===== BASELINE VARIABILITY =====")
print(results.round(3).to_string(index=False))

print("\n===== TEMPORAL CHANNELS =====")
print(
    results[
        results["channel"].isin(["T9", "T10", "T7", "T8"])
    ].round(3).to_string(index=False)
)

print("\nVariance decomposition valid:",
      np.allclose(
          total_variance,
          within_variance + between_variance
      ))

# Save quantitative results.
output = Path("results")
output.mkdir(exist_ok=True)

results.to_csv(
    output / "baseline_drift_P001.csv",
    index=False,
)

# Compare the actual signals and their local baselines.
channels = ["T9", "T10", "T7", "T8"]

fig, axes = plt.subplots(
    len(channels),
    1,
    figsize=(14, 10),
    sharex=True,
)

times = np.arange(trimmed.shape[1]) / sfreq

window_centers = (
    np.arange(n_windows) * window_samples
    + window_samples / 2
) / sfreq

for ax, channel in zip(axes, channels):
    idx = raw.ch_names.index(channel)

    ax.plot(
        times,
        trimmed[idx],
        linewidth=0.5,
        alpha=0.6,
        label="EEG signal",
    )

    ax.plot(
        window_centers,
        window_means[idx],
        color="red",
        marker="o",
        markersize=3,
        label="5-second mean",
    )

    ax.set_title(channel)
    ax.set_ylabel("Amplitude (µV)")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Time (s)")

fig.suptitle("EEG baseline variability — P001 CURATED")
fig.tight_layout()

figures = output / "figures"
figures.mkdir(exist_ok=True)

fig.savefig(
    figures / "baseline_drift_P001.png",
    dpi=180,
    bbox_inches="tight",
)

plt.close(fig)

print("\nSaved:")
print("results/baseline_drift_P001.csv")
print("results/figures/baseline_drift_P001.png")
