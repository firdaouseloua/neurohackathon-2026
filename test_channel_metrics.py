"""Compare baseline and extended channel detectors."""

from pathlib import Path

from preprocessing.load_data import load_eeg
from preprocessing.channel_metrics import assess_channel_quality


name = "P001_day-1_task-resting-state_multimodal.bdf"

curated = load_eeg(
    Path("sample/CURATED/P001") / name
)

preprocessed = load_eeg(
    Path("sample/PREPROCESSED/P001") / name
)

results = assess_channel_quality(curated)

excluded = set(curated.ch_names) - set(preprocessed.ch_names)

results["habs_excluded"] = results["channel"].isin(excluded)

columns = [
    "channel",
    "robust_z",
    "offset_robust_z",
    "within_robust_z",
    "baseline_detector",
    "extended_detector",
    "habs_excluded",
]

print("\n===== DETECTION RESULTS =====")

print(
    results[columns]
    .sort_values("within_robust_z", ascending=False)
    .round(3)
    .to_string(index=False)
)

for method in ["baseline_detector", "extended_detector"]:

    predicted = results[method]
    reference = results["habs_excluded"]

    tp = int((predicted & reference).sum())
    fp = int((predicted & ~reference).sum())
    fn = int((~predicted & reference).sum())
    tn = int((~predicted & ~reference).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n===== {method.upper()} =====")

    print("Detected:", results.loc[predicted, "channel"].tolist())

    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")

output = Path("results")
output.mkdir(exist_ok=True)

results.to_csv(
    output / "channel_metrics_P001.csv",
    index=False,
)

print("\nSaved: results/channel_metrics_P001.csv")
