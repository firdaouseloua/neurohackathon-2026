"""Automated EEG quality assessment for the HABS dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.load_data import load_eeg
from preprocessing.channel_metrics import assess_channel_quality
from preprocessing.window_quality import assess_windows


# Start small before processing the entire dataset.
RECORDINGS = 3
WINDOW_SECONDS = 5


def evaluate_detector(predicted, reference):
    """Measure agreement with HABS channel exclusions."""

    tp = int((predicted & reference).sum())
    fp = int((predicted & ~reference).sum())
    fn = int((~predicted & reference).sum())
    tn = int((~predicted & ~reference).sum())

    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn
        else np.nan
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def process(data_dir: Path, out_dir: Path) -> None:
    """Run EEG quality assessment across recordings."""

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    recordings = sorted(
        data_dir.glob(
            "CURATED/P*/P*_task-resting-state_*.bdf"
        )
    )

    if not recordings:
        raise FileNotFoundError(
            f"No resting-state recordings found in {data_dir}"
        )

    if RECORDINGS is not None:
        recordings = recordings[:RECORDINGS]

    print(f"Processing {len(recordings)} recordings")

    channel_tables = []
    window_tables = []
    summaries = []
    evaluations = []

    for bdf in recordings:

        print(f"\nProcessing: {bdf.stem}")

        participant = bdf.parent.name

        # Load CURATED EEG without additional filtering.
        curated = load_eeg(bdf)

        # Channel-level quality assessment.
        channels = assess_channel_quality(
            curated,
            window_seconds=WINDOW_SECONDS,
        )

        # Temporal quality assessment.
        windows = assess_windows(
            curated,
            window_seconds=WINDOW_SECONDS,
        )

        channels.insert(0, "recording", bdf.stem)
        channels.insert(0, "participant", participant)

        windows.insert(0, "recording", bdf.stem)
        windows.insert(0, "participant", participant)

        baseline_count = int(
            channels["baseline_detector"].sum()
        )

        extended_count = int(
            channels["extended_detector"].sum()
        )

        # Find the corresponding HABS PREPROCESSED file.
        relative = bdf.relative_to(data_dir / "CURATED")

        preprocessed_path = (
            data_dir / "PREPROCESSED" / relative
        )

        reference_available = preprocessed_path.exists()

        excluded = None
        channels["habs_excluded"] = pd.NA

        if reference_available:

            preprocessed = load_eeg(preprocessed_path)

            excluded = sorted(
                set(curated.ch_names)
                - set(preprocessed.ch_names)
            )

            channels["habs_excluded"] = (
                channels["channel"].isin(excluded)
            )

            reference = channels["habs_excluded"]

            # Compare both detection methods.
            for method in [
                "baseline_detector",
                "extended_detector",
            ]:

                metrics = evaluate_detector(
                    channels[method],
                    reference,
                )

                evaluations.append({
                    "participant": participant,
                    "recording": bdf.stem,
                    "method": method,
                    **metrics,
                })

            del preprocessed

        else:
            print("No matching PREPROCESSED recording")

        summaries.append({
            "participant": participant,
            "recording": bdf.stem,
            "sampling_rate": curated.info["sfreq"],
            "duration_s": (
                curated.n_times / curated.info["sfreq"]
            ),
            "n_channels": len(curated.ch_names),
            "n_windows": windows["window"].nunique(),
            "baseline_flagged": baseline_count,
            "extended_flagged": extended_count,
            "reference_available": reference_available,
            "habs_excluded_count": (
                len(excluded)
                if excluded is not None
                else np.nan
            ),
            "habs_excluded_channels": (
                ",".join(excluded)
                if excluded is not None
                else pd.NA
            ),
        })

        channel_tables.append(channels)
        window_tables.append(windows)

        print(f"Baseline flagged: {baseline_count}")
        print(f"Extended flagged: {extended_count}")
        print(f"HABS excluded: {excluded}")

        del curated

    # Save all outputs in the platform's output directory.
    pd.concat(
        channel_tables,
        ignore_index=True,
    ).to_csv(
        out_dir / "channel_quality.tsv",
        sep="\t",
        index=False,
    )

    pd.concat(
        window_tables,
        ignore_index=True,
    ).to_csv(
        out_dir / "window_quality.tsv",
        sep="\t",
        index=False,
    )

    pd.DataFrame(summaries).to_csv(
        out_dir / "recording_summary.tsv",
        sep="\t",
        index=False,
    )

    evaluation_columns = [
        "participant", "recording", "method",
        "TP", "FP", "FN", "TN",
        "precision", "recall", "f1",
    ]

    pd.DataFrame(
        evaluations,
        columns=evaluation_columns,
    ).to_csv(
        out_dir / "detector_evaluation.tsv",
        sep="\t",
        index=False,
    )

    print(f"\nAll results saved in {out_dir}")
