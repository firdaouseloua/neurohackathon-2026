"""Extended EEG channel quality metrics."""

import numpy as np

from preprocessing.bad_channels import detect_bad_channels


def robust_zscore(values):
    """Calculate robust z-scores using the median and MAD."""

    median = np.median(values)
    mad = np.median(np.abs(values - median))

    if mad == 0:
        return np.full_like(values, np.nan, dtype=float)

    return 0.6745 * (values - median) / mad


def assess_channel_quality(raw, window_seconds=5):
    """Characterize different types of channel abnormalities."""

    eeg = raw.copy().pick("eeg")
    data = eeg.get_data() * 1e6

    # Preserve our original detector as a baseline.
    results = detect_bad_channels(eeg)

    results["baseline_detector"] = results["suspected_bad"]

    # Absolute DC offset.
    results["median_uV"] = np.median(data, axis=1)
    results["abs_offset_uV"] = results["median_uV"].abs()

    results["offset_robust_z"] = robust_zscore(
        results["abs_offset_uV"].to_numpy()
    )

    # Window-based variance decomposition.
    sfreq = eeg.info["sfreq"]
    window_samples = int(window_seconds * sfreq)

    if window_samples < 1:
        raise ValueError("Invalid window duration")

    n_windows = data.shape[1] // window_samples

    if n_windows >= 2:
        trimmed = data[:, :n_windows * window_samples]

        windows = trimmed.reshape(
            data.shape[0],
            n_windows,
            window_samples,
        )

        window_means = windows.mean(axis=2)

        total_var = trimmed.var(axis=1)
        within_var = windows.var(axis=2).mean(axis=1)
        between_var = window_means.var(axis=1)

        results["within_std_uV"] = np.sqrt(within_var)
        results["baseline_std_uV"] = np.sqrt(between_var)
        results["baseline_range_uV"] = np.ptp(
            window_means, axis=1
        )

        results["baseline_variance_fraction"] = np.divide(
            between_var,
            total_var,
            out=np.full_like(total_var, np.nan),
            where=total_var > 0,
        )

    else:
        results["within_std_uV"] = np.nan
        results["baseline_std_uV"] = np.nan
        results["baseline_range_uV"] = np.nan
        results["baseline_variance_fraction"] = np.nan

    results["within_robust_z"] = robust_zscore(
        results["within_std_uV"].to_numpy()
    )

    # Exploratory criteria, not validated rejection rules.
    results["high_offset"] = results["offset_robust_z"] > 3.5

    results["high_local_variability"] = (
        results["within_robust_z"] > 3.5
    )

    results["extended_detector"] = (
        results["baseline_detector"]
        | results["high_offset"]
        | results["high_local_variability"]
    )

    results["n_windows"] = n_windows

    return results
