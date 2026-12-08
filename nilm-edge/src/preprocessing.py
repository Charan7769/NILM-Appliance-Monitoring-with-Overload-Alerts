"""Data preprocessing module for NILM Edge Computing.

Phase 2 — Data Preprocessing:
- Validates and handles missing (NaN) or infinite values in power streams.
- Performs edge-safe median smoothing to suppress random noise without distorting transitions.
- Computes localized settled power estimates around event candidates.
- Calculates step magnitudes for downstream streaming detection (Phase 3).
- Generates comparative diagnostic plots and noise attenuation metrics.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

try:
    from src.config import (
        DEFAULT_CSV_PATH,
        MEDIAN_WINDOW,
        OUTPUTS_DIR,
        PREPROCESSED_PLOT_PATH,
        SETTLED_WINDOW,
    )
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        DEFAULT_CSV_PATH,
        MEDIAN_WINDOW,
        OUTPUTS_DIR,
        PREPROCESSED_PLOT_PATH,
        SETTLED_WINDOW,
    )


def median_smooth(
    signal: Union[np.ndarray, pd.Series, list],
    window_size: int = MEDIAN_WINDOW,
) -> Union[np.ndarray, pd.Series]:
    """Apply median filter to 1D power signal while preserving signal length and edges.

    Uses edge padding to safely compute window medians at boundaries without
    introducing artificial zero-dropoffs.

    Parameters
    ----------
    signal : np.ndarray or pd.Series or list
        1D input power signal.
    window_size : int
        Size of sliding median filter window. Must be a positive odd integer.
        Default is MEDIAN_WINDOW (5).

    Returns
    -------
    np.ndarray or pd.Series
        Smoothed signal with identical length and type as input.

    Raises
    ------
    ValueError
        If signal is empty, window_size <= 0, or window_size is even.
    """
    # Validate window_size
    if not isinstance(window_size, (int, np.integer)):
        raise ValueError(f"window_size must be an integer, got {type(window_size).__name__}.")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}.")
    if window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer, got {window_size}. Use an odd window (e.g. 3, 5, 7).")

    # Validate signal
    if signal is None:
        raise ValueError("Input signal cannot be None.")

    is_series = isinstance(signal, pd.Series)
    series_index = signal.index if is_series else None
    series_name = signal.name if is_series else None

    arr = np.asarray(signal, dtype=np.float64)
    n = len(arr)

    if n == 0:
        raise ValueError("Input signal is empty.")

    if window_size == 1 or n == 1:
        # Trivial window
        return pd.Series(arr, index=series_index, name=series_name) if is_series else arr.copy()

    # Edge padding: repeat boundary values
    pad_width = window_size // 2
    padded = np.pad(arr, pad_width, mode="edge")

    # Vectorized sliding window view
    try:
        from numpy.lib.stride_tricks import sliding_window_view
        windows = sliding_window_view(padded, window_shape=window_size)
        smoothed = np.median(windows, axis=-1)
    except (ImportError, AttributeError):
        # Fallback manual sliding window
        smoothed = np.empty(n, dtype=np.float64)
        for i in range(n):
            smoothed[i] = np.median(padded[i : i + window_size])

    if is_series:
        return pd.Series(smoothed, index=series_index, name=series_name)
    return smoothed


def calculate_settled_mean(
    signal: Union[np.ndarray, pd.Series, list],
    index: int,
    window: int = SETTLED_WINDOW,
) -> float:
    """Estimate settled power around a specific timestamp/transition index.

    Calculates the mean of available signal samples centered at `index`.
    Safely adapts window boundaries at the beginning and end of the array
    without introducing artificial or zero-padded values.

    Parameters
    ----------
    signal : np.ndarray or pd.Series or list
        1D power signal.
    index : int
        Target sample index around which to estimate settled level.
    window : int
        Window diameter in samples. Default is SETTLED_WINDOW (3).

    Returns
    -------
    float
        Mean settled power in Watts over the valid local neighborhood.

    Raises
    ------
    ValueError
        If signal is empty, window <= 0, or index is out of bounds.
    """
    if signal is None or len(signal) == 0:
        raise ValueError("Input signal cannot be empty.")
    if window <= 0:
        raise ValueError(f"Settled window must be positive, got {window}.")

    arr = np.asarray(signal, dtype=np.float64)
    n = len(arr)

    if index < 0 or index >= n:
        raise ValueError(f"Index {index} is out of bounds for signal of length {n}.")

    half = window // 2
    # Determine safe boundaries clamped to array limits [start, end)
    start_idx = max(0, index - half)
    end_idx = min(n, index + half + 1)

    local_slice = arr[start_idx:end_idx]
    if len(local_slice) == 0:
        return float(arr[index])

    return float(np.mean(local_slice))


def calculate_step(
    previous_values: Union[np.ndarray, pd.Series, list],
    current_values: Union[np.ndarray, pd.Series, list],
) -> float:
    """Calculate the step power magnitude between pre-event and post-event states.

    Formula:
        step_magnitude = mean(current_values) - mean(previous_values)

    Parameters
    ----------
    previous_values : array-like
        Power samples immediately preceding a candidate transition.
    current_values : array-like
        Power samples immediately succeeding a candidate transition.

    Returns
    -------
    float
        Step magnitude (ΔP) in Watts. Positive for ON events, negative for OFF events.

    Raises
    ------
    ValueError
        If either input array is empty or contains non-numeric values.
    """
    if previous_values is None or len(previous_values) == 0:
        raise ValueError("previous_values cannot be empty.")
    if current_values is None or len(current_values) == 0:
        raise ValueError("current_values cannot be empty.")

    prev_arr = np.asarray(previous_values, dtype=np.float64)
    curr_arr = np.asarray(current_values, dtype=np.float64)

    return float(np.mean(curr_arr) - np.mean(prev_arr))


def preprocess_power_signal(
    signal: Union[np.ndarray, pd.Series, list],
    median_window: int = MEDIAN_WINDOW,
) -> Union[np.ndarray, pd.Series]:
    """Execute complete edge preprocessing pipeline on aggregate power stream.

    Pipeline stages:
    1. Input validation & dimensionality checking.
    2. Missing value (NaN) detection and linear interpolation / edge fill.
    3. Infinite value (+inf / -inf) detection and clipping to neighboring finite bounds.
    4. Edge-preserving median smoothing (default 5-sample window).

    Parameters
    ----------
    signal : np.ndarray or pd.Series or list
        Raw aggregate power signal.
    median_window : int
        Median filter window size. Default is MEDIAN_WINDOW (5).

    Returns
    -------
    np.ndarray or pd.Series
        Cleaned, smoothed power signal ready for Phase 3 step detection.
        Preserves original length and input container type.

    Raises
    ------
    ValueError
        If input signal is empty or contains no finite numeric data.
    """
    if signal is None:
        raise ValueError("Input signal cannot be None.")

    is_series = isinstance(signal, pd.Series)
    series_index = signal.index if is_series else None
    series_name = signal.name if is_series else None

    arr = np.asarray(signal, dtype=np.float64).copy()
    n = len(arr)

    if n == 0:
        raise ValueError("Input signal cannot be empty.")

    # Check for non-finite values
    nan_mask = np.isnan(arr)
    inf_mask = np.isinf(arr)

    if nan_mask.all() or inf_mask.all():
        raise ValueError("Input signal contains no valid finite numerical values.")

    # 1. Handle Infinite values: clamp to finite min/max or nearest finite
    if inf_mask.any():
        finite_vals = arr[~inf_mask & ~nan_mask]
        if len(finite_vals) > 0:
            finite_max = np.max(finite_vals)
            finite_min = np.min(finite_vals)
            # Replace +inf with finite_max, -inf with finite_min
            arr[arr == np.inf] = finite_max
            arr[arr == -np.inf] = finite_min
        else:
            arr[inf_mask] = 0.0

    # 2. Handle NaN values: linear interpolation across valid indices
    if nan_mask.any():
        indices = np.arange(n)
        valid_mask = ~np.isnan(arr)
        # Interpolate inside interior, and nearest-pad at boundaries
        arr[nan_mask] = np.interp(indices[nan_mask], indices[valid_mask], arr[valid_mask])

    # 3. Apply median smoothing
    smoothed = median_smooth(arr, window_size=median_window)

    if is_series:
        return pd.Series(smoothed, index=series_index, name=series_name)
    return smoothed


def calculate_signal_stats(
    raw_signal: Union[np.ndarray, pd.Series],
    smoothed_signal: Union[np.ndarray, pd.Series],
    step_exclusion_threshold: float = 50.0,
) -> Dict[str, Any]:
    """Compute comparative statistical metrics between raw and smoothed power signals.

    Noise reduction percentage is evaluated on steady-state sample-to-sample fluctuations
    (excluding genuine transition steps greater than `step_exclusion_threshold` W):
        NR% = (1 - std(diff(smoothed)[steady]) / std(diff(raw)[steady])) * 100%

    This isolates random sensor noise rejection without artificially confounding legitimate
    appliance switching events.

    Parameters
    ----------
    raw_signal : array-like
        Raw aggregate power signal.
    smoothed_signal : array-like
        Smoothed aggregate power signal.
    step_exclusion_threshold : float
        Threshold in Watts to delineate genuine steps from noise fluctuations (default: 50.0 W).

    Returns
    -------
    dict
        Dictionary containing raw stats, smoothed stats, residual std, and noise reduction %.
    """
    raw = np.asarray(raw_signal, dtype=np.float64)
    smoothed = np.asarray(smoothed_signal, dtype=np.float64)

    if len(raw) != len(smoothed) or len(raw) == 0:
        raise ValueError("Raw and smoothed signals must have identical non-zero lengths.")

    # High-frequency noise estimation via first-differences
    raw_diff = np.diff(raw)
    smooth_diff = np.diff(smoothed)

    # Exclude macro step transitions (> threshold) to isolate steady-state sensor noise
    steady_mask = np.abs(smooth_diff) < step_exclusion_threshold
    if not np.any(steady_mask):
        steady_mask = np.ones(len(smooth_diff), dtype=bool)

    raw_diff_std = float(np.std(raw_diff[steady_mask]))
    smooth_diff_std = float(np.std(smooth_diff[steady_mask]))

    # Noise attenuation percentage based on steady-state difference variance
    if raw_diff_std > 0:
        noise_reduction_pct = (1.0 - (smooth_diff_std / raw_diff_std)) * 100.0
    else:
        noise_reduction_pct = 0.0

    residuals = raw - smoothed
    residual_std = float(np.std(residuals))

    return {
        "raw": {
            "mean": float(np.mean(raw)),
            "std": float(np.std(raw)),
            "min": float(np.min(raw)),
            "max": float(np.max(raw)),
            "steady_diff_std": raw_diff_std,
        },
        "smoothed": {
            "mean": float(np.mean(smoothed)),
            "std": float(np.std(smoothed)),
            "min": float(np.min(smoothed)),
            "max": float(np.max(smoothed)),
            "steady_diff_std": smooth_diff_std,
        },
        "residual_std": residual_std,
        "noise_reduction_percentage": float(np.clip(noise_reduction_pct, 0.0, 100.0)),
    }


def plot_preprocessed_power(
    raw_signal: Union[np.ndarray, pd.Series],
    smoothed_signal: Union[np.ndarray, pd.Series],
    output_path: Optional[Union[str, Path]] = None,
    zoom_range: Tuple[int, int] = (1750, 2050),
) -> Path:
    """Generate diagnostic figure comparing raw vs preprocessed power streams.

    Visualizes:
    - Panel 1: Full 1-hour overview (Raw vs Median-Smoothed).
    - Panel 2: Zoomed-in transient window around a major transition (kettle ON/OFF).
    - Panel 3: High-frequency residual noise distribution (raw - smoothed).

    Parameters
    ----------
    raw_signal : array-like
        Raw aggregate power.
    smoothed_signal : array-like
        Smoothed aggregate power.
    output_path : str or Path, optional
        Target image path. Defaults to outputs/preprocessed_power.png.
    zoom_range : tuple of (int, int)
        Start and end seconds for zoomed inspection window.

    Returns
    -------
    Path
        Absolute path to the saved figure.
    """
    raw = np.asarray(raw_signal, dtype=np.float64)
    smoothed = np.asarray(smoothed_signal, dtype=np.float64)
    n = len(raw)
    seconds = np.arange(n)

    out = Path(output_path) if output_path else PREPROCESSED_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(13, 9), dpi=150)

    # Panel 1: Full 1-hour Overview
    ax_full = axes[0]
    ax_full.plot(seconds, raw, color="#94a3b8", linewidth=0.7, alpha=0.75, label="Raw Aggregate (with 6W noise)")
    ax_full.plot(seconds, smoothed, color="#0284c7", linewidth=1.1, alpha=0.95, label="Smoothed (5-pt Median Filter)")
    ax_full.set_title("NILM Phase 2: Full 1-Hour Household Power Preprocessing (1 Hz)", fontsize=11, fontweight="bold")
    ax_full.set_ylabel("Power (W)", fontsize=10)
    ax_full.grid(True, linestyle=":", alpha=0.6)
    ax_full.legend(loc="upper right", framealpha=0.9)
    ax_full.set_xlim(0, n)
    ax_full.set_ylim(bottom=0)

    # Panel 2: Zoomed Transient Window
    ax_zoom = axes[1]
    z_start, z_end = zoom_range
    z_mask = (seconds >= z_start) & (seconds <= z_end)
    ax_zoom.plot(seconds[z_mask], raw[z_mask], color="#94a3b8", linewidth=1.0, alpha=0.75, marker=".", markersize=3, label="Raw Aggregate")
    ax_zoom.plot(seconds[z_mask], smoothed[z_mask], color="#0d9488", linewidth=1.8, label="Median Smoothed (Preserved Steps)")
    ax_zoom.axvline(1800, color="#ef4444", linestyle="--", alpha=0.7, label="Kettle ON Event (t=1800s, +2000W)")
    ax_zoom.axvline(1980, color="#f59e0b", linestyle="--", alpha=0.7, label="Kettle OFF Event (t=1980s, -2000W)")
    ax_zoom.set_title(f"Zoomed Transient Window ({z_start}s to {z_end}s): Step Edge Preservation vs Noise Rejection", fontsize=11, fontweight="bold")
    ax_zoom.set_ylabel("Power (W)", fontsize=10)
    ax_zoom.grid(True, linestyle=":", alpha=0.6)
    ax_zoom.legend(loc="upper right", framealpha=0.9)
    ax_zoom.set_xlim(z_start, z_end)

    # Panel 3: Residual Error (Raw - Smoothed)
    ax_res = axes[2]
    residuals = raw - smoothed
    ax_res.plot(seconds, residuals, color="#64748b", linewidth=0.5, alpha=0.7, label=f"Residual Noise (std = {np.std(residuals):.2f} W)")
    ax_res.axhline(0, color="#ef4444", linestyle="-", linewidth=0.8, alpha=0.8)
    ax_res.set_title("Filter Residual (Raw - Smoothed): Zero-Mean Random Measurement Noise", fontsize=11, fontweight="bold")
    ax_res.set_xlabel("Time (seconds)", fontsize=10)
    ax_res.set_ylabel("Residual (W)", fontsize=10)
    ax_res.grid(True, linestyle=":", alpha=0.6)
    ax_res.legend(loc="upper right", framealpha=0.9)
    ax_res.set_xlim(0, n)
    ax_res.set_ylim(-30, 30)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    return out.resolve()
