"""Synthetic household load data simulator for NILM Edge Computing.

Phase 1 — Project Setup + Synthetic Data Generation:
- Generates 1-hour ground-truth power consumption for 5 household appliances.
- Computes aggregate household load with constant base load and Gaussian noise.
- Exports and reloads CSV datasets.
- Generates publication-quality validation plots.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt

try:
    from src.config import (
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        BASE_LOAD,
        DATA_DIR,
        DEFAULT_CSV_PATH,
        DEFAULT_PLOT_PATH,
        DURATION,
        NOISE_MEAN,
        NOISE_STD,
        OUTPUTS_DIR,
        RANDOM_SEED,
        SAMPLE_RATE,
    )
except ImportError:  # Fallback when running directly or in varying import roots
    from nilm_edge.src.config import (  # type: ignore
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        BASE_LOAD,
        DATA_DIR,
        DEFAULT_CSV_PATH,
        DEFAULT_PLOT_PATH,
        DURATION,
        NOISE_MEAN,
        NOISE_STD,
        OUTPUTS_DIR,
        RANDOM_SEED,
        SAMPLE_RATE,
    )


def generate_appliance_truth(
    duration: int = DURATION,
    schedules: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    powers: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Generate ground-truth power series for each appliance.

    Parameters
    ----------
    duration : int
        Total duration in seconds (default: 3600).
    schedules : dict, optional
        Dictionary mapping appliance name to list of (start_second, end_second) tuples.
        Defaults to APPLIANCE_SCHEDULES.
    powers : dict, optional
        Dictionary mapping appliance name to rated active power in Watts.
        Defaults to APPLIANCE_POWER.

    Returns
    -------
    dict of {str: np.ndarray}
        Keys formatted as '<appliance>_power' with 1D numpy arrays of length `duration`.
    """
    if schedules is None:
        schedules = APPLIANCE_SCHEDULES
    if powers is None:
        powers = APPLIANCE_POWER

    seconds = np.arange(duration)
    truth_arrays: Dict[str, np.ndarray] = {}

    for appliance, rated_power in powers.items():
        power_array = np.zeros(duration, dtype=np.float64)
        appliance_intervals = schedules.get(appliance, [])

        for start_s, end_s in appliance_intervals:
            # Active interval [start_s, end_s) clamped to [0, duration]
            clamped_start = max(0, min(start_s, duration))
            clamped_end = max(0, min(end_s, duration))
            if clamped_end > clamped_start:
                mask = (seconds >= clamped_start) & (seconds < clamped_end)
                power_array[mask] = rated_power

        key = f"{appliance}_power"
        truth_arrays[key] = power_array

    return truth_arrays


def generate_aggregate_power(
    appliance_powers: Dict[str, np.ndarray],
    base_load: float = BASE_LOAD,
    noise_std: float = NOISE_STD,
    seed: Optional[int] = RANDOM_SEED,
    duration: Optional[int] = None,
) -> np.ndarray:
    """Calculate aggregate household power from ground truth, base load, and noise.

    Formula:
        aggregate_power = sum(appliance_powers) + base_load + Gaussian_noise(0, noise_std)

    Parameters
    ----------
    appliance_powers : dict of {str: np.ndarray}
        Ground-truth appliance power arrays.
    base_load : float
        Continuous baseline electrical draw in Watts (default: 60 W).
    noise_std : float
        Standard deviation of additive Gaussian measurement noise (default: 6 W).
    seed : int, optional
        Random seed for Gaussian noise generator (default: RANDOM_SEED).
    duration : int, optional
        Length of the series. If None, inferred from first array in appliance_powers.

    Returns
    -------
    np.ndarray
        Aggregate power stream in Watts.
    """
    if duration is None:
        if not appliance_powers:
            raise ValueError("appliance_powers dictionary cannot be empty when duration is None.")
        first_key = next(iter(appliance_powers))
        duration = len(appliance_powers[first_key])

    # Sum all appliance contributions
    clean_aggregate = np.full(duration, base_load, dtype=np.float64)
    for power_arr in appliance_powers.values():
        if len(power_arr) != duration:
            raise ValueError(f"Appliance power array length ({len(power_arr)}) does not match duration ({duration}).")
        clean_aggregate += power_arr

    # Generate Gaussian noise
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=NOISE_MEAN, scale=noise_std, size=duration)
    else:
        noise = np.zeros(duration, dtype=np.float64)

    return clean_aggregate + noise


def generate_dataset(
    duration: int = DURATION,
    sample_rate: int = SAMPLE_RATE,
    schedules: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    powers: Optional[Dict[str, float]] = None,
    base_load: float = BASE_LOAD,
    noise_std: float = NOISE_STD,
    seed: Optional[int] = RANDOM_SEED,
    start_timestamp: str = "2026-01-01 00:00:00",
) -> pd.DataFrame:
    """Generate complete synthetic dataset for NILM Phase 1.

    Returns a pandas DataFrame containing:
    - timestamp (ISO formatted datetime string)
    - second (0 to duration-1)
    - aggregate_power (Watts)
    - fridge_power (Watts)
    - tv_power (Watts)
    - washer_power (Watts)
    - microwave_power (Watts)
    - kettle_power (Watts)

    Parameters
    ----------
    duration : int
        Simulation duration in seconds (default: 3600).
    sample_rate : int
        Sampling frequency in Hz (default: 1).
    schedules : dict, optional
        Appliance on-off schedules.
    powers : dict, optional
        Appliance active power ratings.
    base_load : float
        Continuous base load in Watts.
    noise_std : float
        Noise standard deviation in Watts.
    seed : int, optional
        Reproducibility seed.
    start_timestamp : str
        Initial reference timestamp.

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly `duration` rows.
    """
    if duration <= 0:
        raise ValueError("Duration must be a positive integer.")
    if sample_rate != 1:
        # Currently 1 Hz standard is required by Phase 1 specifications
        pass

    seconds = np.arange(duration)
    # Use standard 1-second step compatible with all pandas versions
    timestamps = pd.date_range(start=start_timestamp, periods=duration, freq="1s" if sample_rate == 1 else f"{int(1000/sample_rate)}ms")

    # Generate ground truth for all appliances
    truth = generate_appliance_truth(duration=duration, schedules=schedules, powers=powers)

    # Generate aggregate power
    aggregate = generate_aggregate_power(
        appliance_powers=truth,
        base_load=base_load,
        noise_std=noise_std,
        seed=seed,
        duration=duration,
    )

    # Build DataFrame matching exact column specification
    data_dict: Dict[str, Union[pd.Series, np.ndarray]] = {
        "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
        "second": seconds,
        "aggregate_power": np.round(aggregate, 3),
    }

    # Ensure required appliance order
    expected_appliances = ["fridge", "tv", "washer", "microwave", "kettle"]
    for app in expected_appliances:
        col_name = f"{app}_power"
        if col_name in truth:
            data_dict[col_name] = truth[col_name]
        else:
            data_dict[col_name] = np.zeros(duration, dtype=np.float64)

    # Any other appliances that might have been provided in custom parameters
    for k, v in truth.items():
        if k not in data_dict:
            data_dict[k] = v

    df = pd.DataFrame(data_dict)
    return df


def save_dataset(df: pd.DataFrame, filepath: Optional[Union[str, Path]] = None) -> Path:
    """Save generated dataset to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    filepath : str or Path, optional
        Destination CSV path. Defaults to data/generated_data.csv.

    Returns
    -------
    Path
        Absolute path to written CSV file.
    """
    path = Path(filepath) if filepath else DEFAULT_CSV_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path.resolve()


def load_dataset(filepath: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """Load dataset from CSV.

    Parameters
    ----------
    filepath : str or Path, optional
        Source CSV path. Defaults to data/generated_data.csv.

    Returns
    -------
    pd.DataFrame
        Parsed DataFrame.
    """
    path = Path(filepath) if filepath else DEFAULT_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    return pd.read_csv(path)


def plot_aggregate_power(
    df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    show_appliances: bool = True,
) -> Path:
    """Create a basic visualization of aggregate power vs time and appliance ground truth.

    Parameters
    ----------
    df : pd.DataFrame
        The generated dataset.
    output_path : str or Path, optional
        Destination image path. Defaults to outputs/aggregate_power.png.
    show_appliances : bool
        Whether to include a secondary panel showing individual ground-truth contributions.

    Returns
    -------
    Path
        Absolute path to the saved figure.
    """
    out = Path(output_path) if output_path else DEFAULT_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        nrows=2 if show_appliances else 1,
        ncols=1,
        figsize=(12, 7 if show_appliances else 4.5),
        sharex=True,
        dpi=150,
    )

    if not show_appliances:
        axes = [axes]  # type: ignore

    ax_agg = axes[0]
    ax_agg.plot(
        df["second"],
        df["aggregate_power"],
        color="#1f77b4",
        linewidth=0.8,
        alpha=0.9,
        label="Aggregate Power (with 6W noise)",
    )
    ax_agg.axhline(
        BASE_LOAD,
        color="#d62728",
        linestyle="--",
        linewidth=1.2,
        label=f"Base Load ({BASE_LOAD:.0f} W)",
    )
    ax_agg.set_title("NILM Phase 1: Aggregate Household Power Stream (1 hour @ 1 Hz)", fontsize=13, fontweight="bold")
    ax_agg.set_ylabel("Power (Watts)", fontsize=11)
    ax_agg.grid(True, linestyle=":", alpha=0.6)
    ax_agg.legend(loc="upper right", framealpha=0.9)
    ax_agg.set_ylim(bottom=0)

    if show_appliances:
        ax_app = axes[1]
        appliance_colors = {
            "fridge_power": "#2ca02c",      # Green (120W)
            "tv_power": "#9467bd",          # Purple (180W)
            "washer_power": "#ff7f0e",      # Orange (500W)
            "microwave_power": "#e377c2",   # Pink (1200W)
            "kettle_power": "#d62728",      # Red (2000W)
        }
        appliance_labels = {
            "fridge_power": "Fridge (120 W)",
            "tv_power": "TV (180 W)",
            "washer_power": "Washer (500 W)",
            "microwave_power": "Microwave (1200 W)",
            "kettle_power": "Kettle (2000 W)",
        }

        for col, color in appliance_colors.items():
            if col in df.columns:
                ax_app.plot(
                    df["second"],
                    df[col],
                    label=appliance_labels.get(col, col),
                    color=color,
                    linewidth=1.2,
                    alpha=0.85,
                )

        ax_app.set_title("Ground-Truth Appliance Active States", fontsize=11, fontweight="semibold")
        ax_app.set_xlabel("Time (seconds)", fontsize=11)
        ax_app.set_ylabel("Power (Watts)", fontsize=11)
        ax_app.grid(True, linestyle=":", alpha=0.6)
        ax_app.legend(loc="upper right", framealpha=0.9, ncol=2)
        ax_app.set_ylim(bottom=0)
    else:
        ax_agg.set_xlabel("Time (seconds)", fontsize=11)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    return out.resolve()
