"""Unit tests for NILM Edge Computing Phase 2 (Data Preprocessing).

Verifies the 10 core preprocessing requirements:
1. Median smoothing preserves array length
2. Median smoothing reduces an isolated noise spike
3. Invalid window size raises an error
4. Empty signal raises an error
5. NaN handling works (interpolates without zero-drop)
6. Infinite-value handling works
7. Step calculation is correct (ΔP = mean_post - mean_pre)
8. Settled mean handles boundaries correctly (start, middle, end)
9. Preprocessing returns a valid signal (finite, clean steps)
10. Preprocessing does not change the number of samples (3600 -> 3600)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CSV_PATH, MEDIAN_WINDOW, SETTLED_WINDOW
from src.preprocessing import (
    calculate_settled_mean,
    calculate_signal_stats,
    calculate_step,
    median_smooth,
    preprocess_power_signal,
)
from src.simulator import generate_dataset


# ---------------------------------------------------------------------------
# Requirement 1: Median smoothing preserves array length
# ---------------------------------------------------------------------------
def test_median_smoothing_preserves_length():
    """Verify median smoothing returns exactly the same length as input."""
    for n in [10, 50, 3600]:
        sig = np.random.normal(100, 5, size=n)
        smoothed = median_smooth(sig, window_size=5)
        assert len(smoothed) == n
        assert isinstance(smoothed, np.ndarray)

    # Test with Pandas Series input
    series_sig = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    series_smoothed = median_smooth(series_sig, window_size=3)
    assert len(series_smoothed) == len(series_sig)
    assert isinstance(series_smoothed, pd.Series)


# ---------------------------------------------------------------------------
# Requirement 2: Median smoothing reduces an isolated noise spike
# ---------------------------------------------------------------------------
def test_median_smoothing_reduces_isolated_spike():
    """Verify an isolated outlier/spike is completely eliminated by median filtering."""
    # Constant 120 W baseline with an isolated 2500 W single-sample glitch
    signal = np.array([120.0, 120.0, 120.0, 2500.0, 120.0, 120.0, 120.0])
    smoothed = median_smooth(signal, window_size=5)

    # The 2500 W glitch at index 3 must be flattened to 120.0 W
    assert smoothed[3] == 120.0
    np.testing.assert_array_equal(smoothed, np.full(len(signal), 120.0))

    # Test that genuine steps (longer than half the window) are NOT eliminated
    # Step transition: 3 samples low, 4 samples high
    step_signal = np.array([100.0, 100.0, 100.0, 500.0, 500.0, 500.0, 500.0])
    step_smoothed = median_smooth(step_signal, window_size=3)
    assert step_smoothed[0] == 100.0
    assert step_smoothed[-1] == 500.0


# ---------------------------------------------------------------------------
# Requirement 3: Invalid window size raises an error
# ---------------------------------------------------------------------------
def test_invalid_window_size_raises_error():
    """Verify non-positive, even, or non-integer window sizes raise ValueError."""
    sig = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

    # Even window sizes
    with pytest.raises(ValueError, match="odd integer"):
        median_smooth(sig, window_size=4)
    with pytest.raises(ValueError, match="odd integer"):
        median_smooth(sig, window_size=2)

    # Non-positive window sizes
    with pytest.raises(ValueError, match="positive"):
        median_smooth(sig, window_size=0)
    with pytest.raises(ValueError, match="positive"):
        median_smooth(sig, window_size=-3)

    # Non-integer window sizes
    with pytest.raises(ValueError, match="integer"):
        median_smooth(sig, window_size=3.5)  # type: ignore


# ---------------------------------------------------------------------------
# Requirement 4: Empty signal raises an error
# ---------------------------------------------------------------------------
def test_empty_signal_raises_error():
    """Verify passing empty signals to preprocessing functions raises ValueError."""
    empty_arr = np.array([])
    empty_series = pd.Series([], dtype=float)

    with pytest.raises(ValueError, match="empty"):
        median_smooth(empty_arr)

    with pytest.raises(ValueError, match="empty"):
        calculate_settled_mean(empty_arr, index=0)

    with pytest.raises(ValueError, match="empty"):
        preprocess_power_signal(empty_arr)

    with pytest.raises(ValueError, match="empty"):
        preprocess_power_signal(empty_series)


# ---------------------------------------------------------------------------
# Requirement 5: NaN handling works
# ---------------------------------------------------------------------------
def test_nan_handling_works():
    """Verify NaN values are interpolated smoothly without zero-dropoffs."""
    # Signal with NaN in the middle and at start
    sig_with_nan = np.array([np.nan, 100.0, 102.0, np.nan, 104.0, 105.0])
    processed = preprocess_power_signal(sig_with_nan, median_window=3)

    assert not np.isnan(processed).any(), "Processed signal should contain no NaNs"
    # Interpolated point between 102 and 104 should be approximately 103
    assert 101.0 <= processed[3] <= 104.5
    # The NaN at index 0 should be filled with boundary value ~100.0, not 0.0
    assert processed[0] >= 90.0, "Boundary NaN must not drop to 0.0"


# ---------------------------------------------------------------------------
# Requirement 6: Infinite-value handling works
# ---------------------------------------------------------------------------
def test_infinite_value_handling_works():
    """Verify +inf and -inf values are clipped to finite bounds."""
    sig_with_inf = np.array([60.0, 60.0, np.inf, 62.0, -np.inf, 61.0, 60.0])
    processed = preprocess_power_signal(sig_with_inf, median_window=3)

    assert np.isfinite(processed).all(), "Processed signal must contain only finite numbers"
    # Filtered output should be in reasonable range of the surrounding ~60 W
    assert np.all(processed >= 50.0)
    assert np.all(processed <= 75.0)


# ---------------------------------------------------------------------------
# Requirement 7: Step calculation is correct
# ---------------------------------------------------------------------------
def test_step_calculation_is_correct():
    """Verify calculate_step computes current_mean - previous_mean accurately."""
    # Kettle ON event: jump from ~60W to ~2060W -> +2000W
    pre_event = np.array([60.0, 62.0, 58.0])   # mean = 60.0
    post_event = np.array([2059.0, 2061.0, 2060.0])  # mean = 2060.0

    step_on = calculate_step(pre_event, post_event)
    assert pytest.approx(step_on, abs=0.01) == 2000.0

    # Washing Machine OFF event: jump from ~560W to ~60W -> -500W
    pre_off = np.array([560.0, 560.0])
    post_off = np.array([60.0, 60.0])
    step_off = calculate_step(pre_off, post_off)
    assert pytest.approx(step_off, abs=0.01) == -500.0

    # Error handling on empty inputs
    with pytest.raises(ValueError):
        calculate_step([], post_event)
    with pytest.raises(ValueError):
        calculate_step(pre_event, [])


# ---------------------------------------------------------------------------
# Requirement 8: Settled mean handles boundaries correctly
# ---------------------------------------------------------------------------
def test_settled_mean_handles_boundaries():
    """Verify calculate_settled_mean handles array start, end, and middle safely."""
    sig = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

    # Beginning boundary (index 0, window 3 -> slice [0, 2] = [10, 20] -> mean 15.0)
    mean_start = calculate_settled_mean(sig, index=0, window=3)
    assert mean_start == 15.0

    # End boundary (index 4, window 3 -> slice [3, 5] = [40, 50] -> mean 45.0)
    mean_end = calculate_settled_mean(sig, index=4, window=3)
    assert mean_end == 45.0

    # Interior index (index 2, window 3 -> slice [1, 4] = [20, 30, 40] -> mean 30.0)
    mean_mid = calculate_settled_mean(sig, index=2, window=3)
    assert mean_mid == 30.0

    # Out of bounds index raises ValueError
    with pytest.raises(ValueError, match="out of bounds"):
        calculate_settled_mean(sig, index=10, window=3)
    with pytest.raises(ValueError, match="out of bounds"):
        calculate_settled_mean(sig, index=-1, window=3)


# ---------------------------------------------------------------------------
# Requirement 9: Preprocessing returns a valid signal
# ---------------------------------------------------------------------------
def test_preprocessing_returns_valid_signal():
    """Verify preprocessing on actual 3600-second synthetic dataset."""
    df = generate_dataset()
    raw = df["aggregate_power"].values
    processed = preprocess_power_signal(raw, median_window=MEDIAN_WINDOW)

    # Output checks
    assert len(processed) == len(raw)
    assert not np.isnan(processed).any()
    assert np.isfinite(processed).all()

    # Major transitions remain intact
    # Kettle turn on at t=1800s: pre-level ~240W (tv+fridge+base) -> ~2240W
    pre_kettle = calculate_settled_mean(processed, index=1795, window=5)
    post_kettle = calculate_settled_mean(processed, index=1805, window=5)
    kettle_step = post_kettle - pre_kettle
    # Kettle is 2000 W; step should be very close to 2000 W (within ±30 W)
    assert 1950.0 <= kettle_step <= 2050.0

    # Verify statistical noise attenuation
    stats = calculate_signal_stats(raw, processed)
    assert stats["noise_reduction_percentage"] > 25.0
    assert abs(stats["raw"]["mean"] - stats["smoothed"]["mean"]) < 1.0


# ---------------------------------------------------------------------------
# Requirement 10: Preprocessing does not change the number of samples
# ---------------------------------------------------------------------------
def test_preprocessing_sample_count_preserved():
    """Verify preprocessing preserves exactly 3600 samples."""
    df = generate_dataset(duration=3600)
    processed = preprocess_power_signal(df["aggregate_power"])
    assert len(processed) == 3600
    assert len(processed) == len(df)
