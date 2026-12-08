"""Unit tests for NILM Edge Computing Phase 1 (Synthetic Data Generation).

Verifies the 6 key requirements:
1. Dataset contains exactly 3600 rows.
2. All five appliances exist.
3. Aggregate power is generated.
4. Base load is included.
5. Appliance schedules are correctly applied.
6. Random seed makes generated data reproducible.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Ensure nilm-edge root is on python path
TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    APPLIANCE_POWER,
    APPLIANCE_SCHEDULES,
    BASE_LOAD,
    DURATION,
    NOISE_STD,
    RANDOM_SEED,
)
from src.simulator import (
    generate_aggregate_power,
    generate_appliance_truth,
    generate_dataset,
    load_dataset,
    save_dataset,
)


@pytest.fixture(scope="module")
def default_dataset() -> pd.DataFrame:
    """Fixture providing the standard generated dataset."""
    return generate_dataset()


# ---------------------------------------------------------------------------
# Requirement 1: Dataset contains exactly 3600 rows
# ---------------------------------------------------------------------------
def test_dataset_row_count(default_dataset: pd.DataFrame):
    """Verify dataset has exactly 3600 rows corresponding to 3600 seconds (1 hour)."""
    assert len(default_dataset) == 3600
    assert len(default_dataset) == DURATION
    assert default_dataset["second"].iloc[0] == 0
    assert default_dataset["second"].iloc[-1] == 3599
    # Verify sequential continuity of second column
    np.testing.assert_array_equal(default_dataset["second"].values, np.arange(3600))


# ---------------------------------------------------------------------------
# Requirement 2: All five appliances exist
# ---------------------------------------------------------------------------
def test_all_five_appliances_exist(default_dataset: pd.DataFrame):
    """Verify all five target appliance columns exist in the DataFrame."""
    expected_appliances = ["fridge", "tv", "washer", "microwave", "kettle"]
    for app in expected_appliances:
        col = f"{app}_power"
        assert col in default_dataset.columns, f"Missing required appliance column: {col}"
        assert pd.api.types.is_numeric_dtype(default_dataset[col]), f"{col} must be numeric"

    # Also check rated wattage values match specification
    assert default_dataset["fridge_power"].max() == 120.0
    assert default_dataset["tv_power"].max() == 180.0
    assert default_dataset["washer_power"].max() == 500.0
    assert default_dataset["microwave_power"].max() == 1200.0
    assert default_dataset["kettle_power"].max() == 2000.0


# ---------------------------------------------------------------------------
# Requirement 3: Aggregate power is generated
# ---------------------------------------------------------------------------
def test_aggregate_power_generated(default_dataset: pd.DataFrame):
    """Verify aggregate power is generated, populated, and non-trivial."""
    assert "aggregate_power" in default_dataset.columns
    agg = default_dataset["aggregate_power"]
    assert not agg.isna().any(), "aggregate_power should not contain NaN values"
    assert agg.min() > 0, "aggregate_power should always be positive"
    # The max aggregate power should reflect peak concurrent usage (e.g. kettle + microwave + others)
    assert agg.max() > 2000.0, "aggregate_power max should reflect heavy load (kettle/microwave)"


# ---------------------------------------------------------------------------
# Requirement 4: Base load is included
# ---------------------------------------------------------------------------
def test_base_load_included(default_dataset: pd.DataFrame):
    """Verify base load (60 W) is continuously present in aggregate power."""
    # When noise is 0, aggregate power at second 0 (all appliances off) must equal base load
    df_no_noise = generate_dataset(noise_std=0.0)
    assert df_no_noise["aggregate_power"].iloc[0] == BASE_LOAD

    # Over the entire series, the average residual between aggregate and appliance sum
    # should converge closely to the 60 W base load
    appliance_cols = [f"{app}_power" for app in ["fridge", "tv", "washer", "microwave", "kettle"]]
    appliance_sum = default_dataset[appliance_cols].sum(axis=1)
    base_load_residual = default_dataset["aggregate_power"] - appliance_sum

    # Mean of residual should be within 0.5 W of BASE_LOAD (60 W) for N=3600
    mean_residual = base_load_residual.mean()
    assert abs(mean_residual - BASE_LOAD) < 0.5, f"Expected base load ~{BASE_LOAD}W, got {mean_residual}W"


# ---------------------------------------------------------------------------
# Requirement 5: Appliance schedules are correctly applied
# ---------------------------------------------------------------------------
def test_appliance_schedules_correctly_applied():
    """Verify that each appliance is active exactly during its configured intervals."""
    truth = generate_appliance_truth(duration=DURATION)

    for app, expected_intervals in APPLIANCE_SCHEDULES.items():
        power_col = f"{app}_power"
        rated_wattage = APPLIANCE_POWER[app]
        signal = truth[power_col]

        # Construct expected boolean mask
        expected_active = np.zeros(DURATION, dtype=bool)
        for start, end in expected_intervals:
            expected_active[start:end] = True

        actual_active = signal > 0.0

        np.testing.assert_array_equal(
            actual_active,
            expected_active,
            err_msg=f"Schedule mismatch for appliance '{app}'",
        )

        # Check exact power value when active
        if np.any(actual_active):
            assert np.all(signal[actual_active] == rated_wattage)
        # Check exact power value when inactive
        if np.any(~actual_active):
            assert np.all(signal[~actual_active] == 0.0)


# ---------------------------------------------------------------------------
# Requirement 6: Random seed makes the generated data reproducible
# ---------------------------------------------------------------------------
def test_random_seed_reproducibility():
    """Verify fixed seed produces identical outputs, and different seeds produce different outputs."""
    df1 = generate_dataset(seed=RANDOM_SEED)
    df2 = generate_dataset(seed=RANDOM_SEED)

    # Identical seed must yield identical results across all 3600 points
    pd.testing.assert_frame_equal(df1, df2)
    np.testing.assert_array_equal(df1["aggregate_power"].values, df2["aggregate_power"].values)

    # Different seed must yield different noisy aggregate values
    df_diff = generate_dataset(seed=999)
    assert not np.array_equal(df1["aggregate_power"].values, df_diff["aggregate_power"].values)

    # But ground truth appliances should remain identical regardless of noise seed
    for app in ["fridge", "tv", "washer", "microwave", "kettle"]:
        col = f"{app}_power"
        np.testing.assert_array_equal(df1[col].values, df_diff[col].values)


# ---------------------------------------------------------------------------
# Additional Helper Tests: File I/O
# ---------------------------------------------------------------------------
def test_save_and_load_dataset(tmp_path: Path):
    """Verify saving to CSV and reloading preserves all columns and row count."""
    df = generate_dataset()
    temp_csv = tmp_path / "test_data.csv"
    saved_path = save_dataset(df, temp_csv)

    assert saved_path.exists()
    loaded_df = load_dataset(saved_path)

    assert len(loaded_df) == 3600
    assert list(loaded_df.columns) == list(df.columns)
    np.testing.assert_allclose(
        loaded_df["aggregate_power"].values,
        df["aggregate_power"].values,
        rtol=1e-5,
    )
