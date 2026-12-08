"""Unit tests for NILM Edge Computing Phase 6 (Appliance Energy & Runtime Accounting).

Verifies the 15 core energy accounting requirements:
1. Basic Wh calculation: 100 W × 3600 s == 100 Wh
2. Basic kWh calculation: 100 Wh == 0.1 kWh
3. Kettle example: 2000 W × 300 s / 3600 == 166.6667 Wh
4. Multiple completed cycles sum correctly per appliance
5. Appliance summary totals match cycle sums
6. Total household energy equals the sum of appliance totals
7. Open cycles (cycle_status='open') produce no energy value (None)
8. Invalid negative runtime is handled safely without crashing
9. Missing or non-positive power is handled safely
10. Ground-truth energy generation works programmatically from schedules
11. Energy error percentage is calculated accurately
12. 5% error threshold evaluation works and flags non-compliant devices
13. Phase 5 appliance_cycles.csv is processed into energy cycles and summary
14. Estimated energy calculation uses zero ground-truth labels or schedules
15. Energy calculation does not mutate original cycle inputs unexpectedly
16. Incremental streaming updates via add_completed_cycle work correctly
"""

import sys
from pathlib import Path
import pandas as pd
import pytest

TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    APPLIANCES,
    CYCLE_STATUS_COMPLETED,
    CYCLE_STATUS_OPEN,
)
from src.energy import (
    EnergyCalculator,
    calculate_cycle_energy,
    calculate_ground_truth_energy,
    evaluate_energy_accuracy,
)
from src.tracker import ApplianceCycle


# ---------------------------------------------------------------------------
# Requirement 1 & 2: Basic Wh and kWh calculation
# ---------------------------------------------------------------------------
def test_basic_wh_and_kwh_calculation():
    """Verify 100 W × 3600 s equals exactly 100 Wh and 0.1 kWh."""
    wh, kwh = calculate_cycle_energy(power_watts=100.0, runtime_seconds=3600)
    assert wh is not None
    assert kwh is not None
    assert pytest.approx(wh, rel=1e-6) == 100.0
    assert pytest.approx(kwh, rel=1e-6) == 0.1


# ---------------------------------------------------------------------------
# Requirement 3: Kettle 300-second cycle calculation
# ---------------------------------------------------------------------------
def test_kettle_energy_calculation():
    """Verify 2000 W × 300 s / 3600 equals approximately 166.6667 Wh."""
    wh, kwh = calculate_cycle_energy(power_watts=2000.0, runtime_seconds=300)
    assert wh is not None
    assert kwh is not None
    assert pytest.approx(wh, rel=1e-4) == 166.6667
    assert pytest.approx(kwh, rel=1e-4) == 0.1666667


# ---------------------------------------------------------------------------
# Requirement 4 & 5: Multiple cycles and appliance totals sum correctly
# ---------------------------------------------------------------------------
def test_multiple_cycles_sum_correctly():
    """Verify multiple cycles of the same appliance aggregate into correct totals."""
    calc = EnergyCalculator()

    # Add 2 fridge cycles: 120W x 600s (20 Wh), 120W x 1200s (40 Wh)
    calc.add_completed_cycle({
        "cycle_id": "fridge_001",
        "appliance": "fridge",
        "on_second": 0,
        "off_second": 600,
        "runtime_seconds": 600,
        "detected_power": 120.0,
        "cycle_status": CYCLE_STATUS_COMPLETED,
    })
    calc.add_completed_cycle({
        "cycle_id": "fridge_002",
        "appliance": "fridge",
        "on_second": 1000,
        "off_second": 2200,
        "runtime_seconds": 1200,
        "detected_power": 120.0,
        "cycle_status": CYCLE_STATUS_COMPLETED,
    })

    summary = calc.calculate_appliance_summary()
    fridge_row = summary[summary["appliance"] == "fridge"].iloc[0]

    assert fridge_row["cycle_count"] == 2
    assert fridge_row["total_runtime_seconds"] == 1800
    assert pytest.approx(fridge_row["total_runtime_hours"], rel=1e-6) == 0.5
    assert pytest.approx(fridge_row["total_energy_wh"], rel=1e-6) == 60.0
    assert pytest.approx(fridge_row["total_energy_kwh"], rel=1e-6) == 0.060
    assert pytest.approx(fridge_row["average_power_w"], rel=1e-6) == 120.0
    assert pytest.approx(fridge_row["average_cycle_energy_wh"], rel=1e-6) == 30.0


# ---------------------------------------------------------------------------
# Requirement 6: Household total equals sum of appliance totals
# ---------------------------------------------------------------------------
def test_household_total_equals_appliance_sums():
    """Verify household total energy equals the sum of individual appliance energy."""
    calc = EnergyCalculator()

    calc.add_completed_cycle({"cycle_id": "fridge_1", "appliance": "fridge", "runtime_seconds": 3600, "detected_power": 100.0})
    calc.add_completed_cycle({"cycle_id": "tv_1", "appliance": "tv", "runtime_seconds": 3600, "detected_power": 200.0})
    calc.add_completed_cycle({"cycle_id": "kettle_1", "appliance": "kettle", "runtime_seconds": 1800, "detected_power": 2000.0})

    summary = calc.calculate_appliance_summary()
    household = calc.calculate_household_total()

    expected_sum_wh = summary["total_energy_wh"].sum()
    expected_sum_kwh = summary["total_energy_kwh"].sum()

    assert pytest.approx(household["total_household_energy_wh"], rel=1e-6) == expected_sum_wh
    assert pytest.approx(household["total_household_energy_kwh"], rel=1e-6) == expected_sum_kwh
    assert pytest.approx(household["total_household_energy_kwh"], rel=1e-6) == 1.300  # 0.1 + 0.2 + 1.0


# ---------------------------------------------------------------------------
# Requirement 7: Open cycles produce no energy value
# ---------------------------------------------------------------------------
def test_open_cycle_produces_no_energy():
    """Verify open cycles yield None for Wh and kWh without crashing."""
    wh, kwh = calculate_cycle_energy(power_watts=2000.0, runtime_seconds=None, cycle_status=CYCLE_STATUS_OPEN)
    assert wh is None
    assert kwh is None

    calc = EnergyCalculator()
    rec = calc.add_completed_cycle({
        "cycle_id": "kettle_open",
        "appliance": "kettle",
        "on_second": 3000,
        "off_second": None,
        "runtime_seconds": None,
        "detected_power": 2000.0,
        "cycle_status": CYCLE_STATUS_OPEN,
    })
    assert rec["energy_wh"] is None
    assert rec["energy_kwh"] is None
    assert calc.appliance_totals["kettle"]["total_energy_wh"] == 0.0


# ---------------------------------------------------------------------------
# Requirement 8 & 9: Invalid runtime and power handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "pwr, rt",
    [
        (100.0, -50),     # Negative runtime
        (None, 100),      # Missing power
        (100.0, None),    # Missing runtime
        (-150.0, 100),    # Negative power
        (0.0, 100),       # Zero power
        ("bad_str", 100), # Malformed power
    ],
)
def test_invalid_values_handling(pwr, rt):
    """Verify invalid numeric parameters yield None for energy calculations."""
    wh, kwh = calculate_cycle_energy(power_watts=pwr, runtime_seconds=rt)
    assert wh is None
    assert kwh is None


# ---------------------------------------------------------------------------
# Requirement 10: Ground-truth energy generation
# ---------------------------------------------------------------------------
def test_ground_truth_energy_calculation():
    """Verify ground truth generation produces expected schedule sums."""
    gt_df = calculate_ground_truth_energy()
    assert len(gt_df) == 5
    assert set(gt_df["appliance"]) == set(APPLIANCES)

    # Fridge: 120W * (870 + 540 + 450)s = 120W * 1860s = 62.0 Wh
    fridge_gt = gt_df[gt_df["appliance"] == "fridge"].iloc[0]
    assert fridge_gt["true_cycle_count"] == 3
    assert fridge_gt["true_runtime_seconds"] == 1860
    assert pytest.approx(fridge_gt["true_energy_wh"], rel=1e-5) == 62.0

    # TV: 180W * 2400s = 120.0 Wh
    tv_gt = gt_df[gt_df["appliance"] == "tv"].iloc[0]
    assert tv_gt["true_runtime_seconds"] == 2400
    assert pytest.approx(tv_gt["true_energy_wh"], rel=1e-5) == 120.0


# ---------------------------------------------------------------------------
# Requirement 11 & 12: Energy error and 5% threshold evaluation
# ---------------------------------------------------------------------------
def test_energy_error_and_threshold_evaluation():
    """Verify percentage error formula and 5% compliance thresholding."""
    calc = EnergyCalculator()

    # Add estimated cycles closely matching true schedules
    gt_df = calculate_ground_truth_energy()
    for _, row in gt_df.iterrows():
        # Inject 2% timing variation
        calc.add_completed_cycle({
            "cycle_id": f"{row['appliance']}_test",
            "appliance": row["appliance"],
            "runtime_seconds": row["true_runtime_seconds"],
            "detected_power": row["nominal_power_w"] * 1.02,  # 2% higher power
        })

    summary = calc.calculate_appliance_summary()
    eval_res = evaluate_energy_accuracy(summary, target_error_percent=5.0)

    assert eval_res["appliances_within_5_percent"] == 5
    assert eval_res["appliances_above_5_percent"] == 0
    assert pytest.approx(eval_res["mean_absolute_percentage_error"], rel=1e-2) == 2.0


# ---------------------------------------------------------------------------
# Requirement 13: Phase 5 appliance_cycles.csv processing
# ---------------------------------------------------------------------------
def test_phase_5_cycles_processing(tmp_path: Path):
    """Verify processing synthetic Phase 5 cycle records yields valid energy outputs within 5%."""
    cycles_file = PROJECT_ROOT / "outputs" / "appliance_cycles.csv"
    assert cycles_file.exists(), "Phase 5 outputs/appliance_cycles.csv missing"

    df_cycles = pd.read_csv(cycles_file)
    calc = EnergyCalculator()
    energy_cycles_df = calc.process_cycles(df_cycles)

    assert len(energy_cycles_df) == 9
    assert "energy_wh" in energy_cycles_df.columns
    assert "energy_kwh" in energy_cycles_df.columns
    assert energy_cycles_df["energy_wh"].isna().sum() == 0

    summary_df = calc.calculate_appliance_summary()
    assert len(summary_df) == 5

    eval_res = evaluate_energy_accuracy(summary_df, target_error_percent=5.0)
    # The case study requires <= 5% error per appliance
    assert eval_res["appliances_within_5_percent"] == 5
    assert eval_res["mean_absolute_percentage_error"] < 3.0
    assert eval_res["maximum_energy_error_percent"] < 5.0

    # Test file saving
    out_cycles = tmp_path / "appliance_energy_cycles.csv"
    out_summary = tmp_path / "appliance_energy_summary.csv"
    calc.save_cycle_energy(out_cycles)
    calc.save_appliance_summary(out_summary)

    assert out_cycles.exists()
    assert out_summary.exists()


# ---------------------------------------------------------------------------
# Requirement 14: Zero ground-truth contamination during estimation
# ---------------------------------------------------------------------------
def test_zero_ground_truth_contamination():
    """Verify energy calculation uses solely detected power and runtime."""
    import inspect
    sig = inspect.signature(calculate_cycle_energy)
    params = list(sig.parameters.keys())
    assert "ground_truth" not in params
    assert "true_power" not in params


# ---------------------------------------------------------------------------
# Requirement 15: Immutability of input data
# ---------------------------------------------------------------------------
def test_input_data_immutability():
    """Verify calculate methods do not modify input dict or DataFrame."""
    raw_cycle = {
        "cycle_id": "test_001",
        "appliance": "washer",
        "on_second": 100,
        "off_second": 700,
        "runtime_seconds": 600,
        "detected_power": 500.0,
        "cycle_status": CYCLE_STATUS_COMPLETED,
    }
    cycle_copy = raw_cycle.copy()
    calc = EnergyCalculator()
    calc.add_completed_cycle(raw_cycle)

    assert raw_cycle == cycle_copy
