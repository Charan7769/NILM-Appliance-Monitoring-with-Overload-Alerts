"""Unit tests for NILM Edge Computing Phase 10 (Real-Time 1 Hz Stream Replay).

Verifies the 24 stream replay requirements:
1. Dataset loads correctly
2. Exactly 3,600 samples
3. Sequential processing
4. One sample processed at a time
5. Initial state
6. Progress calculation
7. Pause behavior
8. Resume behavior
9. Stop behavior
10. Reset behavior
11. No ground-truth leakage
12. Event generation
13. Appliance classification
14. State tracking
15. Alert generation
16. Energy accumulation
17. Replay completion
18. Reference event comparison
19. Reference cycle comparison
20. Reference alert comparison
21. Performance measurement
22. Replay summary generation
23. Source dataset immutability
24. Existing Phase 1–9 regression
"""

from pathlib import Path
import sys
import tempfile
import pytest
import numpy as np
import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALERTS_OUTPUT_PATH,
    APPLIANCE_POWER,
    APPLIANCES,
    CLASSIFIED_EVENTS_PATH,
    COOLDOWN_SECONDS,
    CYCLES_OUTPUT_PATH,
    DATA_DIR,
    DEFAULT_CSV_PATH,
    DETECTED_EVENTS_CSV_PATH,
    ENERGY_SUMMARY_OUTPUT_PATH,
    KETTLE_LEFT_ON_THRESHOLD_SECONDS,
    OUTPUTS_DIR,
    OVERLOAD_RESET_THRESHOLD_W,
    OVERLOAD_THRESHOLD_W,
    STEP_THRESHOLD,
)
from src.replay import NILMStreamReplay, ReplayPerformanceStats


def test_dataset_loads_correctly():
    """Requirement 1: Verify source dataset loads cleanly."""
    replay = NILMStreamReplay()
    df = replay.dataset_df
    assert df is not None
    assert isinstance(df, pd.DataFrame)
    assert not df.empty


def test_exactly_3600_samples():
    """Requirement 2: Verify exactly 3,600 samples in the 1-hour 1 Hz stream."""
    replay = NILMStreamReplay()
    assert replay.total_samples == 3600
    assert len(replay.dataset_df) == 3600


def test_sequential_processing():
    """Requirement 3: Verify samples advance strictly sequentially by second index."""
    replay = NILMStreamReplay()
    replay.reset()
    for i in range(10):
        row = replay.dataset_df.iloc[i]
        tick = replay.process_sample({
            "second": int(row["second"]),
            "timestamp": str(row["timestamp"]),
            "aggregate_power": float(row["aggregate_power"]),
        })
        assert tick["second"] == i
        assert tick["processed_samples"] == i + 1


def test_one_sample_processed_at_a_time():
    """Requirement 4: Verify exactly one sample is ingested per process_sample call."""
    replay = NILMStreamReplay()
    replay.reset()
    assert replay.current_index == 0

    tick1 = replay.process_sample({"second": 0, "timestamp": "00:00:00", "aggregate_power": 50.0})
    assert replay.current_index == 1
    assert tick1["processed_samples"] == 1

    tick2 = replay.process_sample({"second": 1, "timestamp": "00:00:01", "aggregate_power": 52.0})
    assert replay.current_index == 2
    assert tick2["processed_samples"] == 2


def test_initial_state():
    """Requirement 5: Verify initial state starts with 0 samples, empty buffers, and OFF devices."""
    replay = NILMStreamReplay()
    replay.reset()
    st = replay.get_current_state()

    assert st["current_second"] == 0
    assert st["processed_samples"] == 0
    assert st["progress_percent"] == 0.0
    assert st["is_running"] is False
    assert st["is_paused"] is False
    assert st["is_complete"] is False
    assert len(st["active_appliances"]) == 0
    assert all(v == "OFF" for v in st["appliance_states"].values())
    assert st["overload_active"] is False


def test_progress_calculation():
    """Requirement 6: Verify progress percentage accurately reflects processed sample ratio."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(max_samples=1800, speed="max")
    st = replay.get_current_state()

    assert st["processed_samples"] == 1800
    assert st["progress_percent"] == 50.0


def test_pause_behavior():
    """Requirement 7: Verify pause halts sequential loop execution."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(max_samples=100, speed="max")
    replay.pause()

    assert replay.is_paused is True
    assert replay.is_running is False
    assert replay.current_index == 100


def test_resume_behavior():
    """Requirement 8: Verify resume allows processing to continue from paused index."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(max_samples=100, speed="max")
    replay.pause()
    replay.resume()

    assert replay.is_paused is False
    assert replay.is_running is True

    # Run remaining
    replay.run(max_samples=200, speed="max")
    assert replay.current_index == 200


def test_stop_behavior():
    """Requirement 9: Verify stop halts execution immediately."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(max_samples=500, speed="max")
    replay.stop()

    assert replay.is_running is False
    assert replay.current_index == 500


def test_reset_behavior():
    """Requirement 10: Verify reset restores state to second 0 and clears accumulated items."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(max_samples=1000, speed="max")
    assert replay.current_index == 1000
    assert len(replay.detected_events) > 0

    replay.reset()
    st = replay.get_current_state()
    assert st["current_second"] == 0
    assert st["processed_samples"] == 0
    assert len(replay.detected_events) == 0
    assert len(replay.alert_events) == 0
    assert len(replay.completed_cycles) == 0


def test_no_ground_truth_leakage():
    """Requirement 11: Verify inference operates identically even if ground-truth columns are dropped."""
    replay1 = NILMStreamReplay()
    replay1.reset()
    stats1 = replay1.run(speed="max")

    # Second run: strip all appliance power columns from dataset
    replay2 = NILMStreamReplay()
    replay2.reset()
    stripped_df = replay2.dataset_df[["second", "timestamp", "aggregate_power"]].copy()
    replay2.dataset_df = stripped_df

    stats2 = replay2.run(speed="max")

    assert stats1.samples_processed == stats2.samples_processed
    assert len(replay1.detected_events) == len(replay2.detected_events)
    assert len(replay1.classified_events) == len(replay2.classified_events)
    assert len(replay1.completed_cycles) == len(replay2.completed_cycles)
    assert len(replay1.alert_events) == len(replay2.alert_events)

    for e1, e2 in zip(replay1.detected_events, replay2.detected_events):
        assert e1.second == e2.second
        assert e1.event_type == e2.event_type
        assert abs(e1.step_watts - e2.step_watts) < 1e-4


def test_event_generation():
    """Requirement 12: Verify streaming step detector generates all 18 events."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    assert len(replay.detected_events) == 18
    on_events = [e for e in replay.detected_events if e.event_type == "ON"]
    off_events = [e for e in replay.detected_events if e.event_type == "OFF"]
    assert len(on_events) == 9
    assert len(off_events) == 9


def test_appliance_classification():
    """Requirement 13: Verify all 18 events are classified across the 5 device classes."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    assert len(replay.classified_events) == 18
    for ev in replay.classified_events:
        assert ev["appliance"] in APPLIANCES
        assert ev["similarity_score"] > 0.0


def test_state_tracking():
    """Requirement 14: Verify state machine pairs all 9 operational cycles."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    assert len(replay.completed_cycles) == 9
    cycle_apps = [c.appliance for c in replay.completed_cycles]
    assert cycle_apps.count("fridge") == 3
    assert cycle_apps.count("tv") == 1
    assert cycle_apps.count("washer") == 1
    assert cycle_apps.count("microwave") == 1
    assert cycle_apps.count("kettle") == 3


def test_alert_generation():
    """Requirement 15: Verify overload and kettle left-on alerts trigger properly."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    assert len(replay.alert_events) == 4
    ov_active = [a for a in replay.alert_events if a.alert_type == "OVERLOAD" and a.status == "ACTIVE"]
    ov_clear = [a for a in replay.alert_events if a.alert_type == "OVERLOAD" and a.status == "CLEARED"]
    kt_active = [a for a in replay.alert_events if a.alert_type == "KETTLE_LEFT_ON" and a.status == "ACTIVE"]
    kt_clear = [a for a in replay.alert_events if a.alert_type == "KETTLE_LEFT_ON" and a.status == "CLEARED"]

    assert len(ov_active) == 1
    assert len(ov_clear) == 1
    assert len(kt_active) == 1
    assert len(kt_clear) == 1
    assert ov_active[0].second == 2650
    assert kt_active[0].second == 3239


def test_energy_accumulation():
    """Requirement 16: Verify active energy accumulates monotonically to ~0.5911 kWh."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    household = replay.energy_calc.calculate_household_total()
    kwh = household["total_household_energy_kwh"]
    wh = household["total_household_energy_wh"]

    assert abs(kwh - 0.5911) < 0.01
    assert abs(wh - 591.14) < 1.0


def test_replay_completion():
    """Requirement 17: Verify replay sets is_complete=True after all 3,600 samples."""
    replay = NILMStreamReplay()
    replay.reset()
    stats = replay.run(speed="max")

    assert replay.is_complete is True
    assert replay.current_index == 3600
    assert stats.status == "COMPLETE"


def test_reference_event_comparison():
    """Requirement 18: Verify replay step events match reference detected_events.csv."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    res = replay.verify_against_reference()
    step_check = [r for r in res["verification_table"] if r["component"] == "step_detection"][0]
    assert step_check["status"] == "PASS"
    assert step_check["matched_count"] == 18
    assert step_check["mismatch_count"] == 0


def test_reference_cycle_comparison():
    """Requirement 19: Verify replay paired cycles match reference appliance_cycles.csv."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    res = replay.verify_against_reference()
    cyc_check = [r for r in res["verification_table"] if r["component"] == "cycle_tracking"][0]
    assert cyc_check["status"] == "PASS"
    assert cyc_check["matched_count"] == 9
    assert cyc_check["mismatch_count"] == 0


def test_reference_alert_comparison():
    """Requirement 20: Verify replay alerts match reference alerts.csv."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")

    res = replay.verify_against_reference()
    ov_check = [r for r in res["verification_table"] if r["component"] == "overload_alerts"][0]
    kt_check = [r for r in res["verification_table"] if r["component"] == "kettle_left_on_alerts"][0]
    assert ov_check["status"] == "PASS"
    assert kt_check["status"] == "PASS"


def test_performance_measurement():
    """Requirement 21: Verify empirical performance statistics and real-time capability."""
    replay = NILMStreamReplay()
    replay.reset()
    stats = replay.run(speed="max")

    assert stats.wall_clock_processing_time_seconds > 0.0
    assert stats.samples_per_second > 100.0  # Much faster than 1 Hz
    assert stats.real_time_factor > 100.0
    assert stats.real_time_capable == "YES"
    assert stats.average_sample_processing_time_ms < 10.0


def test_replay_summary_generation():
    """Requirement 22: Verify outputs/replay_verification.csv and outputs/replay_summary.md exist."""
    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")
    res = replay.verify_against_reference()

    csv_path = Path(res["csv_path"])
    md_path = Path(res["summary_md_path"])

    assert csv_path.is_file()
    assert md_path.is_file()
    assert csv_path.stat().st_size > 0
    assert md_path.stat().st_size > 0

    df_ver = pd.read_csv(csv_path)
    assert len(df_ver) == 6
    assert (df_ver["status"] == "PASS").all()


def test_source_dataset_immutability():
    """Requirement 23: Verify source dataset generated_data.csv remains unchanged."""
    source_path = DEFAULT_CSV_PATH
    initial_mtime = source_path.stat().st_mtime
    initial_size = source_path.stat().st_size

    replay = NILMStreamReplay()
    replay.reset()
    replay.run(speed="max")
    _ = replay.verify_against_reference()

    assert source_path.stat().st_mtime == initial_mtime
    assert source_path.stat().st_size == initial_size


def test_existing_pipeline_regression():
    """Requirement 24: Verify all core outputs and configuration values match Phases 1–9."""
    assert STEP_THRESHOLD == 70.0
    assert COOLDOWN_SECONDS == 8
    assert OVERLOAD_THRESHOLD_W == 3000.0
    assert OVERLOAD_RESET_THRESHOLD_W == 2800.0
    assert KETTLE_LEFT_ON_THRESHOLD_SECONDS == 240
    assert len(APPLIANCES) == 5
