"""Unit tests for NILM Edge Computing Phase 5 (Appliance State Tracking & Cycle Pairing).

Verifies the 17+ core tracking requirements:
1. Initial state for all appliances is OFF
2. ON event changes state to ON
3. OFF event changes state to OFF
4. ON/OFF transition pair creates a completed cycle
5. Runtime calculation (off_second - on_second) is exact
6. Multiple sequential cycles of the same appliance are tracked
7. Kettle's 3 distinct cycles are handled independently
8. Duplicate ON event does not overwrite original cycle start second
9. Unmatched OFF event is logged safely without crashing
10. Unknown appliance events are safely quarantined
11. Open cycle (appliance remaining ON at end-of-stream) is handled correctly
12. get_state() returns exact dictionary snapshot of states
13. get_active_appliances() returns list of currently energised appliances
14. Out-of-order events are sorted chronologically before processing
15. Processing Phase 4 classified_events.csv outputs valid cycles and state log
16. Expected cycle count (9 cycles) and runtimes on synthetic benchmark
17. No energy/kWh calculation is performed in Phase 5
18. Cycle evaluation metrics against ground truth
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
    STATE_OFF,
    STATE_ON,
)
from src.tracker import (
    ApplianceCycle,
    ApplianceStateTracker,
    evaluate_cycles,
)


# ---------------------------------------------------------------------------
# Requirement 1: Initial state is OFF for all appliances
# ---------------------------------------------------------------------------
def test_initial_state_is_off():
    """Verify all monitored appliances start in OFF state with zero activation count."""
    tracker = ApplianceStateTracker()
    state = tracker.get_state()

    for app in APPLIANCES:
        assert state[app] == STATE_OFF
        assert tracker.appliance_states[app]["status"] == STATE_OFF
        assert tracker.appliance_states[app]["start_second"] is None
        assert tracker.appliance_states[app]["activation_count"] == 0

    assert tracker.get_active_appliances() == []
    assert len(tracker.active_cycles) == 0
    assert len(tracker.completed_cycles) == 0


# ---------------------------------------------------------------------------
# Requirement 2 & 3: ON changes state to ON, OFF changes state to OFF
# ---------------------------------------------------------------------------
def test_on_and_off_state_transitions():
    """Verify single ON and OFF events transition the internal state machine."""
    tracker = ApplianceStateTracker()

    # Step 1: Turn Fridge ON at t=30
    tracker.process_event({
        "second": 30,
        "event_type": "ON",
        "appliance": "fridge",
        "step_watts": 122.4,
        "timestamp": "2026-01-01 00:00:30",
    })
    assert tracker.get_state()["fridge"] == STATE_ON
    assert "fridge" in tracker.get_active_appliances()
    assert tracker.appliance_states["fridge"]["start_second"] == 30

    # Step 2: Turn Fridge OFF at t=899
    cycle = tracker.process_event({
        "second": 899,
        "event_type": "OFF",
        "appliance": "fridge",
        "step_watts": -121.4,
        "timestamp": "2026-01-01 00:14:59",
    })
    assert tracker.get_state()["fridge"] == STATE_OFF
    assert "fridge" not in tracker.get_active_appliances()
    assert tracker.appliance_states["fridge"]["start_second"] is None
    assert cycle is not None
    assert cycle.cycle_status == CYCLE_STATUS_COMPLETED


# ---------------------------------------------------------------------------
# Requirement 4 & 5: ON/OFF creates a completed cycle with exact runtime
# ---------------------------------------------------------------------------
def test_completed_cycle_and_runtime_calculation():
    """Verify cycle attributes and runtime = off_second - on_second."""
    tracker = ApplianceStateTracker()

    tracker.process_event({
        "second": 400,
        "event_type": "ON",
        "appliance": "tv",
        "step_magnitude": 180.0,
        "timestamp": "2026-01-01 00:06:40",
    })
    cycle = tracker.process_event({
        "second": 2800,
        "event_type": "OFF",
        "appliance": "tv",
        "step_magnitude": 180.0,
        "timestamp": "2026-01-01 00:46:40",
    })

    assert cycle is not None
    assert cycle.cycle_id == "tv_001"
    assert cycle.appliance == "tv"
    assert cycle.on_second == 400
    assert cycle.off_second == 2800
    assert cycle.runtime_seconds == 2400  # 2800 - 400
    assert cycle.activation_number == 1
    assert cycle.cycle_status == CYCLE_STATUS_COMPLETED
    assert cycle.detected_power == 180.0


# ---------------------------------------------------------------------------
# Requirement 6 & 7: Multiple cycles of same appliance (Kettle 3 cycles)
# ---------------------------------------------------------------------------
def test_multiple_cycles_kettle():
    """Verify an appliance can undergo multiple distinct activations without merging."""
    tracker = ApplianceStateTracker()

    events = [
        {"second": 1800, "event_type": "ON", "appliance": "kettle", "step_watts": 2000.0},
        {"second": 1980, "event_type": "OFF", "appliance": "kettle", "step_watts": -2000.0},
        {"second": 2650, "event_type": "ON", "appliance": "kettle", "step_watts": 2000.0},
        {"second": 2700, "event_type": "OFF", "appliance": "kettle", "step_watts": -2000.0},
        {"second": 3000, "event_type": "ON", "appliance": "kettle", "step_watts": 2000.0},
        {"second": 3300, "event_type": "OFF", "appliance": "kettle", "step_watts": -2000.0},
    ]

    completed = tracker.process_events(events)
    assert len(completed) == 3

    c1, c2, c3 = completed
    assert c1.cycle_id == "kettle_001" and c1.runtime_seconds == 180
    assert c2.cycle_id == "kettle_002" and c2.runtime_seconds == 50
    assert c3.cycle_id == "kettle_003" and c3.runtime_seconds == 300
    assert tracker.appliance_states["kettle"]["activation_count"] == 3


# ---------------------------------------------------------------------------
# Requirement 8: Duplicate ON does not overwrite original start time
# ---------------------------------------------------------------------------
def test_duplicate_on_event_does_not_overwrite_start():
    """Verify an extraneous ON event while already ON logs a duplicate without corrupting start."""
    tracker = ApplianceStateTracker()

    tracker.process_event({"second": 100, "event_type": "ON", "appliance": "fridge", "step_watts": 120.0})
    assert tracker.appliance_states["fridge"]["start_second"] == 100

    # Spurious duplicate ON at t=120
    tracker.process_event({"second": 120, "event_type": "ON", "appliance": "fridge", "step_watts": 120.0})
    # Start second must remain 100
    assert tracker.appliance_states["fridge"]["start_second"] == 100
    assert len(tracker.duplicate_on_events) == 1
    assert tracker.duplicate_on_events[0]["original_start_second"] == 100

    # Legitimate OFF at t=300
    cycle = tracker.process_event({"second": 300, "event_type": "OFF", "appliance": "fridge", "step_watts": -120.0})
    assert cycle is not None
    assert cycle.runtime_seconds == 200  # 300 - 100, not 300 - 120


# ---------------------------------------------------------------------------
# Requirement 9: Unmatched OFF is handled safely
# ---------------------------------------------------------------------------
def test_unmatched_off_handled_safely():
    """Verify an unexpected OFF event when appliance is OFF does not crash and is recorded."""
    tracker = ApplianceStateTracker()

    cycle = tracker.process_event({"second": 50, "event_type": "OFF", "appliance": "washer", "step_watts": -500.0})
    assert cycle is None
    assert len(tracker.unmatched_off_events) == 1
    assert tracker.unmatched_off_events[0]["appliance"] == "washer"
    assert tracker.unmatched_off_events[0]["second"] == 50
    assert tracker.get_state()["washer"] == STATE_OFF


# ---------------------------------------------------------------------------
# Requirement 10: Unknown appliance is handled safely
# ---------------------------------------------------------------------------
def test_unknown_appliance_handled_safely():
    """Verify unknown appliance labels are quarantined without creating states."""
    tracker = ApplianceStateTracker()

    tracker.process_event({"second": 200, "event_type": "ON", "appliance": "unknown", "step_watts": 850.0})
    assert len(tracker.unknown_appliance_events) == 1
    assert tracker.unknown_appliance_events[0]["power"] == 850.0
    assert "unknown" not in tracker.appliance_states


# ---------------------------------------------------------------------------
# Requirement 11: Open cycle handling (appliance still ON at end-of-stream)
# ---------------------------------------------------------------------------
def test_open_cycle_handling():
    """Verify an appliance remaining ON has an open cycle with off_second=None."""
    tracker = ApplianceStateTracker()

    tracker.process_event({"second": 2900, "event_type": "ON", "appliance": "kettle", "step_watts": 2000.0})
    assert len(tracker.active_cycles) == 1
    assert len(tracker.completed_cycles) == 0

    all_cycles = tracker.get_all_cycles()
    assert len(all_cycles) == 1
    open_c = all_cycles[0]
    assert open_c.cycle_status == CYCLE_STATUS_OPEN
    assert open_c.off_second is None
    assert open_c.runtime_seconds is None
    assert open_c.on_second == 2900


# ---------------------------------------------------------------------------
# Requirement 12 & 13: get_state() and get_active_appliances()
# ---------------------------------------------------------------------------
def test_state_snapshot_apis():
    """Verify real-time state and active appliances querying."""
    tracker = ApplianceStateTracker()

    tracker.process_event({"second": 100, "event_type": "ON", "appliance": "fridge", "step_watts": 120.0})
    tracker.process_event({"second": 200, "event_type": "ON", "appliance": "tv", "step_watts": 180.0})

    state = tracker.get_state()
    assert state["fridge"] == STATE_ON
    assert state["tv"] == STATE_ON
    assert state["washer"] == STATE_OFF

    active = tracker.get_active_appliances()
    assert set(active) == {"fridge", "tv"}

    # Active duration check
    assert tracker.get_active_duration("fridge", current_second=250) == 150
    assert tracker.get_active_duration("washer", current_second=250) is None


# ---------------------------------------------------------------------------
# Requirement 14: Events are sorted chronologically
# ---------------------------------------------------------------------------
def test_out_of_order_events_sorted():
    """Verify process_events auto-sorts out-of-order event lists."""
    tracker = ApplianceStateTracker()

    # Pass OFF event before ON event in the list
    events = [
        {"second": 500, "event_type": "OFF", "appliance": "tv", "step_watts": -180.0},
        {"second": 100, "event_type": "ON", "appliance": "tv", "step_watts": 180.0},
    ]

    completed = tracker.process_events(events)
    assert len(completed) == 1
    assert completed[0].runtime_seconds == 400
    assert len(tracker.unmatched_off_events) == 0


# ---------------------------------------------------------------------------
# Requirement 15 & 16: Phase 4 classified_events.csv produces 9 cycles
# ---------------------------------------------------------------------------
def test_phase_4_events_full_pipeline_verification(tmp_path: Path):
    """Verify processing synthetic Phase 4 classified events produces 9 cycles and valid outputs."""
    csv_file = PROJECT_ROOT / "outputs" / "classified_events.csv"
    assert csv_file.exists(), "Phase 4 outputs/classified_events.csv not found"

    df_events = pd.read_csv(csv_file)
    tracker = ApplianceStateTracker()
    cycles = tracker.process_events(df_events)

    assert len(cycles) == 9, f"Expected 9 cycles, got {len(cycles)}"
    assert tracker.processed_event_count == 18
    assert len(tracker.unmatched_off_events) == 0
    assert len(tracker.duplicate_on_events) == 0
    assert len(tracker.unknown_appliance_events) == 0

    # Test saving cycles CSV
    out_cycles_csv = tmp_path / "appliance_cycles.csv"
    tracker.save_cycles(out_cycles_csv)
    assert out_cycles_csv.exists()
    loaded_cycles = pd.read_csv(out_cycles_csv)
    expected_cols = [
        "cycle_id", "appliance", "on_second", "off_second", "on_timestamp",
        "off_timestamp", "runtime_seconds", "detected_power", "activation_number", "cycle_status"
    ]
    assert list(loaded_cycles.columns) == expected_cols

    # Test saving state log CSV
    out_state_log = tmp_path / "appliance_state_log.csv"
    tracker.save_state_log(out_state_log, duration=3600)
    assert out_state_log.exists()
    loaded_state_log = pd.read_csv(out_state_log)
    assert len(loaded_state_log) == 3600
    assert "fridge_state" in loaded_state_log.columns
    assert "kettle_state" in loaded_state_log.columns

    # Test cycle evaluation against ground truth
    eval_res = evaluate_cycles(cycles)
    assert eval_res["number_of_true_cycles"] == 9
    assert eval_res["matched_cycles"] == 9
    assert eval_res["missed_cycles"] == 0
    assert eval_res["mean_runtime_error_seconds"] < 2.0


# ---------------------------------------------------------------------------
# Requirement 17: No energy calculation is performed in Phase 5
# ---------------------------------------------------------------------------
def test_no_energy_calculation_performed():
    """Verify cycle schema and tracker logic contain zero energy / kWh fields."""
    tracker = ApplianceStateTracker()
    cycle = tracker.process_event({"second": 10, "event_type": "ON", "appliance": "washer", "step_watts": 500.0})
    cycle = tracker.process_event({"second": 60, "event_type": "OFF", "appliance": "washer", "step_watts": -500.0})

    assert cycle is not None
    cycle_dict = cycle.to_dict()
    assert "energy_joules" not in cycle_dict
    assert "energy_kwh" not in cycle_dict
    assert "kwh" not in cycle_dict
    assert "energy" not in cycle_dict
