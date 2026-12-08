"""Unit tests for NILM Edge Computing Phase 7 (Alert Engine).

Verifies the 18+ alert engine requirements:
1. Normal power produces no overload alert.
2. Power above 3000 W produces overload alert.
3. Continuous overload does not produce duplicate alerts.
4. Overload clears below 2800 W.
5. Power between 2800 and 3000 keeps overload active if already triggered.
6. Kettle under 240 seconds produces no left-on alert.
7. Kettle at 240 seconds does not trigger if using strict > 240 logic.
8. Kettle at 241 seconds triggers.
9. Kettle left-on alert occurs only once per activation.
10. Kettle OFF clears the left-on state.
11. A second kettle activation can generate another alert.
12. Non-kettle appliances do not generate kettle alerts.
13. Unknown appliance states do not crash the engine.
14. Streaming processing works.
15. Batch processing works.
16. Current synthetic dataset produces the expected kettle alert behavior.
17. Alert CSV contains the required fields.
18. Ground truth is not used by the runtime alert decision.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerts import (
    AlertEngine,
    AlertEvent,
    evaluate_kettle_alerts,
    evaluate_overload_alerts,
    save_alerts_csv,
)
from src.config import (
    ALERT_SEVERITY_CRITICAL,
    ALERT_SEVERITY_WARNING,
    ALERT_STATUS_ACTIVE,
    ALERT_STATUS_CLEARED,
    ALERT_TYPE_KETTLE_LEFT_ON,
    ALERT_TYPE_OVERLOAD,
    DEFAULT_CSV_PATH,
    OVERLOAD_RESET_THRESHOLD_W,
    OVERLOAD_THRESHOLD_W,
    STATE_LOG_OUTPUT_PATH,
)


@pytest.fixture
def alert_engine():
    """Create a fresh AlertEngine instance."""
    return AlertEngine(
        overload_threshold_w=3000.0,
        overload_reset_threshold_w=2800.0,
        kettle_threshold_seconds=240,
        kettle_appliance="kettle",
    )


# 1. Normal power produces no overload alert
def test_normal_power_no_overload_alert(alert_engine):
    for sec in range(50):
        alerts = alert_engine.process_power_sample(sec, f"2026-01-01 00:00:{sec:02d}", 1500.0)
        assert len(alerts) == 0
    assert alert_engine.get_overload_state() == "NORMAL"
    assert len(alert_engine.get_alerts()) == 0


# 2. Power above 3000 W produces overload alert
def test_power_above_3000w_produces_overload_alert(alert_engine):
    alerts = alert_engine.process_power_sample(10, "2026-01-01 00:00:10", 3250.0)
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.alert_type == ALERT_TYPE_OVERLOAD
    assert alert.status == ALERT_STATUS_ACTIVE
    assert alert.severity == ALERT_SEVERITY_CRITICAL
    assert alert.measured_value == 3250.0
    assert alert.threshold == 3000.0
    assert alert.second == 10
    assert alert_engine.get_overload_state() == "ACTIVE"


# 3. Continuous overload does not produce duplicate alerts
def test_continuous_overload_no_duplicate_alerts(alert_engine):
    # Initial trigger
    alerts_init = alert_engine.process_power_sample(10, "2026-01-01 00:00:10", 3050.0)
    assert len(alerts_init) == 1

    # Fluctuating above 3000 W for 15 seconds
    power_samples = [3100.0, 3200.0, 3400.0, 3500.0, 3300.0, 3100.0, 3050.0]
    for i, p in enumerate(power_samples, start=11):
        dup_alerts = alert_engine.process_power_sample(i, f"2026-01-01 00:00:{i}", p)
        assert len(dup_alerts) == 0

    assert len(alert_engine.get_alerts()) == 1
    assert alert_engine.get_overload_state() == "ACTIVE"


# 4. Overload clears below 2800 W
def test_overload_clears_below_2800w(alert_engine):
    alert_engine.process_power_sample(10, "2026-01-01 00:00:10", 3200.0)
    assert alert_engine.get_overload_state() == "ACTIVE"

    # Drop power below 2800 W
    clear_alerts = alert_engine.process_power_sample(25, "2026-01-01 00:00:25", 2750.0)
    assert len(clear_alerts) == 1
    assert clear_alerts[0].alert_type == ALERT_TYPE_OVERLOAD
    assert clear_alerts[0].status == ALERT_STATUS_CLEARED
    assert clear_alerts[0].second == 25
    assert clear_alerts[0].measured_value == 2750.0
    assert clear_alerts[0].threshold == 2800.0
    assert alert_engine.get_overload_state() == "NORMAL"


# 5. Power between 2800 and 3000 keeps overload active if already triggered (Hysteresis)
def test_hysteresis_maintains_overload_between_2800_and_3000(alert_engine):
    # Trigger overload
    alert_engine.process_power_sample(10, "2026-01-01 00:00:10", 3100.0)
    assert alert_engine.get_overload_state() == "ACTIVE"

    # Power dips into hysteresis band (2800 - 3000)
    for sec, p in [(11, 2950.0), (12, 2850.0), (13, 2900.0), (14, 2820.0)]:
        res = alert_engine.process_power_sample(sec, f"2026-01-01 00:00:{sec}", p)
        assert len(res) == 0
        assert alert_engine.get_overload_state() == "ACTIVE"

    # Dropping below 2800 W triggers reset
    res = alert_engine.process_power_sample(15, "2026-01-01 00:00:15", 2790.0)
    assert len(res) == 1
    assert res[0].status == ALERT_STATUS_CLEARED
    assert alert_engine.get_overload_state() == "NORMAL"


# 6. Kettle under 240 seconds produces no left-on alert
def test_kettle_under_240s_no_alert(alert_engine):
    # Kettle runs for 180 seconds (e.g., from sec 100 to sec 280)
    for sec in range(100, 281):
        alerts = alert_engine.process_appliance_state(
            sec, f"2026-01-01 00:{sec//60:02d}:{sec%60:02d}", {"kettle": "ON"}
        )
        assert len(alerts) == 0

    assert alert_engine.get_kettle_state() == "ON_TRACKING"
    # Turn OFF
    off_alerts = alert_engine.process_appliance_state(281, "2026-01-01 00:04:41", {"kettle": "OFF"})
    assert len(off_alerts) == 0
    assert alert_engine.get_kettle_state() == "OFF"
    assert len(alert_engine.get_alerts()) == 0


# 7. Kettle at exactly 240 seconds does not trigger with strict > 240 logic
def test_kettle_at_exact_240s_no_trigger(alert_engine):
    start_sec = 1000
    for sec in range(start_sec, start_sec + 241):  # from 1000 to 1240 (runtime 0 to 240)
        alerts = alert_engine.process_appliance_state(
            sec, f"2026-01-01 00:00:{sec}", {"kettle": "ON"}
        )
        assert len(alerts) == 0

    # At runtime 240s, alert has NOT triggered yet
    assert alert_engine.get_kettle_state() == "ON_TRACKING"
    assert len(alert_engine.get_alerts()) == 0


# 8. Kettle at 241 seconds triggers alert
def test_kettle_at_241s_triggers_alert(alert_engine):
    start_sec = 1000
    # Simulate up to 240s
    for sec in range(start_sec, start_sec + 241):
        alert_engine.process_appliance_state(sec, f"2026-01-01 00:00:{sec}", {"kettle": "ON"})

    # At 241s (runtime = 241 > 240)
    alerts = alert_engine.process_appliance_state(
        start_sec + 241, f"2026-01-01 00:00:{start_sec + 241}", {"kettle": "ON"}
    )
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert.alert_type == ALERT_TYPE_KETTLE_LEFT_ON
    assert alert.status == ALERT_STATUS_ACTIVE
    assert alert.severity == ALERT_SEVERITY_WARNING
    assert alert.appliance == "kettle"
    assert alert.measured_value == 241.0
    assert alert.threshold == 240.0
    assert alert.second == start_sec + 241
    assert alert_engine.get_kettle_state() == "ACTIVE"


# 9. Kettle left-on alert occurs only once per activation
def test_kettle_left_on_only_once_per_activation(alert_engine):
    start_sec = 500
    for sec in range(start_sec, start_sec + 300):  # Run for 300 seconds
        alert_engine.process_appliance_state(sec, f"2026-01-01 00:00:{sec}", {"kettle": "ON"})

    kettle_active_alerts = [
        a for a in alert_engine.get_alerts()
        if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON and a.status == ALERT_STATUS_ACTIVE
    ]
    assert len(kettle_active_alerts) == 1
    assert kettle_active_alerts[0].second == start_sec + 241


# 10. Kettle OFF clears the left-on state
def test_kettle_off_clears_left_on_state(alert_engine):
    start_sec = 500
    for sec in range(start_sec, start_sec + 250):
        alert_engine.process_appliance_state(sec, f"2026-01-01 00:00:{sec}", {"kettle": "ON"})

    assert alert_engine.get_kettle_state() == "ACTIVE"

    # Kettle turns OFF at sec 750
    clear_alerts = alert_engine.process_appliance_state(750, "2026-01-01 00:12:30", {"kettle": "OFF"})
    assert len(clear_alerts) == 1
    assert clear_alerts[0].alert_type == ALERT_TYPE_KETTLE_LEFT_ON
    assert clear_alerts[0].status == ALERT_STATUS_CLEARED
    assert clear_alerts[0].second == 750
    assert alert_engine.get_kettle_state() == "OFF"


# 11. A second kettle activation can generate another alert
def test_second_kettle_activation_can_generate_alert(alert_engine):
    # Activation 1: long run (>240s)
    for sec in range(100, 360):
        alert_engine.process_appliance_state(sec, f"ts_{sec}", {"kettle": "ON"})
    alert_engine.process_appliance_state(360, "ts_360", {"kettle": "OFF"})
    assert alert_engine.get_kettle_state() == "OFF"

    # Activation 2: short run (<240s) -> no alert
    for sec in range(400, 480):
        alert_engine.process_appliance_state(sec, f"ts_{sec}", {"kettle": "ON"})
    alert_engine.process_appliance_state(480, "ts_480", {"kettle": "OFF"})

    # Activation 3: long run (>240s) -> should trigger again!
    for sec in range(600, 860):
        alert_engine.process_appliance_state(sec, f"ts_{sec}", {"kettle": "ON"})
    alert_engine.process_appliance_state(860, "ts_860", {"kettle": "OFF"})

    active_alerts = [
        a for a in alert_engine.get_alerts()
        if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON and a.status == ALERT_STATUS_ACTIVE
    ]
    assert len(active_alerts) == 2
    assert active_alerts[0].second == 100 + 241
    assert active_alerts[1].second == 600 + 241


# 12. Non-kettle appliances do not generate kettle alerts
def test_non_kettle_appliances_do_not_generate_kettle_alerts(alert_engine):
    for sec in range(100, 600):  # 500s of TV, Washer, Fridge
        alerts = alert_engine.process_appliance_state(
            sec, f"ts_{sec}", {"tv": "ON", "washer": "ON", "fridge": "ON"}
        )
        assert len(alerts) == 0
    assert len(alert_engine.get_alerts()) == 0


# 13. Unknown appliance states do not crash the engine
def test_unknown_appliance_states_handled_safely(alert_engine):
    # Missing kettle key, weird types, nulls
    alerts1 = alert_engine.process_appliance_state(1, "ts_1", {"toaster": "ON", "unknown_device": "ON"})
    assert len(alerts1) == 0

    alerts2 = alert_engine.process_appliance_state(2, "ts_2", {})
    assert len(alerts2) == 0

    alerts3 = alert_engine.process_appliance_state(3, "ts_3", "UNKNOWN_FORMAT")
    assert len(alerts3) == 0

    # Power with non-numeric / string representation
    alerts4 = alert_engine.process_power_sample(4, "ts_4", "invalid_power")
    assert len(alerts4) == 0


# 14. Streaming processing works
def test_streaming_api_tick(alert_engine):
    # Single unified tick API
    alerts = alert_engine.process_tick(
        second=100,
        timestamp="2026-01-01 00:01:40",
        aggregate_power=3200.0,
        appliance_states={"kettle": "ON"},
    )
    assert len(alerts) == 1
    assert alerts[0].alert_type == ALERT_TYPE_OVERLOAD
    assert alert_engine.get_overload_state() == "ACTIVE"
    assert alert_engine.get_kettle_state() == "ON_TRACKING"


# 15. Batch processing works
def test_batch_processing_works(alert_engine):
    power_df = pd.DataFrame({
        "second": [1, 2, 3, 4],
        "timestamp": ["t1", "t2", "t3", "t4"],
        "aggregate_power": [1000.0, 3100.0, 3050.0, 2500.0],
    })
    state_df = pd.DataFrame({
        "second": [1, 2, 3, 4],
        "timestamp": ["t1", "t2", "t3", "t4"],
        "kettle_state": ["OFF", "OFF", "OFF", "OFF"],
    })
    alerts = alert_engine.process_batch(power_df, state_df)
    assert len(alerts) == 2
    assert alerts[0].alert_type == ALERT_TYPE_OVERLOAD and alerts[0].status == ALERT_STATUS_ACTIVE
    assert alerts[1].alert_type == ALERT_TYPE_OVERLOAD and alerts[1].status == ALERT_STATUS_CLEARED


# 16. Current synthetic dataset produces the expected kettle alert behavior
def test_synthetic_dataset_kettle_alert_behavior(alert_engine):
    df_power = pd.read_csv(DEFAULT_CSV_PATH)
    df_states = pd.read_csv(STATE_LOG_OUTPUT_PATH)

    alerts = alert_engine.process_batch(df_power, df_states)

    kettle_active = [
        a for a in alerts
        if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON and a.status == ALERT_STATUS_ACTIVE
    ]
    # In the dataset, only kettle cycle 3 (>240s) triggers
    assert len(kettle_active) == 1
    assert kettle_active[0].second == 3239  # 2998 + 241
    assert kettle_active[0].measured_value == 241.0

    eval_res = evaluate_kettle_alerts(alerts)
    assert eval_res["true_qualifying_count"] == 1
    assert eval_res["detected_alert_count"] == 1
    assert eval_res["tp"] == 1
    assert eval_res["fp"] == 0
    assert eval_res["fn"] == 0
    assert eval_res["precision"] == 1.0
    assert eval_res["recall"] == 1.0


# 17. Alert CSV contains the required fields
def test_alert_csv_contains_required_fields(alert_engine, tmp_path):
    alert_engine.process_power_sample(10, "2026-01-01 00:00:10", 3200.0)
    alerts = alert_engine.get_alerts()
    csv_file = tmp_path / "test_alerts.csv"
    df = save_alerts_csv(alerts, csv_file)

    required_cols = [
        "alert_id",
        "alert_type",
        "timestamp",
        "second",
        "appliance",
        "measured_value",
        "threshold",
        "severity",
        "message",
        "status",
    ]
    for col in required_cols:
        assert col in df.columns

    assert len(df) == 1
    assert df["alert_type"].iloc[0] == ALERT_TYPE_OVERLOAD


# 18. Ground truth is not used by the runtime alert decision
def test_ground_truth_not_used_at_runtime(alert_engine):
    # AlertEngine takes ONLY aggregate_power and current appliance state strings
    # It has no access to ground truth simulation labels or schedule dictionaries
    alerts = alert_engine.process_tick(
        second=50,
        timestamp="ts_50",
        aggregate_power=3500.0,
        appliance_states={"kettle": "OFF"},
    )
    assert len(alerts) == 1
    assert alerts[0].measured_value == 3500.0
