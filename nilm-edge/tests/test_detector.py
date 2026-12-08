"""Unit tests for NILM Edge Computing Phase 3 (Streaming Step Detector).

Verifies the 15+ core requirements:
1. Positive step detection (ON)
2. Negative step detection (OFF)
3. Threshold prevents small sub-threshold changes
4. Cooldown prevents duplicate / rapid events
5. Detector reset clears state
6. StepEvent dataclass contains all required fields
7. Full synthetic stream detection
8. Event DataFrame serialization and schema
9. Boundary safety near signal extremes
10. Detector operates without appliance ground-truth
11. Metrics: Perfect detection yields precision = 1.0
12. Metrics: Perfect detection yields recall = 1.0
13. Metrics: Spurious event increments FP and lowers precision
14. Metrics: Missed event increments FN and lowers recall
15. Metrics: Temporal matching tolerance (+/- 5 s)
16. Streaming single-sample API functionality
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

from src.config import (
    COOLDOWN_SECONDS,
    EVENT_MATCH_TOLERANCE,
    PREVIOUS_WINDOW,
    SETTLED_WINDOW,
    STEP_THRESHOLD,
)
from src.detector import (
    StepDetector,
    StepEvent,
    events_to_dataframe,
    save_events,
)
from src.metrics import (
    TrueEvent,
    evaluate_detection,
    generate_ground_truth_events,
)
from src.preprocessing import preprocess_power_signal
from src.simulator import generate_dataset


# ---------------------------------------------------------------------------
# Requirement 1 & 2: Positive (ON) and Negative (OFF) Step Detection
# ---------------------------------------------------------------------------
def test_positive_and_negative_step_detection():
    """Verify clean ON and OFF transitions are detected with proper sign and magnitude."""
    # Synthetic clean signal: 100W for 20s, 600W for 20s (+500W step), 100W for 20s (-500W step)
    sig = np.concatenate([
        np.full(20, 100.0),
        np.full(20, 600.0),
        np.full(20, 100.0),
    ])

    detector = StepDetector(threshold=70.0, cooldown=8)
    events = detector.detect_stream(sig)

    assert len(events) == 2, f"Expected 2 events, got {len(events)}"

    on_event = events[0]
    assert on_event.event_type == "ON"
    assert pytest.approx(on_event.step_watts, abs=5.0) == 500.0
    assert 17 <= on_event.second <= 23

    off_event = events[1]
    assert off_event.event_type == "OFF"
    assert pytest.approx(off_event.step_watts, abs=5.0) == -500.0
    assert 37 <= off_event.second <= 43


# ---------------------------------------------------------------------------
# Requirement 3: Threshold Prevents Small Changes
# ---------------------------------------------------------------------------
def test_threshold_prevents_small_changes():
    """Verify changes below the 70 W threshold do not trigger events."""
    # Step jump of 40 W (from 100 W to 140 W), threshold is 70 W
    sig = np.concatenate([np.full(20, 100.0), np.full(20, 140.0)])
    detector = StepDetector(threshold=70.0, cooldown=8)
    events = detector.detect_stream(sig)

    assert len(events) == 0, f"Sub-threshold change triggered {len(events)} events"


# ---------------------------------------------------------------------------
# Requirement 4: Cooldown Prevents Duplicate Events
# ---------------------------------------------------------------------------
def test_cooldown_prevents_duplicate_events():
    """Verify cooldown suppresses rapid repeated events within cooldown duration."""
    # Step 1 at t=20 (+500W), Step 2 at t=24 (+500W). Cooldown is 8 seconds.
    sig = np.concatenate([
        np.full(20, 100.0),
        np.full(4, 600.0),   # 4 seconds at 600W
        np.full(20, 1100.0), # Jump to 1100W at second 24
    ])

    # With cooldown = 8 seconds, the second jump at t=24 must be suppressed
    detector = StepDetector(threshold=70.0, cooldown=8)
    events = detector.detect_stream(sig)

    assert len(events) == 1, f"Expected 1 event due to cooldown, got {len(events)}"
    assert events[0].event_type == "ON"


# ---------------------------------------------------------------------------
# Requirement 5: Detector Reset Works
# ---------------------------------------------------------------------------
def test_detector_reset():
    """Verify reset() clears internal cooldown and buffer state."""
    detector = StepDetector(threshold=70.0, cooldown=8)
    detector.last_event_second = 100
    detector.buffer_powers = [100.0, 200.0]

    detector.reset()
    assert detector.last_event_second == -99999
    assert len(detector.buffer_powers) == 0
    assert len(detector.buffer_seconds) == 0


# ---------------------------------------------------------------------------
# Requirement 6: Event Object Contains Required Fields
# ---------------------------------------------------------------------------
def test_event_object_fields():
    """Verify StepEvent contains second, timestamp, event_type, step_watts, aggregate_power."""
    event = StepEvent(
        second=400,
        timestamp="2026-01-01 00:06:40",
        event_type="ON",
        step_watts=178.4,
        aggregate_power=420.7,
    )

    d = event.to_dict()
    assert d["second"] == 400
    assert d["timestamp"] == "2026-01-01 00:06:40"
    assert d["event_type"] == "ON"
    assert d["step_watts"] == 178.4
    assert d["aggregate_power"] == 420.7


# ---------------------------------------------------------------------------
# Requirement 7: Full Stream Returns Events on Phase 1 Dataset
# ---------------------------------------------------------------------------
def test_full_stream_detection():
    """Verify step detection on the 3600-second preprocessed dataset."""
    df = generate_dataset()
    smooth = preprocess_power_signal(df["aggregate_power"].values)

    detector = StepDetector()
    events = detector.detect_stream(smooth, timestamps=df["timestamp"].values)

    # There are 18 ground truth transitions (9 ON, 9 OFF)
    assert len(events) == 18, f"Expected 18 events, detected {len(events)}"

    on_count = sum(1 for e in events if e.event_type == "ON")
    off_count = sum(1 for e in events if e.event_type == "OFF")
    assert on_count == 9
    assert off_count == 9


# ---------------------------------------------------------------------------
# Requirement 8: Detected Event DataFrame Has Correct Columns
# ---------------------------------------------------------------------------
def test_event_dataframe_columns(tmp_path: Path):
    """Verify events_to_dataframe formats columns correctly and saves to CSV."""
    events = [
        StepEvent(second=30, timestamp="00:00:30", event_type="ON", step_watts=120.0, aggregate_power=180.0),
        StepEvent(second=900, timestamp="00:15:00", event_type="OFF", step_watts=-120.0, aggregate_power=60.0),
    ]
    df = events_to_dataframe(events)
    expected_cols = ["second", "timestamp", "event_type", "step_watts", "aggregate_power"]
    assert list(df.columns) == expected_cols
    assert len(df) == 2

    # Save CSV test
    csv_file = tmp_path / "events.csv"
    save_events(df, csv_file)
    assert csv_file.exists()
    loaded = pd.read_csv(csv_file)
    assert list(loaded.columns) == expected_cols


# ---------------------------------------------------------------------------
# Requirement 9: Detection Near Signal Boundaries
# ---------------------------------------------------------------------------
def test_detection_near_signal_boundaries():
    """Verify detector handles steps near signal start and end without crashing."""
    # Step near the very beginning (sample 6)
    sig_start = np.concatenate([np.full(6, 60.0), np.full(20, 560.0)])
    det = StepDetector(threshold=70.0)
    events_start = det.detect_stream(sig_start)
    assert len(events_start) >= 1

    # Short signal
    short_sig = np.array([60.0, 60.0, 60.0])
    events_short = det.detect_stream(short_sig)
    assert len(events_short) == 0


# ---------------------------------------------------------------------------
# Requirement 10: Detector Does Not Use Appliance Ground Truth
# ---------------------------------------------------------------------------
def test_detector_operates_only_on_aggregate_power():
    """Verify detector signature and execution take zero appliance ground truth."""
    import inspect
    sig = inspect.signature(StepDetector.detect_stream)
    params = list(sig.parameters.keys())
    assert "signal" in params
    assert "schedules" not in params
    assert "appliance_power" not in params
    assert "ground_truth" not in params


# ---------------------------------------------------------------------------
# Requirement 11 & 12: Perfect Detection Gives Precision = 1 and Recall = 1
# ---------------------------------------------------------------------------
def test_perfect_detection_metrics():
    """Verify evaluate_detection yields precision = 1.0 and recall = 1.0 for perfect matches."""
    true_events = [
        TrueEvent(appliance="kettle", second=1800, event_type="ON", power=2000.0),
        TrueEvent(appliance="kettle", second=1980, event_type="OFF", power=2000.0),
    ]
    detected_events = [
        StepEvent(second=1801, timestamp="", event_type="ON", step_watts=2000.0, aggregate_power=2060.0),
        StepEvent(second=1979, timestamp="", event_type="OFF", step_watts=-2000.0, aggregate_power=60.0),
    ]

    metrics = evaluate_detection(detected_events, true_events, tolerance=5)
    assert metrics["TP"] == 2
    assert metrics["FP"] == 0
    assert metrics["FN"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0


# ---------------------------------------------------------------------------
# Requirement 13: Extra Detection Increases False Positives
# ---------------------------------------------------------------------------
def test_extra_detection_increases_fp():
    """Verify an unmatched detected event increments FP and reduces precision."""
    true_events = [
        TrueEvent(appliance="tv", second=400, event_type="ON", power=180.0),
    ]
    detected_events = [
        StepEvent(second=400, timestamp="", event_type="ON", step_watts=180.0, aggregate_power=240.0),
        StepEvent(second=1200, timestamp="", event_type="ON", step_watts=500.0, aggregate_power=740.0), # Extra FP
    ]

    metrics = evaluate_detection(detected_events, true_events, tolerance=5)
    assert metrics["TP"] == 1
    assert metrics["FP"] == 1
    assert metrics["FN"] == 0
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0


# ---------------------------------------------------------------------------
# Requirement 14: Missed Detection Increases False Negatives
# ---------------------------------------------------------------------------
def test_missed_detection_increases_fn():
    """Verify an undetected true event increments FN and reduces recall."""
    true_events = [
        TrueEvent(appliance="tv", second=400, event_type="ON", power=180.0),
        TrueEvent(appliance="tv", second=2800, event_type="OFF", power=180.0),
    ]
    detected_events = [
        StepEvent(second=400, timestamp="", event_type="ON", step_watts=180.0, aggregate_power=240.0),
        # second 2800 is missed
    ]

    metrics = evaluate_detection(detected_events, true_events, tolerance=5)
    assert metrics["TP"] == 1
    assert metrics["FP"] == 0
    assert metrics["FN"] == 1
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


# ---------------------------------------------------------------------------
# Requirement 15: Temporal Matching Tolerance (+/- 5 Seconds)
# ---------------------------------------------------------------------------
def test_tolerance_matching():
    """Verify matching behavior respects the +/- 5 second boundary strictly."""
    true_events = [
        TrueEvent(appliance="fridge", second=100, event_type="ON", power=120.0),
    ]

    # Offset of +4 seconds: within tolerance 5 -> Match
    det_within = [StepEvent(second=104, timestamp="", event_type="ON", step_watts=120.0, aggregate_power=180.0)]
    metrics_within = evaluate_detection(det_within, true_events, tolerance=5)
    assert metrics_within["TP"] == 1

    # Offset of +7 seconds: outside tolerance 5 -> No match
    det_outside = [StepEvent(second=107, timestamp="", event_type="ON", step_watts=120.0, aggregate_power=180.0)]
    metrics_outside = evaluate_detection(det_outside, true_events, tolerance=5)
    assert metrics_outside["TP"] == 0
    assert metrics_outside["FP"] == 1
    assert metrics_outside["FN"] == 1


# ---------------------------------------------------------------------------
# Requirement 16: End-to-End Evaluation on Full Synthetic Stream
# ---------------------------------------------------------------------------
def test_end_to_end_synthetic_evaluation():
    """Verify full evaluation pipeline yields 100% precision and recall on Phase 1 benchmark."""
    df = generate_dataset()
    smooth = preprocess_power_signal(df["aggregate_power"].values)

    detector = StepDetector(threshold=STEP_THRESHOLD, cooldown=COOLDOWN_SECONDS)
    detected = detector.detect_stream(smooth, timestamps=df["timestamp"].values)

    true_events = generate_ground_truth_events()
    metrics = evaluate_detection(detected, true_events, tolerance=EVENT_MATCH_TOLERANCE)

    assert metrics["total_true"] == 18
    assert metrics["total_detected"] == 18
    assert metrics["TP"] == 18
    assert metrics["FP"] == 0
    assert metrics["FN"] == 0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
