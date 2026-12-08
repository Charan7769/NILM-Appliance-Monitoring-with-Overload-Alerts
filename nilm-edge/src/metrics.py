"""Evaluation metrics and ground-truth matching for NILM Step Detection.

Phase 3 — Detection Metrics:
- Derives ground-truth appliance switching events from simulator schedules.
- Performs one-to-one bipartite temporal matching within tolerance (+/- 5 seconds).
- Computes True Positives (TP), False Positives (FP), and False Negatives (FN).
- Calculates Precision, Recall, F1 Score, and Event Detection Accuracy.

IMPORTANT: Ground-truth events are strictly used for offline evaluation and
are NEVER fed into the detector during inference.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

try:
    from src.config import (
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        EVENT_MATCH_TOLERANCE,
    )
    from src.detector import StepEvent
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        EVENT_MATCH_TOLERANCE,
    )
    from nilm_edge.src.detector import StepEvent  # type: ignore


@dataclass
class TrueEvent:
    """Represents a ground-truth appliance state transition.

    Attributes
    ----------
    appliance : str
        Appliance identifier ('fridge', 'tv', 'washer', 'microwave', 'kettle').
    second : int
        Exact simulation second when the transition occurred.
    event_type : str
        'ON' or 'OFF'.
    power : float
        Rated active power in Watts.
    """

    appliance: str
    second: int
    event_type: str
    power: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_ground_truth_events(
    schedules: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    powers: Optional[Dict[str, float]] = None,
) -> List[TrueEvent]:
    """Derive chronological ground-truth appliance switching events from configured schedules.

    For each active interval [start, end):
    - At start second: appliance transitions 0 -> rated power ('ON').
    - At end second: appliance transitions rated power -> 0 ('OFF').

    Parameters
    ----------
    schedules : dict, optional
        Appliance on-off schedules. Defaults to APPLIANCE_SCHEDULES.
    powers : dict, optional
        Appliance rated powers. Defaults to APPLIANCE_POWER.

    Returns
    -------
    List[TrueEvent]
        Chronologically sorted list of ground-truth events.
    """
    sched_dict = schedules if schedules is not None else APPLIANCE_SCHEDULES
    pwr_dict = powers if powers is not None else APPLIANCE_POWER

    true_events: List[TrueEvent] = []

    for appliance, intervals in sched_dict.items():
        rated_w = pwr_dict.get(appliance, 0.0)
        for start_s, end_s in intervals:
            # ON transition
            true_events.append(
                TrueEvent(
                    appliance=appliance,
                    second=start_s,
                    event_type="ON",
                    power=rated_w,
                )
            )
            # OFF transition
            true_events.append(
                TrueEvent(
                    appliance=appliance,
                    second=end_s,
                    event_type="OFF",
                    power=rated_w,
                )
            )

    # Sort strictly chronologically by second
    true_events.sort(key=lambda e: (e.second, 0 if e.event_type == "ON" else 1))
    return true_events


def evaluate_detection(
    detected_events: List[StepEvent],
    true_events: Optional[List[TrueEvent]] = None,
    tolerance: int = EVENT_MATCH_TOLERANCE,
) -> Dict[str, Any]:
    """Evaluate detected step events against ground-truth transitions.

    Matching Rules (One-to-One):
    1. event_type must match ('ON' matches 'ON', 'OFF' matches 'OFF').
    2. Timing difference |detected.second - true.second| <= tolerance.
    3. Each ground-truth event is matched to at most one detected event.
    4. Each detected event is matched to at most one ground-truth event.
    5. Prioritizes the closest temporal match.

    Parameters
    ----------
    detected_events : List[StepEvent]
        List of detected events from StepDetector.
    true_events : List[TrueEvent], optional
        List of reference ground-truth events. Defaults to generated schedule events.
    tolerance : int
        Maximum allowable timing offset in seconds (default: 5 s).

    Returns
    -------
    dict
        Evaluation summary containing:
        - TP: True Positives count
        - FP: False Positives count
        - FN: False Negatives count
        - precision: TP / (TP + FP)
        - recall: TP / (TP + FN)
        - f1_score: 2 * P * R / (P + R)
        - accuracy: TP / (TP + FP + FN)
        - matches: List of match detail dicts
        - unmatched_detected: List of false positive StepEvent dicts
        - unmatched_true: List of false negative TrueEvent dicts
    """
    if true_events is None:
        true_events = generate_ground_truth_events()

    # Pre-sort copies chronologically
    det_list = sorted(detected_events, key=lambda d: d.second)
    true_list = sorted(true_events, key=lambda t: t.second)

    matched_true_indices = set()
    matched_det_indices = set()
    matches: List[Dict[str, Any]] = []

    # Find candidate pairs (det_idx, true_idx, timing_diff)
    candidate_pairs = []
    for d_idx, d_ev in enumerate(det_list):
        for t_idx, t_ev in enumerate(true_list):
            if d_ev.event_type == t_ev.event_type:
                dt = abs(d_ev.second - t_ev.second)
                if dt <= tolerance:
                    candidate_pairs.append((dt, d_idx, t_idx))

    # Sort candidates by smallest temporal difference (greedy nearest-neighbor matching)
    candidate_pairs.sort(key=lambda x: x[0])

    for dt, d_idx, t_idx in candidate_pairs:
        if d_idx not in matched_det_indices and t_idx not in matched_true_indices:
            matched_det_indices.add(d_idx)
            matched_true_indices.add(t_idx)
            d_ev = det_list[d_idx]
            t_ev = true_list[t_idx]
            matches.append(
                {
                    "detected_second": d_ev.second,
                    "true_second": t_ev.second,
                    "timing_error_seconds": d_ev.second - t_ev.second,
                    "event_type": d_ev.event_type,
                    "appliance": t_ev.appliance,
                    "true_power": t_ev.power,
                    "detected_step_watts": d_ev.step_watts,
                    "step_error_watts": abs(d_ev.step_watts) - t_ev.power,
                }
            )

    tp = len(matches)
    fp = len(det_list) - tp
    fn = len(true_list) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    unmatched_det = [
        det_list[i].to_dict() for i in range(len(det_list)) if i not in matched_det_indices
    ]
    unmatched_true = [
        true_list[i].to_dict() for i in range(len(true_list)) if i not in matched_true_indices
    ]

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "accuracy": float(accuracy),
        "total_detected": len(det_list),
        "total_true": len(true_list),
        "tolerance_seconds": tolerance,
        "matches": matches,
        "unmatched_detected": unmatched_det,
        "unmatched_true": unmatched_true,
    }
