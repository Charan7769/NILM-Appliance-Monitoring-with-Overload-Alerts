"""Streaming Step Detector for NILM Edge Computing.

Phase 3 — Streaming Step Detector:
- Detects sudden aggregate electrical load transitions (ON and OFF events).
- Compares historical pre-event power against settled post-event power estimates.
- Implements edge-compliant streaming with configurable cooldown suppression.
- Quantifies step magnitudes (Watts) without attempting appliance classification (Phase 4).
- Exports detected event logs to CSV and visualizes annotated step transitions.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt

try:
    from src.config import (
        COOLDOWN_SECONDS,
        DETECTED_EVENTS_CSV_PATH,
        EVENT_MATCH_TOLERANCE,
        OUTPUTS_DIR,
        PREVIOUS_WINDOW,
        SETTLED_WINDOW,
        STEP_DETECTION_PLOT_PATH,
        STEP_THRESHOLD,
    )
    from src.preprocessing import calculate_step
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        COOLDOWN_SECONDS,
        DETECTED_EVENTS_CSV_PATH,
        EVENT_MATCH_TOLERANCE,
        OUTPUTS_DIR,
        PREVIOUS_WINDOW,
        SETTLED_WINDOW,
        STEP_DETECTION_PLOT_PATH,
        STEP_THRESHOLD,
    )
    from nilm_edge.src.preprocessing import calculate_step  # type: ignore


@dataclass
class StepEvent:
    """Represents a detected aggregate power step transition.

    Attributes
    ----------
    second : int
        Simulation second at which the step transition occurred.
    timestamp : str
        Formatted ISO timestamp string.
    event_type : str
        'ON' for positive power steps, 'OFF' for negative power steps.
    step_watts : float
        Calculated step magnitude in Watts (new_mean - previous_mean).
    aggregate_power : float
        Aggregate power reading at or immediately after the event (Watts).
    appliance : Optional[str]
        Placeholder for Phase 4 KNN classification. Defaults to None.
    """

    second: int
    timestamp: str
    event_type: str
    step_watts: float
    aggregate_power: float
    appliance: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert event to dictionary matching required CSV schema."""
        d = asdict(self)
        if d.get("appliance") is None:
            del d["appliance"]
        return d


class StepDetector:
    """Streaming step detector for edge-based Non-Intrusive Load Monitoring.

    Analyzes sequential 1 Hz aggregate power samples by comparing a historical
    window against a settled future window to detect step transitions while
    enforcing a temporal cooldown to suppress duplicate transient triggers.

    Parameters
    ----------
    threshold : float
        Minimum step magnitude (Watts) to trigger an event. Default: 70.0 W.
    cooldown : int
        Temporal suppression window (seconds) following an event. Default: 8 s.
    previous_window : int
        Duration (seconds) of pre-event reference window. Default: 3 s.
    settled_window : int
        Duration (seconds) of post-event settled reference window. Default: 3 s.
    search_window : int
        Duration (seconds) to locate the maximum settled step peak. Default: 6 s.
    """

    def __init__(
        self,
        threshold: float = STEP_THRESHOLD,
        cooldown: int = COOLDOWN_SECONDS,
        previous_window: int = PREVIOUS_WINDOW,
        settled_window: int = SETTLED_WINDOW,
        search_window: int = 6,
    ):
        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}.")
        if cooldown < 0:
            raise ValueError(f"cooldown cannot be negative, got {cooldown}.")
        if previous_window <= 0 or settled_window <= 0:
            raise ValueError("previous_window and settled_window must be positive integers.")

        self.threshold = float(threshold)
        self.cooldown = int(cooldown)
        self.previous_window = int(previous_window)
        self.settled_window = int(settled_window)
        self.search_window = int(search_window)

        # Internal streaming state
        self.last_event_second: int = -99999
        self.buffer_powers: List[float] = []
        self.buffer_seconds: List[int] = []
        self.buffer_timestamps: List[str] = []

    def reset(self) -> None:
        """Reset internal streaming buffer and cooldown state."""
        self.last_event_second = -99999
        self.buffer_powers.clear()
        self.buffer_seconds.clear()
        self.buffer_timestamps.clear()

    def detect_step(
        self,
        previous_values: Union[np.ndarray, list],
        current_values: Union[np.ndarray, list],
    ) -> float:
        """Calculate step magnitude between pre-event and settled post-event states."""
        return calculate_step(previous_values, current_values)

    def process_sample(
        self,
        power: float,
        second: int,
        timestamp: Optional[str] = None,
    ) -> Optional[StepEvent]:
        """Process a single incoming 1 Hz sample in a streaming pipeline.

        Employs an internal circular-style buffer to maintain historical and
        settled windows. Operates with an approximate 6-second settling delay
        to ensure step transitions have fully converged before emission.

        Parameters
        ----------
        power : float
            Current aggregate power reading in Watts.
        second : int
            Current simulation second.
        timestamp : str, optional
            ISO timestamp string.

        Returns
        -------
        Optional[StepEvent]
            Detected StepEvent if a transition has fully settled and cooldown is respected,
            otherwise None.
        """
        ts_str = timestamp if timestamp is not None else str(second)
        self.buffer_powers.append(float(power))
        self.buffer_seconds.append(int(second))
        self.buffer_timestamps.append(ts_str)

        # Minimum buffer needed: previous_window + settled_window + settled_window + search_window
        min_required = self.previous_window + 2 * self.settled_window + self.search_window
        if len(self.buffer_powers) < min_required:
            return None

        # Candidate index to evaluate is at offset `search_window` from the settled front
        # buffer structure: [ ... (i - prev_win) ... i ... (i + settled_win) ... (i + 2*settled_win) ... latest ]
        target_idx = len(self.buffer_powers) - 2 * self.settled_window - self.search_window
        cand_sec = self.buffer_seconds[target_idx]

        # Check cooldown
        if cand_sec < self.last_event_second + self.cooldown:
            # Maintain fixed buffer size to prevent memory growth on long edge runs
            if len(self.buffer_powers) > min_required * 2:
                self.buffer_powers.pop(0)
                self.buffer_seconds.pop(0)
                self.buffer_timestamps.pop(0)
            return None

        # Search for peak step over the search_window centered on target_idx
        best_step = 0.0
        best_idx = -1

        for offset in range(self.search_window):
            idx = target_idx + offset
            if idx - self.previous_window < 0 or idx + 2 * self.settled_window > len(self.buffer_powers):
                continue
            prev_m = np.mean(self.buffer_powers[idx - self.previous_window : idx])
            post_m = np.mean(self.buffer_powers[idx + self.settled_window : idx + 2 * self.settled_window])
            step = post_m - prev_m
            if abs(step) > abs(best_step):
                best_step = step
                best_idx = idx

        if best_idx != -1 and abs(best_step) >= self.threshold:
            event_sec = self.buffer_seconds[best_idx]
            if event_sec >= self.last_event_second + self.cooldown:
                event_type = "ON" if best_step > 0 else "OFF"
                event = StepEvent(
                    second=event_sec,
                    timestamp=self.buffer_timestamps[best_idx],
                    event_type=event_type,
                    step_watts=float(best_step),
                    aggregate_power=float(self.buffer_powers[best_idx]),
                )
                self.last_event_second = event_sec

                # Prune buffer up to best_idx to save memory
                trim = max(0, best_idx - self.previous_window)
                if trim > 0:
                    del self.buffer_powers[:trim]
                    del self.buffer_seconds[:trim]
                    del self.buffer_timestamps[:trim]

                return event

        return None

    def detect_stream(
        self,
        signal: Union[np.ndarray, pd.Series, list],
        timestamps: Optional[Union[List[str], pd.Series]] = None,
    ) -> List[StepEvent]:
        """Detect all step transitions across a complete power stream.

        Processes sequentially sample-by-sample, respecting cooldown and
        settling delays. Operates purely on aggregate power without ground-truth
        knowledge.

        Parameters
        ----------
        signal : array-like
            1D power series (ideally preprocessed).
        timestamps : array-like of str, optional
            Corresponding timestamps for each sample.

        Returns
        -------
        List[StepEvent]
            Chronological list of detected StepEvent objects.
        """
        arr = np.asarray(signal, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return []

        ts_list: List[str]
        if timestamps is not None and len(timestamps) == n:
            ts_list = [str(t) for t in timestamps]
        else:
            ts_list = [f"t={s}s" for s in range(n)]

        self.reset()
        events: List[StepEvent] = []

        # Vectorized candidate step calculation
        steps = np.zeros(n, dtype=np.float64)
        margin_start = self.previous_window
        margin_end = n - 2 * self.settled_window

        if margin_end > margin_start:
            for i in range(margin_start, margin_end):
                prev_m = np.mean(arr[i - self.previous_window : i])
                new_m = np.mean(arr[i + self.settled_window : i + 2 * self.settled_window])
                steps[i] = new_m - prev_m

        # Sequential scan with cooldown and local peak refinement
        i = margin_start
        while i < margin_end:
            if abs(steps[i]) >= self.threshold:
                # Find maximum magnitude within the transient neighborhood (search_window)
                search_end = min(margin_end, i + self.search_window)
                local_window = np.abs(steps[i:search_end])
                max_offset = int(np.argmax(local_window))
                peak_idx = i + max_offset

                peak_step = float(steps[peak_idx])
                ev_type = "ON" if peak_step > 0 else "OFF"

                event = StepEvent(
                    second=peak_idx,
                    timestamp=ts_list[peak_idx],
                    event_type=ev_type,
                    step_watts=peak_step,
                    aggregate_power=float(arr[peak_idx]),
                )
                events.append(event)
                self.last_event_second = peak_idx

                # Advance pointer past cooldown
                i = peak_idx + self.cooldown
            else:
                i += 1

        return events


def events_to_dataframe(events: List[StepEvent]) -> pd.DataFrame:
    """Convert a list of StepEvent objects into a sorted Pandas DataFrame.

    Columns:
    - second (int)
    - timestamp (str)
    - event_type (str)
    - step_watts (float)
    - aggregate_power (float)

    Parameters
    ----------
    events : List[StepEvent]
        Detected events.

    Returns
    -------
    pd.DataFrame
        Formatted DataFrame sorted by second.
    """
    if not events:
        return pd.DataFrame(
            columns=["second", "timestamp", "event_type", "step_watts", "aggregate_power"]
        )

    records = [e.to_dict() for e in events]
    df = pd.DataFrame(records)
    df = df.sort_values(by="second").reset_index(drop=True)
    return df[["second", "timestamp", "event_type", "step_watts", "aggregate_power"]]


def save_events(
    events: Union[List[StepEvent], pd.DataFrame],
    filepath: Optional[Union[str, Path]] = None,
) -> Path:
    """Save detected events to a CSV file.

    Parameters
    ----------
    events : List[StepEvent] or pd.DataFrame
        Events to export.
    filepath : str or Path, optional
        Target file path. Defaults to DETECTED_EVENTS_CSV_PATH.

    Returns
    -------
    Path
        Absolute path to the written CSV file.
    """
    out_path = Path(filepath) if filepath else DETECTED_EVENTS_CSV_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(events, pd.DataFrame):
        df = events
    else:
        df = events_to_dataframe(events)

    df.to_csv(out_path, index=False)
    return out_path.resolve()


def plot_step_detection(
    signal: Union[np.ndarray, pd.Series],
    events: List[StepEvent],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Visualize preprocessed aggregate power with annotated ON/OFF step events.

    Parameters
    ----------
    signal : array-like
        Preprocessed aggregate power series.
    events : List[StepEvent]
        Detected step events.
    output_path : str or Path, optional
        Target image path. Defaults to STEP_DETECTION_PLOT_PATH.

    Returns
    -------
    Path
        Absolute path to the saved figure.
    """
    arr = np.asarray(signal, dtype=np.float64)
    seconds = np.arange(len(arr))

    out_path = Path(output_path) if output_path else STEP_DETECTION_PLOT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)

    # Plot base preprocessed power curve
    ax.plot(
        seconds,
        arr,
        color="#0284c7",
        linewidth=1.0,
        alpha=0.85,
        label="Preprocessed Aggregate Power (W)",
    )

    # Annotate detected ON and OFF events
    on_events = [e for e in events if e.event_type == "ON"]
    off_events = [e for e in events if e.event_type == "OFF"]

    if on_events:
        ax.scatter(
            [e.second for e in on_events],
            [e.aggregate_power for e in on_events],
            color="#16a34a",
            marker="^",
            s=80,
            zorder=5,
            label=f"ON Events ({len(on_events)})",
        )

    if off_events:
        ax.scatter(
            [e.second for e in off_events],
            [e.aggregate_power for e in off_events],
            color="#dc2626",
            marker="v",
            s=80,
            zorder=5,
            label=f"OFF Events ({len(off_events)})",
        )

    # Label key steps
    for e in events:
        sign_str = f"+{e.step_watts:.0f} W" if e.step_watts > 0 else f"{e.step_watts:.0f} W"
        label_text = f"{e.event_type} {sign_str}"
        y_offset = 120 if e.event_type == "ON" else -180
        ax.annotate(
            label_text,
            xy=(e.second, e.aggregate_power),
            xytext=(e.second, min(3700, max(50, e.aggregate_power + y_offset))),
            fontsize=7.5,
            fontweight="semibold",
            color="#15803d" if e.event_type == "ON" else "#b91c1c",
            ha="center",
            arrowprops=dict(
                arrowstyle="->",
                color="#64748b",
                lw=0.6,
                shrinkA=2,
                shrinkB=3,
            ),
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="#ffffff",
                edgecolor="#cbd5e1",
                alpha=0.85,
            ),
        )

    ax.set_title(
        "NILM Phase 3: Streaming Step Detection (Threshold = 70 W, Cooldown = 8 s)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Time (seconds)", fontsize=10)
    ax.set_ylabel("Aggregate Power (Watts)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_xlim(0, len(arr))
    ax.set_ylim(bottom=0, top=max(arr) * 1.15)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return out_path.resolve()
