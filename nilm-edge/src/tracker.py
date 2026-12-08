"""Appliance State Tracking & Cycle Pairing for NILM Edge Computing.

Phase 5 — Appliance State Tracking & Cycle Pairing:
- Tracks discrete ON/OFF operational states for all monitored household appliances.
- Pairs detected ON step events with corresponding OFF step events into discrete cycles.
- Computes operational runtime (seconds) without calculating energy/kWh (deferred to Phase 6).
- Robustly handles repeated activations, duplicate triggers, unmatched events, and open cycles.
- Exposes real-time streaming state snapshots (`get_state`, `get_active_appliances`).
- Exports cycle records to CSV, generates continuous second-by-second state logs,
  and plots appliance state timelines.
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
        APPLIANCES,
        APPLIANCE_SCHEDULES,
        CYCLE_STATUS_COMPLETED,
        CYCLE_STATUS_OPEN,
        CYCLES_OUTPUT_PATH,
        DURATION,
        EVENT_MATCH_TOLERANCE,
        OUTPUTS_DIR,
        STATE_LOG_OUTPUT_PATH,
        STATE_OFF,
        STATE_ON,
        STATES_PLOT_PATH,
    )
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        APPLIANCES,
        APPLIANCE_SCHEDULES,
        CYCLE_STATUS_COMPLETED,
        CYCLE_STATUS_OPEN,
        CYCLES_OUTPUT_PATH,
        DURATION,
        EVENT_MATCH_TOLERANCE,
        OUTPUTS_DIR,
        STATE_LOG_OUTPUT_PATH,
        STATE_OFF,
        STATE_ON,
        STATES_PLOT_PATH,
    )


@dataclass
class ApplianceCycle:
    """Represents a discrete operational cycle of an individual appliance.

    Attributes
    ----------
    cycle_id : str
        Unique identifier formatted as '<appliance>_<activation_number:03d>'.
    appliance : str
        Appliance category (fridge, tv, washer, microwave, kettle).
    on_second : int
        Simulation second when the appliance energized.
    off_second : Optional[int]
        Simulation second when the appliance de-energized (None if still active).
    on_timestamp : str
        Timestamp when appliance turned ON.
    off_timestamp : Optional[str]
        Timestamp when appliance turned OFF.
    runtime_seconds : Optional[int]
        Total elapsed operating duration (off_second - on_second).
    detected_power : float
        Nominal or detected step magnitude (Watts) at turn-on.
    activation_number : int
        Sequential activation index for this appliance (1-indexed).
    cycle_status : str
        'completed' or 'open'.
    """

    cycle_id: str
    appliance: str
    on_second: int
    off_second: Optional[int]
    on_timestamp: str
    off_timestamp: Optional[str]
    runtime_seconds: Optional[int]
    detected_power: float
    activation_number: int
    cycle_status: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert cycle instance to dictionary."""
        return asdict(self)


class ApplianceStateTracker:
    """State machine maintaining real-time operational status and cycle pairing.

    Tracks state for configured appliances:
    - Initial state for every appliance: OFF.
    - Transitions on 'ON' event to create an active cycle.
    - Transitions on 'OFF' event to close cycle and compute runtime.
    - Suppresses duplicate 'ON' events without overwriting original start times.
    - Flags unmatched 'OFF' events or unknown appliance triggers.
    - Tracks open cycles at end-of-stream.
    """

    def __init__(self, appliances: Optional[List[str]] = None):
        self.monitored_appliances: List[str] = (
            list(appliances) if appliances is not None else list(APPLIANCES)
        )
        self.appliance_states: Dict[str, Dict[str, Any]] = {}
        self.active_cycles: Dict[str, ApplianceCycle] = {}
        self.completed_cycles: List[ApplianceCycle] = []
        self.unmatched_off_events: List[Dict[str, Any]] = []
        self.duplicate_on_events: List[Dict[str, Any]] = []
        self.unknown_appliance_events: List[Dict[str, Any]] = []
        self.processed_event_count: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset all appliance state machines and historical logs."""
        self.appliance_states = {
            app: {
                "appliance": app,
                "status": STATE_OFF,
                "start_second": None,
                "start_timestamp": None,
                "detected_power": 0.0,
                "activation_count": 0,
            }
            for app in self.monitored_appliances
        }
        self.active_cycles.clear()
        self.completed_cycles.clear()
        self.unmatched_off_events.clear()
        self.duplicate_on_events.clear()
        self.unknown_appliance_events.clear()
        self.processed_event_count = 0

    def get_state(self) -> Dict[str, str]:
        """Return snapshot dictionary of current appliance states.

        Example: {'fridge': 'ON', 'tv': 'OFF', 'washer': 'OFF', ...}
        """
        return {app: str(self.appliance_states[app]["status"]) for app in self.monitored_appliances}

    def get_active_appliances(self) -> List[str]:
        """Return list of appliance names currently in 'ON' state."""
        return [
            app
            for app, state in self.appliance_states.items()
            if state["status"] == STATE_ON
        ]

    def get_active_duration(self, appliance: str, current_second: int) -> Optional[int]:
        """Return current active duration in seconds for an active appliance.

        Returns None if the appliance is currently OFF.
        """
        if appliance not in self.appliance_states:
            return None
        st = self.appliance_states[appliance]
        if st["status"] == STATE_ON and st["start_second"] is not None:
            return max(0, int(current_second) - int(st["start_second"]))
        return None

    def process_event(
        self,
        event: Union[Dict[str, Any], pd.Series, Any],
    ) -> Optional[ApplianceCycle]:
        """Process a single incoming classified appliance event sequentially.

        Parameters
        ----------
        event : dict, Series, or StepEvent
            Must contain 'second', 'event_type', 'appliance', and optionally
            'timestamp', 'step_watts', or 'step_magnitude'.

        Returns
        -------
        Optional[ApplianceCycle]
            The completed ApplianceCycle if an OFF transition closed an active
            cycle, otherwise None.
        """
        # Extract event attributes cleanly
        if isinstance(event, dict):
            sec = int(event["second"])
            ev_type = str(event["event_type"]).upper()
            app = str(event["appliance"]).lower()
            ts = str(event.get("timestamp", f"t={sec}s"))
            pwr = float(event.get("step_magnitude", abs(event.get("step_watts", 0.0))))
        elif isinstance(event, pd.Series):
            sec = int(event["second"])
            ev_type = str(event["event_type"]).upper()
            app = str(event["appliance"]).lower()
            ts = str(event.get("timestamp", f"t={sec}s"))
            pwr = float(event.get("step_magnitude", abs(event.get("step_watts", 0.0))))
        else:
            sec = int(getattr(event, "second"))
            ev_type = str(getattr(event, "event_type")).upper()
            app = str(getattr(event, "appliance", "unknown")).lower()
            ts = str(getattr(event, "timestamp", f"t={sec}s"))
            pwr = float(getattr(event, "step_magnitude", abs(getattr(event, "step_watts", 0.0))))

        self.processed_event_count += 1

        # CASE C: Unknown appliance handling
        if app not in self.monitored_appliances or app == "unknown":
            self.unknown_appliance_events.append({
                "second": sec,
                "timestamp": ts,
                "event_type": ev_type,
                "appliance": app,
                "power": pwr,
            })
            return None

        state = self.appliance_states[app]

        if ev_type == STATE_ON:
            # CASE B: Duplicate/re-triggered ON event
            if state["status"] == STATE_ON:
                self.duplicate_on_events.append({
                    "second": sec,
                    "timestamp": ts,
                    "appliance": app,
                    "original_start_second": state["start_second"],
                    "detected_power": pwr,
                })
                return None

            # Normal ON Transition: Appliance transitions OFF -> ON
            state["status"] = STATE_ON
            state["start_second"] = sec
            state["start_timestamp"] = ts
            state["detected_power"] = pwr
            state["activation_count"] += 1
            act_num = state["activation_count"]

            cycle = ApplianceCycle(
                cycle_id=f"{app}_{act_num:03d}",
                appliance=app,
                on_second=sec,
                off_second=None,
                on_timestamp=ts,
                off_timestamp=None,
                runtime_seconds=None,
                detected_power=pwr,
                activation_number=act_num,
                cycle_status=CYCLE_STATUS_OPEN,
            )
            self.active_cycles[app] = cycle
            return None

        elif ev_type == STATE_OFF:
            # CASE A: Unmatched OFF event (appliance already OFF)
            if state["status"] == STATE_OFF or app not in self.active_cycles:
                self.unmatched_off_events.append({
                    "second": sec,
                    "timestamp": ts,
                    "appliance": app,
                    "detected_power": pwr,
                })
                return None

            # Normal OFF Transition: Closes the active cycle
            active_cycle = self.active_cycles.pop(app)
            runtime = max(0, sec - active_cycle.on_second)

            active_cycle.off_second = sec
            active_cycle.off_timestamp = ts
            active_cycle.runtime_seconds = runtime
            active_cycle.cycle_status = CYCLE_STATUS_COMPLETED

            state["status"] = STATE_OFF
            state["start_second"] = None
            state["start_timestamp"] = None
            state["detected_power"] = 0.0

            self.completed_cycles.append(active_cycle)
            return active_cycle

        return None

    def process_events(
        self,
        events: Union[List[Any], pd.DataFrame],
    ) -> List[ApplianceCycle]:
        """Process a collection of events in strict chronological order.

        Parameters
        ----------
        events : list or pd.DataFrame
            Event list or DataFrame with Phase 4 schema.

        Returns
        -------
        List[ApplianceCycle]
            All completed cycles generated during the run.
        """
        if isinstance(events, pd.DataFrame):
            df_sorted = events.sort_values(by="second").reset_index(drop=True)
            for _, row in df_sorted.iterrows():
                self.process_event(row)
        else:
            events_sorted = sorted(events, key=lambda e: (
                e["second"] if isinstance(e, dict)
                else getattr(e, "second")
            ))
            for ev in events_sorted:
                self.process_event(ev)

        return self.completed_cycles

    def get_all_cycles(self) -> List[ApplianceCycle]:
        """Return all cycles including both completed and currently open cycles."""
        all_c = list(self.completed_cycles)
        for _, open_c in self.active_cycles.items():
            all_c.append(open_c)
        all_c.sort(key=lambda c: (c.on_second, c.appliance))
        return all_c

    def cycles_to_dataframe(
        self,
        cycles: Optional[List[ApplianceCycle]] = None,
    ) -> pd.DataFrame:
        """Convert cycle records to a formatted Pandas DataFrame.

        Required columns:
        ['cycle_id', 'appliance', 'on_second', 'off_second', 'on_timestamp',
         'off_timestamp', 'runtime_seconds', 'detected_power',
         'activation_number', 'cycle_status']
        """
        cycle_list = cycles if cycles is not None else self.get_all_cycles()
        if not cycle_list:
            cols = [
                "cycle_id", "appliance", "on_second", "off_second",
                "on_timestamp", "off_timestamp", "runtime_seconds",
                "detected_power", "activation_number", "cycle_status"
            ]
            return pd.DataFrame(columns=cols)

        records = [c.to_dict() for c in cycle_list]
        df = pd.DataFrame(records)
        cols = [
            "cycle_id", "appliance", "on_second", "off_second",
            "on_timestamp", "off_timestamp", "runtime_seconds",
            "detected_power", "activation_number", "cycle_status"
        ]
        return df[cols].sort_values(by="on_second").reset_index(drop=True)

    def save_cycles(self, filepath: Optional[Union[str, Path]] = None) -> Path:
        """Save cycle records to CSV."""
        out = Path(filepath) if filepath else CYCLES_OUTPUT_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.cycles_to_dataframe()
        df.to_csv(out, index=False)
        return out.resolve()

    def generate_state_log(
        self,
        duration: int = DURATION,
        timestamps: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Construct continuous second-by-second operational state log for all appliances.

        Columns:
        ['second', 'timestamp', 'fridge_state', 'tv_state', 'washer_state',
         'microwave_state', 'kettle_state']
        """
        all_cycles = self.get_all_cycles()

        # Build active second intervals per appliance
        app_active_intervals: Dict[str, List[Tuple[int, int]]] = {
            app: [] for app in self.monitored_appliances
        }

        for c in all_cycles:
            end_sec = c.off_second if c.off_second is not None else duration
            app_active_intervals[c.appliance].append((c.on_second, end_sec))

        records = []
        for s in range(duration):
            ts = timestamps[s] if timestamps is not None and s < len(timestamps) else f"t={s}s"
            row: Dict[str, Any] = {"second": s, "timestamp": ts}
            for app in self.monitored_appliances:
                is_on = any(st <= s < et for st, et in app_active_intervals[app])
                row[f"{app}_state"] = STATE_ON if is_on else STATE_OFF
            records.append(row)

        df = pd.DataFrame(records)
        return df

    def save_state_log(
        self,
        filepath: Optional[Union[str, Path]] = None,
        duration: int = DURATION,
        timestamps: Optional[List[str]] = None,
    ) -> Path:
        """Save second-by-second appliance state log to CSV."""
        out = Path(filepath) if filepath else STATE_LOG_OUTPUT_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.generate_state_log(duration=duration, timestamps=timestamps)
        df.to_csv(out, index=False)
        return out.resolve()

    def plot_appliance_states(
        self,
        output_path: Optional[Union[str, Path]] = None,
        duration: int = DURATION,
    ) -> Path:
        """Visualize appliance operational timelines across the monitoring session."""
        out = Path(output_path) if output_path else STATES_PLOT_PATH
        out.parent.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(14, 5.5), dpi=150)

        colors = {
            "fridge": "#10b981",
            "tv": "#8b5cf6",
            "washer": "#f59e0b",
            "microwave": "#ec4899",
            "kettle": "#ef4444",
        }

        appliances = list(self.monitored_appliances)
        y_pos = {app: idx for idx, app in enumerate(appliances)}

        all_cycles = self.get_all_cycles()

        for c in all_cycles:
            app = c.appliance
            start = c.on_second
            end = c.off_second if c.off_second is not None else duration
            runtime = end - start
            y = y_pos[app]

            ax.broken_barh(
                [(start, runtime)],
                (y - 0.3, 0.6),
                facecolors=colors.get(app, "#3b82f6"),
                edgecolor="#0f172a",
                linewidth=1.2,
                alpha=0.9,
            )

            # Label runtime on the bar
            mid = start + runtime / 2.0
            label_text = f"{c.cycle_id}\n({runtime}s)"
            ax.text(
                mid,
                y,
                label_text,
                color="white",
                fontsize=7.5,
                fontweight="bold",
                ha="center",
                va="center",
            )

        ax.set_yticks(list(y_pos.values()))
        ax.set_yticklabels([a.upper() for a in appliances], fontweight="semibold")
        ax.set_xlabel("Time (seconds)", fontsize=10)
        ax.set_title("NILM Phase 5: Appliance Operational Cycles & State Tracking", fontsize=11, fontweight="bold")
        ax.set_xlim(0, duration)
        ax.grid(True, linestyle=":", alpha=0.5, axis="x")

        fig.tight_layout()
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        return out.resolve()


def evaluate_cycles(
    detected_cycles: List[ApplianceCycle],
    schedules: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    tolerance: int = EVENT_MATCH_TOLERANCE,
) -> Dict[str, Any]:
    """Evaluate detected appliance cycles against simulator ground truth schedules.

    Matches detected cycles to known interval ground truth where:
    - Appliance category matches.
    - |detected.on_second - true.on_second| <= tolerance
    - |detected.off_second - true.off_second| <= tolerance
    """
    sched_dict = schedules if schedules is not None else APPLIANCE_SCHEDULES

    # Build reference true cycles
    true_cycles: List[Dict[str, Any]] = []
    for app, intervals in sched_dict.items():
        for act_idx, (st, et) in enumerate(intervals, 1):
            true_cycles.append({
                "appliance": app,
                "on_second": st,
                "off_second": et,
                "runtime_seconds": et - st,
                "activation_number": act_idx,
            })

    true_cycles.sort(key=lambda c: (c["on_second"], c["appliance"]))

    matched_pairs: List[Dict[str, Any]] = []
    matched_true_indices = set()
    matched_det_indices = set()

    # Candidate pairs (timing_error, det_idx, true_idx)
    candidates = []
    for d_idx, d_c in enumerate(detected_cycles):
        if d_c.off_second is None:
            continue  # Open cycles do not match finished intervals
        for t_idx, t_c in enumerate(true_cycles):
            if d_c.appliance == t_c["appliance"]:
                dt_on = abs(d_c.on_second - t_c["on_second"])
                dt_off = abs(d_c.off_second - t_c["off_second"])
                if dt_on <= tolerance and dt_off <= tolerance:
                    candidates.append((dt_on + dt_off, d_idx, t_idx, dt_on, dt_off))

    candidates.sort(key=lambda x: x[0])

    for total_err, d_idx, t_idx, dt_on, dt_off in candidates:
        if d_idx not in matched_det_indices and t_idx not in matched_true_indices:
            matched_det_indices.add(d_idx)
            matched_true_indices.add(t_idx)
            d_c = detected_cycles[d_idx]
            t_c = true_cycles[t_idx]
            runtime_err = abs(int(d_c.runtime_seconds or 0) - int(t_c["runtime_seconds"]))
            matched_pairs.append({
                "cycle_id": d_c.cycle_id,
                "appliance": d_c.appliance,
                "detected_on": d_c.on_second,
                "true_on": t_c["on_second"],
                "detected_off": d_c.off_second,
                "true_off": t_c["off_second"],
                "detected_runtime": d_c.runtime_seconds,
                "true_runtime": t_c["runtime_seconds"],
                "runtime_error_seconds": runtime_err,
                "on_error_seconds": d_c.on_second - t_c["on_second"],
                "off_error_seconds": (d_c.off_second or 0) - t_c["off_second"],
            })

    runtime_errors = [m["runtime_error_seconds"] for m in matched_pairs]
    mean_runtime_err = float(np.mean(runtime_errors)) if runtime_errors else 0.0
    max_runtime_err = float(np.max(runtime_errors)) if runtime_errors else 0.0

    return {
        "number_of_true_cycles": len(true_cycles),
        "number_of_detected_cycles": len(detected_cycles),
        "matched_cycles": len(matched_pairs),
        "missed_cycles": len(true_cycles) - len(matched_pairs),
        "unmatched_detected_cycles": len(detected_cycles) - len(matched_pairs),
        "mean_runtime_error_seconds": mean_runtime_err,
        "max_runtime_error_seconds": max_runtime_err,
        "matched_details": matched_pairs,
    }
