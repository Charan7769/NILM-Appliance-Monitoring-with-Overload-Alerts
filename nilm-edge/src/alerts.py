"""Edge Alert Engine for NILM Edge Computing.

Phase 7 — Alert Engine:
- Overload Alert: Monitors aggregate smart-meter power with hysteresis (3000 W trip, 2800 W reset).
- Kettle Left-On Alert: Tracks kettle continuous runtime (> 240 seconds safety threshold).
- Non-duplication / Debouncing: Exactly one ACTIVE alert per event window; one CLEARED alert on reset.
- Dual execution: Streaming single-tick edge API & Batch historical DataFrame processor.
- Pure edge inference: Zero reliance on ground-truth appliance labels during runtime decision-making.
"""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ALERT_SEVERITY_CRITICAL,
    ALERT_SEVERITY_WARNING,
    ALERT_STATUS_ACTIVE,
    ALERT_STATUS_CLEARED,
    ALERT_TYPE_KETTLE_LEFT_ON,
    ALERT_TYPE_OVERLOAD,
    ALERTS_OUTPUT_PATH,
    ALERTS_PLOT_PATH,
    APPLIANCE_SCHEDULES,
    KETTLE_APPLIANCE,
    KETTLE_LEFT_ON_THRESHOLD_SECONDS,
    OVERLOAD_PLOT_PATH,
    OVERLOAD_RESET_THRESHOLD_W,
    OVERLOAD_THRESHOLD_W,
    STATE_OFF,
    STATE_ON,
)


@dataclass
class AlertEvent:
    """Strongly-typed data container representing an alert transition event."""

    alert_id: str
    alert_type: str
    timestamp: str
    second: int
    appliance: str
    measured_value: float
    threshold: float
    severity: str
    message: str
    status: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert alert event to a dictionary."""
        return asdict(self)


class AlertEngine:
    """Edge-side alert engine with hysteresis overload detection and kettle left-on tracking."""

    def __init__(
        self,
        overload_threshold_w: float = OVERLOAD_THRESHOLD_W,
        overload_reset_threshold_w: float = OVERLOAD_RESET_THRESHOLD_W,
        kettle_threshold_seconds: int = KETTLE_LEFT_ON_THRESHOLD_SECONDS,
        kettle_appliance: str = KETTLE_APPLIANCE,
    ) -> None:
        """Initialize AlertEngine with configurable thresholds."""
        if overload_reset_threshold_w >= overload_threshold_w:
            raise ValueError(
                f"Reset threshold ({overload_reset_threshold_w}) must be strictly less than "
                f"trigger threshold ({overload_threshold_w}) for hysteresis."
            )
        if kettle_threshold_seconds <= 0:
            raise ValueError("Kettle threshold seconds must be positive.")

        self.overload_threshold_w: float = float(overload_threshold_w)
        self.overload_reset_threshold_w: float = float(overload_reset_threshold_w)
        self.kettle_threshold_seconds: int = int(kettle_threshold_seconds)
        self.kettle_appliance: str = str(kettle_appliance).lower()

        self._alert_counter: int = 0
        self.alerts: List[AlertEvent] = []

        # Internal state machine tracking
        self._overload_state: str = "NORMAL"  # "NORMAL" or "ACTIVE"
        self._overload_start_second: Optional[int] = None

        self._kettle_state: str = "OFF"  # "OFF", "ON_TRACKING", or "ACTIVE"
        self._kettle_on_second: Optional[int] = None
        self._kettle_activation_count: int = 0

    def reset(self) -> None:
        """Reset internal engine state and clear alert logs."""
        self._alert_counter = 0
        self.alerts.clear()
        self._overload_state = "NORMAL"
        self._overload_start_second = None
        self._kettle_state = "OFF"
        self._kettle_on_second = None
        self._kettle_activation_count = 0

    def get_overload_state(self) -> str:
        """Return the current overload operational state ('NORMAL' or 'ACTIVE')."""
        return self._overload_state

    def get_kettle_state(self) -> str:
        """Return the current kettle operational state ('OFF', 'ON_TRACKING', or 'ACTIVE')."""
        return self._kettle_state

    def get_alerts(self) -> List[AlertEvent]:
        """Return a copy of all emitted alert events."""
        return list(self.alerts)

    def get_active_alerts(self) -> List[AlertEvent]:
        """Return currently active alerts that have not been cleared."""
        # Find active alerts by checking current states
        active: List[AlertEvent] = []
        if self._overload_state == "ACTIVE":
            for a in reversed(self.alerts):
                if a.alert_type == ALERT_TYPE_OVERLOAD and a.status == ALERT_STATUS_ACTIVE:
                    active.append(a)
                    break
        if self._kettle_state == "ACTIVE":
            for a in reversed(self.alerts):
                if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON and a.status == ALERT_STATUS_ACTIVE:
                    active.append(a)
                    break
        return active

    def _next_alert_id(self) -> str:
        """Generate a sequential alert ID."""
        self._alert_counter += 1
        return f"alert_{self._alert_counter:03d}"

    def process_power_sample(
        self,
        second: int,
        timestamp: str,
        aggregate_power: float,
    ) -> List[AlertEvent]:
        """Streaming API: Process a single power reading for overload monitoring with hysteresis.

        Hysteresis Logic:
        - If NORMAL: Trigger ACTIVE alert when aggregate_power > overload_threshold_w (3000 W).
        - If ACTIVE: Maintain ACTIVE status while aggregate_power > overload_reset_threshold_w (2800 W).
        - If ACTIVE: Clear to NORMAL when aggregate_power < overload_reset_threshold_w (2800 W).
        - No duplicate alerts are emitted during continuous overload.
        """
        try:
            power_val = float(aggregate_power)
        except (ValueError, TypeError):
            return []

        new_alerts: List[AlertEvent] = []

        if self._overload_state == "NORMAL":
            if power_val > self.overload_threshold_w:
                self._overload_state = "ACTIVE"
                self._overload_start_second = second
                event = AlertEvent(
                    alert_id=self._next_alert_id(),
                    alert_type=ALERT_TYPE_OVERLOAD,
                    timestamp=str(timestamp),
                    second=int(second),
                    appliance="aggregate",
                    measured_value=round(power_val, 2),
                    threshold=self.overload_threshold_w,
                    severity=ALERT_SEVERITY_CRITICAL,
                    message=(
                        f"Overload detected! Aggregate power ({power_val:.1f} W) "
                        f"exceeds safety threshold ({self.overload_threshold_w:.1f} W)."
                    ),
                    status=ALERT_STATUS_ACTIVE,
                )
                self.alerts.append(event)
                new_alerts.append(event)

        elif self._overload_state == "ACTIVE":
            if power_val < self.overload_reset_threshold_w:
                self._overload_state = "NORMAL"
                duration = second - (self._overload_start_second or second)
                event = AlertEvent(
                    alert_id=self._next_alert_id(),
                    alert_type=ALERT_TYPE_OVERLOAD,
                    timestamp=str(timestamp),
                    second=int(second),
                    appliance="aggregate",
                    measured_value=round(power_val, 2),
                    threshold=self.overload_reset_threshold_w,
                    severity=ALERT_SEVERITY_WARNING,
                    message=(
                        f"Overload cleared. Aggregate power ({power_val:.1f} W) "
                        f"dropped below reset threshold ({self.overload_reset_threshold_w:.1f} W) "
                        f"after {duration} s."
                    ),
                    status=ALERT_STATUS_CLEARED,
                )
                self.alerts.append(event)
                new_alerts.append(event)
                self._overload_start_second = None
            # If power_val >= overload_reset_threshold_w, remain ACTIVE without duplicate alert

        return new_alerts

    def process_appliance_state(
        self,
        second: int,
        timestamp: str,
        appliance_states: Union[Dict[str, str], str],
    ) -> List[AlertEvent]:
        """Streaming API: Process appliance operational states for kettle left-on monitoring.

        Left-On Logic:
        - When kettle turns ON: records start time.
        - While ON: tracks continuous runtime = current_second - kettle_on_second.
        - Strict boundary: triggers KETTLE_LEFT_ON ACTIVE when runtime > 240 seconds (at 241s).
        - Exactly one alert per activation; no duplicates while remaining ON.
        - When kettle turns OFF: resets tracking; if in ACTIVE alert, emits CLEARED alert.
        """
        # Extract kettle status safely from dict or direct string
        kettle_status: Optional[str] = None
        if isinstance(appliance_states, dict):
            # Check for "kettle", "kettle_state", or case variants
            for k, v in appliance_states.items():
                if k.lower() in ("kettle", "kettle_state"):
                    kettle_status = str(v).strip().upper()
                    break
        elif isinstance(appliance_states, str):
            kettle_status = appliance_states.strip().upper()

        if kettle_status is None:
            return []

        new_alerts: List[AlertEvent] = []

        if kettle_status == STATE_ON:
            if self._kettle_state == "OFF" or self._kettle_on_second is None:
                self._kettle_state = "ON_TRACKING"
                self._kettle_on_second = int(second)
                self._kettle_activation_count += 1

            elif self._kettle_state == "ON_TRACKING":
                runtime = int(second) - self._kettle_on_second
                # Strict > threshold boundary check (e.g. 240s -> no alert, 241s -> alert)
                if runtime > self.kettle_threshold_seconds:
                    self._kettle_state = "ACTIVE"
                    event = AlertEvent(
                        alert_id=self._next_alert_id(),
                        alert_type=ALERT_TYPE_KETTLE_LEFT_ON,
                        timestamp=str(timestamp),
                        second=int(second),
                        appliance=self.kettle_appliance,
                        measured_value=float(runtime),
                        threshold=float(self.kettle_threshold_seconds),
                        severity=ALERT_SEVERITY_WARNING,
                        message=(
                            f"Kettle left-on alert! Continuous runtime of {runtime} s "
                            f"exceeds {self.kettle_threshold_seconds} s threshold."
                        ),
                        status=ALERT_STATUS_ACTIVE,
                    )
                    self.alerts.append(event)
                    new_alerts.append(event)

            elif self._kettle_state == "ACTIVE":
                # Alert already emitted for this activation, do not duplicate
                pass

        elif kettle_status == STATE_OFF:
            if self._kettle_state == "ACTIVE":
                total_duration = int(second) - (self._kettle_on_second or second)
                event = AlertEvent(
                    alert_id=self._next_alert_id(),
                    alert_type=ALERT_TYPE_KETTLE_LEFT_ON,
                    timestamp=str(timestamp),
                    second=int(second),
                    appliance=self.kettle_appliance,
                    measured_value=float(total_duration),
                    threshold=float(self.kettle_threshold_seconds),
                    severity=ALERT_SEVERITY_WARNING,
                    message=(
                        f"Kettle left-on alert cleared. Kettle turned OFF after "
                        f"{total_duration} s operating duration."
                    ),
                    status=ALERT_STATUS_CLEARED,
                )
                self.alerts.append(event)
                new_alerts.append(event)

            self._kettle_state = "OFF"
            self._kettle_on_second = None

        return new_alerts

    def process_tick(
        self,
        second: int,
        timestamp: str,
        aggregate_power: float,
        appliance_states: Optional[Union[Dict[str, str], str]] = None,
    ) -> List[AlertEvent]:
        """Streaming API: Process a combined single-second tick of power and appliance states."""
        alerts: List[AlertEvent] = []
        alerts.extend(self.process_power_sample(second, timestamp, aggregate_power))
        if appliance_states is not None:
            alerts.extend(self.process_appliance_state(second, timestamp, appliance_states))
        return alerts

    def process_sample(
        self,
        second: int,
        timestamp: str,
        aggregate_power: float,
        appliance_states: Optional[Union[Dict[str, str], str]] = None,
    ) -> List[AlertEvent]:
        """Alias for process_tick to satisfy unified streaming call conventions."""
        return self.process_tick(second, timestamp, aggregate_power, appliance_states)

    def process_batch(
        self,
        power_df: pd.DataFrame,
        state_log_df: Optional[pd.DataFrame] = None,
    ) -> List[AlertEvent]:
        """Batch API: Ingest full session dataframes chronologically to produce all alert events.

        Parameters
        ----------
        power_df : pd.DataFrame
            Contains 'second', 'timestamp', and 'aggregate_power'.
        state_log_df : Optional[pd.DataFrame]
            Contains 'second', 'timestamp', and 'kettle_state' (or 'kettle').
        """
        self.reset()

        if "second" not in power_df.columns or "aggregate_power" not in power_df.columns:
            raise ValueError("power_df must contain 'second' and 'aggregate_power' columns.")

        # Sort power dataframe by second
        p_df = power_df.sort_values("second").reset_index(drop=True)

        # Merge state log if available
        if state_log_df is not None and not state_log_df.empty:
            s_df = state_log_df.sort_values("second").reset_index(drop=True)
            kettle_col = "kettle_state" if "kettle_state" in s_df.columns else "kettle"
            merged = pd.merge(
                p_df[["second", "timestamp", "aggregate_power"]],
                s_df[["second", kettle_col]],
                on="second",
                how="left",
            )
            has_states = True
        else:
            merged = p_df
            has_states = False
            kettle_col = None

        for _, row in merged.iterrows():
            sec = int(row["second"])
            ts = str(row["timestamp"])
            power_val = float(row["aggregate_power"])
            state_val = str(row[kettle_col]) if has_states and pd.notna(row[kettle_col]) else None

            self.process_tick(
                second=sec,
                timestamp=ts,
                aggregate_power=power_val,
                appliance_states={"kettle": state_val} if state_val else None,
            )

        return list(self.alerts)


def save_alerts_csv(alerts: List[AlertEvent], output_path: Union[str, Path] = ALERTS_OUTPUT_PATH) -> pd.DataFrame:
    """Save alert events list to a standardized CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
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

    if not alerts:
        df = pd.DataFrame(columns=columns)
    else:
        df = pd.DataFrame([a.to_dict() for a in alerts])
        df = df[columns]

    df.to_csv(path, index=False)
    return df


def evaluate_overload_alerts(
    alerts: List[AlertEvent],
    power_df: pd.DataFrame,
    threshold: float = OVERLOAD_THRESHOLD_W,
) -> Dict[str, Any]:
    """Evaluate overload alert accuracy against actual continuous aggregate power periods > 3000 W."""
    # Find contiguous ground-truth intervals in aggregate_power > threshold
    p_df = power_df.sort_values("second").reset_index(drop=True)
    overload_mask = p_df["aggregate_power"] > threshold

    true_intervals: List[Tuple[int, int]] = []
    in_interval = False
    start_sec = 0

    for sec, is_ov in zip(p_df["second"], overload_mask):
        if is_ov and not in_interval:
            in_interval = True
            start_sec = int(sec)
        elif not is_ov and in_interval:
            in_interval = False
            true_intervals.append((start_sec, int(sec) - 1))
    if in_interval:
        true_intervals.append((start_sec, int(p_df["second"].iloc[-1])))

    # Detected overload intervals from ACTIVE and CLEARED alert pairs
    detected_intervals: List[Tuple[int, int]] = []
    active_sec: Optional[int] = None

    for a in alerts:
        if a.alert_type == ALERT_TYPE_OVERLOAD:
            if a.status == ALERT_STATUS_ACTIVE:
                active_sec = a.second
            elif a.status == ALERT_STATUS_CLEARED and active_sec is not None:
                detected_intervals.append((active_sec, a.second))
                active_sec = None
    if active_sec is not None:
        detected_intervals.append((active_sec, int(p_df["second"].iloc[-1])))

    # Interval matching with 5-second tolerance
    matched_true = 0
    matched_detected = 0

    for t_start, t_end in true_intervals:
        for d_start, d_end in detected_intervals:
            if abs(t_start - d_start) <= 5:
                matched_true += 1
                matched_detected += 1
                break

    tp = matched_detected
    fp = max(0, len(detected_intervals) - matched_detected)
    fn = max(0, len(true_intervals) - matched_true)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(true_intervals) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(true_intervals) == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "true_intervals": true_intervals,
        "true_interval_count": len(true_intervals),
        "detected_intervals": detected_intervals,
        "detected_interval_count": len(detected_intervals),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_kettle_alerts(
    alerts: List[AlertEvent],
    true_schedules: Optional[List[Tuple[int, int]]] = None,
    threshold_seconds: int = KETTLE_LEFT_ON_THRESHOLD_SECONDS,
) -> Dict[str, Any]:
    """Evaluate kettle left-on alert accuracy against known simulation schedules."""
    if true_schedules is None:
        true_schedules = APPLIANCE_SCHEDULES.get("kettle", [])

    # Identify qualifying activations (duration > threshold_seconds)
    qualifying_activations: List[Dict[str, Any]] = []
    for on_sec, off_sec in true_schedules:
        duration = off_sec - on_sec
        if duration > threshold_seconds:
            qualifying_activations.append({
                "on_second": on_sec,
                "off_second": off_sec,
                "duration": duration,
                "threshold_crossing_second": on_sec + threshold_seconds,
            })

    # Extract detected kettle ACTIVE alerts
    detected_kettle_alerts = [
        a for a in alerts
        if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON and a.status == ALERT_STATUS_ACTIVE
    ]

    matched_alerts: List[Dict[str, Any]] = []
    delays: List[float] = []

    for qual in qualifying_activations:
        t_cross = qual["threshold_crossing_second"]
        matched = False
        for a in detected_kettle_alerts:
            # Alert should fire shortly after threshold crossing (e.g. within 10s tolerance)
            if qual["on_second"] <= a.second <= qual["off_second"] + 5:
                delay = a.second - t_cross
                delays.append(delay)
                matched_alerts.append({
                    "qualifying_cycle": qual,
                    "alert": a,
                    "delay_seconds": delay,
                })
                matched = True
                break

    tp = len(matched_alerts)
    fp = max(0, len(detected_kettle_alerts) - tp)
    fn = max(0, len(qualifying_activations) - tp)

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(qualifying_activations) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(qualifying_activations) == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_delay = float(np.mean(delays)) if delays else 0.0

    return {
        "true_qualifying_count": len(qualifying_activations),
        "qualifying_activations": qualifying_activations,
        "detected_alert_count": len(detected_kettle_alerts),
        "detected_alerts": detected_kettle_alerts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "delays": delays,
        "mean_delay_seconds": mean_delay,
    }


def plot_alerts_timeline(
    alerts: List[AlertEvent],
    max_second: int = 3600,
    output_path: Union[str, Path] = ALERTS_PLOT_PATH,
) -> None:
    """Generate professional timeline visualization showing alert occurrences and operational active windows."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    fig.patch.set_facecolor("#0b0f19")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#475569")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Lane 1: Overload Alert State
    ax1.set_title("NILM Edge Alert Engine — Overload Status Timeline (Hysteresis 3000 W / 2800 W)", color="#f8fafc", fontsize=12, pad=10, weight="bold")
    ax1.set_ylim(-0.2, 1.4)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(["Normal", "OVERLOAD"], color="#94a3b8", fontsize=10, weight="bold")

    # Plot Overload intervals
    ov_active_sec: Optional[int] = None
    for a in alerts:
        if a.alert_type == ALERT_TYPE_OVERLOAD:
            if a.status == ALERT_STATUS_ACTIVE:
                ov_active_sec = a.second
                ax1.scatter(a.second, 1.0, color="#ef4444", s=100, zorder=5, edgecolors="#ffffff", linewidth=1.5, label="Overload Trigger (>3000W)")
                ax1.annotate(
                    f"TRIP @ {a.second}s\n({a.measured_value:.0f} W)",
                    (a.second, 1.0),
                    textcoords="offset points",
                    xytext=(-25, 14),
                    color="#ef4444",
                    fontsize=8.5,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1),
                )
            elif a.status == ALERT_STATUS_CLEARED and ov_active_sec is not None:
                ax1.scatter(a.second, 0.0, color="#10b981", s=100, zorder=5, edgecolors="#ffffff", linewidth=1.5, label="Overload Reset (<2800W)")
                ax1.fill_between([ov_active_sec, a.second], 0, 1, color="#ef4444", alpha=0.35, label="Overload Active Window")
                ax1.annotate(
                    f"CLEARED @ {a.second}s\n({a.measured_value:.0f} W)",
                    (a.second, 0.0),
                    textcoords="offset points",
                    xytext=(10, 14),
                    color="#10b981",
                    fontsize=8.5,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#10b981", lw=1),
                )
                ov_active_sec = None

    # Lane 2: Kettle Left-On State
    ax2.set_title("NILM Edge Alert Engine — Kettle Left-On Alert Timeline (> 240 s Continuous Runtime)", color="#f8fafc", fontsize=12, pad=10, weight="bold")
    ax2.set_ylim(-0.2, 1.4)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Normal / Off", "LEFT-ON ALERT"], color="#94a3b8", fontsize=10, weight="bold")
    ax2.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=11, labelpad=8)
    ax2.set_xlim(0, max_second)

    # Plot Kettle Left-On intervals
    kt_active_sec: Optional[int] = None
    for a in alerts:
        if a.alert_type == ALERT_TYPE_KETTLE_LEFT_ON:
            if a.status == ALERT_STATUS_ACTIVE:
                kt_active_sec = a.second
                ax2.scatter(a.second, 1.0, color="#f59e0b", s=110, zorder=5, edgecolors="#ffffff", linewidth=1.5, label="Left-On Trigger (>240s)")
                ax2.annotate(
                    f"LEFT-ON @ {a.second}s\n(Runtime: {a.measured_value:.0f}s)",
                    (a.second, 1.0),
                    textcoords="offset points",
                    xytext=(-35, 14),
                    color="#f59e0b",
                    fontsize=8.5,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1),
                )
            elif a.status == ALERT_STATUS_CLEARED and kt_active_sec is not None:
                ax2.scatter(a.second, 0.0, color="#10b981", s=100, zorder=5, edgecolors="#ffffff", linewidth=1.5, label="Left-On Cleared (Kettle OFF)")
                ax2.fill_between([kt_active_sec, a.second], 0, 1, color="#f59e0b", alpha=0.35, label="Left-On Active Window")
                ax2.annotate(
                    f"CLEARED @ {a.second}s\n(Total: {a.measured_value:.0f}s)",
                    (a.second, 0.0),
                    textcoords="offset points",
                    xytext=(10, 14),
                    color="#10b981",
                    fontsize=8.5,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#10b981", lw=1),
                )
                kt_active_sec = None

    # Handle duplicates in legend
    for ax in (ax1, ax2):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            ax.legend(by_label.values(), by_label.keys(), loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_overload_power(
    power_df: pd.DataFrame,
    alerts: List[AlertEvent],
    output_path: Union[str, Path] = OVERLOAD_PLOT_PATH,
) -> None:
    """Generate detailed electrical power chart showing aggregate power vs overload and reset thresholds."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor("#0b0f19")
    ax.set_facecolor("#111827")
    ax.grid(True, linestyle="--", alpha=0.25, color="#475569")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    # Plot aggregate power line
    p_df = power_df.sort_values("second").reset_index(drop=True)
    ax.plot(p_df["second"], p_df["aggregate_power"], color="#38bdf8", linewidth=1.3, alpha=0.9, label="Aggregate Power (W)")

    # Plot threshold lines
    ax.axhline(OVERLOAD_THRESHOLD_W, color="#ef4444", linestyle="--", linewidth=1.8, label=f"Overload Limit ({OVERLOAD_THRESHOLD_W:.0f} W)")
    ax.axhline(OVERLOAD_RESET_THRESHOLD_W, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"Reset Threshold ({OVERLOAD_RESET_THRESHOLD_W:.0f} W)")

    # Highlight hysteresis zone
    ax.axhspan(OVERLOAD_RESET_THRESHOLD_W, OVERLOAD_THRESHOLD_W, color="#f59e0b", alpha=0.10, label="Hysteresis Band (2800W - 3000W)")

    # Mark overload alerts
    for a in alerts:
        if a.alert_type == ALERT_TYPE_OVERLOAD:
            if a.status == ALERT_STATUS_ACTIVE:
                ax.scatter(a.second, a.measured_value, color="#ef4444", s=110, zorder=6, edgecolors="#ffffff", linewidth=1.5)
                ax.annotate(
                    f"Overload Trigger\n{a.measured_value:.1f} W @ {a.second}s",
                    (a.second, a.measured_value),
                    textcoords="offset points",
                    xytext=(-35, 18),
                    color="#ef4444",
                    fontsize=9,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#ef4444", lw=1.2),
                )
            elif a.status == ALERT_STATUS_CLEARED:
                ax.scatter(a.second, a.measured_value, color="#10b981", s=110, zorder=6, edgecolors="#ffffff", linewidth=1.5)
                ax.annotate(
                    f"Overload Reset\n{a.measured_value:.1f} W @ {a.second}s",
                    (a.second, a.measured_value),
                    textcoords="offset points",
                    xytext=(15, 18),
                    color="#10b981",
                    fontsize=9,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.2),
                )

    ax.set_title("NILM Edge Smart-Meter Aggregate Power & Overload Protection Profile", color="#f8fafc", fontsize=12, pad=12, weight="bold")
    ax.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=11, labelpad=8)
    ax.set_ylabel("Active Power (Watts)", color="#94a3b8", fontsize=11, labelpad=8)
    ax.set_xlim(0, int(p_df["second"].max()))
    ax.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
