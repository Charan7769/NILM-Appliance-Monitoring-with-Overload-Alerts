"""Appliance Energy & Runtime Accounting for NILM Edge Computing.

Phase 6 — Appliance Energy & Runtime Accounting:
- Computes electrical energy consumption per appliance cycle:
    Energy (Wh) = Power (W) × Runtime (seconds) / 3600
    Energy (kWh) = Energy (Wh) / 1000
- Aggregates energy consumption at the appliance and household levels.
- Rejects or safely handles invalid inputs (negative runtime, zero/negative power).
- Quarantines open cycles without estimating energy or inventing off times.
- Evaluates estimated energy accuracy against ground-truth schedules.
- Verifies adherence to the case study target (< 5% error margin).
- Exports cycle energy logs, appliance summary tables, and comparison charts.
- Supports both batch processing and incremental streaming updates.
"""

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
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        CYCLE_STATUS_COMPLETED,
        CYCLE_STATUS_OPEN,
        ENERGY_COMPARISON_PLOT_PATH,
        ENERGY_CYCLES_OUTPUT_PATH,
        ENERGY_PLOT_PATH,
        ENERGY_SUMMARY_OUTPUT_PATH,
        ENERGY_TARGET_ERROR_PERCENT,
        OUTPUTS_DIR,
    )
    from src.tracker import ApplianceCycle
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        APPLIANCES,
        APPLIANCE_POWER,
        APPLIANCE_SCHEDULES,
        CYCLE_STATUS_COMPLETED,
        CYCLE_STATUS_OPEN,
        ENERGY_COMPARISON_PLOT_PATH,
        ENERGY_CYCLES_OUTPUT_PATH,
        ENERGY_PLOT_PATH,
        ENERGY_SUMMARY_OUTPUT_PATH,
        ENERGY_TARGET_ERROR_PERCENT,
        OUTPUTS_DIR,
    )
    from nilm_edge.src.tracker import ApplianceCycle  # type: ignore


def calculate_cycle_energy(
    power_watts: Optional[float],
    runtime_seconds: Optional[Union[int, float]],
    cycle_status: str = CYCLE_STATUS_COMPLETED,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute electrical energy in Wh and kWh for a single cycle.

    Formula:
        Energy (Wh) = Power (W) × Runtime (seconds) / 3600
        Energy (kWh) = Energy (Wh) / 1000

    Parameters
    ----------
    power_watts : float, optional
        Detected power draw in Watts.
    runtime_seconds : int or float, optional
        Operating duration in seconds.
    cycle_status : str
        'completed' or 'open'.

    Returns
    -------
    Tuple[Optional[float], Optional[float]]
        (energy_wh, energy_kwh). Returns (None, None) for open cycles or invalid inputs.
    """
    if cycle_status == CYCLE_STATUS_OPEN or runtime_seconds is None:
        return None, None

    if power_watts is None:
        return None, None

    try:
        p = float(power_watts)
        r = float(runtime_seconds)
    except (ValueError, TypeError):
        return None, None

    if p <= 0.0 or r < 0.0:
        return None, None

    wh = (p * r) / 3600.0
    kwh = wh / 1000.0
    return wh, kwh


class EnergyCalculator:
    """Edge accounting engine for appliance and household energy monitoring.

    Tracks accumulated energy per cycle and maintains running appliance aggregates.
    Supports incremental cycle ingestion (`add_completed_cycle`) and batch processing.
    """

    def __init__(self, appliances: Optional[List[str]] = None):
        self.monitored_appliances: List[str] = (
            list(appliances) if appliances is not None else list(APPLIANCES)
        )
        self.cycle_records: List[Dict[str, Any]] = []
        self.appliance_totals: Dict[str, Dict[str, float]] = {}
        self.invalid_cycles_count: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset internal energy accumulators and cycle records."""
        self.cycle_records.clear()
        self.invalid_cycles_count = 0
        self.appliance_totals = {
            app: {
                "cycle_count": 0,
                "total_runtime_seconds": 0.0,
                "total_energy_wh": 0.0,
            }
            for app in self.monitored_appliances
        }

    def add_completed_cycle(
        self,
        cycle: Union[ApplianceCycle, Dict[str, Any], pd.Series],
    ) -> Dict[str, Any]:
        """Ingest a single cycle record and update appliance energy accumulators.

        Supports real-time incremental edge accounting.

        Parameters
        ----------
        cycle : ApplianceCycle, dict, or pd.Series
            Cycle information.

        Returns
        -------
        dict
            Augmented cycle record with 'energy_wh' and 'energy_kwh'.
        """
        if isinstance(cycle, ApplianceCycle):
            cid = cycle.cycle_id
            app = cycle.appliance
            on_sec = cycle.on_second
            off_sec = cycle.off_second
            runtime = cycle.runtime_seconds
            power = cycle.detected_power
            status = cycle.cycle_status
        elif isinstance(cycle, (dict, pd.Series)):
            cid = str(cycle.get("cycle_id", "unknown_cycle"))
            app = str(cycle.get("appliance", "unknown")).lower()
            on_sec = int(cycle.get("on_second", 0))
            off_val = cycle.get("off_second")
            off_sec = int(off_val) if off_val is not None and not pd.isna(off_val) else None
            rt_val = cycle.get("runtime_seconds")
            runtime = int(rt_val) if rt_val is not None and not pd.isna(rt_val) else None
            pwr_val = cycle.get("detected_power", 0.0)
            power = float(pwr_val) if pwr_val is not None and not pd.isna(pwr_val) else None
            status = str(cycle.get("cycle_status", CYCLE_STATUS_COMPLETED))
        else:
            cid = getattr(cycle, "cycle_id")
            app = getattr(cycle, "appliance")
            on_sec = getattr(cycle, "on_second")
            off_sec = getattr(cycle, "off_second")
            runtime = getattr(cycle, "runtime_seconds")
            power = getattr(cycle, "detected_power")
            status = getattr(cycle, "cycle_status")

        wh, kwh = calculate_cycle_energy(power, runtime, cycle_status=status)

        record: Dict[str, Any] = {
            "cycle_id": cid,
            "appliance": app,
            "on_second": on_sec,
            "off_second": off_sec,
            "runtime_seconds": runtime,
            "detected_power": power,
            "energy_wh": wh,
            "energy_kwh": kwh,
            "cycle_status": status,
        }

        self.cycle_records.append(record)

        # Update running accumulators if valid completed cycle
        if status == CYCLE_STATUS_COMPLETED and wh is not None and runtime is not None:
            if app not in self.appliance_totals:
                self.appliance_totals[app] = {
                    "cycle_count": 0,
                    "total_runtime_seconds": 0.0,
                    "total_energy_wh": 0.0,
                }
            self.appliance_totals[app]["cycle_count"] += 1
            self.appliance_totals[app]["total_runtime_seconds"] += float(runtime)
            self.appliance_totals[app]["total_energy_wh"] += float(wh)
        elif status == CYCLE_STATUS_COMPLETED and (wh is None or runtime is None):
            self.invalid_cycles_count += 1

        return record

    def process_cycles(
        self,
        cycles: Union[List[Any], pd.DataFrame],
    ) -> pd.DataFrame:
        """Batch process a collection of appliance cycle records.

        Parameters
        ----------
        cycles : list or pd.DataFrame
            Cycle records (e.g. from outputs/appliance_cycles.csv).

        Returns
        -------
        pd.DataFrame
            Cycles augmented with energy_wh and energy_kwh.
        """
        self.reset()
        if isinstance(cycles, pd.DataFrame):
            for _, row in cycles.iterrows():
                self.add_completed_cycle(row)
        else:
            for c in cycles:
                self.add_completed_cycle(c)

        return self.get_cycles_dataframe()

    def get_cycles_dataframe(self) -> pd.DataFrame:
        """Return all cycle records as a formatted DataFrame."""
        cols = [
            "cycle_id", "appliance", "on_second", "off_second",
            "runtime_seconds", "detected_power", "energy_wh", "energy_kwh", "cycle_status"
        ]
        if not self.cycle_records:
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(self.cycle_records)
        return df[cols].sort_values(by="on_second").reset_index(drop=True)

    def calculate_appliance_summary(self) -> pd.DataFrame:
        """Compute aggregated energy and runtime summary per appliance.

        Columns:
        ['appliance', 'cycle_count', 'total_runtime_seconds', 'total_runtime_hours',
         'total_energy_wh', 'total_energy_kwh', 'average_power_w', 'average_cycle_energy_wh']
        """
        rows = []
        for app in self.monitored_appliances:
            stats = self.appliance_totals.get(app, {
                "cycle_count": 0,
                "total_runtime_seconds": 0.0,
                "total_energy_wh": 0.0,
            })
            c_count = int(stats["cycle_count"])
            rt_sec = float(stats["total_runtime_seconds"])
            rt_hr = rt_sec / 3600.0
            tot_wh = float(stats["total_energy_wh"])
            tot_kwh = tot_wh / 1000.0

            avg_power = (tot_wh / rt_hr) if rt_hr > 0.0 else 0.0
            avg_cycle_wh = (tot_wh / c_count) if c_count > 0 else 0.0

            rows.append({
                "appliance": app,
                "cycle_count": c_count,
                "total_runtime_seconds": int(rt_sec),
                "total_runtime_hours": rt_hr,
                "total_energy_wh": tot_wh,
                "total_energy_kwh": tot_kwh,
                "average_power_w": avg_power,
                "average_cycle_energy_wh": avg_cycle_wh,
            })

        df = pd.DataFrame(rows)
        return df

    def calculate_household_total(self) -> Dict[str, float]:
        """Compute total detected household appliance energy (excluding base load).

        Returns
        -------
        dict
            {'total_household_energy_wh': float, 'total_household_energy_kwh': float}
        """
        sum_wh = sum(st["total_energy_wh"] for st in self.appliance_totals.values())
        return {
            "total_household_energy_wh": float(sum_wh),
            "total_household_energy_kwh": float(sum_wh / 1000.0),
        }

    def save_cycle_energy(self, filepath: Optional[Union[str, Path]] = None) -> Path:
        """Save cycle energy table to CSV."""
        out = Path(filepath) if filepath else ENERGY_CYCLES_OUTPUT_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.get_cycles_dataframe()
        df.to_csv(out, index=False)
        return out.resolve()

    def save_appliance_summary(self, filepath: Optional[Union[str, Path]] = None) -> Path:
        """Save appliance energy summary to CSV."""
        out = Path(filepath) if filepath else ENERGY_SUMMARY_OUTPUT_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        df = self.calculate_appliance_summary()
        df.to_csv(out, index=False)
        return out.resolve()


def calculate_ground_truth_energy(
    schedules: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    power_ratings: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Calculate exact ground-truth appliance energy from simulator schedules.

    Used strictly for evaluation and benchmarking.

    Parameters
    ----------
    schedules : dict, optional
        Appliance active intervals. Defaults to APPLIANCE_SCHEDULES.
    power_ratings : dict, optional
        Nominal power ratings in Watts. Defaults to APPLIANCE_POWER.

    Returns
    -------
    pd.DataFrame
        Ground-truth metrics per appliance.
    """
    sched_dict = schedules if schedules is not None else APPLIANCE_SCHEDULES
    pwr_dict = power_ratings if power_ratings is not None else APPLIANCE_POWER

    rows = []
    for app in APPLIANCES:
        intervals = sched_dict.get(app, [])
        nom_p = pwr_dict.get(app, 0.0)

        total_runtime_sec = sum(end - start for start, end in intervals)
        total_energy_wh = sum((nom_p * (end - start)) / 3600.0 for start, end in intervals)
        total_energy_kwh = total_energy_wh / 1000.0

        rows.append({
            "appliance": app,
            "true_cycle_count": len(intervals),
            "true_runtime_seconds": int(total_runtime_sec),
            "true_energy_wh": float(total_energy_wh),
            "true_energy_kwh": float(total_energy_kwh),
            "nominal_power_w": float(nom_p),
        })

    return pd.DataFrame(rows)


def evaluate_energy_accuracy(
    summary_df: pd.DataFrame,
    target_error_percent: float = ENERGY_TARGET_ERROR_PERCENT,
) -> Dict[str, Any]:
    """Evaluate estimated appliance energy against ground-truth simulator schedules.

    Assesses the case study 5% error requirement:
        Energy Error (%) = |Estimated - True| / True × 100

    Parameters
    ----------
    summary_df : pd.DataFrame
        Estimated summary from EnergyCalculator.calculate_appliance_summary().
    target_error_percent : float
        Acceptable maximum percentage error (default: 5.0%).

    Returns
    -------
    dict
        Detailed comparative accuracy metrics and per-appliance diagnostics.
    """
    gt_df = calculate_ground_truth_energy()
    merged = pd.merge(summary_df, gt_df, on="appliance")

    records = []
    within_target_count = 0
    above_target_count = 0

    for _, row in merged.iterrows():
        app = row["appliance"]
        est_wh = float(row["total_energy_wh"])
        true_wh = float(row["true_energy_wh"])
        abs_err_wh = abs(est_wh - true_wh)

        pct_err = (abs_err_wh / true_wh * 100.0) if true_wh > 0.0 else 0.0
        meets_target = pct_err <= target_error_percent

        if meets_target:
            within_target_count += 1
        else:
            above_target_count += 1

        records.append({
            "appliance": app,
            "estimated_energy_wh": est_wh,
            "true_energy_wh": true_wh,
            "estimated_energy_kwh": est_wh / 1000.0,
            "true_energy_kwh": true_wh / 1000.0,
            "absolute_error_wh": abs_err_wh,
            "energy_error_percent": pct_err,
            "meets_target_5_percent": meets_target,
        })

    eval_df = pd.DataFrame(records)

    mean_err_pct = float(eval_df["energy_error_percent"].mean())
    max_err_pct = float(eval_df["energy_error_percent"].max())
    mean_abs_wh = float(eval_df["absolute_error_wh"].mean())

    total_est_wh = float(eval_df["estimated_energy_wh"].sum())
    total_true_wh = float(eval_df["true_energy_wh"].sum())
    household_err_wh = abs(total_est_wh - total_true_wh)
    household_err_pct = (household_err_wh / total_true_wh * 100.0) if total_true_wh > 0.0 else 0.0

    return {
        "per_appliance": records,
        "dataframe": eval_df,
        "mean_absolute_error_wh": mean_abs_wh,
        "mean_absolute_percentage_error": mean_err_pct,
        "maximum_energy_error_percent": max_err_pct,
        "total_estimated_energy_wh": total_est_wh,
        "total_true_energy_wh": total_true_wh,
        "total_estimated_energy_kwh": total_est_wh / 1000.0,
        "total_true_energy_kwh": total_true_wh / 1000.0,
        "household_absolute_error_wh": household_err_wh,
        "household_error_percent": household_err_pct,
        "appliances_within_5_percent": within_target_count,
        "appliances_above_5_percent": above_target_count,
        "percentage_within_5_percent": (within_target_count / len(records) * 100.0) if records else 0.0,
        "target_error_percent": target_error_percent,
    }


def plot_appliance_energy(
    summary_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot total energy consumption per appliance (kWh)."""
    out = Path(output_path) if output_path else ENERGY_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

    appliances = summary_df["appliance"].str.upper()
    energy_kwh = summary_df["total_energy_kwh"]

    colors = {
        "fridge": "#10b981",
        "tv": "#8b5cf6",
        "washer": "#f59e0b",
        "microwave": "#ec4899",
        "kettle": "#ef4444",
    }
    bar_colors = [colors.get(a.lower(), "#3b82f6") for a in summary_df["appliance"]]

    bars = ax.bar(appliances, energy_kwh, color=bar_colors, edgecolor="#0f172a", linewidth=1.2, width=0.55)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.4f} kWh\n({h*1000:.1f} Wh)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    tot_kwh = energy_kwh.sum()
    ax.set_title(f"NILM Phase 6: Estimated Appliance Energy Consumption (Total: {tot_kwh:.4f} kWh)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Energy (kWh)", fontsize=10)
    ax.set_xlabel("Monitored Household Appliance", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax.set_ylim(0, max(energy_kwh) * 1.25)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()


def plot_energy_comparison(
    eval_results: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot side-by-side comparison between estimated and ground-truth energy per appliance."""
    out = Path(output_path) if output_path else ENERGY_COMPARISON_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    records = eval_results["per_appliance"]
    apps = [r["appliance"].upper() for r in records]
    est_kwh = [r["estimated_energy_kwh"] for r in records]
    true_kwh = [r["true_energy_kwh"] for r in records]
    pct_errs = [r["energy_error_percent"] for r in records]

    x = np.arange(len(apps))
    width = 0.35

    b1 = ax.bar(x - width / 2, est_kwh, width, label="Estimated (NILM)", color="#0ea5e9", edgecolor="#0f172a", linewidth=1.1)
    b2 = ax.bar(x + width / 2, true_kwh, width, label="Ground Truth (True)", color="#64748b", edgecolor="#0f172a", linewidth=1.1)

    for i, (err, est_val) in enumerate(zip(pct_errs, est_kwh)):
        max_h = max(est_val, true_kwh[i])
        ax.annotate(
            f"Δ {err:.2f}%",
            xy=(x[i], max_h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#059669" if err <= 5.0 else "#dc2626",
        )

    mean_err = eval_results["mean_absolute_percentage_error"]
    ax.set_title(f"NILM Phase 6: Energy Accuracy vs Ground Truth (Mean MAPE: {mean_err:.2f}%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Energy (kWh)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(apps, fontweight="semibold")
    ax.legend(framealpha=0.9, loc="upper left")
    ax.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax.set_ylim(0, max(max(est_kwh), max(true_kwh)) * 1.25)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()
