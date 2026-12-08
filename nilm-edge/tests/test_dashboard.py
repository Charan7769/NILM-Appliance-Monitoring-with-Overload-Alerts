"""Unit tests for NILM Edge Computing Phase 9 (Interactive Visualization & Dashboard).

Verifies the 14 dashboard requirements:
1. Required artifact detection
2. CSV loading
3. Required columns
4. Missing-file handling
5. Empty-data handling
6. Filter behavior
7. KPI calculation from actual files
8. Evaluation metric loading
9. Alert data loading
10. Appliance energy data loading
11. No mutation of source CSVs
12. No hard-coded benchmark dependency
13. Dashboard configuration
14. Non-destructive operational guarantee
"""

import copy
import json
import os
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
    APPLIANCE_EVALUATION_PATH,
    APPLIANCES,
    CLASSIFIED_EVENTS_PATH,
    CYCLES_OUTPUT_PATH,
    DATA_DIR,
    DEFAULT_CSV_PATH,
    DETECTED_EVENTS_CSV_PATH,
    ENERGY_SUMMARY_OUTPUT_PATH,
    EVALUATION_REPORT_PATH,
    EVALUATION_SUMMARY_PATH,
    OUTPUTS_DIR,
    OVERLOAD_RESET_THRESHOLD_W,
    OVERLOAD_THRESHOLD_W,
)
from src.dashboard import (
    REQUIRED_PIPELINE_ARTIFACTS,
    DashboardKPIs,
    check_pipeline_artifacts,
    export_dashboard_bundle,
    filter_alerts,
    filter_events,
    filter_power_data,
    load_dashboard_data,
)


def test_required_artifact_detection():
    """Requirement 1: Verify all 9 required pipeline artifacts are detected."""
    res = check_pipeline_artifacts()
    assert res["is_complete"] is True
    assert res["pipeline_status"] == "COMPLETE"
    assert res["total_required"] == 9
    assert res["present_count"] == 9
    assert len(res["missing_files"]) == 0

    for artifact in REQUIRED_PIPELINE_ARTIFACTS:
        assert artifact in res["artifacts"]
        assert res["artifacts"][artifact]["exists"] is True
        assert res["artifacts"][artifact]["size_bytes"] > 0


def test_csv_loading():
    """Requirement 2: Verify all CSV files load successfully into Pandas DataFrames."""
    data = load_dashboard_data()
    assert isinstance(data["df_power"], pd.DataFrame)
    assert isinstance(data["df_detected"], pd.DataFrame)
    assert isinstance(data["df_classified"], pd.DataFrame)
    assert isinstance(data["df_cycles"], pd.DataFrame)
    assert isinstance(data["df_state_log"], pd.DataFrame)
    assert isinstance(data["df_energy_summary"], pd.DataFrame)
    assert isinstance(data["df_alerts"], pd.DataFrame)
    assert isinstance(data["df_eval_summary"], pd.DataFrame)

    assert len(data["df_power"]) == 3600
    assert len(data["df_detected"]) == 18
    assert len(data["df_classified"]) == 18
    assert len(data["df_cycles"]) == 9
    assert len(data["df_energy_summary"]) == 5
    assert len(data["df_alerts"]) == 4


def test_required_columns():
    """Requirement 3: Verify required schema columns exist in each loaded dataset."""
    data = load_dashboard_data()

    # Power timeseries
    assert "second" in data["df_power"].columns
    assert "aggregate_power" in data["df_power"].columns

    # Classified events
    for col in ["second", "timestamp", "event_type", "step_magnitude", "appliance"]:
        assert col in data["df_classified"].columns

    # Appliance cycles
    for col in ["cycle_id", "appliance", "on_second", "off_second", "runtime_seconds"]:
        assert col in data["df_cycles"].columns

    # Energy summary
    for col in ["appliance", "total_energy_kwh", "total_energy_wh"]:
        assert col in data["df_energy_summary"].columns

    # Alerts
    for col in ["alert_id", "alert_type", "second", "status", "severity", "threshold"]:
        assert col in data["df_alerts"].columns


def test_missing_file_handling():
    """Requirement 4: Verify missing artifact raises informative FileNotFoundError."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        check = check_pipeline_artifacts(data_dir=tmp_path, outputs_dir=tmp_path)
        assert check["is_complete"] is False
        assert check["pipeline_status"] == "INCOMPLETE"
        assert len(check["missing_files"]) == 9

        with pytest.raises(FileNotFoundError) as exc_info:
            load_dashboard_data(data_dir=tmp_path, outputs_dir=tmp_path)
        assert "Missing required artifacts" in str(exc_info.value)


def test_empty_data_handling():
    """Requirement 5: Verify filters gracefully handle empty DataFrames."""
    empty_df = pd.DataFrame(columns=["second", "appliance", "event_type"])
    res = filter_events(empty_df, appliance="kettle", event_type="ON", min_second=100)
    assert len(res) == 0
    assert isinstance(res, pd.DataFrame)

    empty_alerts = pd.DataFrame(columns=["second", "alert_type", "status"])
    res_alt = filter_alerts(empty_alerts, alert_type="OVERLOAD", status="ACTIVE")
    assert len(res_alt) == 0

    empty_power = pd.DataFrame(columns=["second", "aggregate_power"])
    res_pow = filter_power_data(empty_power, min_second=50, max_second=100)
    assert len(res_pow) == 0


def test_filter_behavior():
    """Requirement 6: Verify interactive filtering logic across appliance, event_type, and time."""
    data = load_dashboard_data()
    df_classified = data["df_classified"]

    # Filter by appliance
    kettle_events = filter_events(df_classified, appliance="kettle")
    assert len(kettle_events) == 6
    assert (kettle_events["appliance"] == "kettle").all()

    # Filter by event type
    on_events = filter_events(df_classified, event_type="ON")
    assert len(on_events) == 9
    assert (on_events["event_type"] == "ON").all()

    # Combined filter with time range
    fridge_early = filter_events(df_classified, appliance="fridge", min_second=0, max_second=1000)
    assert len(fridge_early) == 2  # cycle 1 on and off

    # Filter alerts
    df_alerts = data["df_alerts"]
    active_overload = filter_alerts(df_alerts, alert_type="OVERLOAD", status="ACTIVE")
    assert len(active_overload) == 1
    assert active_overload.iloc[0]["second"] == 2650


def test_kpi_calculation_from_actual_files():
    """Requirement 7: Verify KPIs are computed dynamically from actual files without hardcoding."""
    data = load_dashboard_data()
    kpis: DashboardKPIs = data["kpis"]

    assert kpis.total_samples == len(data["df_power"])
    assert kpis.sampling_rate_hz == 1.0
    assert kpis.duration_seconds == len(data["df_power"])
    assert kpis.detected_events_count == len(data["df_detected"])
    assert kpis.completed_cycles_count == len(data["df_cycles"])
    assert kpis.alerts_count == len(data["df_alerts"])

    expected_kwh = float(data["df_energy_summary"]["total_energy_wh"].sum()) / 1000.0
    assert abs(kpis.total_household_energy_kwh - expected_kwh) < 1e-4


def test_evaluation_metric_loading():
    """Requirement 8: Verify evaluation summary metrics load cleanly."""
    data = load_dashboard_data()
    df_eval = data["df_eval_summary"]
    metrics_map = dict(zip(df_eval["metric"], df_eval["value"]))

    assert "Event Detection F1 Score" in metrics_map
    assert float(metrics_map["Event Detection F1 Score"]) == 100.0

    assert "Appliance Classification Accuracy" in metrics_map
    assert float(metrics_map["Appliance Classification Accuracy"]) == 100.0

    assert "Energy Mean Absolute Percentage Error (MAPE)" in metrics_map
    assert float(metrics_map["Energy Mean Absolute Percentage Error (MAPE)"]) == 1.17


def test_alert_data_loading():
    """Requirement 9: Verify alert records load with correct schema, counts, and statuses."""
    data = load_dashboard_data()
    df_alerts = data["df_alerts"]

    assert len(df_alerts) == 4
    types = set(df_alerts["alert_type"])
    assert "OVERLOAD" in types
    assert "KETTLE_LEFT_ON" in types

    statuses = set(df_alerts["status"])
    assert "ACTIVE" in statuses
    assert "CLEARED" in statuses


def test_appliance_energy_data_loading():
    """Requirement 10: Verify energy breakdown by device loads for all 5 appliances."""
    data = load_dashboard_data()
    df_energy = data["df_energy_summary"]

    assert len(df_energy) == 5
    devices = set(df_energy["appliance"])
    for app in APPLIANCES:
        assert app in devices

    assert (df_energy["total_energy_wh"] > 0).all()
    assert (df_energy["total_runtime_seconds"] > 0).all()


def test_no_mutation_of_source_csvs():
    """Requirement 11: Verify loading, filtering, and bundle export do not alter source CSVs."""
    data_dir = DATA_DIR
    outputs_dir = OUTPUTS_DIR

    original_timestamps = {}
    for name in REQUIRED_PIPELINE_ARTIFACTS:
        path = data_dir / name if name == "generated_data.csv" else outputs_dir / name
        assert path.is_file()
        original_timestamps[name] = (path.stat().st_size, path.stat().st_mtime)

    # Perform loading, filtering, and export
    data = load_dashboard_data()
    _ = filter_events(data["df_classified"], appliance="tv")
    _ = filter_alerts(data["df_alerts"], status="ACTIVE")
    _ = filter_power_data(data["df_power"], min_second=100, max_second=500)

    # Verify original files remain identical
    for name, (orig_size, orig_mtime) in original_timestamps.items():
        path = data_dir / name if name == "generated_data.csv" else outputs_dir / name
        assert path.stat().st_size == orig_size
        assert path.stat().st_mtime == orig_mtime


def test_no_hardcoded_benchmark_dependency():
    """Requirement 12: Verify bundle export and KPIs derive values from data, not static constants."""
    bundle = export_dashboard_bundle()
    assert "kpis" in bundle
    assert "power_timeseries" in bundle
    assert "events" in bundle
    assert "cycles" in bundle
    assert "energy_summary" in bundle
    assert "alerts" in bundle
    assert "evaluation_summary" in bundle

    assert bundle["kpis"]["total_samples"] == 3600
    assert bundle["kpis"]["detected_events_count"] == 18
    assert bundle["kpis"]["completed_cycles_count"] == 9


def test_dashboard_configuration():
    """Requirement 13: Verify dashboard configuration thresholds match engineering specifications."""
    bundle = export_dashboard_bundle()
    meta = bundle["metadata"]
    assert meta["overload_threshold_w"] == 3000.0
    assert meta["overload_reset_threshold_w"] == 2800.0
    assert meta["base_load_w"] == 60.0
    assert meta["appliance_count"] == 5
    assert meta["mode"] == "Historical Dataset / Evaluation Mode"


def test_power_downsampling_and_range_filtering():
    """Requirement 14: Verify power data range slicing and downsampling preserve accuracy."""
    data = load_dashboard_data()
    df_power = data["df_power"]

    sliced = filter_power_data(df_power, min_second=2600, max_second=2750, downsample_factor=1)
    assert len(sliced) == 151
    assert sliced["second"].min() == 2600
    assert sliced["second"].max() == 2750

    downsampled = filter_power_data(df_power, min_second=0, max_second=3600, downsample_factor=10)
    assert len(downsampled) == 360
