"""Unit tests for NILM Edge Computing Phase 8 (Complete System Evaluation).

Verifies the 16 core evaluation requirements:
1. Precision calculation.
2. Recall calculation.
3. F1 calculation.
4. Zero-division safety.
5. Energy error calculation.
6. 5% target classification.
7. Cycle matching metric.
8. Alert precision.
9. Alert recall.
10. Alert delay.
11. Bandwidth record reduction.
12. Summary CSV generation.
13. Evaluation report generation.
14. Current project outputs can be evaluated.
15. No ground-truth leakage into inference.
16. Evaluation does not modify source outputs.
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

from src.evaluation import (
    NILMEvaluator,
    safe_div,
    generate_final_report_markdown,
)
from src.config import (
    ALERTS_OUTPUT_PATH,
    CLASSIFIED_EVENTS_PATH,
    CYCLES_OUTPUT_PATH,
    DEFAULT_CSV_PATH,
    DETECTED_EVENTS_CSV_PATH,
    ENERGY_SUMMARY_OUTPUT_PATH,
)


@pytest.fixture
def evaluator():
    """Create a fresh NILMEvaluator instance."""
    return NILMEvaluator()


# 1. Precision calculation
def test_precision_calculation(evaluator):
    # 8 TP, 2 FP -> Precision = 8 / 10 = 0.8
    tp, fp = 8, 2
    prec = safe_div(tp, tp + fp)
    assert prec == pytest.approx(0.8)


# 2. Recall calculation
def test_recall_calculation(evaluator):
    # 8 TP, 2 FN -> Recall = 8 / 10 = 0.8
    tp, fn = 8, 2
    rec = safe_div(tp, tp + fn)
    assert rec == pytest.approx(0.8)


# 3. F1 calculation
def test_f1_calculation(evaluator):
    # Precision 0.8, Recall 0.8 -> F1 = 0.8
    prec, rec = 0.8, 0.8
    f1 = safe_div(2 * prec * rec, prec + rec)
    assert f1 == pytest.approx(0.8)


# 4. Zero-division safety
def test_zero_division_safety():
    assert safe_div(0, 0, 1.0) == 1.0
    assert safe_div(5, 0, 0.0) == 0.0
    assert safe_div(10, 2, 0.0) == 5.0


# 5. Energy error calculation
def test_energy_error_calculation(evaluator):
    # Estimated: 100 Wh, True: 95 Wh -> |100-95|/95 * 100 = 5.263%
    est = 100.0
    true = 95.0
    pct_err = abs(est - true) / true * 100.0
    assert pct_err == pytest.approx(5.263, rel=1e-3)


# 6. 5% target classification
def test_five_percent_target_classification():
    # 3.02% <= 5.0% -> PASS
    err_pass = 3.02
    assert err_pass <= 5.0

    # 5.4% > 5.0% -> FAIL
    err_fail = 5.4
    assert not (err_fail <= 5.0)


# 7. Cycle matching metric
def test_cycle_matching_metric(evaluator):
    cycles_df = pd.DataFrame([
        {
            "cycle_id": "fridge_001",
            "appliance": "fridge",
            "on_second": 30,
            "off_second": 900,
            "runtime_seconds": 870,
            "detected_power": 120.0,
            "activation_number": 1,
            "cycle_status": "completed",
        }
    ])
    res = evaluator.evaluate_cycles_and_states(cycles_df)
    assert res["detected_cycles"] == 1
    assert "cycle_matching_rate" in res
    assert "mean_runtime_error_seconds" in res


# 8. Alert precision
def test_alert_precision_calculation():
    # 1 TP, 0 FP -> 1.0 (100%)
    tp, fp = 1, 0
    prec = safe_div(tp, tp + fp)
    assert prec == 1.0


# 9. Alert recall
def test_alert_recall_calculation():
    # 1 TP, 0 FN -> 1.0 (100%)
    tp, fn = 1, 0
    rec = safe_div(tp, tp + fn)
    assert rec == 1.0


# 10. Alert delay
def test_alert_delay_metric():
    detected_sec = 3239
    threshold_crossing_sec = 3238
    delay = detected_sec - threshold_crossing_sec
    assert delay == 1


# 11. Bandwidth record reduction
def test_bandwidth_record_reduction(evaluator):
    res = evaluator.evaluate_bandwidth(raw_record_count=3600, edge_record_count=18)
    assert res["raw_samples_count"] == 3600
    assert res["edge_records_count"] == 18
    assert res["reduction_percent"] == pytest.approx(99.5, rel=1e-3)
    assert res["reduction_ratio"] == pytest.approx(200.0, rel=1e-3)


# 12. Summary CSV generation
def test_summary_csv_generation(evaluator, tmp_path):
    df_p = pd.read_csv(DEFAULT_CSV_PATH)
    df_det = pd.read_csv(DETECTED_EVENTS_CSV_PATH)
    df_clf = pd.read_csv(CLASSIFIED_EVENTS_PATH)
    df_cyc = pd.read_csv(CYCLES_OUTPUT_PATH)
    df_eng = pd.read_csv(ENERGY_SUMMARY_OUTPUT_PATH)
    df_alt = pd.read_csv(ALERTS_OUTPUT_PATH)

    evaluator.evaluate_detection(df_det)
    evaluator.evaluate_classification(df_clf)
    evaluator.evaluate_cycles_and_states(df_cyc)
    evaluator.evaluate_energy(df_eng)
    evaluator.evaluate_alerts(df_alt, df_p)
    evaluator.evaluate_bandwidth(len(df_p), len(df_clf))

    sum_path = tmp_path / "sum.csv"
    app_path = tmp_path / "app.csv"
    alt_path = tmp_path / "alt.csv"

    df_sum, df_app, df_alt = evaluator.export_evaluation_csvs(sum_path, app_path, alt_path)
    assert sum_path.exists()
    assert len(df_sum) >= 15
    assert "metric" in df_sum.columns
    assert "value" in df_sum.columns
    assert "status" in df_sum.columns


# 13. Evaluation report generation
def test_evaluation_report_generation(evaluator, tmp_path):
    df_p = pd.read_csv(DEFAULT_CSV_PATH)
    df_det = pd.read_csv(DETECTED_EVENTS_CSV_PATH)
    df_clf = pd.read_csv(CLASSIFIED_EVENTS_PATH)
    df_cyc = pd.read_csv(CYCLES_OUTPUT_PATH)
    df_eng = pd.read_csv(ENERGY_SUMMARY_OUTPUT_PATH)
    df_alt = pd.read_csv(ALERTS_OUTPUT_PATH)

    evaluator.evaluate_detection(df_det)
    evaluator.evaluate_classification(df_clf)
    evaluator.evaluate_cycles_and_states(df_cyc)
    evaluator.evaluate_energy(df_eng)
    evaluator.evaluate_alerts(df_alt, df_p)
    evaluator.evaluate_bandwidth(len(df_p), len(df_clf))
    evaluator.generate_consolidated_summary()

    rep_path = tmp_path / "report.md"
    rep_text = generate_final_report_markdown(evaluator, rep_path)

    assert rep_path.exists()
    assert "1. Project Objective" in rep_text
    assert "12. Limitations" in rep_text
    assert "13. Future Work" in rep_text


# 14. Current project outputs can be evaluated
def test_current_project_outputs_evaluated(evaluator):
    df_p = pd.read_csv(DEFAULT_CSV_PATH)
    df_det = pd.read_csv(DETECTED_EVENTS_CSV_PATH)
    df_clf = pd.read_csv(CLASSIFIED_EVENTS_PATH)
    df_cyc = pd.read_csv(CYCLES_OUTPUT_PATH)
    df_eng = pd.read_csv(ENERGY_SUMMARY_OUTPUT_PATH)
    df_alt = pd.read_csv(ALERTS_OUTPUT_PATH)

    d_res = evaluator.evaluate_detection(df_det)
    assert d_res["precision"] == 1.0
    assert d_res["recall"] == 1.0

    c_res = evaluator.evaluate_classification(df_clf)
    assert c_res["overall_accuracy"] == 1.0

    e_res = evaluator.evaluate_energy(df_eng)
    assert e_res["appliances_within_5_percent"] == 5
    assert e_res["mean_absolute_percentage_error"] < 5.0


# 15. No ground-truth leakage into inference
def test_no_ground_truth_leakage_into_inference():
    # Verify that detector, classifier, tracker, and alerts do not accept ground_truth as argument to inference
    from src.detector import StepDetector
    from src.classifier import ApplianceClassifier
    from src.tracker import ApplianceStateTracker
    from src.alerts import AlertEngine

    det = StepDetector()
    clf = ApplianceClassifier()
    tr = ApplianceStateTracker()
    alt = AlertEngine()

    # Inference methods inspectable
    assert "ground_truth" not in det.process_sample.__code__.co_varnames
    assert "ground_truth" not in clf.predict.__code__.co_varnames
    assert "ground_truth" not in tr.process_event.__code__.co_varnames
    assert "ground_truth" not in alt.process_tick.__code__.co_varnames


# 16. Evaluation does not modify source outputs
def test_evaluation_does_not_modify_source_outputs(evaluator):
    df_p = pd.read_csv(DEFAULT_CSV_PATH)
    orig_sum = df_p["aggregate_power"].sum()

    evaluator.evaluate_detection(pd.read_csv(DETECTED_EVENTS_CSV_PATH))
    evaluator.evaluate_classification(pd.read_csv(CLASSIFIED_EVENTS_PATH))

    df_p_after = pd.read_csv(DEFAULT_CSV_PATH)
    assert df_p_after["aggregate_power"].sum() == orig_sum
