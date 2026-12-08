"""Unit tests for NILM Edge Computing Phase 4 (KNN Appliance Classification).

Verifies the 19 core classification requirements:
1. Training dataset contains all five appliances
2. Correct number of training samples (100 total, 20 per class)
3. Classifier trains successfully
4-8. Positive steps predict expected appliance (+120W, +180W, +500W, +1200W, +2000W)
9-13. Negative steps predict expected appliance (-120W, -180W, -500W, -1200W, -2000W)
14. Unknown large or anomalous magnitude is rejected if beyond threshold
15. Batch prediction works accurately
16. Model persistence (save & load via joblib)
17. Prediction does not require or accept ground-truth labels
18. Phase 3 detected events can be classified cleanly
19. classified_events.csv contains all required columns
20. Validation metrics calculation and confusion matrix generation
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
    APPLIANCE_POWER,
    CLASSIFIED_EVENTS_PATH,
    KNN_NEIGHBORS,
    KNN_UNKNOWN_THRESHOLD,
    TRAINING_SAMPLES_PER_APPLIANCE,
)
from src.classifier import (
    ApplianceClassifier,
    classify_events,
    evaluate_classification,
    generate_training_signatures,
)
from src.detector import StepEvent


# ---------------------------------------------------------------------------
# Requirement 1 & 2: Training dataset generation & completeness
# ---------------------------------------------------------------------------
def test_training_dataset_structure_and_counts(tmp_path: Path):
    """Verify training dataset contains all 5 appliances and 100 samples."""
    out_file = tmp_path / "signatures.csv"
    df = generate_training_signatures(
        samples_per_appliance=20,
        noise_std=8.0,
        random_seed=8,
        output_path=out_file,
    )

    assert out_file.exists()
    assert len(df) == 100  # 5 appliances * 20 samples
    assert set(df.columns) == {"step_magnitude", "appliance"}

    expected_appliances = {"fridge", "tv", "washer", "microwave", "kettle"}
    assert set(df["appliance"].unique()) == expected_appliances

    for app in expected_appliances:
        count = (df["appliance"] == app).sum()
        assert count == 20


# ---------------------------------------------------------------------------
# Requirement 3: Classifier Trains Successfully
# ---------------------------------------------------------------------------
def test_classifier_training():
    """Verify ApplianceClassifier initializes and trains without error."""
    clf = ApplianceClassifier(n_neighbors=1)
    assert not clf.is_trained
    clf.train()
    assert clf.is_trained
    assert len(clf.classes_) == 5


# ---------------------------------------------------------------------------
# Requirements 4-8: Positive step classification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "step_watts, expected_appliance",
    [
        (120.0, "fridge"),
        (122.5, "fridge"),
        (180.0, "tv"),
        (178.2, "tv"),
        (500.0, "washer"),
        (497.0, "washer"),
        (1200.0, "microwave"),
        (1203.5, "microwave"),
        (2000.0, "kettle"),
        (1996.0, "kettle"),
    ],
)
def test_positive_step_predictions(step_watts: float, expected_appliance: str):
    """Verify positive ON step wattages predict corresponding appliances."""
    clf = ApplianceClassifier(n_neighbors=1).train()
    pred, dist, sim = clf.predict(step_watts)
    assert pred == expected_appliance
    assert dist < 15.0
    assert 0.5 < sim <= 1.0


# ---------------------------------------------------------------------------
# Requirements 9-13: Negative step classification (Absolute magnitude invariance)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "step_watts, expected_appliance",
    [
        (-120.0, "fridge"),
        (-121.4, "fridge"),
        (-180.0, "tv"),
        (-178.9, "tv"),
        (-500.0, "washer"),
        (-507.4, "washer"),
        (-1200.0, "microwave"),
        (-1205.8, "microwave"),
        (-2000.0, "kettle"),
        (-1997.0, "kettle"),
    ],
)
def test_negative_step_predictions(step_watts: float, expected_appliance: str):
    """Verify negative OFF step wattages use abs() and map to identical appliances."""
    clf = ApplianceClassifier(n_neighbors=1).train()
    pred, dist, sim = clf.predict(step_watts)
    assert pred == expected_appliance
    assert dist < 15.0
    assert 0.5 < sim <= 1.0


# ---------------------------------------------------------------------------
# Requirement 14: Unknown Appliance Rejection
# ---------------------------------------------------------------------------
def test_unknown_appliance_rejection():
    """Verify steps far from any signature are rejected as 'unknown'."""
    clf = ApplianceClassifier(n_neighbors=1, unknown_threshold=50.0).train()

    # Step at 340 W (midpoint between TV 180W and Washer 500W: dist > 150 W)
    pred_340, dist_340, sim_340 = clf.predict(340.0)
    assert pred_340 == "unknown"
    assert dist_340 > 50.0

    # Huge industrial motor step (8000 W)
    pred_huge, dist_huge, sim_huge = clf.predict(8000.0)
    assert pred_huge == "unknown"
    assert dist_huge > 5000.0


# ---------------------------------------------------------------------------
# Requirement 15: Batch Prediction
# ---------------------------------------------------------------------------
def test_batch_prediction():
    """Verify predict_batch returns list of tuples for multiple inputs."""
    clf = ApplianceClassifier(n_neighbors=1).train()
    steps = [120.0, -180.0, 500.0, -1200.0, 2000.0]
    results = clf.predict_batch(steps)

    assert len(results) == 5
    predicted_labels = [r[0] for r in results]
    assert predicted_labels == ["fridge", "tv", "washer", "microwave", "kettle"]


# ---------------------------------------------------------------------------
# Requirement 16: Model Persistence (Save & Load)
# ---------------------------------------------------------------------------
def test_model_persistence(tmp_path: Path):
    """Verify trained model can be saved to joblib and reloaded with identical predictions."""
    model_file = tmp_path / "knn_model.joblib"
    clf = ApplianceClassifier(n_neighbors=1, unknown_threshold=45.0).train()
    clf.save(model_file)
    assert model_file.exists()

    reloaded = ApplianceClassifier().load(model_file)
    assert reloaded.is_trained
    assert reloaded.unknown_threshold == 45.0
    assert reloaded.classes_ == clf.classes_

    # Predict test
    pred_orig, _, _ = clf.predict(1995.0)
    pred_reload, _, _ = reloaded.predict(1995.0)
    assert pred_orig == pred_reload == "kettle"


# ---------------------------------------------------------------------------
# Requirement 17: Inference Does Not Require Ground-Truth Labels
# ---------------------------------------------------------------------------
def test_inference_signature_independence():
    """Verify predict() takes only step wattage value without label inputs."""
    import inspect
    sig = inspect.signature(ApplianceClassifier.predict)
    params = list(sig.parameters.keys())
    assert "step_watts" in params
    assert "ground_truth" not in params
    assert "label" not in params


# ---------------------------------------------------------------------------
# Requirement 18 & 19: Classification of Phase 3 Events & Output Schema
# ---------------------------------------------------------------------------
def test_phase_3_event_classification(tmp_path: Path):
    """Verify classifying Phase 3 events populates all required columns."""
    sample_events = [
        StepEvent(second=30, timestamp="00:00:30", event_type="ON", step_watts=122.43, aggregate_power=166.55),
        StepEvent(second=398, timestamp="00:06:38", event_type="ON", step_watts=177.74, aggregate_power=185.23),
        StepEvent(second=1799, timestamp="00:29:59", event_type="ON", step_watts=1999.54, aggregate_power=359.19),
        StepEvent(second=1977, timestamp="00:32:57", event_type="OFF", step_watts=-1997.01, aggregate_power=2354.56),
    ]

    clf = ApplianceClassifier(n_neighbors=1).train()
    out_csv = tmp_path / "classified_events.csv"
    df = classify_events(sample_events, classifier=clf, output_path=out_csv)

    expected_cols = [
        "second", "timestamp", "event_type", "step_watts", "step_magnitude",
        "aggregate_power", "appliance", "distance", "similarity_score"
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 4
    assert df["appliance"].tolist() == ["fridge", "tv", "kettle", "kettle"]

    # Verify reload from disk
    loaded_df = pd.read_csv(out_csv)
    assert len(loaded_df) == 4
    assert list(loaded_df.columns) == expected_cols


# ---------------------------------------------------------------------------
# Requirement 20: Validation Metrics & Confusion Matrix
# ---------------------------------------------------------------------------
def test_classifier_validation_evaluation():
    """Verify train/test split and cross-validation execute cleanly."""
    clf = ApplianceClassifier(n_neighbors=1).train()
    val_results = clf.evaluate_validation(test_size=0.2, random_state=8)

    assert "validation_accuracy" in val_results
    assert val_results["validation_accuracy"] >= 0.95
    assert "cv_scores" in val_results
    assert len(val_results["cv_scores"]) == 5
    assert val_results["cv_mean_accuracy"] >= 0.95
    assert val_results["confusion_matrix"].shape == (5, 5)
