"""KNN Appliance Classifier for NILM Edge Computing.

Phase 4 — KNN Appliance Classification:
- Classifies detected power-step events into specific household appliance categories.
- Uses absolute step magnitude (|ΔP| in Watts) as a 1D signature feature.
- Employs KNeighborsClassifier (K=1) for deterministic nearest-signature matching.
- Supports edge rejection for unknown step magnitudes beyond UNKNOWN_THRESHOLD.
- Evaluates classification accuracy, confusion matrices, and cross-validation scores.
- Exports classified event tables and publication-grade visualizations.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless backend
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

try:
    from src.config import (
        APPLIANCE_POWER,
        BASE_DIR,
        CLASSIFIED_EVENTS_PATH,
        CLASSIFIED_PLOT_PATH,
        CONFUSION_MATRIX_PATH,
        DATA_DIR,
        DETECTED_EVENTS_CSV_PATH,
        KNN_NEIGHBORS,
        KNN_UNKNOWN_THRESHOLD,
        MODEL_DIR,
        MODEL_PATH,
        OUTPUTS_DIR,
        RANDOM_SEED,
        SIGNATURES_PLOT_PATH,
        TRAINING_DATA_PATH,
        TRAINING_NOISE_STD,
        TRAINING_SAMPLES_PER_APPLIANCE,
    )
    from src.detector import StepEvent
    from src.metrics import evaluate_detection, generate_ground_truth_events
except ImportError:
    from nilm_edge.src.config import (  # type: ignore
        APPLIANCE_POWER,
        BASE_DIR,
        CLASSIFIED_EVENTS_PATH,
        CLASSIFIED_PLOT_PATH,
        CONFUSION_MATRIX_PATH,
        DATA_DIR,
        DETECTED_EVENTS_CSV_PATH,
        KNN_NEIGHBORS,
        KNN_UNKNOWN_THRESHOLD,
        MODEL_DIR,
        MODEL_PATH,
        OUTPUTS_DIR,
        RANDOM_SEED,
        SIGNATURES_PLOT_PATH,
        TRAINING_DATA_PATH,
        TRAINING_NOISE_STD,
        TRAINING_SAMPLES_PER_APPLIANCE,
    )
    from nilm_edge.src.detector import StepEvent  # type: ignore
    from nilm_edge.src.metrics import evaluate_detection, generate_ground_truth_events  # type: ignore


def generate_training_signatures(
    samples_per_appliance: int = TRAINING_SAMPLES_PER_APPLIANCE,
    noise_std: float = TRAINING_NOISE_STD,
    random_seed: int = RANDOM_SEED,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Generate synthetic signature training data for all 5 appliances.

    Generates Gaussian perturbations around each appliance's nominal power:
        step_magnitude ~ Normal(P_nominal, noise_std^2)

    Parameters
    ----------
    samples_per_appliance : int
        Number of training samples per class (default: 20).
    noise_std : float
        Measurement noise standard deviation in Watts (default: 8.0 W).
    random_seed : int
        RNG seed for deterministic reproducibility (default: 8).
    output_path : str or Path, optional
        Target CSV file. Defaults to TRAINING_DATA_PATH.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['step_magnitude', 'appliance'].
    """
    rng = np.random.RandomState(random_seed)
    records = []

    for appliance, nominal_p in APPLIANCE_POWER.items():
        # Generate samples with Gaussian noise
        noise = rng.normal(loc=0.0, scale=noise_std, size=samples_per_appliance)
        samples = np.maximum(10.0, nominal_p + noise)
        for s in samples:
            records.append({"step_magnitude": float(s), "appliance": str(appliance)})

    df = pd.DataFrame(records)
    # Shuffle dataset deterministically
    df = df.sample(frac=1.0, random_state=rng).reset_index(drop=True)

    target_file = Path(output_path) if output_path else TRAINING_DATA_PATH
    target_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_file, index=False)

    return df


class ApplianceClassifier:
    """K-Nearest Neighbors classifier for edge-based NILM appliance disaggregation.

    Maps 1D step magnitude features (|ΔP|) to candidate appliance classes.
    Enforces a maximum distance threshold to reject unknown transient loads.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors for KNN. Default is 1.
    unknown_threshold : float
        Maximum allowable distance in Watts to nearest signature before
        declaring an appliance 'unknown'. Default is 50.0 W.
    """

    def __init__(
        self,
        n_neighbors: int = KNN_NEIGHBORS,
        unknown_threshold: float = KNN_UNKNOWN_THRESHOLD,
    ):
        self.n_neighbors = int(n_neighbors)
        self.unknown_threshold = float(unknown_threshold)
        self.model: KNeighborsClassifier = KNeighborsClassifier(n_neighbors=self.n_neighbors)
        self.is_trained: bool = False
        self.classes_: List[str] = []
        self.training_data_: Optional[pd.DataFrame] = None

    def train(
        self,
        X: Optional[Union[np.ndarray, List[float]]] = None,
        y: Optional[Union[np.ndarray, List[str]]] = None,
        data: Optional[pd.DataFrame] = None,
    ) -> "ApplianceClassifier":
        """Train the KNN classifier on signature power samples.

        Parameters
        ----------
        X : array-like of shape (N,) or (N, 1), optional
            Step magnitude values.
        y : array-like of shape (N,), optional
            Appliance label strings.
        data : pd.DataFrame, optional
            DataFrame containing 'step_magnitude' and 'appliance' columns.

        Returns
        -------
        ApplianceClassifier
            Fitted classifier instance.
        """
        if data is not None:
            self.training_data_ = data.copy()
            x_arr = np.asarray(data["step_magnitude"], dtype=np.float64).reshape(-1, 1)
            y_arr = np.asarray(data["appliance"], dtype=str)
        elif X is not None and y is not None:
            x_arr = np.asarray(X, dtype=np.float64).reshape(-1, 1)
            y_arr = np.asarray(y, dtype=str)
            self.training_data_ = pd.DataFrame({"step_magnitude": x_arr.flatten(), "appliance": y_arr})
        else:
            # Generate or load default training dataset
            if TRAINING_DATA_PATH.exists():
                df = pd.read_csv(TRAINING_DATA_PATH)
            else:
                df = generate_training_signatures()
            self.training_data_ = df.copy()
            x_arr = np.asarray(df["step_magnitude"], dtype=np.float64).reshape(-1, 1)
            y_arr = np.asarray(df["appliance"], dtype=str)

        self.model.fit(x_arr, y_arr)
        self.classes_ = sorted(list(set(y_arr)))
        self.is_trained = True
        return self

    def predict(self, step_watts: Union[float, int]) -> Tuple[str, float, float]:
        """Classify a single power step into an appliance category.

        Parameters
        ----------
        step_watts : float or int
            Signed or unsigned power step in Watts (e.g. +1999 W or -1997 W).

        Returns
        -------
        Tuple[str, float, float]
            (appliance_name, distance_to_signature, similarity_score)
            If distance > unknown_threshold, appliance_name is "unknown".
        """
        if not self.is_trained:
            raise RuntimeError("Classifier must be trained before calling predict().")

        magnitude = abs(float(step_watts))
        x_in = np.array([[magnitude]], dtype=np.float64)

        # Query nearest neighbor distance and index
        distances, indices = self.model.kneighbors(x_in, n_neighbors=1)
        dist = float(distances[0][0])

        # Similarity score: exponential decay with scale 25.0 W (Score in [0.0, 1.0])
        similarity_score = float(np.exp(-dist / 25.0))

        if dist > self.unknown_threshold:
            predicted_label = "unknown"
        else:
            pred_arr = self.model.predict(x_in)
            predicted_label = str(pred_arr[0])

        return predicted_label, dist, similarity_score

    def predict_batch(
        self,
        step_watts_list: Union[List[float], np.ndarray, pd.Series],
    ) -> List[Tuple[str, float, float]]:
        """Classify an iterable of step magnitudes."""
        return [self.predict(val) for val in step_watts_list]

    def get_training_data(self) -> pd.DataFrame:
        """Retrieve the training dataset used by this classifier."""
        if self.training_data_ is not None:
            return self.training_data_
        if TRAINING_DATA_PATH.exists():
            return pd.read_csv(TRAINING_DATA_PATH)
        return generate_training_signatures()

    def evaluate_validation(
        self,
        test_size: float = 0.2,
        random_state: int = RANDOM_SEED,
    ) -> Dict[str, Any]:
        """Perform train/test validation split and cross-validation on signature dataset.

        Returns
        -------
        dict
            Validation metrics (accuracy, precision, recall, f1, cv_scores, confusion_matrix).
        """
        df = self.get_training_data()
        X = df[["step_magnitude"]].values
        y = df["appliance"].values

        # Stratified Train/Test Split (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        val_model = KNeighborsClassifier(n_neighbors=self.n_neighbors)
        val_model.fit(X_train, y_train)
        y_pred = val_model.predict(X_test)

        labels = sorted(list(set(y)))
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        # 5-Fold Stratified Cross-Validation on entire signature pool
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(val_model, X, y, cv=cv)

        return {
            "validation_accuracy": acc,
            "validation_precision": prec,
            "validation_recall": rec,
            "validation_f1": f1,
            "cv_scores": cv_scores.tolist(),
            "cv_mean_accuracy": float(np.mean(cv_scores)),
            "confusion_matrix": cm,
            "labels": labels,
            "test_true": y_test.tolist(),
            "test_pred": y_pred.tolist(),
        }

    def save(self, filepath: Optional[Union[str, Path]] = None) -> Path:
        """Persist the trained KNN model and metadata to disk using joblib."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained classifier.")
        out_path = Path(filepath) if filepath else MODEL_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "n_neighbors": self.n_neighbors,
            "unknown_threshold": self.unknown_threshold,
            "classes": self.classes_,
            "training_data": self.training_data_,
        }
        joblib.dump(payload, out_path)
        return out_path.resolve()

    def load(self, filepath: Optional[Union[str, Path]] = None) -> "ApplianceClassifier":
        """Load a persisted KNN model from disk."""
        in_path = Path(filepath) if filepath else MODEL_PATH
        if not in_path.exists():
            raise FileNotFoundError(f"Model file not found at: {in_path}")
        payload = joblib.load(in_path)
        self.model = payload["model"]
        self.n_neighbors = payload["n_neighbors"]
        self.unknown_threshold = payload["unknown_threshold"]
        self.classes_ = payload["classes"]
        self.training_data_ = payload.get("training_data")
        self.is_trained = True
        return self


def classify_events(
    events: Union[List[StepEvent], pd.DataFrame],
    classifier: Optional[ApplianceClassifier] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Classify Phase 3 detected power step events into appliance names.

    Parameters
    ----------
    events : List[StepEvent] or pd.DataFrame
        Detected events from Phase 3.
    classifier : ApplianceClassifier, optional
        Trained classifier instance. If None, instantiates and trains one.
    output_path : str or Path, optional
        Target CSV path. Defaults to CLASSIFIED_EVENTS_PATH.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['second', 'timestamp', 'event_type', 'step_watts', 'step_magnitude',
         'aggregate_power', 'appliance', 'distance', 'similarity_score']
    """
    if classifier is None or not classifier.is_trained:
        clf = ApplianceClassifier()
        clf.train()
    else:
        clf = classifier

    # Format events into DataFrame if passed as StepEvent list
    if isinstance(events, list):
        records = [e.to_dict() for e in events]
        df = pd.DataFrame(records)
    else:
        df = events.copy()

    if df.empty:
        cols = [
            "second", "timestamp", "event_type", "step_watts", "step_magnitude",
            "aggregate_power", "appliance", "distance", "similarity_score"
        ]
        return pd.DataFrame(columns=cols)

    # Compute classification features
    magnitudes = np.abs(df["step_watts"].values)
    appliances = []
    distances = []
    similarities = []

    for mag in magnitudes:
        app, dist, sim = clf.predict(mag)
        appliances.append(app)
        distances.append(round(dist, 2))
        similarities.append(round(sim, 4))

    classified_df = df.copy()
    classified_df["step_magnitude"] = magnitudes
    classified_df["appliance"] = appliances
    classified_df["distance"] = distances
    classified_df["similarity_score"] = similarities

    out_cols = [
        "second", "timestamp", "event_type", "step_watts", "step_magnitude",
        "aggregate_power", "appliance", "distance", "similarity_score"
    ]
    classified_df = classified_df[out_cols].sort_values(by="second").reset_index(drop=True)

    out_file = Path(output_path) if output_path else CLASSIFIED_EVENTS_PATH
    out_file.parent.mkdir(parents=True, exist_ok=True)
    classified_df.to_csv(out_file, index=False)

    return classified_df


def evaluate_classification(
    classified_df: pd.DataFrame,
    tolerance: int = 5,
) -> Dict[str, Any]:
    """Evaluate predicted appliance labels against simulator ground-truth transitions.

    Reuses Phase 3 event matching to pair each detected event with its ground-truth
    source, then evaluates classification accuracy on matched events.

    Parameters
    ----------
    classified_df : pd.DataFrame
        Classified events table.
    tolerance : int
        Matching tolerance in seconds (default: 5 s).

    Returns
    -------
    dict
        Classification metrics, per-appliance report, and match records.
    """
    true_events = generate_ground_truth_events()

    # Reconstruct StepEvents for matching
    det_events = []
    for _, row in classified_df.iterrows():
        det_events.append(
            StepEvent(
                second=int(row["second"]),
                timestamp=str(row["timestamp"]),
                event_type=str(row["event_type"]),
                step_watts=float(row["step_watts"]),
                aggregate_power=float(row["aggregate_power"]),
                appliance=str(row["appliance"]),
            )
        )

    detection_eval = evaluate_detection(det_events, true_events, tolerance=tolerance)
    matches = detection_eval["matches"]

    # Match each classified row with matched true event
    y_true = []
    y_pred = []
    match_details = []

    for m in matches:
        sec = m["detected_second"]
        row = classified_df[classified_df["second"] == sec].iloc[0]
        pred_app = str(row["appliance"])
        true_app = str(m["appliance"])
        y_true.append(true_app)
        y_pred.append(pred_app)
        match_details.append({
            "second": sec,
            "event_type": m["event_type"],
            "step_watts": float(row["step_watts"]),
            "predicted_appliance": pred_app,
            "true_appliance": true_app,
            "correct": pred_app == true_app,
            "distance": float(row["distance"]),
            "similarity_score": float(row["similarity_score"]),
        })

    appliance_labels = sorted(list(APPLIANCE_POWER.keys()))
    acc = accuracy_score(y_true, y_pred) if y_true else 0.0
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0) if y_true else 0.0
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0) if y_true else 0.0
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) if y_true else 0.0

    report = classification_report(y_true, y_pred, labels=appliance_labels, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=appliance_labels, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=appliance_labels)

    unknown_count = sum(1 for p in y_pred if p == "unknown")
    correct_count = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "total_classified": len(classified_df),
        "correct_predictions": correct_count,
        "unknown_predictions": unknown_count,
        "confusion_matrix": cm,
        "labels": appliance_labels,
        "classification_report": report,
        "classification_report_text": report_text,
        "match_details": match_details,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Plot and save confusion matrix heatmap."""
    out = Path(output_path) if output_path else CONFUSION_MATRIX_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        title="KNN Appliance Classification Confusion Matrix (Phase 4)",
        ylabel="True Appliance",
        xlabel="Predicted Appliance",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    # Annotate numbers in each cell
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()


def plot_appliance_signatures(
    training_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Visualize 1D appliance power signatures and nominal reference levels."""
    out = Path(output_path) if output_path else SIGNATURES_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)

    appliances = sorted(list(APPLIANCE_POWER.keys()), key=lambda k: APPLIANCE_POWER[k])
    colors = {
        "fridge": "#10b981",
        "tv": "#8b5cf6",
        "washer": "#f59e0b",
        "microwave": "#ec4899",
        "kettle": "#ef4444",
    }

    y_positions = {app: idx for idx, app in enumerate(appliances)}

    # Plot scatter of training samples
    for app in appliances:
        subset = training_df[training_df["appliance"] == app]["step_magnitude"].values
        y_val = y_positions[app]
        ax.scatter(
            subset,
            [y_val] * len(subset),
            color=colors.get(app, "#3b82f6"),
            alpha=0.6,
            edgecolors="none",
            s=40,
            label=f"{app} samples ({len(subset)})",
        )
        # Mark nominal signature
        nominal = APPLIANCE_POWER[app]
        ax.scatter(
            [nominal],
            [y_val],
            color="black",
            marker="|",
            s=250,
            linewidths=2.5,
            zorder=10,
        )
        ax.annotate(
            f"Nominal: {nominal:.0f} W",
            xy=(nominal, y_val),
            xytext=(nominal, y_val + 0.25),
            fontsize=8.5,
            fontweight="bold",
            ha="center",
        )

    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels([app.upper() for app in appliances], fontweight="semibold")
    ax.set_xlabel("Step Magnitude |ΔP| (Watts)", fontsize=10)
    ax.set_title("Appliance Power Signatures & Training Sample Distribution (Phase 4)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.set_xlim(0, 2200)
    ax.set_ylim(-0.5, len(appliances) - 0.5 + 0.4)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()


def plot_classified_events(
    signal: Union[np.ndarray, pd.Series],
    classified_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Visualize preprocessed power stream with identified appliance annotations."""
    arr = np.asarray(signal, dtype=np.float64)
    seconds = np.arange(len(arr))

    out = Path(output_path) if output_path else CLASSIFIED_PLOT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 6.5), dpi=150)

    ax.plot(seconds, arr, color="#64748b", linewidth=0.9, alpha=0.8, label="Aggregate Load (Preprocessed)")

    colors = {
        "fridge": "#10b981",
        "tv": "#8b5cf6",
        "washer": "#f59e0b",
        "microwave": "#ec4899",
        "kettle": "#ef4444",
        "unknown": "#94a3b8",
    }

    # Plot event markers by appliance
    for app in classified_df["appliance"].unique():
        sub = classified_df[classified_df["appliance"] == app]
        ax.scatter(
            sub["second"],
            sub["aggregate_power"],
            color=colors.get(app, "#3b82f6"),
            s=80,
            zorder=5,
            label=f"{app.upper()} ({len(sub)} events)",
        )

    # Annotate events
    for _, row in classified_df.iterrows():
        sec = row["second"]
        pwr = row["aggregate_power"]
        app = row["appliance"].upper()
        ev_type = row["event_type"]
        step = row["step_watts"]
        sign_str = f"+{step:.0f}W" if step > 0 else f"{step:.0f}W"

        y_off = 130 if ev_type == "ON" else -180
        ax.annotate(
            f"{app} {ev_type}\n({sign_str})",
            xy=(sec, pwr),
            xytext=(sec, min(3700, max(50, pwr + y_off))),
            fontsize=7,
            fontweight="bold",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.6, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.85),
        )

    ax.set_title("NILM Phase 4: KNN Appliance Classification on Preprocessed Stream", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (seconds)", fontsize=10)
    ax.set_ylabel("Power (Watts)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", framealpha=0.9, ncol=2)
    ax.set_xlim(0, len(arr))
    ax.set_ylim(bottom=0, top=max(arr) * 1.15)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out.resolve()
