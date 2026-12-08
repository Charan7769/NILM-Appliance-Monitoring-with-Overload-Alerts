"""Configuration parameters for NILM synthetic data generation (Phase 1).

Case Study 08 — Non-Intrusive Appliance Load Monitoring (NILM)
with Overload and Left-On Alerts.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Sampling & Duration
SAMPLE_RATE: int = 1  # 1 sample / second (1 Hz)
DURATION: int = 3600  # 3600 seconds (1 hour)
RANDOM_SEED: int = 8  # Fixed random seed for reproducibility

# Base household continuous electrical load (Watts)
BASE_LOAD: float = 60.0

# Gaussian measurement noise
NOISE_MEAN: float = 0.0
NOISE_STD: float = 6.0  # Standard deviation of 6 W

# Appliance rated active power (Watts)
APPLIANCE_POWER: Dict[str, float] = {
    "fridge": 120.0,
    "tv": 180.0,
    "washer": 500.0,
    "microwave": 1200.0,
    "kettle": 2000.0,
}

# Appliance activation intervals (seconds, [start, end))
# fridge: 30 to 900 s, 1560 to 2100 s, 2750 to 3200 s
# tv: 400 to 2800 s
# washer: 950 to 1500 s
# microwave: 2600 to 2720 s
# kettle: 1800 to 1980 s, 2650 to 2700 s, 3000 to 3300 s
APPLIANCE_SCHEDULES: Dict[str, List[Tuple[int, int]]] = {
    "fridge": [
        (30, 900),
        (1560, 2100),
        (2750, 3200),
    ],
    "tv": [
        (400, 2800),
    ],
    "washer": [
        (950, 1500),
    ],
    "microwave": [
        (2600, 2720),
    ],
    "kettle": [
        (1800, 1980),
        (2650, 2700),
        (3000, 3300),
    ],
}

# Standard column names
TIMESTAMP_COL: str = "timestamp"
SECOND_COL: str = "second"
AGGREGATE_COL: str = "aggregate_power"

# Phase 2 Preprocessing Parameters
MEDIAN_WINDOW: int = 5   # Window size for median filtering (must be positive odd integer)
SETTLED_WINDOW: int = 3  # Window size for local settled power estimation

# Phase 3 Step Detection Parameters
STEP_THRESHOLD: float = 70.0       # Minimum step magnitude in Watts to trigger event
COOLDOWN_SECONDS: int = 8          # Suppress duplicate detections for 8 seconds after an event
PREVIOUS_WINDOW: int = 3           # Historical window (seconds) to evaluate pre-transition power
EVENT_MATCH_TOLERANCE: int = 5     # Matching tolerance (seconds) against ground-truth transitions

# Phase 4 KNN Appliance Classification Parameters
KNN_NEIGHBORS: int = 1                     # Nearest neighbor count (K=1 for 1D signature matching)
TRAINING_SAMPLES_PER_APPLIANCE: int = 20   # Synthetic training samples per appliance class
TRAINING_NOISE_STD: float = 8.0            # Measurement jitter std dev for training signatures (Watts)
KNN_UNKNOWN_THRESHOLD: float = 50.0        # Max allowable distance to signature before declaring 'unknown'

# Phase 5 Appliance State Tracking & Cycle Pairing Parameters
APPLIANCES: List[str] = [
    "fridge",
    "tv",
    "washer",
    "microwave",
    "kettle",
]
STATE_ON: str = "ON"
STATE_OFF: str = "OFF"
CYCLE_STATUS_COMPLETED: str = "completed"
CYCLE_STATUS_OPEN: str = "open"

# Phase 6 Energy & Runtime Accounting Parameters
ENERGY_TARGET_ERROR_PERCENT: float = 5.0   # Target maximum error margin (%) against ground truth

# Phase 7 Alert Engine Parameters
OVERLOAD_THRESHOLD_W: float = 3000.0
OVERLOAD_RESET_THRESHOLD_W: float = 2800.0
KETTLE_LEFT_ON_THRESHOLD_SECONDS: int = 240
KETTLE_APPLIANCE: str = "kettle"
ALERT_STATUS_ACTIVE: str = "ACTIVE"
ALERT_STATUS_CLEARED: str = "CLEARED"
ALERT_TYPE_OVERLOAD: str = "OVERLOAD"
ALERT_TYPE_KETTLE_LEFT_ON: str = "KETTLE_LEFT_ON"
ALERT_SEVERITY_WARNING: str = "WARNING"
ALERT_SEVERITY_CRITICAL: str = "CRITICAL"
ALERTS_OUTPUT_PATH: Path = OUTPUTS_DIR / "alerts.csv"
ALERTS_PLOT_PATH: Path = OUTPUTS_DIR / "alerts_timeline.png"
OVERLOAD_PLOT_PATH: Path = OUTPUTS_DIR / "overload_power.png"

# Phase 8 System Evaluation Parameters
EVALUATION_SUMMARY_PATH: Path = OUTPUTS_DIR / "evaluation_summary.csv"
APPLIANCE_EVALUATION_PATH: Path = OUTPUTS_DIR / "appliance_evaluation.csv"
ALERT_EVALUATION_PATH: Path = OUTPUTS_DIR / "alert_evaluation.csv"
EVALUATION_REPORT_PATH: Path = OUTPUTS_DIR / "final_evaluation_report.md"
EVALUATION_METRICS_PLOT_PATH: Path = OUTPUTS_DIR / "evaluation_metrics.png"
ENERGY_ERROR_PLOT_PATH: Path = OUTPUTS_DIR / "energy_error_by_appliance.png"
ALERT_PERFORMANCE_PLOT_PATH: Path = OUTPUTS_DIR / "alert_performance.png"
EVALUATION_CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "evaluation_confusion_matrix.png"

# Directory & Model Paths
MODEL_DIR: Path = BASE_DIR / "models"
MODEL_PATH: Path = MODEL_DIR / "knn_appliance_classifier.joblib"
TRAINING_DATA_PATH: Path = DATA_DIR / "training_signatures.csv"
CLASSIFIED_EVENTS_PATH: Path = OUTPUTS_DIR / "classified_events.csv"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "knn_confusion_matrix.png"
SIGNATURES_PLOT_PATH: Path = OUTPUTS_DIR / "appliance_signatures.png"
CLASSIFIED_PLOT_PATH: Path = OUTPUTS_DIR / "classified_events.png"
CYCLES_OUTPUT_PATH: Path = OUTPUTS_DIR / "appliance_cycles.csv"
STATE_LOG_OUTPUT_PATH: Path = OUTPUTS_DIR / "appliance_state_log.csv"
STATES_PLOT_PATH: Path = OUTPUTS_DIR / "appliance_states.png"
ENERGY_CYCLES_OUTPUT_PATH: Path = OUTPUTS_DIR / "appliance_energy_cycles.csv"
ENERGY_SUMMARY_OUTPUT_PATH: Path = OUTPUTS_DIR / "appliance_energy_summary.csv"
ENERGY_PLOT_PATH: Path = OUTPUTS_DIR / "appliance_energy.png"
ENERGY_COMPARISON_PLOT_PATH: Path = OUTPUTS_DIR / "appliance_energy_comparison.png"

# Output file paths
DEFAULT_CSV_PATH: Path = DATA_DIR / "generated_data.csv"
DEFAULT_PLOT_PATH: Path = OUTPUTS_DIR / "aggregate_power.png"
PREPROCESSED_PLOT_PATH: Path = OUTPUTS_DIR / "preprocessed_power.png"
DETECTED_EVENTS_CSV_PATH: Path = OUTPUTS_DIR / "detected_events.csv"
STEP_DETECTION_PLOT_PATH: Path = OUTPUTS_DIR / "step_detection.png"
