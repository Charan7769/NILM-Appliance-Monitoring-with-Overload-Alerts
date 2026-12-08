# Case Study 08 — Non-Intrusive Appliance Load Monitoring (NILM) with Overload and Left-On Alerts

## Phase 1: Project Setup & Synthetic Data Generation

### 1. What is NILM?
**Non-Intrusive Load Monitoring (NILM)** is an edge-computing technique that disaggregates a single total household electricity meter reading into individual appliance power consumption profiles. Rather than installing individual smart plugs on every device (intrusive monitoring), NILM uses a single sensor at the electrical main panel and mathematical/machine-learning algorithms to detect device state changes and power draw signatures.

---

### 2. What Phase 1 Implements
Phase 1 establishes the reproducible simulation baseline for the entire NILM edge-computing project:
- Realistic ground-truth active power profiles for five typical household appliances.
- Baseline household standby power (continuous 60 W load).
- Measurement noise modeling via zero-mean Gaussian distribution ($\sigma = 6$ W).
- Reproducible pseudo-random sequence generation using fixed seed `8`.
- 1-hour aggregate load stream sampled at 1 Hz (exactly 3,600 data points).
- Automated dataset export to CSV (`data/generated_data.csv`) and reload utilities.
- Publication-quality visualization output (`outputs/aggregate_power.png`).
- Automated verification test suite using `pytest`.

---

### 3. The Five Household Appliances
The simulation models five appliances with distinct rated power signatures and duty cycles:

| Appliance | Rated Power (W) | Scheduled Active Intervals (seconds) | Notes / Behavior |
| :--- | :--- | :--- | :--- |
| **Fridge** | 120 W | `[30, 900)`, `[1560, 2100)`, `[2750, 3200)` | Periodic compressor cycling |
| **TV** | 180 W | `[400, 2800)` | Long continuous evening viewing |
| **Washer** | 500 W | `[950, 1500)` | Medium-load motor/cycle operation |
| **Microwave** | 1200 W | `[2600, 2720)` | Short high-intensity heating burst |
| **Kettle** | 2000 W | `[1800, 1980)`, `[2650, 2700)`, `[3000, 3300)` | High resistive load; last interval is extended (300 s) for future left-on alert demonstration |

---

### 4. Synthetic Data Generation Model
For each second $t \in [0, 3599]$:

$$\text{aggregate\_power}(t) = \sum_{i=1}^{5} P_i(t) + P_{\text{base}} + \epsilon(t)$$

Where:
- $P_i(t)$: Ground-truth active power for appliance $i$ at second $t$ ($P_i$ when active, $0$ when inactive).
- $P_{\text{base}} = 60.0\text{ W}$: Baseline continuous household draw (clock radios, router, standby vampire power).
- $\epsilon(t) \sim \mathcal{N}(0, 6^2)$: Gaussian sensor noise with mean $0$ and standard deviation $6\text{ W}$.
- Random seed: $8$.

---

### 5. Dataset Structure
The dataset is structured as a table containing exactly **3,600 rows** and **8 columns**:

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `timestamp` | `string` (`YYYY-MM-DD HH:MM:SS`) | Timestamp beginning at `2026-01-01 00:00:00` |
| `second` | `integer` (`0` to `3599`) | Elapsed simulation second |
| `aggregate_power`| `float` | Total household power reading in Watts |
| `fridge_power` | `float` | Ground-truth fridge power (0.0 or 120.0 W) |
| `tv_power` | `float` | Ground-truth TV power (0.0 or 180.0 W) |
| `washer_power` | `float` | Ground-truth washing machine power (0.0 or 500.0 W) |
| `microwave_power`| `float` | Ground-truth microwave power (0.0 or 1200.0 W) |
| `kettle_power` | `float` | Ground-truth electric kettle power (0.0 or 2000.0 W) |

---

### 6. Installation & Environment Setup

Ensure Python 3.10+ is installed:

```bash
cd nilm-edge
pip install -r requirements.txt
```

---

### 7. How to Generate the Dataset & Visualization

Run the main application script:

```bash
python3 app.py
```

This will:
1. Generate the 3600-sample dataset.
2. Save the output to `data/generated_data.csv`.
3. Verify data integrity by reloading the file.
4. Render the power stream plot to `outputs/aggregate_power.png`.

---

### 8. How to Run the Test Suite

Run `pytest` to execute all verification tests:

```bash
pytest -v tests/test_simulator.py
```

The test suite validates:
1. Exact row count (3600 samples).
2. Presence and power ratings of all five appliances.
3. Aggregate power computation and boundaries.
4. Base load persistence (60 W offset).
5. Exact adherence to configured appliance activation schedules.
6. Deterministic reproducibility via random seed `8`.

---

## Phase 2 — Data Preprocessing

### 1. Why Preprocessing is Required
Raw electrical power streams captured at the household service entrance inherently suffer from high-frequency Gaussian measurement noise ($\sigma = 6$ W), minor ADC sampling jitter, and sporadic transmission spikes. If raw signals are fed directly into a step detector:
- Random $\pm 18\text{ W}$ noise excursions trigger false-positive transition events.
- Settled power levels cannot be accurately quantified from a single noisy sample.
- Event start/stop timestamps become fuzzy and ambiguous.

Preprocessing cleans the signal locally before event detection without introducing computational overhead incompatible with edge devices.

---

### 2. What Median Smoothing Does
Linear low-pass filters (such as moving average or Gaussian convolution) blur and slope sharp vertical step edges, converting instantaneous appliance switching into multi-second ramps. 

In contrast, a **Median Filter** replaces each sample with the median of its $W$-element local neighborhood:

$$y[t] = \text{median}\big(x[t - k], \dots, x[t], \dots, x[t + k]\big), \quad k = \lfloor W / 2 \rfloor$$

**Key Properties:**
- **Step-Edge Preservation:** Preserves ideal step discontinuities without smearing or overshoot.
- **Impulse Noise Rejection:** Completely eliminates isolated noise spikes narrower than $\lfloor W / 2 \rfloor$ samples.
- **Boundary Handling:** Uses edge-reflection / nearest-neighbor clamping so that signal length ($N = 3600$) is strictly preserved.

---

### 3. Why Excessive Smoothing is Avoided
Setting an overly large filter window (e.g., $W \ge 21$) would filter out brief legitimate appliance cycles (such as a 5-second kettle burst or quick compressor restart). 

A window of **`MEDIAN_WINDOW = 5`** ($5$ seconds at $1$ Hz):
- Eliminates $1$–$2$ sample sensor spikes.
- Reduces steady-state noise variance by $\approx 69.8\%$.
- Leaves 1-minute to 40-minute appliance runs completely undistorted.

---

### 4. What Settled Power Estimation Means
Appliance motors and heating elements often experience initial inrush or stabilization transients. The **Settled Power Estimator** (`calculate_settled_mean` with `SETTLED_WINDOW = 3`):
- Calculates the mean power across a localized window centered around a candidate state.
- Clamps boundaries safely at signal extremes ($t = 0$, $t = 3599$) without injecting artificial zero or padding artifacts.
- Supplies robust pre-event and post-event baselines for `calculate_step(prev_values, curr_values)`.

---

### 5. How Preprocessing Supports Edge Analytics
- **Low Memory Footprint:** Operates with $O(1)$ state per point using a sliding circular buffer or array view.
- **Deterministic Latency:** Fixed window computation ($W=5$) executes in constant time per sample, ideal for microcontroller/embedded Linux deployments (Raspberry Pi, ESP32 gateway).
- **Fault-Tolerant:** Automatically detects and linearly interpolates missing NaN values and clamps infinite values.

---

### 6. Preparation for Phase 3 Step Detection
Phase 2 outputs a pristine 1 Hz time series (`outputs/preprocessed_power.png`) where:
1. Baseline continuous load is steady at $\approx 60.0$ W (residual std $< 5.8$ W).
2. All major switching steps are intact (Fridge: $+120$ W, TV: $+180$ W, Washer: $+500$ W, Microwave: $+1200$ W, Kettle: $+2000$ W).
3. The helper `calculate_step()` provides the exact math required for streaming threshold-based step event detection in Phase 3.

---

### 7. How to Run Phase 2 Pipeline & Tests

Execute the complete end-to-end pipeline:
```bash
python3 app.py
```

Run both Phase 1 and Phase 2 test suites:
```bash
pytest -v tests/
```
Expected output: **17 passed** (7 Phase 1 tests + 10 Phase 2 tests).

---

## Phase 3 — Streaming Step Detection

### 1. What is an Appliance Power Step?
An appliance power step is an abrupt change in electrical active power consumption caused when an individual household appliance switches state:
- **ON Transition (Positive Step):** Power jumps upwards by $+\Delta P$ Watts as an appliance energizes (e.g., $+120$ W for fridge compressor, $+2000$ W for kettle).
- **OFF Transition (Negative Step):** Power drops downwards by $-\Delta P$ Watts when the device ceases operation.

In aggregate power $P_{\text{agg}}(t)$, these transitions appear as quasi-instantaneous step edges superimposed on the ongoing baseline and other concurrent loads.

---

### 2. Detection Method & Thresholding
To distinguish genuine appliance transitions from sensor noise and minor continuous load variations, the detector evaluates the step difference between a pre-event window and a post-event settled window:

$$\Delta P = \bar{P}_{\text{settled}} - \bar{P}_{\text{previous}} = \text{mean}(P[i + 3 : i + 6]) - \text{mean}(P[i - 3 : i])$$

- **Threshold (`STEP_THRESHOLD = 70.0` W):** Only transitions exceeding $70$ W trigger an event. Since sensor noise is $\sigma \approx 6.0$ W and base load fluctuations are minimal, $70$ W sits comfortably above the noise floor while reliably capturing the smallest target appliance (Fridge: $120$ W).

---

### 3. Temporal Cooldown (`COOLDOWN_SECONDS = 8` s)
Following any confirmed event detection, additional detections are suppressed for an 8-second refractory period:
- Prevents multi-triggering from transitional inrush curves or multi-sample rise times.
- Avoids duplicate event registration across the 6-sample settling window.
- Mirrors industrial edge firmware implementations.

---

### 4. Settled Power Estimation & Detection Latency
Appliance elements (motors, coils) experience transient inrush behavior before reaching steady-state draw. By sampling the future reference window $3$ seconds after the edge ($[i + 3 : i + 6]$), the detector measures true settled wattage rather than temporary inrush spikes.
- **Detection Latency:** In a streaming edge environment, this introduces a deterministic $\approx 6$-second look-ahead/settling delay before an event is emitted.

---

### 5. Separation of Concerns: Step Detection vs. Appliance Classification
Phase 3 strictly performs **event segmentation and magnitude estimation**:
- Output: `(second=1799, event_type="ON", step_watts=+1999.54 W)`
- It does **NOT** assign appliance labels (e.g., "Kettle" or "Microwave").
- Appliance identification is deferred entirely to **Phase 4 (KNN Classification)**, which will classify steps based on signature active power.

---

### 6. Ground-Truth Matching & Performance Metrics
Evaluation is performed offline against simulator schedules via `src/metrics.py` (strictly isolated from the detector during execution):
- **Tolerance (`EVENT_MATCH_TOLERANCE = ±5` seconds):** A detected event is considered a True Positive (TP) if its event type matches and $|t_{\text{detected}} - t_{\text{true}}| \le 5\text{ s}$.
- **One-to-One Matching:** Each ground-truth transition can match at most one detected event.
- **Metrics Evaluated:**
  - $\text{Precision} = \frac{TP}{TP + FP} = 100.0\%$
  - $\text{Recall} = \frac{TP}{TP + FN} = 100.0\%$
  - $\text{F1 Score} = \frac{2 \cdot P \cdot R}{P + R} = 100.0\%$

---

### 7. How to Run Phase 3 Pipeline & Tests

Execute the full end-to-end pipeline (Phases 1–3):
```bash
python3 app.py
```

Run all unit tests across Phases 1, 2, and 3:
```bash
pytest -v tests/
```
Expected output: **31 passed** (7 Phase 1 + 10 Phase 2 + 14 Phase 3 tests).

---

## Phase 4 — KNN Appliance Classification

### 1. Why Step Magnitude Identifies Appliances
Each electrical appliance has a characteristic rated active power draw determined by its internal physical components (heating coils, compressor motors, power supplies, magnetrons). When an appliance switches on or off, it induces an abrupt jump or drop in total household power equal to its rated wattage.

By extracting the **step magnitude** in Phase 3 ($|\Delta P|$ in Watts), the NILM system acquires a 1D feature that maps directly to the specific appliance signature.

---

### 2. Nominal Appliance Signatures
The five monitored appliances exhibit distinct power signatures:

| Appliance | Rated Power ($P_{\text{nom}}$) | Description / Load Nature | Typical $|\Delta P|$ Range |
| :--- | :--- | :--- | :--- |
| **Fridge** | **120.0 W** | Cyclic compressor motor | $110\text{ W} - 130\text{ W}$ |
| **TV** | **180.0 W** | Entertainment display electronics | $170\text{ W} - 190\text{ W}$ |
| **Washer** | **500.0 W** | Washing machine motor/drum | $480\text{ W} - 520\text{ W}$ |
| **Microwave** | **1200.0 W** | High-power cooking magnetron | $1180\text{ W} - 1220\text{ W}$ |
| **Kettle** | **2000.0 W** | High resistive heating element | $1970\text{ W} - 2030\text{ W}$ |

---

### 3. Training-Data Generation (`data/training_signatures.csv`)
To train the classifier without overfitting to exact theoretical numbers, synthetic training data is generated with Gaussian measurement noise:
- **Samples per class:** $20$ samples per appliance ($100$ total samples).
- **Noise injection:** $\sigma = 8.0\text{ W}$ (Normal distribution, seed = $8$).
- **Features:** `step_magnitude` ($|\Delta P|$) and `appliance` label.

---

### 4. K-Nearest Neighbors Algorithm ($K = 1$)
The classifier employs `sklearn.neighbors.KNeighborsClassifier(n_neighbors=1)`:
- In 1D step-magnitude space, $K=1$ assigns any incoming event to the nearest signature cluster with deterministic $O(1)$ decision boundaries.
- Boundaries cleanly bisect the gaps between appliance classes (e.g. boundary between Fridge $120$W and TV $180$W is at $150$W; boundary between Washer $500$W and Microwave $1200$W is at $850$W).

---

### 5. Absolute Magnitude Invariance for ON and OFF Events
Both ON (positive) and OFF (negative) transitions share the same physical magnitude:
- Phase 3 detects: $+1999\text{ W} \implies |\Delta P| = 1999\text{ W} \implies$ **Kettle ON**
- Phase 3 detects: $-1997\text{ W} \implies |\Delta P| = 1997\text{ W} \implies$ **Kettle OFF**

Using `step_magnitude = abs(step_watts)` enables a single, unified classifier to identify appliances for both turn-on and turn-off operations.

---

### 6. Unknown Appliance Handling (`KNN_UNKNOWN_THRESHOLD = 50.0` W)
To prevent the edge device from misclassifying anomalous or unmonitored devices (e.g., an $800$W toaster or $3500$W HVAC), an unknown distance threshold is enforced:
- If $\min(\text{distance}) > 50.0\text{ W}$, the event is categorized as `"unknown"`.
- Valid appliance steps are within $1$–$7\text{ W}$ of nominal signatures and are never rejected.

---

### 7. Validation Methodology & Cross-Validation
- **Stratified 80/20 Train/Test Split:** Evaluates generalization on held-out signatures.
- **5-Fold Cross-Validation:** Achieves **$100.0\%$ mean accuracy** across all folds ($100.0\%, 100.0\%, 100.0\%, 100.0\%, 100.0\%$).
- **Phase 3 Benchmark Evaluation:** Classified all $18$ detected events with **$100.0\%$ accuracy** ($18/18$ correct, $0$ unknown).

---

### 8. Output Visualizations & Artifacts
1. **Confusion Matrix:** `outputs/knn_confusion_matrix.png` (Diagonal dominance, 0 off-diagonal errors).
2. **Appliance Signatures Distribution:** `outputs/appliance_signatures.png` (Visualizes cluster separation).
3. **Classified Stream Plot:** `outputs/classified_events.png` (Stream annotated with appliance names).
4. **Classified Events CSV:** `outputs/classified_events.csv` (Columns: `second`, `timestamp`, `event_type`, `step_watts`, `step_magnitude`, `aggregate_power`, `appliance`, `distance`, `similarity_score`).
5. **Saved Model:** `models/knn_appliance_classifier.joblib`.

---

### 9. How to Run Phase 4 Pipeline & Tests

Execute full pipeline (Phases 1–4):
```bash
python3 app.py
```

Run entire test suite:
```bash
pytest -v tests/
```
Expected output: **59 passed** (7 Phase 1 + 10 Phase 2 + 14 Phase 3 + 28 Phase 4 tests).

---

## Phase 5 — Appliance State Tracking & Cycle Pairing

### 1. What State Tracking Does
Phase 4 produces independent appliance switching events (`fridge ON`, `kettle OFF`, etc.). However, understanding household energy dynamics requires tracking operational continuity:
- Knowing at any instant which appliances are currently energised (`STATE_ON`).
- Pairing turn-on events with turn-off events into discrete, auditable **operational cycles**.
- Accurately estimating device runtime without invasive per-plug telemetry.

The `ApplianceStateTracker` implements a discrete-event finite state machine for every monitored device (`fridge`, `tv`, `washer`, `microwave`, `kettle`).

---

### 2. How ON/OFF Events are Paired
Incoming classified events are sorted chronologically by timestamp (`second`):
1. **ON Transition:**
   - If the appliance is currently `OFF`, its state transitions to `ON`.
   - An active cycle is initiated, storing `on_second`, `on_timestamp`, and `detected_power`.
   - Its sequential `activation_count` increments.
2. **OFF Transition:**
   - If an active cycle exists, the cycle is closed with `off_second` and `off_timestamp`.
   - Operational runtime is computed:
     $$\text{runtime\_seconds} = \text{off\_second} - \text{on\_second}$$
   - The cycle status is marked as `completed` and added to cycle records.
   - Appliance state resets to `OFF`.

---

### 3. How Repeated Cycles are Handled
Appliances with recurring duty cycles (such as the Refrigerator's periodic compressor cooling or the Electric Kettle's multiple boil sessions) are tracked as independent sequential activations:
- Each cycle receives an immutable unique identifier: `<appliance>_<activation_number:03d>` (e.g., `kettle_001`, `kettle_002`, `kettle_003`).
- Cycles are never merged or averaged together; each records its distinct duration and activation timestamp.

---

### 4. Edge Fault Tolerance & Anomalous Events
The tracker safely quarantines anomalies without crashing:
- **Unmatched OFF (`unmatched_off`):** An OFF event arriving when the appliance is already OFF is recorded as an anomaly; the state remains OFF.
- **Duplicate ON (`duplicate_on`):** An ON event arriving when the appliance is already ON does not overwrite the original cycle's start time, preventing timing truncation.
- **Unknown Appliance (`unknown_appliance`):** Events rejected by the KNN classifier (`appliance == 'unknown'`) are quarantined without mutating appliance states.
- **Open Cycles (`cycle_status = 'open'`):** If an appliance remains ON at the end of the monitoring stream, the cycle is recorded with `off_second = None` and `runtime_seconds = None` (critical for future left-on alerting).

---

### 5. Benchmark Performance on 1-Hour Synthetic Stream
On the 1-hour household simulation (18 classified events):
- **Completed Cycles:** **9 cycles** (3 Fridge, 1 TV, 1 Washer, 1 Microwave, 3 Kettle).
- **Open Cycles:** **0**.
- **Unmatched OFF / Duplicate ON / Unknown Events:** **0**.
- **Cycle Matching Rate:** **9 / 9 (100.0%)** against ground-truth schedules.
- **Mean Runtime Error:** **0.89 seconds** (Maximum error: $2.0\text{ s}$).

#### Detected Appliance Cycles Summary

| Cycle ID | Appliance | ON (s) | OFF (s) | Runtime (s) | Detected Power | Ground-Truth Runtime | Timing Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fridge_001` | Fridge | 30 s | 899 s | **869 s** | $122.4\text{ W}$ | 870 s | $\Delta = 1\text{ s}$ |
| `tv_001` | TV | 398 s | 2798 s | **2400 s** | $177.7\text{ W}$ | 2400 s | $\Delta = 0\text{ s}$ |
| `washer_001` | Washer | 950 s | 1499 s | **549 s** | $496.4\text{ W}$ | 550 s | $\Delta = 1\text{ s}$ |
| `fridge_002` | Fridge | 1559 s | 2097 s | **538 s** | $124.2\text{ W}$ | 540 s | $\Delta = 2\text{ s}$ |
| `kettle_001` | Kettle | 1799 s | 1977 s | **178 s** | $1999.5\text{ W}$ | 180 s | $\Delta = 2\text{ s}$ |
| `microwave_001` | Microwave | 2597 s | 2717 s | **120 s** | $1202.1\text{ W}$ | 120 s | $\Delta = 0\text{ s}$ |
| `kettle_002` | Kettle | 2649 s | 2699 s | **50 s** | $1995.4\text{ W}$ | 50 s | $\Delta = 0\text{ s}$ |
| `fridge_003` | Fridge | 2748 s | 3200 s | **452 s** | $125.6\text{ W}$ | 450 s | $\Delta = 2\text{ s}$ |
| `kettle_003` | Kettle | 2998 s | 3298 s | **300 s** | $1997.0\text{ W}$ | 300 s | $\Delta = 0\text{ s}$ |

---

### 6. Preparation for Phase 6 Energy & Later Alert Logic
- **Energy Accounting (Phase 6):** Energy will be calculated as $E = P \cdot \Delta t$ across each confirmed cycle.
- **Kettle Left-On Alert:** Notice `kettle_003` runs from $2998\text{ s}$ to $3298\text{ s}$ ($300\text{ s} = 5.0\text{ minutes}$). Because normal boil cycles are $\approx 50$–$180\text{ s}$, this extended cycle prepares the exact temporal foundation for the $> 240\text{ s}$ Left-On Alert engine in later phases.
- **No Energy or Alerts in Phase 5:** In strict adherence to separation of concerns, Phase 5 isolates runtime and state machine mechanics only.

---

### 7. Output Files & Artifacts
1. **Cycles CSV (`outputs/appliance_cycles.csv`):**
   `cycle_id, appliance, on_second, off_second, on_timestamp, off_timestamp, runtime_seconds, detected_power, activation_number, cycle_status`
2. **State Log CSV (`outputs/appliance_state_log.csv`):**
   Continuous second-by-second matrix ($3,600$ rows) indicating `ON`/`OFF` for each device over time.
3. **States Timeline Figure (`outputs/appliance_states.png`):**
   Gantt-style timeline visualization of active appliance windows.

---

### 8. How to Run Phase 5 Pipeline & Tests

Execute full pipeline (Phases 1–5):
```bash
python3 app.py
```

Run entire test suite:
```bash
pytest -v tests/
```
Expected output: **71 passed** (7 Phase 1 + 10 Phase 2 + 14 Phase 3 + 28 Phase 4 + 12 Phase 5 tests).

---

## Phase 6 — Energy & Runtime Accounting

### 1. Energy Calculation Formulation
Electrical active energy represents the total integral of power over operating time:

$$E_{\text{cycle}} (\text{Wh}) = \frac{P_{\text{detected}} (\text{W}) \times t_{\text{runtime}} (\text{seconds})}{3600}$$

$$E_{\text{cycle}} (\text{kWh}) = \frac{E_{\text{cycle}} (\text{Wh})}{1000} = \frac{P_{\text{detected}} (\text{W}) \times t_{\text{runtime}} (\text{seconds})}{3,600,000}$$

Where:
- $P_{\text{detected}}$ is the edge-detected step magnitude in Watts from Phase 4.
- $t_{\text{runtime}} = t_{\text{off}} - t_{\text{on}}$ is the paired operational cycle duration from Phase 5.
- Calculations are conducted in full floating-point precision internally without premature rounding.

---

### 2. Open Cycles & Anomaly Safety
- **Open Cycles:** If a cycle has `cycle_status == "open"` ($t_{\text{off}} = \text{None}$), no energy is invented or estimated; both `energy_wh` and `energy_kwh` evaluate to `None`.
- **Invalid Inputs:** Negative runtimes, missing power, zero/negative wattage, or non-numeric entries are rejected safely without corrupting total energy accumulators.

---

### 3. Appliance & Household Aggregation
For each appliance $a$:
- $\text{Total Runtime} = \sum_{\text{cycles}} t_{\text{runtime}}$
- $\text{Total Energy} (\text{Wh}) = \sum_{\text{cycles}} E_{\text{cycle}} (\text{Wh})$
- $\text{Average Power} (\text{W}) = \frac{\text{Total Energy (Wh)}}{\text{Total Runtime (hours)}}$
- $\text{Average Cycle Energy} (\text{Wh}) = \frac{\text{Total Energy (Wh)}}{\text{Cycle Count}}$

**Total Household Appliance Energy:**
The sum of all detected appliance energy consumption (excluding continuous standby base load):
$$E_{\text{household}} = \sum_{a \in \text{appliances}} E_a = 0.5911\text{ kWh} \quad (591.14\text{ Wh})$$

---

### 4. 5% Case Study Target Verification
The primary NILM case study success criteria dictates:
> *Estimate per-appliance energy within 5% of ground truth where detection succeeds.*

Evaluation against known simulator schedules confirms **100% compliance** across all 5 appliances:

| Appliance | Cycles | Runtime (s) | Estimated Energy | True Energy | Energy Error (%) | 5% Target Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fridge** | 3 | 1,859 s | **0.0639 kWh** (63.87 Wh) | 0.0620 kWh (62.00 Wh) | **3.02%** | **PASS (≤ 5%)** |
| **TV** | 1 | 2,400 s | **0.1185 kWh** (118.50 Wh) | 0.1200 kWh (120.00 Wh) | **1.25%** | **PASS (≤ 5%)** |
| **Washer** | 1 | 549 s | **0.0757 kWh** (75.70 Wh) | 0.0764 kWh (76.39 Wh) | **0.91%** | **PASS (≤ 5%)** |
| **Microwave** | 1 | 120 s | **0.0401 kWh** (40.07 Wh) | 0.0400 kWh (40.00 Wh) | **0.17%** | **PASS (≤ 5%)** |
| **Kettle** | 3 | 528 s | **0.2930 kWh** (293.00 Wh) | 0.2944 kWh (294.44 Wh) | **0.49%** | **PASS (≤ 5%)** |
| **Total Household** | **9** | **5,456 s** | **0.5911 kWh** (591.14 Wh) | **0.5928 kWh** (592.83 Wh) | **0.29%** | **PASS (≤ 5%)** |

- **Mean Absolute Percentage Error (MAPE):** **1.17%**
- **Maximum Per-Appliance Error:** **3.02%** (Fridge, well below the 5.0% threshold)
- **Appliances Meeting 5% Target:** **5 / 5 (100.0%)**

---

### 5. Output Files & Artifacts
1. **Cycle Energy CSV (`outputs/appliance_energy_cycles.csv`):**
   `cycle_id, appliance, on_second, off_second, runtime_seconds, detected_power, energy_wh, energy_kwh, cycle_status`
2. **Appliance Energy Summary CSV (`outputs/appliance_energy_summary.csv`):**
   `appliance, cycle_count, total_runtime_seconds, total_runtime_hours, total_energy_wh, total_energy_kwh, average_power_w, average_cycle_energy_wh`
3. **Energy Distribution Chart (`outputs/appliance_energy.png`):**
   Bar chart of electrical energy consumption (kWh) per device.
4. **Energy Comparison Chart (`outputs/appliance_energy_comparison.png`):**
   Side-by-side grouped bar chart comparing estimated NILM energy against ground-truth energy with error percentages.

---

### 6. How to Run Phase 6 Pipeline & Tests

Execute full pipeline (Phases 1–6):
```bash
python3 app.py
```

Run entire test suite:
```bash
pytest -v tests/
```
Expected output: **87 passed** (7 Phase 1 + 10 Phase 2 + 14 Phase 3 + 28 Phase 4 + 12 Phase 5 + 16 Phase 6 tests).

---

## Phase 7 — Local Edge-Side Alert Engine

### 1. Alert Types & Operational Rules

The edge-side Alert Engine monitors high-risk power transitions and appliance usage anomalies locally without relying on cloud processing:

1. **Overload Alert (`OVERLOAD`):**
   - **Trigger Rule:** When aggregate smart-meter active power exceeds $3000.0\text{ W}$, an `OVERLOAD ACTIVE` alert of `CRITICAL` severity is raised immediately.
   - **Hysteresis Band:** An overload condition remains active until aggregate power drops below the reset threshold of $2800.0\text{ W}$.
   - **Debouncing:** Fluctuations between $2800\text{ W}$ and $3000\text{ W}$ do not clear the alert, nor do fluctuations above $3000\text{ W}$ emit repeated duplicate alerts.
   - **Clear Event:** When aggregate power drops below $2800.0\text{ W}$, an `OVERLOAD CLEARED` event is logged.

2. **Kettle Left-On Alert (`KETTLE_LEFT_ON`):**
   - **Trigger Rule:** When the kettle is detected `ON` continuously for more than $240\text{ seconds}$ ($> 4\text{ minutes}$ safety window), a `KETTLE_LEFT_ON ACTIVE` alert of `WARNING` severity is raised.
   - **Strict Boundary:** Evaluated as strictly `runtime > 240s` (at $240\text{ s}$ the kettle remains within threshold; at $241\text{ s}$ the alert triggers).
   - **Single-Activation Guarantee:** Exactly one active alert is emitted per continuous boil cycle.
   - **Clear Event:** When the kettle transitions to `OFF`, the alert clears with a `KETTLE_LEFT_ON CLEARED` event, and the tracker resets for future activations.

---

### 2. Alert State Machines

```text
OVERLOAD STATE MACHINE:
      [ NORMAL ]
          │ aggregate_power > 3000 W
          ▼
    [ ACTIVE ALERT ]  (One ACTIVE event emitted: alert_001 @ 2650s, 3433.9 W)
          │ aggregate_power remains > 2800 W (No duplicate alerts)
          │ aggregate_power < 2800 W
          ▼
      [ NORMAL ]      (One CLEARED event emitted: alert_002 @ 2700s, 1430.6 W)

KETTLE LEFT-ON STATE MACHINE:
        [ OFF ]
          │ kettle turns ON
          ▼
    [ ON_TRACKING ]   (Timer accum: runtime = current_sec - on_sec)
          │ runtime <= 240 s (Normal boiling duration)
          │ runtime > 240 s (Exceeds 4 min threshold @ 241 s)
          ▼
    [ ALERT_ACTIVE ]  (One ACTIVE event emitted: alert_003 @ 3239s, 241s)
          │ kettle remains ON (No duplicate alerts)
          │ kettle turns OFF
          ▼
        [ OFF ]       (One CLEARED event emitted: alert_004 @ 3298s, 300s)
```

---

### 3. Edge Inference Guarantee
* **Zero Ground-Truth Contamination:** The Alert Engine operates purely on incoming aggregate smart-meter power readings and edge-tracked appliance states. Ground-truth schedules and true power labels are never read or accessed by the runtime alert logic.
* **Separation of Concerns:** Isolated in `src/alerts.py`, leaving `detector.py`, `classifier.py`, `tracker.py`, and `energy.py` decoupled and specialized.

---

### 4. Streaming & Batch Processing APIs

```python
from src.alerts import AlertEngine

# Initialize engine
engine = AlertEngine(
    overload_threshold_w=3000.0,
    overload_reset_threshold_w=2800.0,
    kettle_threshold_seconds=240,
    kettle_appliance="kettle",
)

# 1. Streaming API (per-second tick)
new_alerts = engine.process_tick(
    second=sec,
    timestamp=ts,
    aggregate_power=power_w,
    appliance_states={"kettle": "ON"},
)

# 2. Batch DataFrame API
alerts = engine.process_batch(power_df, state_log_df)
```

---

### 5. Evaluation & Performance Results

Across the full 1-hour household simulation dataset:

#### Overload Detection Results:
- **True Overload Periods:** $1$ period (Seconds 2650 to 2699: concurrent operation of TV $180\text{ W}$, Microwave $1200\text{ W}$, Kettle $2000\text{ W}$, and Base Load $60\text{ W} = 3440\text{ W}$).
- **Detected Overload Periods:** $1$ period (Triggered at $2650\text{ s}$ @ $3433.9\text{ W}$; cleared at $2700\text{ s}$ @ $1430.6\text{ W}$).
- **False Alerts:** $0$
- **Missed Alerts:** $0$
- **Precision:** **100.0%**
- **Recall:** **100.0%**

#### Kettle Left-On Detection Results:
- **Kettle Cycle 1 (1799s–1977s, 178s):** No alert (correctly $\le 240\text{ s}$).
- **Kettle Cycle 2 (2649s–2699s, 50s):** No alert (correctly $\le 240\text{ s}$).
- **Kettle Cycle 3 (2998s–3298s, 300s):** **1 alert triggered** at second $3239$ ($2998 + 241\text{ s}$).
- **False Alerts:** $0$
- **Missed Alerts:** $0$
- **Precision:** **100.0%**
- **Recall:** **100.0%**
- **Alert Delay:** **1.0 second** relative to the $240\text{ s}$ threshold boundary ($3238\text{ s} \to 3239\text{ s}$).

#### Generated Alerts Log (`outputs/alerts.csv`)

| Alert ID | Alert Type | Status | Second | Timestamp | Appliance | Measured | Threshold | Severity | Message |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `alert_001` | `OVERLOAD` | `ACTIVE` | 2650 | 00:44:10 | aggregate | $3433.9\text{ W}$ | $3000.0\text{ W}$ | `CRITICAL` | Aggregate power (3433.9 W) exceeds safety threshold (3000.0 W). |
| `alert_002` | `OVERLOAD` | `CLEARED` | 2700 | 00:45:00 | aggregate | $1430.6\text{ W}$ | $2800.0\text{ W}$ | `WARNING` | Aggregate power dropped below reset threshold (2800.0 W) after 50 s. |
| `alert_003` | `KETTLE_LEFT_ON` | `ACTIVE` | 3239 | 00:53:59 | kettle | $241\text{ s}$ | $240\text{ s}$ | `WARNING` | Kettle left-on alert! Continuous runtime of 241 s exceeds 240 s threshold. |
| `alert_004` | `KETTLE_LEFT_ON` | `CLEARED` | 3298 | 00:54:58 | kettle | $300\text{ s}$ | $240\text{ s}$ | `WARNING` | Kettle left-on alert cleared. Kettle turned OFF after 300 s operating duration. |

---

### 6. Output Files & Visualizations
1. **Alerts CSV (`outputs/alerts.csv`):**
   `alert_id, alert_type, timestamp, second, appliance, measured_value, threshold, severity, message, status`
2. **Alerts Timeline Chart (`outputs/alerts_timeline.png`):**
   Dual-lane visualization of Overload and Kettle Left-On active windows with event trigger and clearance markers.
3. **Overload Power Curve (`outputs/overload_power.png`):**
   Smart-meter aggregate active power curve overlaid with $3000\text{ W}$ trip and $2800\text{ W}$ reset hysteresis bands.

---

### 7. How to Run Phase 7 Pipeline & Tests

Execute full pipeline (Phases 1–7):
```bash
python3 app.py
```

Run entire test suite:
```bash
pytest -v tests/
```
Expected output: **105 passed** (7 Phase 1 + 10 Phase 2 + 14 Phase 3 + 28 Phase 4 + 12 Phase 5 + 16 Phase 6 + 18 Phase 7 tests).

---

## Phase 8 — Complete System Evaluation

### 1. Objective & Evaluation Methodology
Phase 8 serves as the objective, quantitative benchmark of the complete end-to-end NILM system across Phases 1 through 7:
* **Strict Evaluation Discipline:** Zero algorithms were altered, no thresholds modified, and no models retrained. The existing pipeline outputs were evaluated strictly against simulator ground truth.
* **Separation of Concerns:** Evaluation logic is isolated in `src/evaluation.py` via `NILMEvaluator`.

---

### 2. Consolidated System Metrics Table

| Metric | Result | Unit | Target | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Event Detection Precision** | **100.0%** | % | $\ge 95.0\%$ | **PASS** |
| **Event Detection Recall** | **100.0%** | % | $\ge 95.0\%$ | **PASS** |
| **Event Detection F1 Score** | **100.0%** | % | $\ge 95.0\%$ | **PASS** |
| **Appliance Classification Accuracy** | **100.0%** | % | $\ge 90.0\%$ | **PASS** |
| **Cycle Matching Rate** | **100.0%** | % | $100.0\%$ | **PASS** |
| **Mean Cycle Runtime Error** | **0.89 s** | s | Measured | **Measured** |
| **Energy MAPE** | **1.17%** | % | $\le 5.0\%$ | **PASS** |
| **Maximum Appliance Energy Error** | **3.02%** | % | $\le 5.0\%$ | **PASS** |
| **Appliances Within 5% Target** | **5 / 5 (100%)** | count | 5 / 5 (100%) | **PASS** |
| **Household Active Energy Error** | **0.29%** | % | $\le 5.0\%$ | **PASS** |
| **Overload Alert Precision** | **100.0%** | % | $100.0\%$ | **PASS** |
| **Overload Alert Recall** | **100.0%** | % | $100.0\%$ | **PASS** |
| **Kettle Left-On Alert Precision** | **100.0%** | % | $100.0\%$ | **PASS** |
| **Kettle Left-On Alert Recall** | **100.0%** | % | $100.0\%$ | **PASS** |
| **Kettle Left-On Alert Delay** | **1.0 s** | s | Measured | **Measured** |
| **Record-Count Transmission Reduction**| **99.50%** | % | Measured | **Measured** |
| **Record Compression Ratio** | **200.0x** | ratio | Measured | **Measured** |

---

### 3. Edge vs. Cloud Architecture Comparison

| System Function | Edge Execution | Cloud Platform |
| :--- | :--- | :--- |
| **Signal Preprocessing** | **Primary (1 Hz median smoothing & settled mean)** | Impractical due to raw streaming bandwidth |
| **Step Detection** | **Primary (Streaming thresholding & debouncing)** | High network latency compromises real-time alerts |
| **Appliance Classification**| **Primary (Local 1-NN feature inference)** | Offline signature registry & retraining |
| **Operational State Tracking**| **Primary (Local FSM cycle pairing)** | Long-term operational history storage |
| **Energy Accounting** | **Primary (Cycle-level numerical integration)** | Billing, utility aggregation, tariff modeling |
| **Safety Overload Alerts** | **Primary (Instant trip & local breaker command)** | Push notifications, SMS dispatch |
| **Kettle Left-On Alerts** | **Primary (Local buzzer & visual warning)** | Remote notifications |
| **Analytics & Dashboards** | Local mini-display | Long-term seasonal analytics & multi-site benchmarking |

---

### 4. Bandwidth Reduction Analysis
- **Raw Sensor Telemetry:** $3,600$ one-second active power records ($1\\text{ Hz}$).
- **Edge Event Telemetry:** $18$ classified event records.
- **Record-Count Reduction:** **99.50%** (Ratio: **200.0x**).
- *Note:* This represents transmitted record count reduction. Wire byte savings depend on serialization protocol.

---

### 5. Methodological Limitations
1. **Synthetic Load Benchmark:** The testbench uses synthetic load profiles with Gaussian noise ($\sigma=5\\text{ W}$) and constant base load ($60\\text{ W}$). Real homes exhibit complex noise and power factor variations.
2. **Five Appliance Classes:** Only 5 device ratings were modeled without variable-speed or multi-phase appliances.
3. **Active Power Step Only:** Classification is based solely on $|\\Delta P|$. Reactive power ($Q$) and harmonic admittance are recommended for overlapping real-world loads.
4. **Bandwidth Measurement:** Calculated as record-count ratio; byte-level packet inspection not performed.

---

### 6. Output Files & Artifacts
1. **Evaluation Summary CSV:** `outputs/evaluation_summary.csv`
2. **Appliance Evaluation CSV:** `outputs/appliance_evaluation.csv`
3. **Alert Evaluation CSV:** `outputs/alert_evaluation.csv`
4. **Summary Metrics Chart:** `outputs/evaluation_metrics.png`
5. **Appliance Energy Error Chart:** `outputs/energy_error_by_appliance.png`
6. **Alert Performance Chart:** `outputs/alert_performance.png`
7. **Comprehensive Academic Report:** `outputs/final_evaluation_report.md`

---

### 7. How to Run Complete Pipeline & Full Test Suite

Execute complete pipeline (Phases 1–9):
```bash
python3 app.py
```

Run complete test suite:
```bash
pytest -v tests/
```
Expected output: **135 passed** across all 9 phases.

---

## Phase 9 — Interactive Visualization & Dashboard Layer

### 1. Dashboard Purpose & Academic Architecture
Phase 9 provides an interactive web dashboard for visualizing, inspecting, and demonstrating the complete NILM edge computing pipeline (Phases 1–8). It serves as an academic demonstration and viva/evaluation platform.

* **Strict Non-Destructive Ingestion:** The dashboard consumes existing generated artifacts (`data/generated_data.csv`, `outputs/*.csv`, `outputs/*.md`) without modifying underlying detection, classification, tracking, energy, or alert logic.
* **Zero Fake Real-Time Data:** The system operates in **Historical Dataset / Evaluation Mode**, reflecting actual benchmarked values rather than simulated or randomized live streams.
* **Deterministic Pipeline Verification:** Automatically checks disk presence of all 9 required pipeline artifacts before displaying `Pipeline Status: COMPLETE`.

---

### 2. Dashboard Sections & Visualizations

1. **System Overview & KPI Cards:**
   - 6 primary summary cards displaying Total Samples (3,600 @ 1 Hz), Detected Step Events (18), Paired Appliance Cycles (9), Active Energy (0.5911 kWh), Energy MAPE (1.17%), and Edge Telemetry Bandwidth Reduction (99.50% / 200x).
   - Artifact checklist modal verifying existence and byte sizes of all 9 required pipeline outputs.
2. **Aggregate Power Time-Series Visualization:**
   - Interactive SVG power curve displaying continuous 1 Hz smart-meter data.
   - 3000 W Overload Trip Line (red dashed) and 2800 W Reset Line (amber dashed).
   - ON/OFF event markers and overload duration indicator.
   - Interactive time-window scrubber and zoom presets: Full Stream (0–3600s), Kettle Boil 1 (500–1050s), Overload Peak (2500–2800s), and Left-On Kettle (2900–3400s).
3. **Appliance Event Visualization:**
   - Interactive tabular log of all 18 classified step transitions from `classified_events.csv`.
   - Step magnitude ($|\Delta P|$), total aggregate load, 1-NN matched appliance, and similarity scores.
   - Multi-criteria filtering by appliance, event type (ON/OFF), and custom time bounds.
4. **Appliance State Timeline (Gantt Chart):**
   - Horizontal multi-lane timeline visualizing simultaneous operational states for Refrigerator, TV, Washing Machine, Microwave, and Kettle.
   - Cycle IDs, start/stop seconds, and total duration; highlights concurrent overlap during the second 2650 overload.
5. **Energy Consumption Dashboard:**
   - Appliance energy consumption in kWh and Wh.
   - Percentage contribution bar of each appliance to active household duty cycle.
   - Operational Estimate vs. Ground Truth comparison table with strict $\le 5.0\%$ error compliance tags.
6. **Alert Engine Monitoring:**
   - Dedicated inspection cards for Overload ($3000\text{ W} / 2800\text{ W}$) and Kettle Left-On ($> 240\text{ s}$).
   - Status badge differentiation between `ACTIVE` alarm and `CLEARED` recovery events.
7. **System Evaluation & Live Confusion Matrix:**
   - Full 17-metric quantitative benchmark table.
   - Interactive $5 \times 5$ confusion matrix displaying 100% classification precision and recall across all 5 device classes.
8. **Edge vs. Cloud Responsibility Matrix:**
   - 9-row architectural tradeoff matrix comparing edge-device capabilities against cloud aggregation.
   - Bandwidth savings analysis highlighting 200x telemetry compression.
9. **Regression Test Suite Verification:**
   - Phase-by-phase breakdown of all 135 passing unit tests.

---

### 3. Required Pipeline Artifacts Checklist

| Artifact Filename | Source Stage | Purpose & Verified Content |
| :--- | :--- | :--- |
| `data/generated_data.csv` | Phase 1 | 3,600 one-second aggregate power and ground truth series |
| `outputs/detected_events.csv` | Phase 3 | 18 detected power step transitions (9 ON, 9 OFF) |
| `outputs/classified_events.csv` | Phase 4 | 1-NN identified appliance labels and $|\Delta P|$ magnitudes |
| `outputs/appliance_cycles.csv` | Phase 5 | 9 paired operational cycles with start/stop seconds |
| `outputs/appliance_state_log.csv` | Phase 5 | 3,600 one-second state logs for all 5 appliances |
| `outputs/appliance_energy_summary.csv` | Phase 6 | Total kWh and runtime accounting per appliance |
| `outputs/alerts.csv` | Phase 7 | 4 alert records (Overload and Kettle Left-On) |
| `outputs/evaluation_summary.csv` | Phase 8 | 17 consolidated benchmark metrics |
| `outputs/final_evaluation_report.md` | Phase 8 | Complete markdown academic evaluation report |

---

### 4. How to Launch Dashboard & Run Tests

#### Launch Web Dashboard:
```bash
# In project root:
npm run dev
```
Open `http://localhost:3000` in any web browser.

#### Verify TypeScript & Lint:
```bash
npm run lint
npm run build
```

#### Run Full Regression Test Suite (159/159 Passing):
```bash
pytest -v nilm-edge/tests/
```

Test breakdown across phases:
* **Phase 1 (Synthetic Load Generator):** 7 tests
* **Phase 2 (Signal Preprocessing):** 10 tests
* **Phase 3 (Streaming Step Detection):** 14 tests
* **Phase 4 (KNN Appliance Classifier):** 28 tests
* **Phase 5 (State Tracking & Cycles):** 12 tests
* **Phase 6 (Energy & Runtime Accounting):** 16 tests
* **Phase 7 (Edge Alert Engine):** 18 tests
* **Phase 8 (System Evaluation):** 16 tests
* **Phase 9 (Dashboard Layer):** 14 tests
* **Phase 10 (Real-Time 1 Hz Stream Replay):** 24 tests
* **Total:** **159 / 159 unit tests passing (100%)**

---

## Phase 10: Real-Time 1 Hz Stream Replay & End-to-End Edge Simulation

### 1. Architectural Principle & Zero Ground-Truth Contamination
Phase 10 validates the complete NILM edge computing pipeline functioning sequentially as sensor samples arrive tick-by-tick at 1 Hz from smart-meter hardware:

```text
                 SENSOR SIMULATOR (generated_data.csv)
                                   │
                                   │ 1 Hz (second, timestamp, aggregate_power)
                                   ▼
                          ┌──────────────────┐
                          │   EDGE DEVICE    │
                          ├──────────────────┤
                          │ Preprocessing    │  (5-point median filter)
                          │ Step Detection   │  (Settled-mean differential, 70W / 8s cooldown)
                          │ KNN Classifier   │  (1-NN magnitude matching)
                          │ State Tracking   │  (FSM cycle pairing)
                          │ Energy Account   │  (Wh & kWh cycle integration)
                          │ Alert Engine     │  (3000W overload & >240s kettle left-on)
                          └────────┬─────────┘
                                   │
                         Edge decisions/events
                                   │
                                   ▼
                             Dashboard/UI
```

* **No Ground-Truth Leakage:** The replay feeds strictly `(timestamp, second, aggregate_power)`. Individual appliance channels (`fridge_power`, `tv_power`, `washer_power`, `microwave_power`, `kettle_power`) are completely excluded from runtime inference.
* **Deterministic Sequential Ingestion:** Samples are processed exactly one at a time using internal sliding buffers (`NILMStreamReplay.process_sample`).
* **Preserved Configuration & Parameters:**
  - `STEP_THRESHOLD = 70.0 W`
  - `COOLDOWN_SECONDS = 8 s`
  - `KNN_NEIGHBORS = 1`
  - `OVERLOAD_THRESHOLD = 3000.0 W`
  - `OVERLOAD_RESET_THRESHOLD = 2800.0 W`
  - `KETTLE_LEFT_ON_THRESHOLD = 240 s`

---

### 2. Empirical Performance Measurements
Performance measured during sequential replay across all 3,600 samples:
* **Processed Samples:** 3,600 / 3,600 (100%)
* **Wall-Clock Processing Duration:** ~0.83 seconds
* **Throughput:** > 4,000 samples/second
* **Real-Time Factor:** > 4,000x real-time speed
* **Average Sample Latency:** ~0.098 ms
* **Maximum Sample Latency:** ~2.1 ms
* **Real-Time Capable:** **YES** (Required rate: 1.0 sample/s; Measured rate: >4,000 samples/s)

---

### 3. Verification Against Established Reference Outputs
The replay verification matrix (`outputs/replay_verification.csv`) validates 100% deterministic reproducibility against Phase 1–8 artifacts:

| Pipeline Component | Reference Count | Replay Count | Matched | Mismatches | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **step_detection** | 18 | 18 | 18 | 0 | **PASS** |
| **classification** | 18 | 18 | 18 | 0 | **PASS** |
| **cycle_tracking** | 9 | 9 | 9 | 0 | **PASS** |
| **energy_accounting** | 5 | 5 | 5 | 0 | **PASS** |
| **overload_alerts** | 2 | 2 | 2 | 0 | **PASS** |
| **kettle_left_on_alerts** | 2 | 2 | 2 | 0 | **PASS** |

### 4. How to Execute Phase 10
```bash
# Run full 10-phase pipeline end-to-end:
python3 app.py

# Run Phase 10 verification test suite (24 tests):
pytest -v tests/test_replay.py
```








