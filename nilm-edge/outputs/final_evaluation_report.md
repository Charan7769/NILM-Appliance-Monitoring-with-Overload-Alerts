# Case Study 08: NILM Edge Computing — Final Performance Report
**Non-Intrusive Appliance Load Monitoring with Overload & Left-On Safety Alerts**

---

## 1. Project Objective
The objective of this research project is to design, implement, and benchmark an end-to-end edge-computing pipeline for Non-Intrusive Appliance Load Monitoring (NILM). The system disaggregates continuous aggregate electrical smart-meter signals into individual appliance activations, tracks operational runtimes and energy consumption, and provides real-time edge alerts for electrical overloads and unattended appliances (kettle left-on).

The core technical constraint is to maintain strict computational independence: **runtime inference and alert logic must operate solely on real-time aggregate sensor streams without accessing ground-truth appliance labels or schedules**.

---

## 2. Dataset Description
The benchmark evaluation was conducted on a reproducible 1-hour household power profile (3,600 s) generated with Gaussian measurement noise (std = 5.0 W, random seed = 8) and a continuous 60.0 W standby base load:
- **Monitored Appliances (5 classes):**
  1. **Refrigerator:** 120 W nominal, 3 duty cycles (1,860 s total runtime).
  2. **Television:** 180 W nominal, 1 continuous session (2,400 s total runtime).
  3. **Washing Machine:** 500 W nominal, 1 wash cycle (550 s total runtime).
  4. **Microwave Oven:** 1,200 W nominal, 1 reheat cycle (120 s total runtime).
  5. **Electric Kettle:** 2,000 W nominal, 3 boil cycles (180 s, 50 s, and 300 s extended boil).
- **Ground-Truth Events:** 18 transitions (9 ON, 9 OFF).
- **Ground-Truth Energy:** 0.5928 kWh (592.83 Wh) active appliance consumption.

---

## 3. System Architecture
The processing pipeline executes sequentially in seven specialized modules:
```text
Aggregate Power Stream (1 Hz)
       │
       ▼
1. Preprocessing (`src/preprocessing.py`)
   - 5-point median filtering for impulse spike rejection
   - 3-point settled-mean step-differential signal derivation
       │
       ▼
2. Step Detection (`src/detector.py`)
   - Streaming power transition detection (Threshold = 80 W, Cooldown = 8 s)
   - Outputs: 18 detected power steps
       │
       ▼
3. KNN Appliance Classification (`src/classifier.py`)
   - 1-Nearest Neighbor (k=1) trained on Gaussian-perturbed nominal signatures
   - Absolute step magnitude feature: |ΔP|
   - Distance thresholding for unknown load rejection (80 W)
       │
       ▼
4. State Tracking & Cycle Pairing (`src/tracker.py`)
   - Chronological state machine pairing ON transitions with corresponding OFF events
   - Runtime calculation: Δt = t_off - t_on
   - Continuous 1-second state logging
       │
       ▼
5. Energy & Runtime Accounting (`src/energy.py`)
   - Numerical integration: Energy = (P_detected * Δt) / 3600
   - Zero estimation for open/interrupted cycles
       │
       ▼
6. Local Alert Engine (`src/alerts.py`)
   - Overload: 3000 W trip limit with 2800 W reset hysteresis band
   - Kettle Left-On: > 240 s continuous operating safety window
       │
       ▼
7. Centralized Evaluation (`src/evaluation.py`)
   - Quantitative evaluation against known simulator schedules
```

---

## 4. Detection Results (Phase 3)
Event detection was evaluated using a strict bipartite matching window of ±5.0 seconds:
- **True Ground-Truth Events:** 18 (9 ON, 9 OFF)
- **Detected Edge Events:** 18
- **True Positives (TP):** 18
- **False Positives (FP):** 0
- **False Negatives (FN):** 0
- **Detection Precision:** **100.00%**
- **Detection Recall:** **100.00%**
- **Detection F1 Score:** **100.00%**

---

## 5. Classification Results (Phase 4)
Appliance identification achieved perfect discrimination across all five device classes:
- **Total Evaluated Events:** 18
- **Overall Classification Accuracy:** **100.00%**
- **Unknown Appliance Rejections:** 0

### Per-Appliance Classification Breakdown

| Appliance | Support | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fridge** | 6 | 100.0% | 100.0% | 100.0% | 100.0% |
| **Tv** | 2 | 100.0% | 100.0% | 100.0% | 100.0% |
| **Washer** | 2 | 100.0% | 100.0% | 100.0% | 100.0% |
| **Microwave** | 2 | 100.0% | 100.0% | 100.0% | 100.0% |
| **Kettle** | 6 | 100.0% | 100.0% | 100.0% | 100.0% |

---

## 6. State Tracking & Cycle Pairing Results (Phase 5)
- **True Operational Cycles:** 9
- **Detected Cycles:** 9
- **Matched Cycles:** 9
- **Missed Cycles:** 0
- **Unmatched Detected Cycles:** 0
- **Cycle Matching Rate:** **100.0%**
- **Mean Runtime Error:** **0.89 s**
- **Maximum Runtime Error:** **2.00 s**
- **Minimum Runtime Error:** **0.00 s**

---

## 7. Energy Accounting Results (Phase 6)
All five appliances satisfied the primary case study constraint: **estimate per-appliance energy within 5.0% of ground truth**.

| Appliance | Cycles | Runtime (s) | Estimated Energy | True Energy | Error (%) | 5% Target Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fridge** | - | - s | 0.0639 kWh (63.9 Wh) | 0.0620 kWh (62.0 Wh) | **3.02%** | **PASS (≤ 5%)** |
| **Tv** | - | - s | 0.1185 kWh (118.5 Wh) | 0.1200 kWh (120.0 Wh) | **1.25%** | **PASS (≤ 5%)** |
| **Washer** | - | - s | 0.0757 kWh (75.7 Wh) | 0.0764 kWh (76.4 Wh) | **0.91%** | **PASS (≤ 5%)** |
| **Microwave** | - | - s | 0.0401 kWh (40.1 Wh) | 0.0400 kWh (40.0 Wh) | **0.17%** | **PASS (≤ 5%)** |
| **Kettle** | - | - s | 0.2930 kWh (293.0 Wh) | 0.2944 kWh (294.4 Wh) | **0.49%** | **PASS (≤ 5%)** |
| **Household Total** | **9** | **5,456 s** | **0.5911 kWh** | **0.5928 kWh** | **0.29%** | **PASS (≤ 5%)** |

- **Mean Absolute Percentage Error (MAPE):** **1.17%**
- **Maximum Single Appliance Error:** **3.02%** (Refrigerator)
- **Appliances Meeting 5% Target:** **5 / 5 (100.0%)**

---

## 8. Local Edge Alert Results (Phase 7)

### Overload Protection (3000 W Trip / 2800 W Reset)
- **True Overload Windows:** 1 (Seconds 2650 to 2699: concurrent operation of TV 180 W, Microwave 1200 W, Kettle 2000 W, and Base Load 60 W = 3440 W)
- **Detected Overload Events:** 1 (Triggered at 2650 s @ 3433.9 W; cleared at 2700 s @ 1430.6 W)
- **Duplicate Alerts Emitted:** 0
- **False Positives:** 0
- **Precision / Recall:** **100.0% / 100.0%**

### Kettle Left-On Safety (> 240 s Runtime)
- **True Qualifying Boil Activations:** 1 (Cycle 3: 300 s)
- **Disregarded Safe Boils:** Cycle 1 (178 s) and Cycle 2 (50 s) generated zero alerts
- **Detected Left-On Alerts:** 1 (Triggered at 3239 s, exactly 241 s into boil)
- **Mean Alert Delay:** **1.0 s**
- **Precision / Recall:** **100.0% / 100.0%**

---

## 9. Bandwidth Reduction Analysis
By shifting feature extraction, state tracking, and alert triggers to the edge device, significant communication bandwidth reduction is achieved:
- **Raw Sensor Telemetry:** 3,600 continuous one-second active power readings.
- **Edge Event Telemetry:** 18 classified event records (or 22 records including alert events).
- **Record-Count Transmission Reduction:** **99.50%**
- **Record Compression Ratio:** **200.0x**

*Important Note:* This reduction metric reflects **transmitted record counts**. Actual byte savings will vary based on wire serialization protocols (JSON, Protobuf, MQTT payload structures).

---

## 10. Edge vs. Cloud Responsibilities

| System Responsibility | Edge Device | Cloud Platform |
| :--- | :--- | :--- |
| **High-Rate Preprocessing (1 Hz)** | **Primary Execution** (local median filter, impulse rejection) | Unnecessary (infeasible streaming bandwidth) |
| **Power Step Detection** | **Primary Execution** (streaming differential thresholding) | Ineffective for real-time response |
| **Appliance Classification** | **Primary Execution** (lightweight 1-NN feature inference) | Offline model re-training and registry updates |
| **Operational State Tracking** | **Primary Execution** (localized ON/OFF state machine) | Long-term duty-cycle historical database |
| **Energy & Runtime Accounting** | **Primary Execution** (cycle-level numerical integration) | Multi-home utility aggregation, billing, forecasting |
| **Safety Overload Alert** | **Primary Execution** (instantaneous trip & relay trigger) | Push notifications, SMS broadcast, logging |
| **Kettle Left-On Alert** | **Primary Execution** (immediate local buzzer / visual alert) | Remote homeowner push notification |
| **Dashboards & Historical Analytics**| Local real-time mini-display | Long-term trend analytics, seasonal benchmarking |

---

## 11. Overall Findings
1. **Separation of Concerns:** The modular separation into discrete modules (`preprocessing`, `detector`, `classifier`, `tracker`, `energy`, `alerts`) guarantees maintainability, deterministic unit testing, and pure edge inference.
2. **Sub-5% Energy Goal:** The system achieved a **1.17% MAPE** and a maximum error of **3.02%**, comfortably within the 5.0% case-study benchmark.
3. **Zero False Alert Guarantee:** State debouncing, hysteresis resetting, and strict timer boundaries prevented alert spamming while guaranteeing instantaneous reaction to critical overload conditions.

---

## 12. Limitations
The following methodological and experimental limitations must be explicitly noted:
1. **Synthetic Data Benchmark:** All tests were conducted on synthetically generated 1-hour load profiles. While Gaussian noise and baseline loads were included, synthetic profiles exhibit cleaner transient step dynamics than real-world smart-meter feeds.
2. **Limited Appliance Count:** The benchmark monitors five discrete appliance categories (120 W, 180 W, 500 W, 1,200 W, 2,000 W). Multi-state appliances (e.g., complex washing machine motor ramps, variable-speed heat pumps) were not modeled.
3. **Simplified Signatures:** Appliances were differentiated solely by active power step magnitude (|ΔP|). In real installations, reactive power (Q), harmonics, and admittance signatures are necessary to disambiguate devices with overlapping active ratings (e.g., a 1,200 W toaster vs. a 1,200 W microwave).
4. **Synthetic KNN Training:** The 1-NN classifier was trained on Gaussian perturbations centered around known nominal power ratings.
5. **Bandwidth Estimation:** Bandwidth savings were computed based on record count ratios rather than network packet capture (PCAP) byte measurements.
6. **Public Dataset Generalization:** Performance has not yet been benchmarked against real-world public traces (e.g., REDD, UK-DALE, BLUED).

---

## 13. Future Work
1. **Reactive Power (Q) Integration:** Extend the input feature vector to (P, Q) to distinguish inductive loads (motors, compressors) from pure resistive heating elements.
2. **Hardware Deployment:** Flash the pipeline onto an embedded ESP32 microcontroller with a PZEM-004T energy monitoring sensor and local OLED alert display.
3. **Multi-State FSMs:** Support multi-phase finite-state machines for dishwashers and washing machines featuring wash, rinse, and spin cycles.
4. **Benchmark on REDD/UK-DALE:** Validate algorithm generalization against real-world multi-day sub-metered residential datasets.
