# GridGuard — Intelligent Electricity Theft & Abnormal Consumption Detection System

## 1. Introduction
**GridGuard** is an end-to-end, unsupervised Data Science and Machine Learning analytics platform built to analyze smart-meter electricity consumption time series, detect anomalous usage patterns, segment consumers into behavioral groups, and prioritize suspicious records for human field verification.

> **Core Scientific Principle:** An abnormal consumption pattern is **not** proof of electricity theft. GridGuard distinguishes between *Normal consumption*, *Unusual consumption*, *Potential meter malfunction*, *Potential unauthorized consumption*, and *Insufficient data*—never labeling any consumer as a confirmed thief without physical inspection evidence.

---

## 2. Problem Statement
Electricity distribution utilities lose significant revenue to meter tampering, unauthorized bypasses, hardware malfunctions, and unbilled irregular consumption. Manually auditing tens of thousands of smart meters is slow and error-prone. GridGuard automates pattern discovery and answers eight operational questions:
1. Which consumers exhibit unusual electricity consumption?
2. Which consumers show sudden drops in electricity usage?
3. Which consumers have repeated abnormal patterns?
4. How does a consumer's current consumption differ from historical behavior?
5. Are there unusual consumption patterns during specific hours, days, or seasons?
6. Can consumers be grouped based on their consumption behavior?
7. Which records should be prioritized for field investigation?
8. What are the possible behavioral explanations behind each detected anomaly?

---

## 3. Objectives
- Build a modular, leakage-free Python analytics pipeline (`src/`) backed by automated `pytest` tests (`tests/`).
- Preserve immutable raw data (`data/raw/`) while maintaining auditable preprocessing decision logs (`data/processed/`).
- Compare complementary statistical detectors (Z-Score, IQR, Historical Rolling Baseline) and unsupervised ML models (Isolation Forest, Local Outlier Factor, One-Class SVM).
- Segment households via scaled K-Means clustering with Silhouette and Elbow evaluation.
- Rank flagged records with a transparent, configurable `0–100` investigation-priority heuristic.
- Benchmark unsupervised detection fairly using a separate, controlled synthetic anomaly suite (`data/synthetic/`).
- Deliver an interactive 8-page Streamlit analytics application (`app.py`) with a warm cream, coral-orange, and pastel card UI.

---

## 4. System Architecture

```text
GridGuard/
├── app.py                              # 8-page Streamlit application entrypoint
├── run_pipeline.py                     # End-to-end CLI pipeline runner (Modules A–I)
├── requirements.txt
├── .streamlit/config.toml              # Warm cream & coral-orange UI theme
├── data/
│   ├── raw/                            # Immutable LCL CSV partitions + Tariffs.xlsx
│   ├── processed/                      # Cleaned Parquet tables & scored outputs
│   └── synthetic/                      # Controlled labeled synthetic benchmark
├── notebooks/
│   ├── 01_data_understanding.ipynb     # Module A: Data Quality Report
│   ├── 02_data_cleaning.ipynb          # Module B: Cleaning & Parquet export
│   ├── 03_exploratory_analysis.ipynb   # Module C: 12 analytical EDA charts
│   ├── 04_feature_engineering.ipynb    # Module D: 31 leakage-free features
│   ├── 05_anomaly_detection.ipynb      # Modules E & F: Statistical + ML detectors
│   └── 06_clustering_and_evaluation.ipynb  # Modules G, H & I: Clustering, Risk & Eval
├── src/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── exploratory_analysis.py
│   ├── feature_engineering.py
│   ├── statistical_detection.py
│   ├── ml_detection.py
│   ├── clustering.py
│   ├── risk_scoring.py
│   └── evaluation.py
├── dashboard/
│   ├── components/                     # UI cards, Plotly dark theme, CSV upload pipeline
│   ├── pages/                          # 8 modular Streamlit views
│   └── styles/theme.css
├── docs/
│   ├── TECHNICAL_INTUITION.md          # Mathematical intuition behind all algorithms
│   └── INTERVIEW_PREP.md               # 16 Data Science interview Q&As
├── models/                             # Saved joblib ML & K-Means pipelines
├── outputs/
│   ├── figures/                        # 17 static PNGs + 4 interactive Plotly HTMLs
│   ├── reports/                        # Data Quality, Cleaning & Feature Dictionaries
│   └── results/                        # Comparison CSVs & evaluation summaries
└── tests/                              # 21 automated pytest unit & AppTest checks
```

---

## 5. Dataset Source & License
- **Primary Dataset:** **SmartMeter Energy Consumption Data in London Households** (*Low Carbon London* project led by UK Power Networks).
- **Official Source:** [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households) (with partitioned CSV mirror `Small LCL Data` used for `LCL-June2015v2_0.csv`, `_1.csv`, `_2.csv`, `_140.csv` plus official `Tariffs.xlsx`).
- **License:** **Creative Commons Attribution 4.0 (CC BY 4.0)** — permits academic, portfolio, and commercial reuse with attribution to UK Power Networks / Greater London Authority.
- **Loaded Scale:** `4,000,000` raw half-hourly readings across **`115` unique households** (`3,000,000` Standard `Std` rows + `1,000,000` dynamic Time-of-Use `ToU` rows) spanning **`2011-12-06` to `2014-02-28`** (`814` days).
- **Ground-Truth Note:** The real dataset contains **no verified theft labels**. GridGuard trains unsupervised models on real consumption and validates detection capability on a separate synthetic anomaly benchmark stored in `data/synthetic/`.

---

## 6. Data Preprocessing Methodology (Modules A & B)
- **Schema Standardization:** Trims trailing header whitespace (e.g., `'KWH/hh (per half hour) '`) and maps column aliases into canonical fields (`consumer_id`, `timestamp`, `consumption_kwh`, `tariff_type`).
- **Cleaning Decisions (`4,000,000` $\rightarrow$ `3,997,239` rows):**
  - Removed **`2,761`** exact duplicate rows (`0` conflicting key duplicates, `0` invalid timestamps, `0` negative readings).
  - Converted **`114`** sentinel `'Null'` strings to `NaN` with `is_missing_reading=True` rather than fabricating readings.
  - Detected **`768`** irregular timestamp intervals (`540` gaps $> 30$ min, `228` intervals $< 30$ min).
  - **Outlier Preservation Policy:** Deleted **`0`** extreme values—retaining `377,796` readings above the global IQR fence (`0.5485 kWh`), `3,997` readings above the 99.9th percentile (`3.369 kWh`, max `7.567 kWh`), and `112,593` zero-kWh readings.
- **Aggregation:** Aggregated half-hourly data to **`83,520` consumer-day records** (`data/processed/daily_consumption.parquet`) preserving valid, zero, and missing reading counts per day.

---

## 7. Exploratory Data Analysis Findings (Module C)
All 12 analytical visualizations (`outputs/figures/01_*.png`–`12_*.png`) are generated via Matplotlib, Seaborn, and Plotly:
- **Strong Right Skewness:** Half-hourly skewness is `4.7818` (median `0.128 kWh` vs. mean `0.233 kWh`). Across consumers, mean daily usage is **`11.069 kWh/day`** vs. median **`8.782 kWh/day`**.
- **Seasonal Swing (~50%):** **Winter** averages **`13.22 kWh/day`** compared to **Summer** at **`8.82 kWh/day`**, proving static global thresholds are unsuitable.
- **Hourly & Weekly Load Curves:** Weekday demand ramps from `06:00–08:00`, weekend usage stays higher midday (`10:00–15:00`), and both peak at **19:00 (`~0.34 kWh/30 min`)**. **Sunday** shows the highest daily mean (`11.56 kWh/day`).
- **Dormant / High-Variability Accounts:** `MAC000037` recorded **`99.25%` zero half-hourly readings** across `815` days (`mean = 0.080 kWh/day`, `CV = 2.775`), and `839` sudden day-over-day jump/drop events ($\le -70\%$ or $\ge +200\%$) were observed cohort-wide.

---

## 8. Feature Engineering (Module D)
Engineered **`31` documented features** (`44` total columns in `data/processed/daily_features.parquet`), verified leakage-free by unit tests (`tests/test_feature_engineering.py`):
- **Consumption & Causal Baselines (`shift(1)`):** `prev_1d_kwh`, `prev_7d_kwh`, expanding `hist_mean_kwh` / `hist_median_kwh` / `hist_std_kwh`, rolling `7d`/`14d`/`30d` means & stds, `pct_change_1d`, `pct_dev_rolling_14d`, `rolling_14d_zscore`.
- **Time-Based Features:** `day`, `week`, `month`, `day_of_week`, `is_weekend`, `season` (plus `hour` for sub-daily inputs).
- **Behavioral Features:** Past-only `rolling_14d_drop_count`, `rolling_14d_spike_count`, `hist_unusual_count`, `consecutive_zero_days`, `consecutive_unusual_days`, `rolling_14d_cv`, and composite `irregularity_score`.
- **Cold-Start Guard:** `has_sufficient_history` (`>= 7` prior days; `82,715` eligible rows).

---

## 9. Statistical & Machine Learning Anomaly Detection (Modules E & F)

### Statistical Detectors (`82,715` Eligible Consumer-Days)
| Method | Flagged Count | Share | Key Characteristics |
| :--- | ---: | ---: | :--- |
| **Causal Z-Score ($\|z\| \ge 3$)** | `1,245` | `1.505%` | Conservative; extreme past spikes inflate $\sigma_{\text{past}}$ |
| **Causal IQR ($k = 1.5$)** | `3,845` | `4.648%` | Non-parametric; misses near-zero drops when lower bound $\le 0$ |
| **14-Day Rolling Baseline** | `5,075` | `6.136%` | Captures **`3,151` sudden drops** and **`1,924` spikes** |

### Unsupervised ML Detectors (Chronological Train Cutoff `<= 2013-07-11`)
`StandardScaler` is fitted strictly on the chronological training period (`58,006` rows) and persisted with all three models in `models/gridguard_ml_pipeline.joblib`:

| Algorithm | Fit Time | Flagged Count | Share | Consumers Flagged | Mean kWh When Flagged |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Isolation Forest** | `0.90s` | `2,434` | `2.943%` | `62` | `36.328` |
| **Local Outlier Factor (`novelty=True`)** | `4.31s` | `2,678` | `3.238%` | `115` | `13.610` |
| **One-Class SVM (`rbf`)** | `0.19s` | `3,622` | `4.379%` | `111` | `23.839` |

---

## 10. Consumer Clustering & Investigation Scoring (Modules G & H)

### K-Means Behavioral Clustering ($k = 4$, Silhouette = `0.3787`)
| Derived Cluster Label | Consumers | Mean Daily kWh | CV | Unusual Rate | Zero-Day Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Moderate Stable Consumption** | `73` | `8.95` | `0.291` | `4.02%` | `0.18%` |
| **Consistently Low Consumption** | `26` | `6.89` | `0.547` | `11.85%` | `0.05%` |
| **Consistently High Consumption** | `15` | `29.36` | `0.443` | `6.16%` | `0.01%` |
| **Very Low / Intermittent Usage** | `1` | `0.08` | `2.775` | `1.72%` | `87.24%` |

> High consumption alone is **not** suspicious: Cluster 2 averages `29.36 kWh/day` steadily (`0.01%` zero-day rate), reflecting larger household loads rather than irregular behavior.

### Transparent Investigation Priority Heuristic (0–100)
Combines 5 configurable weights: Deviation Magnitude (`25%`), Repeated Unusual Days (`20%`), Sudden/Sustained Drops (`25%`), Detector Consensus (`20%`), and Duration (`10%`).
- **Priority Distribution (`83,520` records):** `High priority`: **`39`** (`0.05%`), `Medium priority`: **`882`** (`1.06%`), `Low priority`: **`11,213`** (`13.43%`), `Normal`: **`70,581`** (`84.51%`), `Insufficient data`: **`805`** (`0.96%`).

---

## 11. Model Validation & Results (Module I)

### Synthetic Anomaly Benchmark (`50` Injected Anomalies / `14,296` Evaluated Days)
| Method | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GridGuard Risk Score ($\ge 25$)** | `0.0464` | **`1.0000`** | `0.0887` | **`0.9895`** | **`0.2954`** |
| **Historical Baseline** | `0.0479` | **`1.0000`** | `0.0914` | `0.9692` | `0.0635` |
| **Isolation Forest** | `0.0462` | `0.2400` | `0.0774` | `0.9391` | `0.0940` |
| **Local Outlier Factor** | `0.0667` | `0.4600` | `0.1165` | `0.8854` | `0.0845` |
| **One-Class SVM** | `0.0399` | `0.4000` | `0.0726` | `0.7845` | `0.0904` |

- **Key Finding:** Global ML detectors (`Isolation Forest`, `One-Class SVM`) achieved `0.0` recall on `sudden_sustained_drop` because a high-usage household dropping 75% still falls within normal global ranges, whereas **Historical Baseline** and **GridGuard Risk Score** achieved **`1.0000` recall** across all 4 fault/tampering scenarios (`sudden_sustained_drop`, `zero_flatline_fault`, `intermittent_tampering`, `meter_spike_fault`).
- **Chronological Stability:** Out-of-sample detection rates remained consistent between the training period (`58,006` rows) and unseen test period (`24,709` rows), e.g., Isolation Forest `3.001%` vs. `2.805%` and Rolling Baseline `6.067%` vs. `6.297%`.

---

## 12. Visual Outputs & Dashboard Views
Generated analytical figures in `outputs/figures/`:
- Hourly Weekday vs. Weekend Load Profile: [06_hourly_patterns.png](file:///c:/Users/Sakshi/Desktop/GridGuard/outputs/figures/06_hourly_patterns.png)
- Multi-Method Consumer Anomaly Timeline: [14_example_consumer_anomalies.png](file:///c:/Users/Sakshi/Desktop/GridGuard/outputs/figures/14_example_consumer_anomalies.png)
- K-Means Consumer Clusters in PCA Space: [16_consumer_clusters_pca.png](file:///c:/Users/Sakshi/Desktop/GridGuard/outputs/figures/16_consumer_clusters_pca.png)
- Synthetic Benchmark ROC & PR Curves: [17_synthetic_roc_pr_curves.png](file:///c:/Users/Sakshi/Desktop/GridGuard/outputs/figures/17_synthetic_roc_pr_curves.png)

Interactive Streamlit pages (`app.py`): **Overview**, **Consumption Analytics**, **Anomaly Detection**, **Consumer Investigation**, **Consumer Clustering**, **Model Performance**, **Reports**, and **About GridGuard** (plus validated custom CSV upload & CSV/JSON export).

---

## 13. Installation & Execution (Windows PowerShell)

```powershell
# 1. Navigate to project root
cd C:\Users\Sakshi\Desktop\GridGuard

# 2. Activate project virtual environment (or create one and install requirements)
.\.venv\Scripts\Activate.ps1
# If setting up from scratch:
# python -m venv .venv
# .\.venv\Scripts\pip.exe install -r requirements.txt

# 3. (Fresh clone) Download sample data & run full pipeline (Modules A–I)
.\.venv\Scripts\python.exe run_pipeline.py --download-sample

# 4. Run automated test suite (21 tests across all modules + Streamlit AppTest)
.\.venv\Scripts\python.exe -m pytest tests\ -v

# 5. Launch the interactive GridGuard web application
.\.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 14. Limitations & Future Scope
**Limitations:**
1. No verified real-world theft labels in the London dataset; synthetic recall evaluates *modeled* patterns only.
2. Legitimate behavioral events (vacations, EV adoption, electric heating changes) cause natural false positives.
3. No household appliance inventory or ambient temperature join in the daily table (temperature & `Tariffs.xlsx` price signals are natural next extensions).

**Future Scope:**
- Integrate `Tariffs.xlsx` dynamic pricing and London temperature logs as exogenous features to separate weather/price demand elasticity from abnormal drops.
- Add half-hourly autoencoder / LSTM reconstruction anomaly detection for sub-daily load-shape shifts.
- Add a field-inspection feedback loop so verified inspection outcomes enable semi-supervised calibration.

---

## 15. Additional Documentation
- Mathematical & Algorithmic Intuition: [docs/TECHNICAL_INTUITION.md](file:///c:/Users/Sakshi/Desktop/GridGuard/docs/TECHNICAL_INTUITION.md)
- Data Science Internship Interview Guide (16 Q&As): [docs/INTERVIEW_PREP.md](file:///c:/Users/Sakshi/Desktop/GridGuard/docs/INTERVIEW_PREP.md)
