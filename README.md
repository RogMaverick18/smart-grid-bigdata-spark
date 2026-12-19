# ⚡ Smart Grid Big Data Analytics with Apache Spark, Scala & MongoDB (v2)
### *Distributed Time-Series Ingestion, Weather Integration, Ensemble Forecasting & Anomaly Detection on 167M+ Smart Meter Readings*

[![Scala](https://img.shields.io/badge/Scala-2.12.18-DC322F?logo=scala&logoColor=white)](https://scala-lang.org)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-3.5.1-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org)
[![Spark MLlib](https://img.shields.io/badge/Spark_MLlib-Weighted_Ensemble-E25A1C)](https://spark.apache.org/mllib/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Community_8.2-47A248?logo=mongodb&logoColor=white)](https://mongodb.com)
[![Python](https://img.shields.io/badge/Python-Visualizations-3776AB?logo=python&logoColor=white)](https://python.org)

---

## 📌 Project Overview (v2)
Smart grids generate high-frequency, massive-scale telemetry across millions of smart electricity meters. Processing this volume of time-series data requires distributed frameworks capable of scalable ingestion, per-household feature engineering, statistical anomaly detection, and accurate load forecasting.

This project implements an end-to-end distributed analytics pipeline in **Apache Spark (Scala 2.12)**, **Spark MLlib**, and **MongoDB**, using the **Low Carbon London (LCL)** Smart Meter dataset ([UK Data Service DOI: `10.5255/UKDA-SN-7857-2`](https://doi.org/10.5255/UKDA-SN-7857-2)) enriched with hourly London meteorological data. On commodity single-node hardware, evaluation runs on block 0 (`1,205,274` valid rows, `45` households; `964,104` train / `241,170` test spanning Nov 2013–Feb 2014), while the Spark DAG scales directly to all 112 blocks (`167.8M` rows, `5,566` households).

### Key Upgrades in v2
- **Weather Data Integration (`DataLoader.scala`)**: Joins hourly weather data (`temperature`, `humidity`, `wind_speed`, `apparent_temperature`) with half-hourly smart meter readings via truncated hourly timestamps, expanding the feature space from 13 to **17 features**.
- **Weekly Lag & Weekend Features (`FeatureEngineering.scala`)**: Adds weekly seasonality lag (`lag_336`), cyclical day-of-week encodings (`dow_sin`, `dow_cos`), and `is_weekend` alongside short-term lags and 24-hour rolling statistics.
- **Tuned Weighted Ensemble & Sensitivity Studies (`EnsembleModels.scala`)**: Uses weighted soft voting (`0.50 GBT + 0.35 RF + 0.15 LR`), extracts RF & GBT feature importances, runs a 16-combination weight sensitivity grid search (`0.2465–0.2492`, $\Delta = 0.0027$), and evaluates 8 RF/GBT hyperparameter configurations (`Light`, `Default`, `Heavy` with $\eta=0.05$ for GBT-Heavy, and `Deep`).
- **MAPE & Granular Error Decomposition (`Evaluator.scala`)**: Evaluates RMSE, MAE, $R^2$, and MAPE, plus RMSE breakdowns by **hour of day**, **season**, and **consumption quartile**.
- **Scalability Benchmark (`Main.scala`)**: Optional multi-block throughput benchmark (`RUN_SCALABILITY`) across 1, 2, 5, 10, and 20 CSV blocks.
- **Expanded Visualization Suite (`visualize.py`)**: Generates 10 publication-ready plots including hourly, seasonal, and quartile error decompositions.

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    A["LCL Smart Meter Data (167M+ Rows) + Hourly Weather CSV"] -->|Explicit Schema & Filtering| B["DataLoader.scala: Distributed Ingestion & Weather Join"]
    B --> C["FeatureEngineering.scala: 17 Lag, Rolling, Calendar & Weather Features"]
    C --> D["AnomalyDetection.scala: Per-Household Tukey IQR (1.5x IQR)"]

    D --> E{"Distributed MLlib Models (80/20 Chronological Split)"}
    E --> E1["Linear Regression (MaxIter=100, Reg=0.01)"]
    E --> E2["Random Forest (100 Trees, Depth=10)"]
    E --> E3["Gradient Boosted Trees (50 Iter, Depth=6)"]

    E1 & E2 & E3 --> F["Weighted Ensemble (0.50 GBT + 0.35 RF + 0.15 LR)"]
    F --> G["Evaluator.scala: Ablation, Sensitivity & Error Decomposition"]
    F --> H["MongoWriter.scala: Spark MongoDB Connector 10.4.0"]
    H --> I[("MongoDB: smart_grid.predictions")]
    I --> J["visualize.py: 10 Diagnostic & Error Charts"]
```

---

## 🔬 Pipeline Modules

### 1. Distributed Ingestion & Weather Join (`DataLoader.scala`)
- Loads LCL half-hourly `block_*.csv` files with an explicit Spark schema (`LCLid`, `tstp`, `energy(kWh/hh)`).
- Filters invalid timestamps, negative readings, and implausible spikes (`>= 5.0` kWh/hh).
- Configurable block loading (`BLOCK_COUNT`: `1` for dry runs, `10` for medium runs, `0` for all 112 blocks).
- Left-joins hourly weather records (`weather_hourly_darksky.csv`) and fills missing meteorological values with column averages.

### 2. Window Function Feature Engineering (`FeatureEngineering.scala`)
Computes 17 features partitioned by `LCLid` and ordered by `timestamp`:
- **Lag Features (4):** `lag_1` (30 min), `lag_2` (1 hr), `lag_48` (24 hr), `lag_336` (1 week).
- **Rolling Statistics (2):** 24-hour backward rolling mean (`rolling_avg_48`) and standard deviation (`rolling_std_48`).
- **Cyclical & Calendar (7):** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `half_hour`, `month`, `is_weekend`.
- **Weather (4):** `temperature`, `humidity`, `wind_speed`, `apparent_temperature`.

### 3. Per-Household Anomaly Detection (`AnomalyDetection.scala`)
- Computes per-household quartiles (`Q1`, `Q3`) via `percentile_approx(..., 1000)` ($\le 0.1\%$ relative rank error) and flags readings outside `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` (`is_anomaly = 1`; test split rate `8.37%`, peak `21.6%` at `19:00`).

### 4. Weighted Ensemble & Sensitivity Studies (`EnsembleModels.scala`)
- Splits chronologically at the 80th percentile of timestamps (preventing look-ahead leakage).
- Trains LR, RF, and GBT in Spark MLlib and combines predictions using weighted soft voting (`0.50 * pred_gbt + 0.35 * pred_rf + 0.15 * pred_lr`).
- Ranks RF and GBT feature importances and optionally executes weight-grid sensitivity and 8-variant hyperparameter sensitivity (`RF-Light/Default/Heavy/Deep`, `GBT-Light/Default/Heavy/Deep`).

### 5. Evaluation, MongoDB Persistence & Visualization (`Evaluator.scala`, `MongoWriter.scala`, `visualize.py`)
- Computes **RMSE**, **MAE**, **$R^2$**, and **MAPE** across all models, plus RMSE decomposition by **hour**, **season**, and **consumption quartile**.
- Writes per-household predictions, base-model outputs, anomaly flags, and absolute errors to `smart_grid.predictions` in MongoDB.
- `visualize.py` queries MongoDB and produces **10 PNG charts**:
  1. `1_predictions_vs_actual.png` — 7-day single-household forecast vs. actual with IQR anomaly markers
  2. `2_ablation_rmse_comparison.png` — Ablation RMSE bar chart vs. prior baseline
  3. `3_ablation_metrics_table.png` — Summary table of RMSE, MAE, $R^2$, and MAPE
  4. `4_actual_vs_predicted_scatter.png` — Actual vs. predicted scatter plot ($R^2$)
  5. `5_residual_distribution.png` — Prediction residual histogram & KDE
  6. `6_hourly_consumption_pattern.png` — 24-hour mean actual vs. predicted demand curve
  7. `7_anomaly_rate_by_hour.png` — Hourly anomaly rate distribution
  8. `8_rmse_by_hour.png` — Error decomposition by hour of day
  9. `9_rmse_by_season.png` — Error decomposition by season
  10. `10_rmse_by_consumption_quartile.png` — Error decomposition by consumption quartile (Q1–Q4)

---

## 📊 Experimental Results (LCL Benchmark)

| Model | RMSE ↓ | MAE ↓ | $R^2$ ↑ | MAPE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Prior Baseline LR (Ali et al., 2024) | 0.3729 | — | — | — |
| Linear Regression (Ours) | 0.2521 | 0.1460 | 0.7942 | 48.61% |
| Random Forest (Default) | 0.2500 | 0.1387 | 0.7975 | 42.93% |
| Gradient Boosted Trees (Default) | 0.2525 | 0.1416 | 0.7935 | 42.68% |
| **Weighted Ensemble (Ours)** | **0.2478** | **0.1389** | **0.8011** | **42.96%** |

---

## 📂 Repository Structure

```text
├── build.sbt                              # SBT build, Spark 3.5.1 & MongoDB Connector 10.4.0
├── project/
│   ├── build.properties                   # SBT version (1.10.10)
│   └── plugins.sbt                        # sbt-assembly plugin
├── src/
│   ├── .scalafmt.conf                     # Scala formatting configuration
│   └── main/scala/
│       ├── Main.scala                     # SparkSession config, experiment flags & orchestrator
│       ├── DataLoader.scala               # CSV ingestion, filtering & weather join
│       ├── FeatureEngineering.scala       # Window lags, rolling stats & cyclical encodings
│       ├── AnomalyDetection.scala         # Per-household Tukey IQR outlier flagging
│       ├── EnsembleModels.scala           # LR, RF, GBT, weighted voting & sensitivity studies
│       ├── Evaluator.scala                # Ablation metrics & hourly/seasonal/quartile RMSE
│       └── MongoWriter.scala              # MongoDB persistence (smart_grid.predictions)
├── run_pipeline.ps1                       # Windows PowerShell runner (Java 11 + MongoDB + SBT + Python)
├── visualize.py                           # Generates 10 analytical PNG plots from MongoDB
├── .gitignore                             # Excludes build targets, IDE caches & Spark temp files
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- **Java 11** (OpenJDK 11)
- **Scala 2.12.18** & **SBT 1.10.10**
- **Apache Spark 3.5.1**
- **MongoDB** running on `localhost:27017`
- **Python 3.9+** with `pandas`, `numpy`, `matplotlib`, `seaborn`, `pymongo`

### Data Setup
1. Obtain the **Low Carbon London (LCL)** half-hourly dataset ([UK Data Service DOI: `10.5255/UKDA-SN-7857-2`](https://doi.org/10.5255/UKDA-SN-7857-2) / [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households)).
2. Place `halfhourly_dataset/block_*.csv` (and `weather_hourly_darksky.csv` if `USE_WEATHER = true`) inside the `DATA_PATH` configured in `src/main/scala/Main.scala`.
3. Configure experiment flags in `src/main/scala/Main.scala` (`BLOCK_COUNT`, `USE_WEATHER`, `RUN_SENSITIVITY`, `RUN_SCALABILITY`) and update `spark.local.dir` / `DATA_PATH` for your environment.

### Build & Run
```bash
# 1. Clone repository
git clone https://github.com/RogMaverick18/smart-grid-bigdata-spark.git
cd smart-grid-bigdata-spark

# 2. Compile with SBT
sbt compile

# 3. Execute distributed Spark pipeline
sbt run

# 4. Generate all 10 analytical visualizations from MongoDB
python visualize.py
```

On Windows, you can also run the automated helper script (after adjusting `$JAVA11_PATH` if needed):
```powershell
.\run_pipeline.ps1
```
