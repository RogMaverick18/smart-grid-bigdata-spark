# ⚡ Smart Grid Big Data Analytics with Apache Spark, Scala & MongoDB
### *Distributed Time-Series Ingestion, Ensemble Forecasting & Anomaly Detection on 167M+ Smart Meter Readings*

[![Scala](https://img.shields.io/badge/Scala-2.12-DC322F?logo=scala&logoColor=white)](https://scala-lang.org)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-3.x-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org)
[![Spark MLlib](https://img.shields.io/badge/Spark_MLlib-Ensemble_Models-E25A1C)](https://spark.apache.org/mllib/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Distributed_Store-47A248?logo=mongodb&logoColor=white)](https://mongodb.com)
[![Python](https://img.shields.io/badge/Python-3.10_%7C_Visualizations-3776AB?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📌 Project Overview
Smart grids generate high-frequency, massive-scale telemetry across millions of smart electricity meters. Processing this deluge of streaming time-series data requires distributed computing frameworks capable of handling petabyte-scale throughput, near real-time anomaly detection, and accurate load forecasting.

This project implements an end-to-end distributed Big Data analytics pipeline using **Apache Spark**, **Scala**, **Spark MLlib**, and **MongoDB** evaluated on the London SmartMeter dataset (scaling up to **167 Million+ rows / half-hourly readings**).

---

## 🏗️ System Architecture & Data Flow

```mermaid
flowchart TD
    A[Smart Meter Time-Series: 167M+ Rows] -->|Custom Schema Parsing| B[DataLoader.scala: Distributed Ingestion]
    B --> C[FeatureEngineering.scala: Temporal & Window Aggregates]
    C --> D[AnomalyDetection.scala: Household IQR & Dynamic Z-Score]
    
    D --> E{Distributed Ensemble Regressors}
    E --> E1[Random Forest Regressor]
    E --> E2[Gradient Boosted Trees - GBT]
    E --> E3[Linear Regression Baseline]
    E --> E4[Stacking / Weighted Ensemble]
    
    E1 & E2 & E3 & E4 --> F[Evaluator.scala: Distributed Ablation Study RMSE / MAE / R²]
    F --> G[MongoWriter.scala: Spark MongoDB Connector]
    G --> H[(MongoDB Time-Series Collections)]
    H --> I[visualize.py: Publication-Ready Analysis]
```

---

## 🔬 Core Components & Innovations

### 1. **Distributed High-Throughput Ingestion (`DataLoader.scala`)**
- Optimized for distributed execution across multi-core executors with partition tuning (`spark.sql.shuffle.partitions = 200`).
- Configurable multi-scale block batching (from 1.2M rows dry runs to full 167M+ row cluster-scale executions).

### 2. **Window Function Feature Engineering (`FeatureEngineering.scala`)**
- Generates lag features (30-min, 1-hr, 24-hr historical consumption).
- Computes moving averages, rolling standard deviations, and temporal cyclic embeddings (hour-of-day, day-of-week, seasonality).

### 3. **Per-Household IQR Anomaly Detection (`AnomalyDetection.scala`)**
- Flags suspicious consumption drops and surges (energy theft, smart meter malfunctions, or grid line faults) using statistical Interquartile Range (IQR) localized to each household's historical baseline.

### 4. **Distributed MLlib Ensemble Forecasting (`EnsembleModels.scala`)**
- Combines Gradient-Boosted Trees (GBT), Random Forest, and Linear Regression into a stacked ensemble to forecast short-term and peak energy demand.

### 5. **Persistence & Visual Analytics (`MongoWriter.scala` & `visualize.py`)**
- Directly streams inference results and flagged anomalies to MongoDB collections.
- Python visualizer produces 7 comprehensive analytical charts (ablation studies, residual distributions, diurnal demand curves).

---

## 📊 Analytical Visualizations

The pipeline generates publication-quality evaluations:
- `1_predictions_vs_actual.png`: Time-series forecasting tracking ground truth load.
- `2_ablation_rmse_comparison.png` & `3_ablation_metrics_table.png`: Quantitative performance ablation across model architectures.
- `4_actual_vs_predicted_scatter.png`: Regression goodness-of-fit scatter plot.
- `5_residual_distribution.png`: Error normality and residual density analysis.
- `6_hourly_consumption_pattern.png`: Diurnal consumption cycle across customer classes.
- `7_anomaly_rate_by_hour.png`: Diurnal anomaly rate mapping peak grid vulnerability periods.

---

## 📂 Repository Structure

```
├── build.sbt                              # SBT dependencies & Scala 2.12 build configuration
├── src/main/scala/
│   ├── Main.scala                         # SparkSession entrypoint & pipeline orchestrator
│   ├── DataLoader.scala                   # Distributed CSV ingestion & schema definition
│   ├── FeatureEngineering.scala           # Spark SQL window functions & lag features
│   ├── AnomalyDetection.scala             # Per-household IQR & statistical thresholding
│   ├── EnsembleModels.scala               # Spark MLlib GBT, RF & Stacking regressors
│   ├── Evaluator.scala                    # Distributed RMSE, MAE, R² evaluation
│   └── MongoWriter.scala                  # MongoDB Spark connector integration
├── visualize.py                           # Python matplotlib/seaborn visualization suite
└── *.png                                  # Generated analytical charts
```

---

## 🚀 Getting Started

### Prerequisites
- Java 8 or Java 11
- Scala 2.12.x & SBT (Simple Build Tool)
- Apache Spark 3.x
- MongoDB (Running on `localhost:27017` or configured URI)

### Build & Run
```bash
# 1. Clone repository
git clone https://github.com/RogMaverick18/smart-grid-bigdata-spark.git
cd smart-grid-bigdata-spark

# 2. Compile with SBT
sbt compile

# 3. Execute distributed pipeline
sbt run

# 4. Generate visual analytics
python visualize.py
```
