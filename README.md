# ⚡ Smart Grid Multi-Horizon Forecasting & Adaptive Conformal Calibration (v4.1)
### *Strictly Causal Apache Spark MLlib Pipeline with Regime-Adaptive Simplex NNLS, Delayed-Feedback ACI, and Indexed MongoDB Serving*

[![Scala](https://img.shields.io/badge/Scala-2.12.18-DC322F?logo=scala&logoColor=white)](https://scala-lang.org)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-3.5.1-E25A1C?logo=apachespark&logoColor=white)](https://spark.apache.org)
[![Spark MLlib](https://img.shields.io/badge/Spark_MLlib-Multi--Horizon_NNLS-E25A1C)](https://spark.apache.org/mllib/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Community_8.2-47A248?logo=mongodb&logoColor=white)](https://mongodb.com)
[![Python](https://img.shields.io/badge/Python-Auxiliary_Benchmarks-3776AB?logo=python&logoColor=white)](https://python.org)

---

## 📌 Overview (v4.1)

This repository implements an end-to-end, strictly causal distributed load forecasting and uncertainty quantification pipeline in **Apache Spark 3.5.1 (Scala 2.12.18)**, **Spark MLlib**, **MongoDB 8.2**, and **Python** on the **Low Carbon London (LCL)** Smart Meter dataset ([UK Data Service DOI: `10.5255/UKDA-SN-7857-2`](https://doi.org/10.5255/UKDA-SN-7857-2)).

### Cohort & Alignment
- **6 socioeconomically balanced blocks:** `block_2`, `block_16` (Affluent), `block_62`, `block_63` (Comfortable), `block_78`, `block_79` (Adversity).
- **Quality filtering:** `9,002,178` raw rows $\to$ `9,001,434` valid rows (`299` non-numeric/null dropped, `445` readings $\ge 5.0$ kWh/hh dropped).
- **Household cohort funnel (`300 -> 299 -> 283`):** `300` unique households in raw CSVs; `0` dropped by `FeatureEngineering` (`dropped_households.csv` header-only). `MAC001653` starts `2013-10-24 00:30 UTC` (after `ts70`/`ts80`, so `299` households appear in train KMeans: `138 + 122 + 39 = 299`, while remaining eligible in test). `17` other households stopped reporting on/before `2013-10-15 00:00 UTC`, leaving **`283` active test households** (`282` seen in train + `MAC001653`) after `lag_336` and `lead(h)` purging.
- **Temporal & weather alignment (UTC):** DarkSky weather covariates (`temperature`, `humidity`, `wind_speed`, `apparent_temperature`) are left-joined strictly at **issue time $t$** (imputation means fitted on train only). Target-time calendar features (`t_*_h{h}`) are deterministic at $t + h \times 1800\text{s}$. Raw UK bank holiday CSV date transpositions (2012/2013) are sanitized against canonical England & Wales dates.

### Key v4.1 Capabilities
- **Direct Multi-Horizon Forecasting ($h \in \{1, 2, 12, 48\}$):** 30m, 1h, 6h, and 24h direct targets (`lead(energy_kwh, h)`) with **22 causal features** for $h \in \{1,2,12\}$ and **23** for $h=48$ (adds `lag_288`, exact 7d lag relative to $t+48$).
- **Strictly Causal Anomaly Detection (`AnomalyDetection.scala`):** Trailing 336-slot past-window rolling MAD modified z-score (`rowsBetween(-336, -1)`, lagged flag `is_anomaly_mad_lag1`), benchmarked under synthetic fault injection (spikes, zero dropouts, flatlines, combined) against Global IQR and Per-HH Train IQR.
- **Regime-Adaptive Simplex-Constrained NNLS Ensemble (`EnsembleModels.scala`):** Convex holdout blending over a strict **70 / 5 / 5 / 20 chronological split** (Train / Val-Blend / Val-Cal / Test) with $1800h$-second target boundary guards. Train-fitted KMeans ($K=3$) $\times$ Peak (17–21 UTC) $\times$ ToU defines **12 discrete regimes**.
- **Heteroscedastic Conformal Calibration & Delayed-Feedback ACI (`run_aux_benchmarks.py`):** Regime-normalized split conformal intervals (90% / 95%) plus online **Rolling 14d** and **Gibbs & Candès (2021) ACI** ($\gamma \in \{0.005, 0.01, 0.02\}$) using strictly **delayed feedback** (`delay = h`, matching `err_{t-h}` on a gap-free 30-min grid).
- **Rigorous Statistical & Systems Validation:** Cross-sectional panel Diebold–Mariano + HLN + Newey–West HAC (`lag = h-1` and conservative `max(h-1, 48)`), 283-HH Wilcoxon signed-rank tests, 3-seed stability (`{42, 123, 2025}`), zero-shot cross-ACORN transfer (unseen `Adversity`), 1–12 thread strong scaling, 1–12 block throughput scaling (`17.84M` rows), Spark vs. scikit-learn 3-block parity, and MongoDB 8.2 query benchmarks (Q1–Q4 on 1M documents).

---

## 📊 Key Experimental Results (v4.1, Seed 42)

### Multi-Horizon Point Forecasting (Full 283-HH Test Cohort)

| Horizon | Model | RMSE ↓ | MAE ↓ | $R^2$ ↑ | WAPE (%) ↓ | Skill vs. Persist. ↑ | $n_{\text{test}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $h=1$ (30m) | Persistence ($y_t$) | 0.2065 | 0.0966 | 0.5640 | 38.41 | 0.0000 | 1,780,170 |
| $h=1$ (30m) | Global NNLS | 0.1833 | 0.0945 | 0.6565 | 37.57 | +0.1124 | 1,780,170 |
| $h=1$ (30m) | **Regime NNLS** | **0.1832** | **0.0938** | **0.6570** | **37.29** | **+0.1130** | 1,780,170 |
| $h=2$ (1h) | Persistence ($y_t$) | 0.2549 | 0.1241 | 0.3359 | 49.38 | 0.0000 | 1,779,887 |
| $h=2$ (1h) | **Regime NNLS** | **0.2095** | **0.1121** | **0.5514** | **44.57** | **+0.1781** | 1,779,887 |
| $h=12$ (6h) | Persistence ($y_t$) | 0.3751 | 0.2183 | −0.4367 | 86.80 | 0.0000 | 1,777,057 |
| $h=12$ (6h) | **Global NNLS** | **0.2349** | 0.1335 | **0.4363** | 53.09 | **+0.3736** | 1,777,057 |
| $h=12$ (6h) | Regime NNLS | 0.2352 | **0.1334** | 0.4353 | **53.06** | +0.3731 | 1,777,057 |
| $h=48$ (24h) | Persistence ($y_t$) | 0.2871 | 0.1418 | 0.1597 | 56.33 | 0.0000 | 1,766,869 |
| $h=48$ (24h) | **Regime NNLS** | **0.2207** | **0.1172** | **0.5032** | **46.56** | **+0.2311** | 1,766,869 |

*3-seed stability (`{42, 123, 2025}`):* Regime NNLS achieves `0.1830 ± 0.0006` (`h=1`) and `0.2210 ± 0.0005` (`h=48`).

### Delayed-Feedback Conformal & ACI Calibration (45-HH Panel, $T \approx 6{,}027\text{--}6{,}074$ Eval Half-Hours)
- Full 283-HH **Regime vs. Global** static conformal cuts Winkler score by **6.22%–8.75%** across all 4 horizons (both 90% and 95% targets).
- **Delayed ACI ($\gamma=0.01$)** (`feedback_delay_slots = h`) converges to **89.98%–90.00%** (90% target) and **95.00%–95.01%** (95% target), consistent with Gibbs & Candès's Proposition 4.1 $O(1/(\gamma T))$ bound ($\le 1.68\%$ undelayed; $\le 2.48\%$ including the $h/T \le 0.80\%$ delayed-feedback shift at $h=48$).

### Systems & MongoDB 8.2 Benchmarks
- **Strong scaling (3 blocks, 4.47M rows):** `185.98 s` (`local[1]`) $\to$ `44.34 s` (`local[12]`) = **4.19× speedup**.
- **Data volume scaling (`local[*]`):** `65.1K rows/s` (1 blk, 1.49M) $\to$ `121.7K rows/s` (12 blk, 17.84M rows).
- **MongoDB 8.2 (1M docs, 250K/h, ~41 HH/h):**
  - `Q1` (7-day single-meter multi-horizon, 1,344 docs): `703.94 ms` $\to$ `6.17 ms` (`IXSCAN`, **114.05×**)
  - `Q2` (peak anomaly scan, 12,293 docs): `741.75 ms` $\to$ `41.60 ms` (`IXSCAN`, **17.83×**)
  - `Q3` (95% breach alert via materialized `is_breach_95`, 16,788 docs): `731.05 ms` $\to$ `57.13 ms` (`IXSCAN`, **12.80×**)
  - `Q4` (ACORN×ToU×regime RMSE agg via covering index on `sq_error`, 26 docs): `814.75 ms` $\to$ `272.72 ms` (`PROJECTION_COVERED+IXSCAN`, **2.99×**)

---

## 🛠️ Hardware & Software Environment
- **CPU / RAM:** AMD Ryzen 5 4600H (6 cores / 12 threads), 16 GB RAM (8 GB Spark heap, 120 shuffle partitions)
- **Stack:** OpenJDK 11.0.31, Apache Spark 3.5.1, Scala 2.12.18, SBT 1.10.10, MongoDB 8.2, MongoDB Spark Connector 10.4.0
- **Python:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `pymongo`, `psutil`

---

## 📂 Repository Structure

```text
├── build.sbt                     # SBT build (Spark 3.5.1, MongoDB Spark Connector 10.4.0)
├── project/                      # SBT version (1.10.10) & plugins
├── src/main/scala/
│   ├── Main.scala                # CLI orchestrator, modes & MongoDB persistence
│   ├── DataLoader.scala          # LCL CSV loader, issue-time weather & UK holiday sanitizer
│   ├── FeatureEngineering.scala  # Strictly causal lags, [-47,0] rolling, t+h calendar
│   ├── AnomalyDetection.scala    # Train IQR & causal rolling MAD ([-336,-1])
│   ├── EnsembleModels.scala      # 70/5/5/20 split, KMeans regimes, NNLS, conformal, ablations
│   ├── Evaluator.scala           # RMSE, MAE, R2, WAPE, MAPE, skill, error decomposition
│   └── MongoWriter.scala         # v4.1 schema (is_breach_95, sq_error) & compound indexes
├── run_aux_benchmarks.py         # Panel DM, Wilcoxon, delayed ACI, fault-inj, sklearn, MongoDB
├── run_pipeline.ps1              # End-to-end Windows PowerShell runner
├── results/                      # All compact v4.1 summary CSVs & regime_weights.json
└── .gitignore                    # Excludes build caches, backups, & ~55 MB residual CSVs
```

---

## 🚀 Reproducing Results

1. Place the official LCL dataset ([DOI: `10.5255/UKDA-SN-7857-2`](https://doi.org/10.5255/UKDA-SN-7857-2)) in `DATA_PATH` (`halfhourly_dataset/block_*.csv`, `informations_households.csv`, `weather_hourly_darksky.csv`, `uk_bank_holidays.csv`).
2. Run the Spark pipeline (adjust `JAVA_HOME` / `sbt` path as needed):
   ```powershell
   sbt "run --RUN_MODE=full --WRITE_MONGO=true --MONGO_MAX_ROWS=250000"
   ```
3. Run the auxiliary Python verification & benchmark suite:
   ```powershell
   python run_aux_benchmarks.py --only dm,aci,wape,anomaly,sklearn,mongo
   ```
