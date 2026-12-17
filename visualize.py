import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pymongo import MongoClient

def main():
    print("Connecting to MongoDB...")
    client = MongoClient("mongodb://localhost:27017")
    db = client["smart_grid"]
    collection = db["predictions"]

    total_docs = collection.count_documents({})
    print(f"Total documents in database: {total_docs}")
    if total_docs == 0:
        print("Error: No predictions found in MongoDB. Please run the Spark job first!")
        return

    # =====================================================================
    # FETCH ALL DATA
    # =====================================================================
    print("Fetching all predictions from MongoDB...")
    all_cursor = collection.find({}, {
        "_id": 0, "actual_kwh": 1, "predicted_kwh": 1,
        "lr_prediction": 1, "rf_prediction": 1, "gbt_prediction": 1,
        "is_anomaly": 1, "timestamp": 1, "household_id": 1,
        "hour": 1, "month": 1
    })
    df_all = pd.DataFrame(list(all_cursor))
    df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
    print(f"Loaded {len(df_all)} total prediction records")

    # =====================================================================
    # GLOBAL METRICS
    # =====================================================================
    def rmse(actual, pred):
        return np.sqrt(np.mean((actual - pred) ** 2))
    def mae(actual, pred):
        return np.mean(np.abs(actual - pred))
    def r2(actual, pred):
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    def mape(actual, pred):
        mask = actual > 0.01
        return np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100

    models = {
        "Linear Regression":      "lr_prediction",
        "Random Forest":          "rf_prediction",
        "Gradient Boosted Trees": "gbt_prediction",
        "Weighted Ensemble":      "predicted_kwh",
    }

    print("\n" + "=" * 75)
    print("  GLOBAL METRICS (All Households)")
    print("=" * 75)
    print(f"  {'Model':<25s} {'RMSE':>10s} {'MAE':>10s} {'R²':>10s} {'MAPE(%)':>10s}")
    print("-" * 75)

    global_metrics = {}
    for name, col_name in models.items():
        r = rmse(df_all["actual_kwh"], df_all[col_name])
        m = mae(df_all["actual_kwh"], df_all[col_name])
        r2v = r2(df_all["actual_kwh"], df_all[col_name])
        mp = mape(df_all["actual_kwh"], df_all[col_name])
        global_metrics[name] = {"rmse": r, "mae": m, "r2": r2v, "mape": mp}
        print(f"  {name:<25s} {r:>10.4f} {m:>10.4f} {r2v:>10.4f} {mp:>10.2f}")

    print("-" * 75)
    print(f"  {'Base Paper (Reference)':<25s} {'0.3729':>10s} {'-':>10s} {'-':>10s} {'-':>10s}")
    print("=" * 75)

    # =====================================================================
    # SINGLE HOUSEHOLD for time-series plot
    # =====================================================================
    print("\nFinding household with most records...")
    pipeline = [
        {"$group": {"_id": "$household_id", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 1}
    ]
    result = list(collection.aggregate(pipeline))
    target_household = result[0]["_id"]
    print(f"Selected: {target_household} ({result[0]['count']} records)")

    cursor = collection.find({"household_id": target_household}).sort("timestamp", 1)
    df_hh = pd.DataFrame(list(cursor))
    df_hh["timestamp"] = pd.to_datetime(df_hh["timestamp"])

    # Set styling
    sns.set_theme(style="darkgrid")
    plt.rcParams["font.sans-serif"] = "Arial"
    plt.rcParams["font.family"] = "sans-serif"

    output_dir = os.path.dirname(os.path.abspath(__file__))

    # =========================================================================
    # PLOT 1: Actual vs Predicted Time-Series (single household, 7 days)
    # =========================================================================
    plt.figure(figsize=(15, 6))
    plot_df = df_hh.iloc[:336].copy()

    plt.plot(plot_df["timestamp"], plot_df["actual_kwh"],
             label="Actual Consumption", color="#2c3e50", linewidth=1.5, alpha=0.9)
    plt.plot(plot_df["timestamp"], plot_df["predicted_kwh"],
             label="Ensemble Prediction", color="#e74c3c", linestyle="--", linewidth=1.2, alpha=0.8)

    anomalies = plot_df[plot_df["is_anomaly"] == 1]
    if not anomalies.empty:
        plt.scatter(anomalies["timestamp"], anomalies["actual_kwh"],
                    color="#e67e22", s=50, zorder=5, label="Detected Anomalies (IQR)",
                    edgecolors="black", linewidth=0.5)

    plt.title(f"Energy Consumption: Actual vs Ensemble Prediction ({target_household})",
              fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Timestamp", fontsize=12)
    plt.ylabel("Energy Consumption (kWh/hh)", fontsize=12)
    plt.legend(loc="upper right", frameon=True, shadow=True)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "1_predictions_vs_actual.png"), dpi=150)
    print("Saved: 1_predictions_vs_actual.png")
    plt.close()

    # =========================================================================
    # PLOT 2: Ablation RMSE Bar Chart (GLOBAL) — includes base paper
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 5))
    model_names = ["Linear\nRegression", "Random\nForest", "Gradient\nBoosting",
                   "Weighted\nEnsemble", "Base Paper\n(Reference)"]
    rmses = [global_metrics["Linear Regression"]["rmse"],
             global_metrics["Random Forest"]["rmse"],
             global_metrics["Gradient Boosted Trees"]["rmse"],
             global_metrics["Weighted Ensemble"]["rmse"],
             0.3729]
    colors = ["#95a5a6", "#3498db", "#9b59b6", "#2ecc71", "#e74c3c"]

    bars = ax.bar(model_names, rmses, color=colors, edgecolor="black", width=0.6)
    ax.set_ylabel("RMSE (Lower is Better)", fontsize=12)
    ax.set_title("Ablation Study: Model RMSE Comparison (All Households)",
                 fontsize=14, fontweight="bold", pad=15)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, height + 0.005,
                f"{height:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    ax.set_ylim(0, max(rmses) * 1.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "2_ablation_rmse_comparison.png"), dpi=150)
    print("Saved: 2_ablation_rmse_comparison.png")
    plt.close()

    # =========================================================================
    # PLOT 3: Ablation Full Metrics Table (GLOBAL) — with MAPE
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.axis("off")

    table_data = []
    for name in ["Linear Regression", "Random Forest", "Gradient Boosted Trees", "Weighted Ensemble"]:
        m = global_metrics[name]
        table_data.append([name, f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}", f"{m['mape']:.2f}%"])
    table_data.append(["Base Paper (Reference)", "0.3729", "-", "-", "-"])

    table = ax.table(cellText=table_data,
                     colLabels=["Model", "RMSE ↓", "MAE ↓", "R² ↑", "MAPE ↓"],
                     cellLoc="center", loc="center",
                     colColours=["#2c3e50"]*5)

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    for j in range(5):
        table[0, j].set_text_props(color="white", fontweight="bold")
    for j in range(5):
        table[4, j].set_facecolor("#d5f5e3")
    for j in range(5):
        table[5, j].set_facecolor("#fadbd8")

    ax.set_title("Ablation Study: Complete Metrics Comparison",
                 fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "3_ablation_metrics_table.png"), dpi=150, bbox_inches="tight")
    print("Saved: 3_ablation_metrics_table.png")
    plt.close()

    # =========================================================================
    # PLOT 4: Actual vs Predicted Scatter (GLOBAL)
    # =========================================================================
    plt.figure(figsize=(7, 7))
    ens = global_metrics["Weighted Ensemble"]

    scatter_sample = df_all.sample(n=min(10000, len(df_all)), random_state=42)
    plt.scatter(scatter_sample["actual_kwh"], scatter_sample["predicted_kwh"],
                alpha=0.2, s=6, color="#3498db", label="Predictions")

    max_val = max(scatter_sample["actual_kwh"].max(), scatter_sample["predicted_kwh"].max())
    plt.plot([0, max_val], [0, max_val], color="#e74c3c", linewidth=2,
             linestyle="--", label="Perfect Prediction (y=x)")

    plt.xlabel("Actual Consumption (kWh)", fontsize=12)
    plt.ylabel("Predicted Consumption (kWh)", fontsize=12)
    plt.title(f"Actual vs Predicted — All Households (R² = {ens['r2']:.4f})",
              fontsize=14, fontweight="bold", pad=15)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "4_actual_vs_predicted_scatter.png"), dpi=150)
    print("Saved: 4_actual_vs_predicted_scatter.png")
    plt.close()

    # =========================================================================
    # PLOT 5: Residual Distribution (GLOBAL)
    # =========================================================================
    plt.figure(figsize=(8, 5))
    residuals = df_all["actual_kwh"] - df_all["predicted_kwh"]

    sns.histplot(residuals, kde=True, color="#2ecc71", bins=60, edgecolor="black", alpha=0.7)
    plt.axvline(0, color="#e74c3c", linestyle="--", linewidth=1.5, label="Zero Error")
    plt.axvline(residuals.mean(), color="#3498db", linestyle=":", linewidth=1.5,
                label=f"Mean Error: {residuals.mean():.4f}")

    plt.xlabel("Residual Error (Actual - Predicted)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Distribution of Prediction Errors (All Households)",
              fontsize=14, fontweight="bold", pad=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "5_residual_distribution.png"), dpi=150)
    print("Saved: 5_residual_distribution.png")
    plt.close()

    # =========================================================================
    # PLOT 6: Hourly Consumption Pattern (GLOBAL)
    # =========================================================================
    plt.figure(figsize=(10, 5))
    if "hour" not in df_all.columns:
        df_all["hour"] = df_all["timestamp"].dt.hour
    hourly = df_all.groupby("hour").agg(
        actual_mean=("actual_kwh", "mean"),
        predicted_mean=("predicted_kwh", "mean")
    ).reset_index()

    plt.plot(hourly["hour"], hourly["actual_mean"],
             marker="o", color="#2c3e50", linewidth=2, label="Actual (Mean)")
    plt.plot(hourly["hour"], hourly["predicted_mean"],
             marker="s", color="#e74c3c", linewidth=2, linestyle="--", label="Predicted (Mean)")
    plt.fill_between(hourly["hour"], hourly["actual_mean"], hourly["predicted_mean"],
                     alpha=0.15, color="#e74c3c")

    plt.xlabel("Hour of Day", fontsize=12)
    plt.ylabel("Average Energy Consumption (kWh)", fontsize=12)
    plt.title("Daily Demand Curve: Actual vs Predicted (All Households)",
              fontsize=14, fontweight="bold", pad=15)
    plt.xticks(range(0, 24))
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "6_hourly_consumption_pattern.png"), dpi=150)
    print("Saved: 6_hourly_consumption_pattern.png")
    plt.close()

    # =========================================================================
    # PLOT 7: Anomaly Rate by Hour of Day (GLOBAL)
    # =========================================================================
    plt.figure(figsize=(10, 5))

    if "hour" not in df_all.columns:
        df_all["hour"] = df_all["timestamp"].dt.hour
    anomaly_df = df_all[df_all["is_anomaly"] == 1]
    normal_df = df_all[df_all["is_anomaly"] == 0]

    anomaly_counts = anomaly_df["hour"].value_counts().sort_index()
    normal_counts = normal_df["hour"].value_counts().sort_index()
    anomaly_pct = (anomaly_counts / (anomaly_counts + normal_counts) * 100).fillna(0)

    bars = plt.bar(anomaly_pct.index, anomaly_pct.values,
                   color="#e74c3c", edgecolor="black", alpha=0.8)

    peak_hour = anomaly_pct.idxmax()
    peak_val = anomaly_pct.max()
    plt.annotate(f"Peak: {peak_val:.1f}%",
                 xy=(peak_hour, peak_val), xytext=(peak_hour + 2, peak_val + 1),
                 arrowprops=dict(arrowstyle="->", color="#2c3e50"),
                 fontsize=11, fontweight="bold", color="#2c3e50")

    plt.xlabel("Hour of Day", fontsize=12)
    plt.ylabel("Anomaly Rate (%)", fontsize=12)
    plt.title("Anomaly Detection Rate by Hour of Day (All Households)",
              fontsize=14, fontweight="bold", pad=15)
    plt.xticks(range(0, 24))
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "7_anomaly_rate_by_hour.png"), dpi=150)
    print("Saved: 7_anomaly_rate_by_hour.png")
    plt.close()

    # =========================================================================
    # PLOT 8: RMSE by Hour of Day (Error Decomposition)
    # =========================================================================
    plt.figure(figsize=(10, 5))
    df_all["sq_error"] = (df_all["actual_kwh"] - df_all["predicted_kwh"]) ** 2
    hourly_rmse = df_all.groupby("hour")["sq_error"].mean().apply(np.sqrt)

    plt.bar(hourly_rmse.index, hourly_rmse.values, color="#e67e22", edgecolor="black", alpha=0.8)
    plt.axhline(y=global_metrics["Weighted Ensemble"]["rmse"], color="#e74c3c",
                linestyle="--", linewidth=1.5, label=f"Overall RMSE: {global_metrics['Weighted Ensemble']['rmse']:.4f}")

    plt.xlabel("Hour of Day", fontsize=12)
    plt.ylabel("RMSE", fontsize=12)
    plt.title("Error Decomposition: RMSE by Hour of Day",
              fontsize=14, fontweight="bold", pad=15)
    plt.xticks(range(0, 24))
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "8_rmse_by_hour.png"), dpi=150)
    print("Saved: 8_rmse_by_hour.png")
    plt.close()

    # =========================================================================
    # PLOT 9: RMSE by Season (Error Decomposition)
    # =========================================================================
    plt.figure(figsize=(8, 5))
    if "month" not in df_all.columns:
        df_all["month"] = df_all["timestamp"].dt.month

    def get_season(m):
        if m in [12, 1, 2]: return "Winter"
        elif m in [3, 4, 5]: return "Spring"
        elif m in [6, 7, 8]: return "Summer"
        else: return "Autumn"

    df_all["season"] = df_all["month"].apply(get_season)
    season_order = ["Spring", "Summer", "Autumn", "Winter"]
    season_rmse = df_all.groupby("season")["sq_error"].mean().apply(np.sqrt)
    season_rmse = season_rmse.reindex(season_order)

    colors_season = ["#2ecc71", "#f1c40f", "#e67e22", "#3498db"]
    plt.bar(season_rmse.index, season_rmse.values, color=colors_season, edgecolor="black", alpha=0.85)
    plt.axhline(y=global_metrics["Weighted Ensemble"]["rmse"], color="#e74c3c",
                linestyle="--", linewidth=1.5, label=f"Overall RMSE: {global_metrics['Weighted Ensemble']['rmse']:.4f}")

    for i, (season, val) in enumerate(season_rmse.items()):
        plt.text(i, val + 0.003, f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    plt.xlabel("Season", fontsize=12)
    plt.ylabel("RMSE", fontsize=12)
    plt.title("Error Decomposition: RMSE by Season",
              fontsize=14, fontweight="bold", pad=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "9_rmse_by_season.png"), dpi=150)
    print("Saved: 9_rmse_by_season.png")
    plt.close()

    # =========================================================================
    # PLOT 10: RMSE by Consumption Quartile (Error Decomposition)
    # =========================================================================
    plt.figure(figsize=(8, 5))
    q1 = df_all["actual_kwh"].quantile(0.25)
    q2 = df_all["actual_kwh"].quantile(0.50)
    q3 = df_all["actual_kwh"].quantile(0.75)

    def get_quartile(v):
        if v <= q1: return "Low (Q1)"
        elif v <= q2: return "Med-Low (Q2)"
        elif v <= q3: return "Med-High (Q3)"
        else: return "High (Q4)"

    df_all["consumption_level"] = df_all["actual_kwh"].apply(get_quartile)
    quartile_order = ["Low (Q1)", "Med-Low (Q2)", "Med-High (Q3)", "High (Q4)"]
    quartile_rmse = df_all.groupby("consumption_level")["sq_error"].mean().apply(np.sqrt)
    quartile_rmse = quartile_rmse.reindex(quartile_order)

    colors_q = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
    plt.bar(quartile_rmse.index, quartile_rmse.values, color=colors_q, edgecolor="black", alpha=0.85)

    for i, (level, val) in enumerate(quartile_rmse.items()):
        plt.text(i, val + 0.005, f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=10)

    plt.xlabel("Consumption Level", fontsize=12)
    plt.ylabel("RMSE", fontsize=12)
    plt.title("Error Decomposition: RMSE by Consumption Quartile",
              fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "10_rmse_by_consumption_quartile.png"), dpi=150)
    print("Saved: 10_rmse_by_consumption_quartile.png")
    plt.close()

    print("\n" + "=" * 50)
    print("VISUALIZATION COMPLETE!")
    print(f"All 10 plots saved in: {output_dir}")
    print("=" * 50)

if __name__ == "__main__":
    main()
