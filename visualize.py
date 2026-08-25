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

    # Verify that data exists
    total_docs = collection.count_documents({})
    print(f"Total documents in database: {total_docs}")
    if total_docs == 0:
        print("Error: No predictions found in MongoDB. Please run the Spark job first!")
        return

    # =====================================================================
    # FETCH ALL DATA for global metrics (matches Spark ablation output)
    # =====================================================================
    print("Fetching all predictions from MongoDB (this may take a moment)...")
    all_cursor = collection.find({}, {
        "_id": 0, "actual_kwh": 1, "predicted_kwh": 1,
        "lr_prediction": 1, "rf_prediction": 1, "gbt_prediction": 1,
        "is_anomaly": 1, "timestamp": 1, "household_id": 1
    })
    df_all = pd.DataFrame(list(all_cursor))
    df_all["timestamp"] = pd.to_datetime(df_all["timestamp"])
    print(f"Loaded {len(df_all)} total prediction records")

    # =====================================================================
    # GLOBAL METRICS (matches Spark ablation study output exactly)
    # =====================================================================
    def rmse(actual, pred):
        return np.sqrt(np.mean((actual - pred) ** 2))
    def mae(actual, pred):
        return np.mean(np.abs(actual - pred))
    def r2(actual, pred):
        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    models = {
        "Linear Regression":    ("lr_prediction",  None),
        "Random Forest":        ("rf_prediction",  None),
        "Gradient Boosted Trees": ("gbt_prediction", None),
        "Weighted Ensemble":    ("predicted_kwh",  None),
    }

    print("\n" + "=" * 65)
    print("  GLOBAL METRICS (All Households — matches Spark output)")
    print("=" * 65)
    print(f"  {'Model':<25s} {'RMSE':>10s} {'MAE':>10s} {'R²':>10s}")
    print("-" * 65)

    global_metrics = {}
    for name, (col_name, _) in models.items():
        r = rmse(df_all["actual_kwh"], df_all[col_name])
        m = mae(df_all["actual_kwh"], df_all[col_name])
        r2v = r2(df_all["actual_kwh"], df_all[col_name])
        global_metrics[name] = {"rmse": r, "mae": m, "r2": r2v}
        print(f"  {name:<25s} {r:>10.4f} {m:>10.4f} {r2v:>10.4f}")

    print("-" * 65)
    print(f"  {'Base Paper (Reference)':<25s} {'0.3729':>10s} {'-':>10s} {'-':>10s}")
    print("=" * 65)

    # =====================================================================
    # FETCH SINGLE HOUSEHOLD for time-series plot
    # =====================================================================
    print("\nFinding household with most records for time-series plot...")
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
    # PURPOSE: Shows the model tracking real consumption over time.
    #          Anomalies are highlighted as orange dots.
    # =========================================================================
    plt.figure(figsize=(15, 6))
    plot_df = df_hh.iloc[:336].copy()  # 7 days × 48 half-hours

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

    plot1_path = os.path.join(output_dir, "1_predictions_vs_actual.png")
    plt.savefig(plot1_path, dpi=150)
    print(f"Saved: {plot1_path}")
    plt.close()

    # =========================================================================
    # PLOT 2: Ablation Study — RMSE Comparison Bar Chart (GLOBAL)
    # PURPOSE: Compares all individual models vs ensemble vs base paper.
    #          This is the KEY result proving ensemble > individual models.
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

    plot2_path = os.path.join(output_dir, "2_ablation_rmse_comparison.png")
    plt.savefig(plot2_path, dpi=150)
    print(f"Saved: {plot2_path}")
    plt.close()

    # =========================================================================
    # PLOT 3: Ablation Study — Full Metrics Table (GLOBAL)
    # PURPOSE: Shows RMSE + MAE + R² for all models in a clean table format.
    #          This replaces a text table in your report with a visual figure.
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")

    table_data = []
    for name in ["Linear Regression", "Random Forest", "Gradient Boosted Trees", "Weighted Ensemble"]:
        m = global_metrics[name]
        table_data.append([name, f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}"])
    table_data.append(["Base Paper (Reference)", "0.3729", "-", "-"])

    table = ax.table(cellText=table_data,
                     colLabels=["Model", "RMSE ↓", "MAE ↓", "R² ↑"],
                     cellLoc="center", loc="center",
                     colColours=["#2c3e50"]*4)

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    # Style header row
    for j in range(4):
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Highlight ensemble row (row index 4, 0-indexed after header)
    for j in range(4):
        table[4, j].set_facecolor("#d5f5e3")
    # Highlight base paper row
    for j in range(4):
        table[5, j].set_facecolor("#fadbd8")

    ax.set_title("Ablation Study: Complete Metrics Comparison",
                 fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()

    plot3_path = os.path.join(output_dir, "3_ablation_metrics_table.png")
    plt.savefig(plot3_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {plot3_path}")
    plt.close()

    # =========================================================================
    # PLOT 4: Actual vs Predicted Scatter Plot (GLOBAL)
    # PURPOSE: Shows prediction quality. Perfect predictions lie on y=x line.
    #          Tight clustering around the line = good R².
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

    plot4_path = os.path.join(output_dir, "4_actual_vs_predicted_scatter.png")
    plt.savefig(plot4_path, dpi=150)
    print(f"Saved: {plot4_path}")
    plt.close()

    # =========================================================================
    # PLOT 5: Residual Distribution (GLOBAL)
    # PURPOSE: Shows prediction errors are centered around zero (unbiased).
    #          A bell-shaped curve centered at 0 = good model.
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

    plot5_path = os.path.join(output_dir, "5_residual_distribution.png")
    plt.savefig(plot5_path, dpi=150)
    print(f"Saved: {plot5_path}")
    plt.close()

    # =========================================================================
    # PLOT 6: Hourly Consumption Pattern (GLOBAL)
    # PURPOSE: Shows the model captures the daily demand curve (low at night,
    #          peak in morning/evening). Validates temporal feature engineering.
    # =========================================================================
    plt.figure(figsize=(10, 5))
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

    plot6_path = os.path.join(output_dir, "6_hourly_consumption_pattern.png")
    plt.savefig(plot6_path, dpi=150)
    print(f"Saved: {plot6_path}")
    plt.close()

    # =========================================================================
    # PLOT 7: Anomaly Rate by Hour of Day (GLOBAL)
    # PURPOSE: Shows when anomalies occur most frequently during the day.
    #          Useful for understanding consumption behavior patterns.
    # =========================================================================
    plt.figure(figsize=(10, 5))

    df_all["hour"] = df_all["timestamp"].dt.hour
    anomaly_df = df_all[df_all["is_anomaly"] == 1]
    normal_df = df_all[df_all["is_anomaly"] == 0]

    anomaly_counts = anomaly_df["hour"].value_counts().sort_index()
    normal_counts = normal_df["hour"].value_counts().sort_index()
    anomaly_pct = (anomaly_counts / (anomaly_counts + normal_counts) * 100).fillna(0)

    bars = plt.bar(anomaly_pct.index, anomaly_pct.values,
                   color="#e74c3c", edgecolor="black", alpha=0.8)

    # Annotate peak hours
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

    plot7_path = os.path.join(output_dir, "7_anomaly_rate_by_hour.png")
    plt.savefig(plot7_path, dpi=150)
    print(f"Saved: {plot7_path}")
    plt.close()

    print("\n" + "=" * 50)
    print("VISUALIZATION COMPLETE!")
    print(f"All 7 plots saved in: {output_dir}")
    print("=" * 50)

if __name__ == "__main__":
    main()
