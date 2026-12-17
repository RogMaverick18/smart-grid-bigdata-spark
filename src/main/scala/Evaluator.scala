import org.apache.spark.ml.evaluation.RegressionEvaluator
import org.apache.spark.sql._
import org.apache.spark.sql.functions._

object Evaluator {

  def evaluate(predictions: DataFrame, label: String = "energy_kwh"): Unit = {

    val sc = predictions.sparkSession.sparkContext

    def metrics(predCol: String): (Double, Double, Double, Double) = {
      val eval = new RegressionEvaluator()
        .setLabelCol(label)
        .setPredictionCol(predCol)
      val rmse = eval.setMetricName("rmse").evaluate(predictions)
      val mae = eval.setMetricName("mae").evaluate(predictions)
      val r2 = eval.setMetricName("r2").evaluate(predictions)

      // MAPE — standard metric in energy forecasting literature
      // Filter out near-zero actuals to avoid division by zero
      val mape = predictions
        .filter(col(label) > 0.01)
        .withColumn(
          "ape",
          abs(col(label) - col(predCol)) / col(label) * 100
        )
        .agg(avg("ape"))
        .first()
        .getDouble(0)

      (rmse, mae, r2, mape)
    }

    // =============================================
    // ABLATION STUDY — Individual Model Performance
    // =============================================
    println()
    println("=" * 75)
    println("  ABLATION STUDY — Individual vs Ensemble Performance")
    println("=" * 75)
    println(
      f"  ${"Model"}%-25s ${"RMSE"}%10s ${"MAE"}%10s ${"R²"}%10s ${"MAPE(%)"}%10s"
    )
    println("-" * 75)

    val modelConfigs = Seq(
      ("pred_lr", "Linear Regression"),
      ("pred_rf", "Random Forest"),
      ("pred_gbt", "Gradient Boosted Trees"),
      ("prediction", "Weighted Ensemble")
    )

    modelConfigs.foreach { case (predCol, name) =>
      sc.setJobDescription(s"Step 5: Evaluating $name")
      val (rmse, mae, r2, mape) = metrics(predCol)
      println(
        f"  $name%-25s ${rmse}%10.4f ${mae}%10.4f ${r2}%10.4f ${mape}%10.2f"
      )
    }

    println("-" * 75)
    println(
      f"  ${"Base Paper (Reference)"}%-25s ${"0.3729"}%10s ${"-"}%10s ${"-"}%10s ${"-"}%10s"
    )
    println("=" * 75)
    println()

    // =============================================
    // ERROR DECOMPOSITION — RMSE by Hour and Season
    // =============================================
    sc.setJobDescription("Step 5b: Error decomposition by hour")
    println("=" * 55)
    println("  ERROR DECOMPOSITION — RMSE by Hour of Day")
    println("=" * 55)

    val withError = predictions.withColumn(
      "sq_error",
      pow(col(label) - col("prediction"), 2)
    )

    val hourlyRmse = withError
      .groupBy("hour")
      .agg(sqrt(avg("sq_error")).alias("rmse"), count("*").alias("n"))
      .orderBy("hour")
      .collect()

    println(f"  ${"Hour"}%-6s ${"RMSE"}%10s ${"Count"}%12s")
    println("-" * 30)
    hourlyRmse.foreach { row =>
      val h = row.getInt(0)
      val r = row.getDouble(1)
      val n = row.getLong(2)
      println(f"  $h%-6d ${r}%10.4f ${n}%12d")
    }
    println("=" * 55)
    println()

    // RMSE by Season
    sc.setJobDescription("Step 5c: Error decomposition by season")
    println("=" * 55)
    println("  ERROR DECOMPOSITION — RMSE by Season")
    println("=" * 55)

    val withSeason = withError.withColumn(
      "season",
      when(col("month").isin(12, 1, 2), "Winter")
        .when(col("month").isin(3, 4, 5), "Spring")
        .when(col("month").isin(6, 7, 8), "Summer")
        .otherwise("Autumn")
    )

    val seasonalRmse = withSeason
      .groupBy("season")
      .agg(sqrt(avg("sq_error")).alias("rmse"), count("*").alias("n"))
      .orderBy("rmse")
      .collect()

    println(f"  ${"Season"}%-10s ${"RMSE"}%10s ${"Count"}%12s")
    println("-" * 35)
    seasonalRmse.foreach { row =>
      val s = row.getString(0)
      val r = row.getDouble(1)
      val n = row.getLong(2)
      println(f"  $s%-10s ${r}%10.4f ${n}%12d")
    }
    println("=" * 55)
    println()

    // RMSE by Consumption Quartile
    sc.setJobDescription(
      "Step 5d: Error decomposition by consumption level"
    )
    println("=" * 55)
    println("  ERROR DECOMPOSITION — RMSE by Consumption Level")
    println("=" * 55)

    val q1 = predictions.stat.approxQuantile(label, Array(0.25), 0.01)(0)
    val q2 = predictions.stat.approxQuantile(label, Array(0.50), 0.01)(0)
    val q3 = predictions.stat.approxQuantile(label, Array(0.75), 0.01)(0)

    val withLevel = withError.withColumn(
      "consumption_level",
      when(col(label) <= q1, "Low (Q1)")
        .when(col(label) <= q2, "Medium-Low (Q2)")
        .when(col(label) <= q3, "Medium-High (Q3)")
        .otherwise("High (Q4)")
    )

    val levelRmse = withLevel
      .groupBy("consumption_level")
      .agg(sqrt(avg("sq_error")).alias("rmse"), count("*").alias("n"))
      .orderBy("rmse")
      .collect()

    println(f"  ${"Level"}%-18s ${"RMSE"}%10s ${"Count"}%12s")
    println("-" * 42)
    levelRmse.foreach { row =>
      val l = row.getString(0)
      val r = row.getDouble(1)
      val n = row.getLong(2)
      println(f"  $l%-18s ${r}%10.4f ${n}%12d")
    }
    println("=" * 55)
    println()
  }
}
