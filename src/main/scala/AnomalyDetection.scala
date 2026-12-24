import org.apache.spark.sql._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object AnomalyDetection {

  /**
   * Fit per-household Tukey IQR fences strictly on trainDF to eliminate future leakage.
   * Returned columns: LCLid, q1, q3, iqr, lower_fence, upper_fence.
   */
  def fitIqrStats(trainDF: DataFrame): DataFrame = {
    trainDF
      .groupBy("LCLid")
      .agg(
        percentile_approx(col("energy_kwh"), lit(0.25), lit(1000)).alias("q1"),
        percentile_approx(col("energy_kwh"), lit(0.75), lit(1000)).alias("q3")
      )
      .withColumn("iqr", col("q3") - col("q1"))
      .withColumn("lower_fence", col("q1") - lit(1.5) * col("iqr"))
      .withColumn("upper_fence", col("q3") + lit(1.5) * col("iqr"))
  }

  /**
   * Apply pre-fitted trainDF IQR fences to any split (train/val/test).
   * - Always attaches `is_anomaly` (Int: 1 if outside [lower_fence, upper_fence], else 0).
   * - Unseen households (e.g., cross-ACORN holdout) safely default to is_anomaly = 0.
   * - When `winsorize = true`, also attaches `energy_kwh_winsorized` clipped to
   *   [max(0.0, lower_fence), upper_fence] while keeping original `energy_kwh` intact.
   */
  def applyIqrFences(
      df: DataFrame,
      stats: DataFrame,
      winsorize: Boolean = false
  ): DataFrame = {
    val joined = df
      .join(broadcast(stats), Seq("LCLid"), "left")
      .withColumn(
        "is_anomaly",
        when(
          col("lower_fence").isNotNull &&
            col("upper_fence").isNotNull &&
            (col("energy_kwh") < col("lower_fence") || col("energy_kwh") > col("upper_fence")),
          lit(1)
        ).otherwise(lit(0))
      )

    val withOptionalWinsor = if (winsorize) {
      val safeLower = greatest(lit(0.0), col("lower_fence"))
      joined.withColumn(
        "energy_kwh_winsorized",
        when(
          col("lower_fence").isNotNull && col("upper_fence").isNotNull,
          when(col("energy_kwh") < safeLower, safeLower)
            .when(col("energy_kwh") > col("upper_fence"), col("upper_fence"))
            .otherwise(col("energy_kwh"))
        ).otherwise(col("energy_kwh"))
      )
    } else {
      joined
    }

    withOptionalWinsor.drop("q1", "q3", "iqr", "lower_fence", "upper_fence")
  }

  /**
   * Strictly causal rolling Median Absolute Deviation (MAD) anomaly detector.
   * Compares current energy_kwh(t) against the strictly past reference window
   * rowsBetween(-windowSize, -1) per household (causal at issue time t, never
   * looking at future observations; excludes t from the rolling median/MAD).
   * Modified z-score = 0.6745 * |x - median| / MAD; flagged when z > zThreshold
   * and at least minHistory (48) past observations exist.
   *
   * Attaches: `mad_zscore` (Double), `is_anomaly_mad` (Int: 0 or 1), and
   * `is_anomaly_mad_lag1` (Int: 0 or 1, lagged by 1 slot for strict t-1 parity with lag_1).
   */
  def flagCausalRollingMAD(
      df: DataFrame,
      windowSize: Int = 336,
      zThreshold: Double = 3.5,
      minHistory: Int = 48
  ): DataFrame = {
    val orderWindow = Window
      .partitionBy("LCLid")
      .orderBy("timestamp")

    val pastWindow = orderWindow.rowsBetween(-windowSize, -1)

    val withSorted = df
      .withColumn("_mad_sorted", array_sort(collect_list(col("energy_kwh")).over(pastWindow)))
      .withColumn("_mad_n", size(col("_mad_sorted")))

    val withMedian = withSorted.withColumn(
      "_mad_med",
      when(
        col("_mad_n") >= minHistory,
        expr(
          "CASE WHEN _mad_n % 2 = 0 " +
            "THEN (element_at(_mad_sorted, int(_mad_n / 2)) + element_at(_mad_sorted, int(_mad_n / 2) + 1)) / 2.0 " +
            "ELSE element_at(_mad_sorted, int(_mad_n / 2) + 1) END"
        )
      ).otherwise(lit(null).cast("double"))
    )

    val withMad = withMedian
      .withColumn(
        "_mad_devs",
        when(
          col("_mad_n") >= minHistory && col("_mad_med").isNotNull,
          expr("array_sort(transform(_mad_sorted, x -> abs(x - _mad_med)))")
        ).otherwise(lit(null).cast("array<double>"))
      )
      .withColumn(
        "_mad_val",
        when(
          col("_mad_devs").isNotNull,
          expr(
            "CASE WHEN _mad_n % 2 = 0 " +
              "THEN (element_at(_mad_devs, int(_mad_n / 2)) + element_at(_mad_devs, int(_mad_n / 2) + 1)) / 2.0 " +
              "ELSE element_at(_mad_devs, int(_mad_n / 2) + 1) END"
          )
        ).otherwise(lit(null).cast("double"))
      )

    withMad
      .withColumn(
        "mad_zscore",
        when(
          col("_mad_med").isNotNull && col("_mad_val").isNotNull && col("_mad_val") > 1e-6,
          lit(0.6745) * abs(col("energy_kwh") - col("_mad_med")) / col("_mad_val")
        ).otherwise(lit(0.0))
      )
      .withColumn(
        "is_anomaly_mad",
        when(col("_mad_n") >= minHistory && col("mad_zscore") > zThreshold, lit(1))
          .otherwise(lit(0))
      )
      .withColumn(
        "is_anomaly_mad_lag1",
        coalesce(lag(col("is_anomaly_mad"), 1).over(orderWindow), lit(0))
      )
      .drop("_mad_sorted", "_mad_n", "_mad_med", "_mad_devs", "_mad_val")
  }
}
