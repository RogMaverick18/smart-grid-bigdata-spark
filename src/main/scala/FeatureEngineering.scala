import org.apache.spark.sql._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object FeatureEngineering {

  /** Standard multi-step forecast horizons in half-hourly slots (30m, 1h, 6h, 24h). */
  val targetHorizons: Seq[Int] = Seq(1, 2, 12, 48)

  /**
   * Issue-time causal lag features:
   * - lag_0: current reading at issue time t (strictly causal for direct targets t + h, h >= 1)
   * - lag_288: exact 7-day lag relative to t + 48 (i.e. (t + 48) - 336 = t - 288)
   * - lag_1, lag_2, lag_48, lag_336: recent & seasonal lags relative to issue time t
   */
  val lagCols: Seq[String] = Seq("lag_0", "lag_1", "lag_2", "lag_48", "lag_288", "lag_336")

  /** Rolling features over the 48 half-hours ending at issue time t: rowsBetween(-47, 0). */
  val rollingCols: Seq[String] = Seq("rolling_avg_48", "rolling_std_48")

  /** Issue-time calendar features (retained for backward compatibility). */
  val calendarCols: Seq[String] = Seq(
    "hour",
    "dow",
    "month",
    "is_weekend",
    "is_peak_hour",
    "half_hour",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_holiday"
  )

  /** Issue-time weather covariates (strictly at t — zero future weather leakage). */
  val weatherCols: Seq[String] = Seq(
    "temperature",
    "humidity",
    "wind_speed",
    "apparent_temperature"
  )

  val demoCols: Seq[String] = Seq("is_tou", "acorn_idx")

  /** All base forecasting features prior to anomaly-flag ablation. */
  val allFeatureCols: Seq[String] =
    lagCols ++ rollingCols ++ calendarCols ++ weatherCols ++ demoCols

  def targetCol(horizon: Int): String = s"target_h$horizon"

  /** Horizon-specific causal lag set (includes lag_288 specifically for h=48). */
  def horizonLagCols(horizon: Int): Seq[String] = horizon match {
    case 48 => lagCols
    case _  => lagCols.filterNot(_ == "lag_288")
  }

  /**
   * Deterministic target-time calendar covariates computed at timestamp + h * 1800s.
   * Calendar & bank holiday indicators at t + h are known deterministically at issue time t.
   */
  def calendarColsForHorizon(horizon: Int): Seq[String] = {
    if (targetHorizons.contains(horizon)) {
      Seq(
        s"t_hour_sin_h$horizon",
        s"t_hour_cos_h$horizon",
        s"t_dow_sin_h$horizon",
        s"t_dow_cos_h$horizon",
        s"t_is_peak_h$horizon",
        s"t_is_weekend_h$horizon",
        s"t_half_hour_h$horizon",
        s"t_is_holiday_h$horizon"
      )
    } else {
      calendarCols
    }
  }

  /** Convenience helper returning the full causal feature list for a given forecast horizon. */
  def featureColsForHorizon(horizon: Int): Seq[String] =
    horizonLagCols(horizon) ++ rollingCols ++ calendarColsForHorizon(horizon) ++ weatherCols ++ demoCols

  /**
   * Build strictly causal v4.1 features aligned to issue time t for direct targets t + h (h >= 1):
   * - lag_0 = energy_kwh(t), plus lag_1, lag_2, lag_48, lag_288 (7d before t+48), lag_336.
   * - rollingWindow = rowsBetween(-47, 0) (48 half-hours ending at issue time t).
   * - Weather kept strictly at issue time t (no future weather peek).
   * - Deterministic target-time calendar covariates at t + h * 1800s for h in {1, 2, 12, 48},
   *   including UK bank holiday flag via Catalyst array_contains (zero extra join).
   * - Direct multi-horizon targets via lead(energy_kwh, h).
   * - Explicit non-null filter on all lag and rolling columns.
   */
  def engineer(df: DataFrame, cacheResult: Boolean = false): DataFrame = {
    val windowSpec = Window
      .partitionBy("LCLid")
      .orderBy("timestamp")

    // Strictly causal 24-hour rolling window ending at issue time t (valid for all h >= 1)
    val rollingWindow = windowSpec.rowsBetween(-47, 0)

    val existingCols = df.columns.toSet
    val withDefaults = {
      var cur = df
      if (!existingCols.contains("is_holiday")) {
        cur = cur.withColumn("is_holiday", lit(0.0))
      }
      if (!existingCols.contains("is_tou")) {
        cur = cur.withColumn("is_tou", lit(0.0))
      }
      if (!existingCols.contains("acorn_idx")) {
        cur = cur.withColumn("acorn_idx", lit(3))
      }
      if (!existingCols.contains("acorn_group")) {
        cur = cur.withColumn("acorn_group", lit("Other"))
      }
      cur
    }

    val rawStd = stddev(col("energy_kwh")).over(rollingWindow)

    val withCore = withDefaults
      // Strictly causal issue-time lags (lag_0 = reading at t)
      .withColumn("lag_0", col("energy_kwh"))
      .withColumn("lag_1", lag(col("energy_kwh"), 1).over(windowSpec))
      .withColumn("lag_2", lag(col("energy_kwh"), 2).over(windowSpec))
      .withColumn("lag_48", lag(col("energy_kwh"), 48).over(windowSpec))
      .withColumn("lag_288", lag(col("energy_kwh"), 288).over(windowSpec))
      .withColumn("lag_336", lag(col("energy_kwh"), 336).over(windowSpec))
      // Strictly causal rolling statistics over [-47, 0] ending at issue time t
      .withColumn("rolling_avg_48", avg(col("energy_kwh")).over(rollingWindow))
      .withColumn(
        "rolling_std_48",
        coalesce(when(isnan(rawStd), lit(0.0)).otherwise(rawStd), lit(0.0))
      )
      // Direct multi-horizon targets (future energy_kwh at t + h)
      .withColumn("target_h1", lead(col("energy_kwh"), 1).over(windowSpec))
      .withColumn("target_h2", lead(col("energy_kwh"), 2).over(windowSpec))
      .withColumn("target_h12", lead(col("energy_kwh"), 12).over(windowSpec))
      .withColumn("target_h48", lead(col("energy_kwh"), 48).over(windowSpec))
      // Issue-time calendar & cyclical time features
      .withColumn("hour", hour(col("timestamp")))
      .withColumn("hour_sin", sin(col("hour") * (2.0 * Math.PI / 24.0)))
      .withColumn("hour_cos", cos(col("hour") * (2.0 * Math.PI / 24.0)))
      .withColumn("dow", dayofweek(col("timestamp")))
      .withColumn("dow_sin", sin(col("dow") * (2.0 * Math.PI / 7.0)))
      .withColumn("dow_cos", cos(col("dow") * (2.0 * Math.PI / 7.0)))
      .withColumn("month", month(col("timestamp")))
      .withColumn("is_weekend", when(col("dow").isin(1, 7), lit(1.0)).otherwise(lit(0.0)))
      .withColumn("is_peak_hour", when(col("hour").between(17, 21), lit(1.0)).otherwise(lit(0.0)))
      .withColumn(
        "half_hour",
        ((hour(col("timestamp")) * 60 + minute(col("timestamp"))) / 30).cast("integer")
      )

    // Deterministic target-time calendar covariates at t + h * 1800s (UTC session TZ)
    val holidaysLit = typedLit(DataLoader.CanonicalUkBankHolidays)
    val withTargetCalendar = targetHorizons.foldLeft(withCore) { (acc, h) =>
      val tsCol = s"_target_ts_h$h"
      val tHour = hour(col(tsCol))
      val tDow = dayofweek(col(tsCol))
      acc
        .withColumn(tsCol, (unix_timestamp(col("timestamp")) + lit(h.toLong * 1800L)).cast("timestamp"))
        .withColumn(s"t_hour_sin_h$h", sin(tHour * (2.0 * Math.PI / 24.0)))
        .withColumn(s"t_hour_cos_h$h", cos(tHour * (2.0 * Math.PI / 24.0)))
        .withColumn(s"t_dow_sin_h$h", sin(tDow * (2.0 * Math.PI / 7.0)))
        .withColumn(s"t_dow_cos_h$h", cos(tDow * (2.0 * Math.PI / 7.0)))
        .withColumn(s"t_is_peak_h$h", when(tHour.between(17, 21), lit(1.0)).otherwise(lit(0.0)))
        .withColumn(s"t_is_weekend_h$h", when(tDow.isin(1, 7), lit(1.0)).otherwise(lit(0.0)))
        .withColumn(
          s"t_half_hour_h$h",
          ((tHour * 60 + minute(col(tsCol))) / 30).cast("integer")
        )
        .withColumn(
          s"t_is_holiday_h$h",
          when(array_contains(holidaysLit, date_format(col(tsCol), "yyyy-MM-dd")), lit(1.0))
            .otherwise(lit(0.0))
        )
        .drop(tsCol)
    }

    val engineered = withTargetCalendar
      // Explicit non-null filter for full lag + rolling history (1 full week = 336 slots)
      .filter(
        col("lag_0").isNotNull &&
          col("lag_1").isNotNull &&
          col("lag_2").isNotNull &&
          col("lag_48").isNotNull &&
          col("lag_288").isNotNull &&
          col("lag_336").isNotNull &&
          col("rolling_avg_48").isNotNull &&
          col("rolling_std_48").isNotNull
      )

    if (cacheResult) engineered.cache() else engineered
  }
}
