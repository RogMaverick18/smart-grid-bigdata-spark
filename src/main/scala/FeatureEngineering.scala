import org.apache.spark.sql._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object FeatureEngineering {

  def engineer(df: DataFrame): DataFrame = {

    // Window partitioned by household, ordered by time
    // This is the core of why our features outperform the base paper
    val windowSpec = Window
      .partitionBy("LCLid")
      .orderBy("timestamp")

    // Rolling window for 24-hour average (48 half-hourly slots)
    val rollingWindow = windowSpec
      .rowsBetween(-47, 0) // current row + previous 47 = 48 rows = 24 hours

    df
      .withColumn("lag_1", lag(col("energy_kwh"), 1).over(windowSpec))
      .withColumn("lag_2", lag(col("energy_kwh"), 2).over(windowSpec))
      .withColumn(
        "lag_48",
        lag(col("energy_kwh"), 48).over(windowSpec)
      )
      .withColumn(
        "lag_336",
        lag(col("energy_kwh"), 336).over(windowSpec)
      )

      .withColumn("rolling_avg_48", avg(col("energy_kwh")).over(rollingWindow))
      .withColumn(
        "rolling_std_48",
        stddev(col("energy_kwh")).over(rollingWindow)
      )

      // Time-of-day features (cyclical encoding — critical for ML models)
      // Raw hour as integer is wrong: hour 23 and hour 0 are 1 apart but appear far apart
      // Cyclical encoding maps them onto a circle so the model understands 23:30 ≈ 00:00
      .withColumn("hour", hour(col("timestamp")))
      .withColumn("hour_sin", sin(col("hour") * (2 * Math.PI / 24)))
      .withColumn("hour_cos", cos(col("hour") * (2 * Math.PI / 24)))
      .withColumn("dow", dayofweek(col("timestamp")))
      .withColumn("dow_sin", sin(col("dow") * (2 * Math.PI / 7)))
      .withColumn("dow_cos", cos(col("dow") * (2 * Math.PI / 7)))
      .withColumn("month", month(col("timestamp")))
      .withColumn("is_weekend", when(col("dow").isin(1, 7), 1.0).otherwise(0.0))
      .withColumn(
        "half_hour",
        ((hour(col("timestamp")) * 60 +
          minute(col("timestamp"))) / 30).cast("integer")
      )

      .filter(col("lag_1").isNotNull && col("lag_48").isNotNull)

      // Cache here — this DataFrame is used 3 times (LR, RF, GBT)
      // Without caching, Spark recomputes the entire window pipeline 3 times
      .cache()
  }
}
