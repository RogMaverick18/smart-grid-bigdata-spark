import org.apache.spark.sql._
import org.apache.spark.sql.functions._

object AnomalyDetection {

  def flagAnomalies(df: DataFrame): DataFrame = {

    // Compute IQR statistics per household — anomalies are household-relative
    // A 3 kWh reading is normal for a large house but anomalous for a flat
    val stats = df
      .groupBy("LCLid")
      .agg(
        percentile_approx(col("energy_kwh"), lit(0.25), lit(1000)).alias("q1"),
        percentile_approx(col("energy_kwh"), lit(0.75), lit(1000)).alias("q3")
      )
      .withColumn("iqr", col("q3") - col("q1"))
      .withColumn("lower_fence", col("q1") - lit(1.5) * col("iqr"))
      .withColumn("upper_fence", col("q3") + lit(1.5) * col("iqr"))

    // 1.5 * IQR is Tukey's standard outlier fence
    df.join(stats, Seq("LCLid"), "left")
      .withColumn(
        "is_anomaly",
        when(
          col("energy_kwh") < col("lower_fence") ||
            col("energy_kwh") > col("upper_fence"),
          1
        )
          .otherwise(0)
      )
      .drop("q1", "q3", "iqr", "lower_fence", "upper_fence")
  }
}
