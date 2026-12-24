import org.apache.spark.sql._
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

import java.io.{BufferedWriter, File, FileOutputStream, OutputStreamWriter}
import java.nio.charset.StandardCharsets
import java.util.Locale

case class PointMetrics(
    rmse: Double,
    mae: Double,
    r2: Double,
    mape: Double,
    wape: Double,
    n: Long
)

case class IntervalMetrics(
    picp: Double,
    pinaw: Double,
    winkler: Double,
    avgWidth: Double,
    n: Long
)

object Evaluator {

  private def safeDouble(row: Row, idx: Int, fallback: Double = Double.NaN): Double = {
    if (row.isNullAt(idx)) fallback
    else {
      val v = row.getDouble(idx)
      if (v.isNaN || v.isInfinite) fallback else v
    }
  }

  /** Compute Forecast Skill Score vs persistence RMSE: 1 - rmse / persistRmse. */
  def skillVsPersist(rmse: Double, persistRmse: Double): Double = {
    if (rmse.isNaN || persistRmse.isNaN || persistRmse <= 1e-12) Double.NaN
    else 1.0 - (rmse / persistRmse)
  }

  /** Compute (mean, population std) of a numeric label column for NRMSE reporting. */
  def computeTargetStats(df: DataFrame, labelCol: String): (Double, Double) = {
    val row = df
      .select(col(labelCol).cast(DoubleType).alias("y"))
      .filter(col("y").isNotNull && !isnan(col("y")))
      .agg(avg("y"), stddev_pop("y"))
      .first()
    val meanY = safeDouble(row, 0, Double.NaN)
    val stdY = safeDouble(row, 1, Double.NaN)
    (meanY, stdY)
  }

  /** Compute RMSE, MAE, R2, MAPE (masked for actual > 0.01), and WAPE in a single Spark pass. */
  def computePointMetrics(
      df: DataFrame,
      labelCol: String,
      predCol: String
  ): PointMetrics = {
    val clean = df
      .select(col(labelCol).cast(DoubleType).alias("y"), col(predCol).cast(DoubleType).alias("yhat"))
      .filter(
        col("y").isNotNull && col("yhat").isNotNull &&
          !isnan(col("y")) && !isnan(col("yhat"))
      )

    val row = clean
      .agg(
        count(lit(1L)).alias("n"),
        avg(pow(col("y") - col("yhat"), 2)).alias("mse"),
        avg(abs(col("y") - col("yhat"))).alias("mae"),
        var_pop(col("y")).alias("var_y"),
        avg(when(col("y") > 0.01, abs(col("y") - col("yhat")) / col("y") * 100.0)).alias("mape"),
        sum(abs(col("y") - col("yhat"))).alias("sum_ae"),
        sum(abs(col("y"))).alias("sum_abs_y")
      )
      .first()

    val n = if (row.isNullAt(0)) 0L else row.getLong(0)
    if (n == 0L) {
      PointMetrics(Double.NaN, Double.NaN, Double.NaN, Double.NaN, Double.NaN, 0L)
    } else {
      val mse = safeDouble(row, 1, 0.0)
      val rmse = math.sqrt(math.max(0.0, mse))
      val mae = safeDouble(row, 2, Double.NaN)
      val varY = safeDouble(row, 3, 0.0)
      val r2 = if (varY > 1e-12) 1.0 - (mse / varY) else 0.0
      val mape = safeDouble(row, 4, Double.NaN)
      val sumAe = safeDouble(row, 5, Double.NaN)
      val sumAbsY = safeDouble(row, 6, 0.0)
      val wape = if (!sumAe.isNaN && sumAbsY > 1e-12) (sumAe / sumAbsY) * 100.0 else Double.NaN
      PointMetrics(rmse, mae, r2, mape, wape, n)
    }
  }

  /** Compute range (max - min) of labelCol for PINAW normalization. */
  def computeYRange(df: DataFrame, labelCol: String): Double = {
    val row = df
      .select(col(labelCol).cast(DoubleType).alias("y"))
      .filter(col("y").isNotNull && !isnan(col("y")))
      .agg(min("y"), max("y"))
      .first()
    if (row.isNullAt(0) || row.isNullAt(1)) 1.0
    else math.max(1e-6, row.getDouble(1) - row.getDouble(0))
  }

  /** Compute PICP, PINAW, Winkler Score, and average interval width for prediction intervals. */
  def computeIntervalMetrics(
      df: DataFrame,
      labelCol: String,
      lowerCol: String,
      upperCol: String,
      alpha: Double,
      yRange: Double
  ): IntervalMetrics = {
    val penalty = 2.0 / alpha
    val clean = df
      .select(
        col(labelCol).cast(DoubleType).alias("y"),
        col(lowerCol).cast(DoubleType).alias("lo"),
        col(upperCol).cast(DoubleType).alias("hi")
      )
      .filter(
        col("y").isNotNull && col("lo").isNotNull && col("hi").isNotNull &&
          !isnan(col("y")) && !isnan(col("lo")) && !isnan(col("hi"))
      )

    val row = clean
      .withColumn("width", col("hi") - col("lo"))
      .withColumn("covered", when(col("y") >= col("lo") && col("y") <= col("hi"), 1.0).otherwise(0.0))
      .withColumn(
        "winkler",
        col("width") +
          when(col("y") < col("lo"), lit(penalty) * (col("lo") - col("y")))
            .when(col("y") > col("hi"), lit(penalty) * (col("y") - col("hi")))
            .otherwise(lit(0.0))
      )
      .agg(
        count(lit(1L)).alias("n"),
        avg("covered").alias("picp"),
        avg("width").alias("avg_width"),
        avg("winkler").alias("winkler")
      )
      .first()

    val n = if (row.isNullAt(0)) 0L else row.getLong(0)
    if (n == 0L) {
      IntervalMetrics(Double.NaN, Double.NaN, Double.NaN, Double.NaN, 0L)
    } else {
      val picp = safeDouble(row, 1, Double.NaN)
      val avgWidth = safeDouble(row, 2, Double.NaN)
      val pinaw = if (yRange > 1e-12) avgWidth / yRange else Double.NaN
      val winkler = safeDouble(row, 3, Double.NaN)
      IntervalMetrics(picp, pinaw, winkler, avgWidth, n)
    }
  }

  /** Compute error decomposition rows (dimension, bucket, rmse, mae, r2, n) for a horizon. */
  def computeErrorDecomposition(
      df: DataFrame,
      labelCol: String,
      predCol: String,
      horizon: Int,
      modelName: String
  ): Seq[Seq[Any]] = {
    val withErr = df
      .withColumn("_y", col(labelCol).cast(DoubleType))
      .withColumn("_yhat", col(predCol).cast(DoubleType))
      .filter(col("_y").isNotNull && col("_yhat").isNotNull && !isnan(col("_y")) && !isnan(col("_yhat")))
      .withColumn("_sq_err", pow(col("_y") - col("_yhat"), 2))
      .withColumn("_abs_err", abs(col("_y") - col("_yhat")))
      .withColumn(
        "_season",
        when(col("month").isin(12, 1, 2), "Winter")
          .when(col("month").isin(3, 4, 5), "Spring")
          .when(col("month").isin(6, 7, 8), "Summer")
          .otherwise("Autumn")
      )

    val qArr = withErr
      .selectExpr(
        "percentile_approx(_y, 0.25, 1000) as q1",
        "percentile_approx(_y, 0.50, 1000) as q2",
        "percentile_approx(_y, 0.75, 1000) as q3"
      )
      .first()
    val q1 = if (qArr.isNullAt(0)) 0.0 else qArr.getDouble(0)
    val q2 = if (qArr.isNullAt(1)) 0.1 else qArr.getDouble(1)
    val q3 = if (qArr.isNullAt(2)) 0.3 else qArr.getDouble(2)

    val enriched = withErr.withColumn(
      "_quartile",
      when(col("_y") <= q1, "Q1_Low")
        .when(col("_y") <= q2, "Q2_MedLow")
        .when(col("_y") <= q3, "Q3_MedHigh")
        .otherwise("Q4_High")
    )

    def aggDim(dimension: String, groupCol: String): Seq[Seq[Any]] = {
      if (!enriched.columns.contains(groupCol)) Seq.empty
      else {
        enriched
          .groupBy(col(groupCol).cast(StringType).alias("bucket"))
          .agg(
            count(lit(1L)).alias("n"),
            avg("_sq_err").alias("mse"),
            avg("_abs_err").alias("mae"),
            var_pop("_y").alias("var_y")
          )
          .orderBy("bucket")
          .collect()
          .toSeq
          .map { r =>
            val bucket = if (r.isNullAt(0)) "NULL" else r.getString(0)
            val n = if (r.isNullAt(1)) 0L else r.getLong(1)
            val mse = safeDouble(r, 2, 0.0)
            val rmse = math.sqrt(math.max(0.0, mse))
            val mae = safeDouble(r, 3, Double.NaN)
            val varY = safeDouble(r, 4, 0.0)
            val r2 = if (varY > 1e-12) 1.0 - (mse / varY) else 0.0
            Seq(horizon, modelName, dimension, bucket, fmt(rmse), fmt(mae), fmt(r2), n)
          }
      }
    }

    aggDim("hour", "hour") ++
      aggDim("season", "_season") ++
      aggDim("quartile", "_quartile") ++
      aggDim("acorn_group", "acorn_group") ++
      aggDim("is_tou", "is_tou") ++
      aggDim("regime_id", "regime_id")
  }

  /** Backward-compatible summary printer. */
  def evaluate(predictions: DataFrame, label: String = "energy_kwh"): Unit = {
    println()
    println("=" * 88)
    println("  MODEL EVALUATION SUMMARY")
    println("=" * 88)
    println(f"  ${"Model"}%-28s ${"RMSE"}%10s ${"MAE"}%10s ${"R2"}%10s ${"MAPE(%)"}%10s ${"WAPE(%)"}%10s ${"N"}%10s")
    println("-" * 88)

    val candidates = Seq(
      ("pred_lr", "Linear Regression"),
      ("pred_rf", "Random Forest"),
      ("pred_gbt", "Gradient Boosted Trees"),
      ("pred_equal", "Equal Ensemble (1/3)"),
      ("pred_global_nnls", "Global NNLS"),
      ("prediction", "Regime-Adaptive NNLS")
    ).filter { case (c, _) => predictions.columns.contains(c) }

    candidates.foreach { case (predCol, name) =>
      val m = computePointMetrics(predictions, label, predCol)
      println(f"  $name%-28s ${m.rmse}%10.4f ${m.mae}%10.4f ${m.r2}%10.4f ${m.mape}%10.2f ${m.wape}%10.2f ${m.n}%10d")
    }
    println("=" * 88)
    println()
  }

  // =========================================================================
  // File / CSV / JSON utilities (UTF-8, safe header, creates parent dirs)
  // =========================================================================

  def fmt(v: Double, digits: Int = 6): String = {
    if (v.isNaN || v.isInfinite) ""
    else String.format(Locale.US, s"%.${digits}f", Double.box(v))
  }

  def ensureParentDir(path: String): File = {
    val file = new File(path)
    val parent = file.getParentFile
    if (parent != null && !parent.exists()) {
      parent.mkdirs()
    }
    file
  }

  def csvEscape(value: Any): String = {
    val s = value match {
      case null => ""
      case d: Double =>
        if (d.isNaN || d.isInfinite) "" else String.format(Locale.US, "%.6f", Double.box(d))
      case f: Float =>
        if (f.isNaN || f.isInfinite) "" else String.format(Locale.US, "%.6f", Double.box(f.toDouble))
      case other => other.toString
    }
    if (s.contains(",") || s.contains("\"") || s.contains("\n") || s.contains("\r")) {
      "\"" + s.replace("\"", "\"\"") + "\""
    } else {
      s
    }
  }

  def writeCsv(path: String, header: Seq[String], rows: Seq[Seq[Any]]): Unit = {
    val file = ensureParentDir(path)
    val bw = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(file, false), StandardCharsets.UTF_8))
    try {
      bw.write(header.map(csvEscape).mkString(","))
      bw.newLine()
      rows.foreach { r =>
        bw.write(r.map(csvEscape).mkString(","))
        bw.newLine()
      }
    } finally {
      bw.close()
    }
  }

  def appendCsvRow(path: String, header: Seq[String], row: Seq[Any]): Unit = {
    val file = ensureParentDir(path)
    val writeHeader = !file.exists() || file.length() == 0L
    val bw = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(file, true), StandardCharsets.UTF_8))
    try {
      if (writeHeader) {
        bw.write(header.map(csvEscape).mkString(","))
        bw.newLine()
      }
      bw.write(row.map(csvEscape).mkString(","))
      bw.newLine()
    } finally {
      bw.close()
    }
  }

  def writeText(path: String, content: String): Unit = {
    val file = ensureParentDir(path)
    val bw = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(file, false), StandardCharsets.UTF_8))
    try {
      bw.write(content)
    } finally {
      bw.close()
    }
  }

  /** Write a bounded Spark DataFrame to a single clean CSV file without requiring winutils.exe. */
  def writeDataFrameToCsv(df: DataFrame, path: String): Long = {
    val file = ensureParentDir(path)
    val cols = df.columns.toSeq
    val bw = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(file, false), StandardCharsets.UTF_8), 1024 * 1024)
    var count = 0L
    try {
      bw.write(cols.map(csvEscape).mkString(","))
      bw.newLine()
      val it = df.toLocalIterator()
      while (it.hasNext) {
        val row = it.next()
        val line = new StringBuilder(220)
        var i = 0
        while (i < cols.length) {
          if (i > 0) line.append(',')
          if (!row.isNullAt(i)) {
            line.append(csvEscape(row.get(i)))
          }
          i += 1
        }
        bw.write(line.toString())
        bw.newLine()
        count += 1L
      }
    } finally {
      bw.close()
    }
    count
  }

  def jsonEscape(s: String): String = {
    val sb = new StringBuilder(s.length + 8)
    s.foreach {
      case '"'  => sb.append("\\\"")
      case '\\' => sb.append("\\\\")
      case '\b' => sb.append("\\b")
      case '\f' => sb.append("\\f")
      case '\n' => sb.append("\\n")
      case '\r' => sb.append("\\r")
      case '\t' => sb.append("\\t")
      case c    => sb.append(c)
    }
    sb.toString()
  }

  def jsonDouble(d: Double, digits: Int = 6): String = {
    if (d.isNaN || d.isInfinite) "null"
    else String.format(Locale.US, s"%.${digits}f", Double.box(d))
  }
}
