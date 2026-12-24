import org.apache.spark.ml.clustering.{KMeans, KMeansModel}
import org.apache.spark.ml.feature.{PolynomialExpansion, StandardScaler, StandardScalerModel, VectorAssembler}
import org.apache.spark.ml.regression._
import org.apache.spark.sql._
import org.apache.spark.sql.expressions.UserDefinedFunction
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.storage.StorageLevel

import java.sql.Timestamp

case class ChronoSplit(
    train: DataFrame,
    valBlend: DataFrame,
    valCal: DataFrame,
    test: DataFrame,
    ts70Epoch: Long,
    ts75Epoch: Long,
    ts80Epoch: Long,
    ts70: Timestamp,
    ts75: Timestamp,
    ts80: Timestamp
) {
  /** Backward-compatible combined validation window (valBlend union valCal). */
  def validation: DataFrame = valBlend.unionByName(valCal)
}

case class SimplexWeights(
    wLr: Double,
    wRf: Double,
    wGbt: Double,
    n: Long,
    fallbackUsed: Boolean = false
)

case class ConformalParams(
    sigma: Double,
    q90: Double,
    q95: Double,
    n: Long,
    fallbackUsed: Boolean = false
)

case class ConformalCalibration(
    globalParams: ConformalParams,
    rawQ90Global: Double,
    rawQ95Global: Double,
    perRegime: Map[String, ConformalParams]
)

case class ClusterSummary(
    clusterId: Int,
    meanKwh: Double,
    stdKwh: Double,
    peakRatio: Double,
    nHouseholds: Long
)

case class HouseholdRegimeModel(
    scaler: StandardScalerModel,
    kmeans: KMeansModel,
    clusterRemap: Map[Int, Int],
    clusterSummaries: Seq[ClusterSummary],
    defaultCluster: Int,
    householdClusterDF: DataFrame
)

case class FeatureGroups(
    lagCols: Array[String],
    rollingCols: Array[String],
    calendarCols: Array[String],
    weatherCols: Array[String],
    demoCols: Array[String],
    anomalyCol: String = "is_anomaly_mad"
) {
  def allBaseCols: Array[String] =
    (lagCols ++ rollingCols ++ calendarCols ++ weatherCols ++ demoCols).distinct

  def forHorizon(horizon: Int): FeatureGroups = {
    copy(
      lagCols = FeatureEngineering.horizonLagCols(horizon).toArray,
      calendarCols = FeatureEngineering.calendarColsForHorizon(horizon).toArray
    )
  }
}

case class ExperimentConfig(
    resultsDir: String = "results",
    horizons: Seq[Int] = Seq(1, 2, 12, 48),
    dryRun: Boolean = false,
    seed: Long = 42L,
    trainTargetRows: Long = 400000L,
    ablationTargetRows: Long = 250000L,
    minRegimeCount: Int = 500,
    maxResidualRows: Int = 0,
    panelHouseholds: Int = 45,
    kClusters: Int = 3
) {
  def mainRfTrees: Int = if (dryRun) 20 else 60
  def mainRfDepth: Int = if (dryRun) 6 else 10
  def mainGbtIter: Int = if (dryRun) 10 else 30
  def mainGbtDepth: Int = if (dryRun) 4 else 5

  def fastRfTrees: Int = if (dryRun) 15 else 30
  def fastRfDepth: Int = if (dryRun) 5 else 7
  def fastGbtIter: Int = if (dryRun) 8 else 15
  def fastGbtDepth: Int = if (dryRun) 3 else 4

  def modelConfigTag: String =
    s"LR(100,reg=0.01);RF(${mainRfTrees}x${mainRfDepth});GBT(${mainGbtIter}x${mainGbtDepth},step=0.1)"

  def fastModelConfigTag: String =
    s"LR(100,reg=0.01);RF(${fastRfTrees}x${fastRfDepth});GBT(${fastGbtIter}x${fastGbtDepth},step=0.1)"

  def effectiveTrainRows: Long = if (dryRun) math.min(trainTargetRows, 80000L) else trainTargetRows
  def effectiveAblationRows: Long = if (dryRun) math.min(ablationTargetRows, 60000L) else ablationTargetRows
  def effectiveMinRegimeCount: Int = if (dryRun) math.min(minRegimeCount, 150) else minRegimeCount
  def effectivePanelHouseholds: Int = if (dryRun) math.min(panelHouseholds, 18) else panelHouseholds
}

object EnsembleModels {

  /** v4.1 default feature groups: issue-time lags (incl. lag_0 & lag_288), causal rolling [-47,0],
    * deterministic target-time calendar (resolved per horizon via `forHorizon(h)`), issue-time weather,
    * ACORN/ToU demographics, and strictly causal issue-time `is_anomaly_mad` (fair alongside `lag_0`).
    */
  val DefaultFeatureGroups: FeatureGroups = FeatureGroups(
    lagCols = FeatureEngineering.lagCols.toArray,
    rollingCols = FeatureEngineering.rollingCols.toArray,
    calendarCols = FeatureEngineering.calendarCols.toArray,
    weatherCols = FeatureEngineering.weatherCols.toArray,
    demoCols = FeatureEngineering.demoCols.toArray,
    anomalyCol = "is_anomaly_mad"
  )

  private val HalfHourSeconds: Long = 1800L

  private def resolvePersistCol(df: DataFrame): String =
    if (df.columns.contains("lag_0")) "lag_0" else "energy_kwh"

  private def resolvePeakCol(df: DataFrame, horizon: Int): Option[String] = {
    val targetPeak = s"t_is_peak_h$horizon"
    if (df.columns.contains(targetPeak)) Some(targetPeak)
    else if (df.columns.contains("is_peak_hour")) Some("is_peak_hour")
    else None
  }

  private def resolveAnomalyCol(df: DataFrame, preferred: String): String = {
    if (df.columns.contains(preferred)) preferred
    else if (df.columns.contains("is_anomaly_mad")) "is_anomaly_mad"
    else if (df.columns.contains("is_anomaly_mad_lag1")) "is_anomaly_mad_lag1"
    else if (df.columns.contains("is_anomaly")) "is_anomaly"
    else ""
  }

  // =========================================================================
  // 1. Strict 4-way Chronological Split (70% Train / 5% Val-Blend / 5% Val-Cal / 20% Test)
  // =========================================================================

  /** Compute strict 70/5/5/20 chronological split using percentile_approx on timestamp epoch seconds.
    * - `train`:    ts <= ts70 (- h*1800s guarded per horizon)
    * - `valBlend`: ts70 < ts <= ts75 (- h*1800s guarded) -> NNLS weights & conformal scales sigma_r
    * - `valCal`:   ts75 < ts <= ts80 (- h*1800s guarded) -> split-conformal quantiles q90, q95
    * - `test`:     ts > ts80 -> untouched evaluation
    */
  def chronologicalSplit(df: DataFrame, timestampCol: String = "timestamp"): ChronoSplit = {
    val withEpoch = df.withColumn("_ts_epoch", unix_timestamp(col(timestampCol)).cast(DoubleType))
    val row = withEpoch
      .selectExpr(
        "percentile_approx(_ts_epoch, 0.70, 10000) as ts70",
        "percentile_approx(_ts_epoch, 0.75, 10000) as ts75",
        "percentile_approx(_ts_epoch, 0.80, 10000) as ts80"
      )
      .first()

    val ts70Epoch = row.get(0).asInstanceOf[Number].longValue()
    val ts75Epoch = row.get(1).asInstanceOf[Number].longValue()
    val ts80Epoch = row.get(2).asInstanceOf[Number].longValue()

    val train = withEpoch.filter(col("_ts_epoch") <= lit(ts70Epoch.toDouble)).drop("_ts_epoch")
    val valBlend = withEpoch
      .filter(col("_ts_epoch") > lit(ts70Epoch.toDouble) && col("_ts_epoch") <= lit(ts75Epoch.toDouble))
      .drop("_ts_epoch")
    val valCal = withEpoch
      .filter(col("_ts_epoch") > lit(ts75Epoch.toDouble) && col("_ts_epoch") <= lit(ts80Epoch.toDouble))
      .drop("_ts_epoch")
    val test = withEpoch.filter(col("_ts_epoch") > lit(ts80Epoch.toDouble)).drop("_ts_epoch")

    ChronoSplit(
      train = train,
      valBlend = valBlend,
      valCal = valCal,
      test = test,
      ts70Epoch = ts70Epoch,
      ts75Epoch = ts75Epoch,
      ts80Epoch = ts80Epoch,
      ts70 = new Timestamp(ts70Epoch * 1000L),
      ts75 = new Timestamp(ts75Epoch * 1000L),
      ts80 = new Timestamp(ts80Epoch * 1000L)
    )
  }

  /** Guard against lead(energy_kwh, h) target boundary overlap across chronological splits. */
  def filterHorizonTarget(
      df: DataFrame,
      horizon: Int,
      maxAllowedEpochOpt: Option[Long] = None,
      timestampCol: String = "timestamp"
  ): DataFrame = {
    val targetCol = s"target_h$horizon"
    val base = df.filter(col(targetCol).isNotNull && !isnan(col(targetCol)))
    maxAllowedEpochOpt match {
      case Some(maxEpoch) =>
        base.filter(unix_timestamp(col(timestampCol)) <= lit(maxEpoch - horizon.toLong * HalfHourSeconds))
      case None =>
        base
    }
  }

  // =========================================================================
  // 2. Stratified Training Subsampling
  // =========================================================================

  /** Stratified random subsample by acorn_group x is_tou to targetRows.
    * Used strictly on trainDF; valBlend, valCal, and test remain untouched.
    */
  def stratifiedSubsample(
      df: DataFrame,
      targetRows: Long,
      seed: Long = 42L,
      strataCols: Seq[String] = Seq("acorn_group", "is_tou")
  ): DataFrame = {
    if (targetRows <= 0L) return df

    val availStrata = strataCols.filter(df.columns.contains)
    if (availStrata.isEmpty) {
      val total = df.count()
      if (total <= targetRows) return df
      val frac = targetRows.toDouble / total.toDouble
      return df.sample(withReplacement = false, fraction = frac, seed = seed)
    }

    val keyCol = "_stratum_key"
    val keyed = df.withColumn(
      keyCol,
      concat_ws("|", availStrata.map(c => coalesce(col(c).cast(StringType), lit("UNK"))): _*)
    )

    val counts = keyed
      .groupBy(keyCol)
      .count()
      .collect()
      .map(r => r.getString(0) -> r.getLong(1))
      .toMap

    val total = counts.values.sum
    if (total <= targetRows) return df

    val globalFrac = targetRows.toDouble / total.toDouble
    val fractions = counts.map { case (k, cnt) =>
      val f = if (cnt < 20) 1.0 else math.min(1.0, math.max(globalFrac, 10.0 / cnt.toDouble))
      k -> f
    }

    keyed.stat.sampleBy(keyCol, fractions, seed).drop(keyCol)
  }

  // =========================================================================
  // 3a. KMeans Household Load-Profile Regime Clustering (fitted strictly on trainDF)
  // =========================================================================

  def fitHouseholdRegimes(
      trainDF: DataFrame,
      k: Int = 3,
      seed: Long = 42L
  ): HouseholdRegimeModel = {
    val peakExpr =
      if (trainDF.columns.contains("is_peak_hour")) col("is_peak_hour") === 1.0
      else hour(col("timestamp")).between(17, 21)

    val hhSummaryRaw = trainDF
      .groupBy("LCLid")
      .agg(
        avg(col("energy_kwh")).alias("mean_kwh"),
        coalesce(stddev(col("energy_kwh")), lit(0.0)).alias("std_kwh"),
        avg(when(peakExpr, col("energy_kwh"))).alias("peak_mean_kwh"),
        count(lit(1L)).alias("n_obs")
      )
      .withColumn(
        "peak_ratio",
        least(
          lit(10.0),
          greatest(
            lit(0.0),
            coalesce(col("peak_mean_kwh"), col("mean_kwh")) / (col("mean_kwh") + lit(1e-6))
          )
        )
      )
      .drop("peak_mean_kwh")
      .na.fill(Map("mean_kwh" -> 0.0, "std_kwh" -> 0.0, "peak_ratio" -> 1.0))

    val assembler = new VectorAssembler()
      .setInputCols(Array("mean_kwh", "std_kwh", "peak_ratio"))
      .setOutputCol("profile_raw")
      .setHandleInvalid("skip")

    val assembled = assembler.transform(hhSummaryRaw)

    val scaler = new StandardScaler()
      .setInputCol("profile_raw")
      .setOutputCol("profile_scaled")
      .setWithMean(true)
      .setWithStd(true)
      .fit(assembled)

    val scaled = scaler.transform(assembled)

    val distinctHh = scaled.count()
    val effectiveK = math.max(1, math.min(k, distinctHh.toInt))

    val kmeans = new KMeans()
      .setK(effectiveK)
      .setSeed(seed)
      .setMaxIter(40)
      .setFeaturesCol("profile_scaled")
      .setPredictionCol("hh_cluster_raw")
      .fit(scaled)

    val clustered = kmeans.transform(scaled)

    val rawStats = clustered
      .groupBy("hh_cluster_raw")
      .agg(
        avg("mean_kwh").alias("c_mean"),
        avg("std_kwh").alias("c_std"),
        avg("peak_ratio").alias("c_peak"),
        count(lit(1L)).alias("c_hh")
      )
      .collect()
      .sortBy(_.getDouble(1))

    val remap = rawStats.zipWithIndex.map { case (r, newId) => r.getInt(0) -> newId }.toMap

    val summaries = rawStats.zipWithIndex.map { case (r, newId) =>
      ClusterSummary(
        clusterId = newId,
        meanKwh = r.getDouble(1),
        stdKwh = r.getDouble(2),
        peakRatio = r.getDouble(3),
        nHouseholds = r.getLong(4)
      )
    }.toSeq

    val defaultCluster =
      if (summaries.isEmpty) 0
      else summaries.maxBy(_.nHouseholds).clusterId

    val remapUdf: UserDefinedFunction = udf((raw: Int) => remap.getOrElse(raw, defaultCluster))
    val hhClusterDF = clustered
      .select(col("LCLid"), remapUdf(col("hh_cluster_raw")).alias("hh_cluster"))
      .persist(StorageLevel.MEMORY_AND_DISK)
    hhClusterDF.count()

    HouseholdRegimeModel(scaler, kmeans, remap, summaries, defaultCluster, hhClusterDF)
  }

  /** Attach hh_cluster and discrete regime_id = c{cluster}_p{peak}_t{tou}.
    * Uses target-time deterministic peak bit `t_is_peak_h{h}` when `peakColOpt` is supplied.
    */
  def attachRegimes(
      df: DataFrame,
      regimeModel: HouseholdRegimeModel,
      includeTou: Boolean = true,
      anomalyGateCol: Option[String] = None,
      peakColOpt: Option[String] = None
  ): DataFrame = {
    val withCluster = df
      .drop("hh_cluster", "regime_id")
      .join(broadcast(regimeModel.householdClusterDF), Seq("LCLid"), "left")
      .withColumn("hh_cluster", coalesce(col("hh_cluster"), lit(regimeModel.defaultCluster)))

    val peakBit = peakColOpt match {
      case Some(pcol) if withCluster.columns.contains(pcol) =>
        when(col(pcol) >= 0.5, lit(1)).otherwise(lit(0))
      case _ =>
        if (withCluster.columns.contains("is_peak_hour"))
          when(col("is_peak_hour") >= 0.5, lit(1)).otherwise(lit(0))
        else
          when(hour(col("timestamp")).between(17, 21), lit(1)).otherwise(lit(0))
    }

    val baseRegime =
      if (includeTou && withCluster.columns.contains("is_tou")) {
        val touBit = when(col("is_tou") >= 0.5, lit(1)).otherwise(lit(0))
        concat(lit("c"), col("hh_cluster"), lit("_p"), peakBit, lit("_t"), touBit)
      } else {
        concat(lit("c"), col("hh_cluster"), lit("_p"), peakBit)
      }

    anomalyGateCol match {
      case Some(acol) if withCluster.columns.contains(acol) =>
        val aBit = when(col(acol) >= 0.5, lit(1)).otherwise(lit(0))
        withCluster.withColumn("regime_id", concat(baseRegime, lit("_a"), aBit))
      case _ =>
        withCluster.withColumn("regime_id", baseRegime)
    }
  }

  // =========================================================================
  // 3b. Exact Pure-Scala Simplex-Constrained NNLS Solver (3x3 KKT Enumeration)
  // =========================================================================

  /** Solve min_{w >= 0, sum(w) = 1} 0.5 * w^T (G + ridge*I) w - c^T w exactly over the 2-simplex. */
  def solveSimplexNNLS3(
      g: Array[Array[Double]],
      c: Array[Double],
      ridgeScale: Double = 1e-6
  ): (Double, Double, Double) = {
    val trace = g(0)(0) + g(1)(1) + g(2)(2)
    val ridge = math.max(1e-9, ridgeScale * (if (trace > 0.0) trace / 3.0 else 1.0))

    val a00 = g(0)(0) + ridge
    val a01 = g(0)(1)
    val a02 = g(0)(2)
    val a11 = g(1)(1) + ridge
    val a12 = g(1)(2)
    val a22 = g(2)(2) + ridge

    def obj(w0: Double, w1: Double, w2: Double): Double = {
      val quad =
        a00 * w0 * w0 + a11 * w1 * w1 + a22 * w2 * w2 +
          2.0 * (a01 * w0 * w1 + a02 * w0 * w2 + a12 * w1 * w2)
      0.5 * quad - (c(0) * w0 + c(1) * w1 + c(2) * w2)
    }

    var bestW = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    var bestObj = obj(bestW._1, bestW._2, bestW._3)

    def consider(w0: Double, w1: Double, w2: Double): Unit = {
      if (w0 >= -1e-12 && w1 >= -1e-12 && w2 >= -1e-12) {
        val c0 = math.max(0.0, w0)
        val c1 = math.max(0.0, w1)
        val c2 = math.max(0.0, w2)
        val s = c0 + c1 + c2
        if (s > 1e-12) {
          val n0 = c0 / s
          val n1 = c1 / s
          val n2 = c2 / s
          val v = obj(n0, n1, n2)
          if (v < bestObj) {
            bestObj = v
            bestW = (n0, n1, n2)
          }
        }
      }
    }

    consider(1.0, 0.0, 0.0)
    consider(0.0, 1.0, 0.0)
    consider(0.0, 0.0, 1.0)

    def edgeOpt(aii: Double, aij: Double, ajj: Double, ci: Double, cj: Double): (Double, Double) = {
      val denom = aii - 2.0 * aij + ajj
      val numer = ajj - aij + ci - cj
      val wi = if (denom > 1e-15) math.max(0.0, math.min(1.0, numer / denom)) else 0.5
      (wi, 1.0 - wi)
    }

    val (e01a, e01b) = edgeOpt(a00, a01, a11, c(0), c(1))
    consider(e01a, e01b, 0.0)

    val (e02a, e02b) = edgeOpt(a00, a02, a22, c(0), c(2))
    consider(e02a, 0.0, e02b)

    val (e12a, e12b) = edgeOpt(a11, a12, a22, c(1), c(2))
    consider(0.0, e12a, e12b)

    val cof00 = a11 * a22 - a12 * a12
    val cof01 = -(a01 * a22 - a12 * a02)
    val cof02 = a01 * a12 - a11 * a02
    val cof11 = a00 * a22 - a02 * a02
    val cof12 = -(a00 * a12 - a01 * a02)
    val cof22 = a00 * a11 - a01 * a01

    val det = a00 * cof00 + a01 * cof01 + a02 * cof02
    if (math.abs(det) > 1e-18) {
      val invDet = 1.0 / det
      val z0 = (cof00 * c(0) + cof01 * c(1) + cof02 * c(2)) * invDet
      val z1 = (cof01 * c(0) + cof11 * c(1) + cof12 * c(2)) * invDet
      val z2 = (cof02 * c(0) + cof12 * c(1) + cof22 * c(2)) * invDet
      val u0 = (cof00 + cof01 + cof02) * invDet
      val u1 = (cof01 + cof11 + cof12) * invDet
      val u2 = (cof02 + cof12 + cof22) * invDet
      val oneTu = u0 + u1 + u2
      if (math.abs(oneTu) > 1e-18) {
        val lam = (z0 + z1 + z2 - 1.0) / oneTu
        consider(z0 - lam * u0, z1 - lam * u1, z2 - lam * u2)
      }
    }

    bestW
  }

  private def gramAggCols(labelCol: String): Seq[Column] = Seq(
    count(lit(1L)).alias("n"),
    sum(col("pred_lr") * col("pred_lr")).alias("g00"),
    sum(col("pred_lr") * col("pred_rf")).alias("g01"),
    sum(col("pred_lr") * col("pred_gbt")).alias("g02"),
    sum(col("pred_rf") * col("pred_rf")).alias("g11"),
    sum(col("pred_rf") * col("pred_gbt")).alias("g12"),
    sum(col("pred_gbt") * col("pred_gbt")).alias("g22"),
    sum(col("pred_lr") * col(labelCol)).alias("c0"),
    sum(col("pred_rf") * col(labelCol)).alias("c1"),
    sum(col("pred_gbt") * col(labelCol)).alias("c2")
  )

  private def rowToWeights(r: Row, startIdx: Int, fallback: Boolean = false): SimplexWeights = {
    val n = r.getLong(startIdx)
    if (n <= 0L) return SimplexWeights(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0L, fallbackUsed = true)
    def gd(i: Int): Double = if (r.isNullAt(i)) 0.0 else r.getDouble(i)
    val g = Array(
      Array(gd(startIdx + 1), gd(startIdx + 2), gd(startIdx + 3)),
      Array(gd(startIdx + 2), gd(startIdx + 4), gd(startIdx + 5)),
      Array(gd(startIdx + 3), gd(startIdx + 5), gd(startIdx + 6))
    )
    val c = Array(gd(startIdx + 7), gd(startIdx + 8), gd(startIdx + 9))
    val (w0, w1, w2) = solveSimplexNNLS3(g, c)
    SimplexWeights(w0, w1, w2, n, fallbackUsed = fallback)
  }

  /** Fit Global NNLS and Regime-Adaptive NNLS strictly on `valBlendPreds`. */
  def fitNnlsWeights(
      valBlendPreds: DataFrame,
      labelCol: String,
      minRegimeCount: Int = 500
  ): (SimplexWeights, Map[String, SimplexWeights]) = {
    val clean = valBlendPreds.filter(
      col(labelCol).isNotNull && col("pred_lr").isNotNull && col("pred_rf").isNotNull && col("pred_gbt").isNotNull &&
        !isnan(col(labelCol)) && !isnan(col("pred_lr")) && !isnan(col("pred_rf")) && !isnan(col("pred_gbt"))
    )

    val aggs = gramAggCols(labelCol)
    val globalRow = clean.agg(aggs.head, aggs.tail: _*).first()
    val globalW = rowToWeights(globalRow, 0, fallback = false)

    val regimeMap =
      if (!clean.columns.contains("regime_id")) {
        Map.empty[String, SimplexWeights]
      } else {
        clean
          .groupBy("regime_id")
          .agg(aggs.head, aggs.tail: _*)
          .collect()
          .map { r =>
            val rid = if (r.isNullAt(0)) "global" else r.getString(0)
            val n = r.getLong(1)
            if (n < minRegimeCount.toLong) {
              rid -> globalW.copy(n = n, fallbackUsed = true)
            } else {
              rid -> rowToWeights(r, 1, fallback = false)
            }
          }
          .toMap
      }

    (globalW, regimeMap)
  }

  /** Apply equal, global NNLS, and regime-adaptive NNLS predictions. */
  def applyEnsembleWeights(
      df: DataFrame,
      globalW: SimplexWeights,
      regimeW: Map[String, SimplexWeights]
  ): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._

    val withBasic = df
      .withColumn("pred_equal", (col("pred_lr") + col("pred_rf") + col("pred_gbt")) / lit(3.0))
      .withColumn(
        "pred_global_nnls",
        col("pred_lr") * lit(globalW.wLr) +
          col("pred_rf") * lit(globalW.wRf) +
          col("pred_gbt") * lit(globalW.wGbt)
      )

    if (regimeW.isEmpty || !withBasic.columns.contains("regime_id")) {
      withBasic.withColumn("prediction", col("pred_global_nnls"))
    } else {
      val wLookup = regimeW.toSeq.map { case (rid, w) => (rid, w.wLr, w.wRf, w.wGbt) }
        .toDF("regime_id", "_w_lr", "_w_rf", "_w_gbt")

      withBasic
        .join(broadcast(wLookup), Seq("regime_id"), "left")
        .withColumn("_w_lr", coalesce(col("_w_lr"), lit(globalW.wLr)))
        .withColumn("_w_rf", coalesce(col("_w_rf"), lit(globalW.wRf)))
        .withColumn("_w_gbt", coalesce(col("_w_gbt"), lit(globalW.wGbt)))
        .withColumn(
          "prediction",
          col("pred_lr") * col("_w_lr") +
            col("pred_rf") * col("_w_rf") +
            col("pred_gbt") * col("_w_gbt")
        )
        .drop("_w_lr", "_w_rf", "_w_gbt")
    }
  }

  // =========================================================================
  // 3c. Split Conformal Prediction (scales on valBlend, quantiles STRICTLY on valCal)
  // =========================================================================

  /** Fit global and per-regime MAE normalization scales sigma_r strictly on `valBlendPreds`. */
  def fitConformalScales(
      valBlendPreds: DataFrame,
      labelCol: String,
      predCol: String = "prediction",
      minRegimeCount: Int = 500
  ): (Double, Map[String, (Double, Long, Boolean)]) = {
    val withErr = valBlendPreds
      .select(
        coalesce(col("regime_id"), lit("global")).alias("regime_id"),
        abs(col(labelCol).cast(DoubleType) - col(predCol).cast(DoubleType)).alias("abs_err")
      )
      .filter(col("abs_err").isNotNull && !isnan(col("abs_err")))

    val gStat = withErr.agg(avg("abs_err")).first()
    val sigmaGlobal = math.max(1e-3, if (gStat.isNullAt(0)) 0.1 else gStat.getDouble(0))

    val regimeScales = withErr
      .groupBy("regime_id")
      .agg(count(lit(1L)).alias("n_r"), avg("abs_err").alias("mae_r"))
      .collect()
      .map { r =>
        val rid = r.getString(0)
        val nr = r.getLong(1)
        val maeR = if (r.isNullAt(2)) sigmaGlobal else r.getDouble(2)
        val useFallback = nr < minRegimeCount.toLong
        val effSigma = if (useFallback) sigmaGlobal else math.max(1e-3, maeR)
        rid -> (effSigma, nr, useFallback)
      }
      .toMap

    (sigmaGlobal, regimeScales)
  }

  /** Calibrate finite-sample split-conformal quantiles q90, q95 strictly on independent `valCalPreds`,
    * using pre-frozen `sigmaGlobal` and `regimeScales` fitted on `valBlend`.
    */
  def fitConformalFromScales(
      valCalPreds: DataFrame,
      labelCol: String,
      sigmaGlobal: Double,
      regimeScales: Map[String, (Double, Long, Boolean)],
      predCol: String = "prediction",
      minRegimeCount: Int = 500
  ): ConformalCalibration = {
    val spark = valCalPreds.sparkSession
    import spark.implicits._

    val sigmaDF =
      if (regimeScales.isEmpty) Seq(("__none__", sigmaGlobal)).toDF("regime_id", "_sigma_r")
      else regimeScales.toSeq.map { case (rid, (s, _, _)) => (rid, s) }.toDF("regime_id", "_sigma_r")

    val withErr = valCalPreds
      .select(
        coalesce(col("regime_id"), lit("global")).alias("regime_id"),
        abs(col(labelCol).cast(DoubleType) - col(predCol).cast(DoubleType)).alias("abs_err")
      )
      .filter(col("abs_err").isNotNull && !isnan(col("abs_err")))
      .join(broadcast(sigmaDF), Seq("regime_id"), "left")
      .withColumn("_eff_sigma", coalesce(col("_sigma_r"), lit(sigmaGlobal)))
      .withColumn("norm_score", col("abs_err") / col("_eff_sigma"))
      .persist(StorageLevel.MEMORY_AND_DISK)

    try {
      val nGlobal = withErr.count()
      val p90G = if (nGlobal > 0) math.min(1.0, ((nGlobal + 1.0) * 0.90) / nGlobal.toDouble) else 0.90
      val p95G = if (nGlobal > 0) math.min(1.0, ((nGlobal + 1.0) * 0.95) / nGlobal.toDouble) else 0.95

      val gQuant = withErr
        .selectExpr(
          s"percentile_approx(abs_err, $p90G, 1000) as raw_q90",
          s"percentile_approx(abs_err, $p95G, 1000) as raw_q95",
          s"percentile_approx(norm_score, $p90G, 1000) as norm_q90",
          s"percentile_approx(norm_score, $p95G, 1000) as norm_q95"
        )
        .first()
      val rawQ90G = if (gQuant.isNullAt(0)) 0.5 else gQuant.getDouble(0)
      val rawQ95G = if (gQuant.isNullAt(1)) 0.7 else gQuant.getDouble(1)
      val q90G = if (gQuant.isNullAt(2)) rawQ90G / sigmaGlobal else gQuant.getDouble(2)
      val q95G = if (gQuant.isNullAt(3)) rawQ95G / sigmaGlobal else gQuant.getDouble(3)
      val globalParams = ConformalParams(sigmaGlobal, q90G, q95G, nGlobal, fallbackUsed = false)

      val calCounts = withErr
        .groupBy("regime_id")
        .agg(count(lit(1L)).alias("n_cal"))
        .collect()
        .map(r => r.getString(0) -> r.getLong(1))
        .toMap

      val allRegimes = (regimeScales.keySet ++ calCounts.keySet).toSeq.sorted
      val validRegimes = allRegimes.filter { rid =>
        val nCal = calCounts.getOrElse(rid, 0L)
        val scaleFallback = regimeScales.get(rid).exists(_._3)
        nCal >= minRegimeCount.toLong && !scaleFallback
      }

      val qExprs = validRegimes.flatMap { rid =>
        val nCal = calCounts(rid)
        val p90 = math.min(1.0, ((nCal + 1.0) * 0.90) / nCal.toDouble)
        val p95 = math.min(1.0, ((nCal + 1.0) * 0.95) / nCal.toDouble)
        val safeRid = rid.replace("'", "''")
        Seq(
          s"percentile_approx(IF(regime_id = '$safeRid', norm_score, NULL), $p90, 1000)",
          s"percentile_approx(IF(regime_id = '$safeRid', norm_score, NULL), $p95, 1000)"
        )
      }

      val validQuantMap: Map[String, (Double, Double)] =
        if (qExprs.isEmpty) Map.empty
        else {
          val qRow = withErr.selectExpr(qExprs: _*).first()
          validRegimes.zipWithIndex.map { case (rid, idx) =>
            val q90 = if (qRow.isNullAt(idx * 2)) q90G else qRow.getDouble(idx * 2)
            val q95 = if (qRow.isNullAt(idx * 2 + 1)) q95G else qRow.getDouble(idx * 2 + 1)
            rid -> (q90, q95)
          }.toMap
        }

      val perRegime = allRegimes.map { rid =>
        val nCal = calCounts.getOrElse(rid, 0L)
        val (sig, _, scaleFallback) = regimeScales.getOrElse(rid, (sigmaGlobal, 0L, true))
        if (nCal < minRegimeCount.toLong || scaleFallback) {
          rid -> globalParams.copy(n = nCal, fallbackUsed = true)
        } else {
          val (q90, q95) = validQuantMap.getOrElse(rid, (q90G, q95G))
          rid -> ConformalParams(sig, q90, q95, nCal, fallbackUsed = false)
        }
      }.toMap

      ConformalCalibration(globalParams, rawQ90G, rawQ95G, perRegime)
    } finally {
      withErr.unpersist()
    }
  }

  /** Split-conformal convenience wrapper (when given separate valBlend & valCal). */
  def fitConformalSplit(
      valBlendPreds: DataFrame,
      valCalPreds: DataFrame,
      labelCol: String,
      predCol: String = "prediction",
      minRegimeCount: Int = 500
  ): ConformalCalibration = {
    val (sigG, sigMap) = fitConformalScales(valBlendPreds, labelCol, predCol, minRegimeCount)
    fitConformalFromScales(valCalPreds, labelCol, sigG, sigMap, predCol, minRegimeCount)
  }

  /** Legacy single-DF conformal helper (kept for API compatibility). */
  def fitConformal(
      valPreds: DataFrame,
      labelCol: String,
      predCol: String = "prediction",
      minRegimeCount: Int = 500
  ): ConformalCalibration = {
    fitConformalSplit(valPreds, valPreds, labelCol, predCol, minRegimeCount)
  }

  /** Attach regime-normalized conformal intervals (90% & 95%, clipped lower >= 0) plus unnormalized global baseline. */
  def applyConformal(
      df: DataFrame,
      cal: ConformalCalibration,
      predCol: String = "prediction"
  ): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._

    val lookup = cal.perRegime.toSeq.map { case (rid, p) =>
      (rid, p.sigma, p.q90, p.q95)
    }.toDF("regime_id", "_c_sigma", "_c_q90", "_c_q95")

    val g = cal.globalParams
    df.join(broadcast(lookup), Seq("regime_id"), "left")
      .withColumn("_c_sigma", coalesce(col("_c_sigma"), lit(g.sigma)))
      .withColumn("_c_q90", coalesce(col("_c_q90"), lit(g.q90)))
      .withColumn("_c_q95", coalesce(col("_c_q95"), lit(g.q95)))
      .withColumn("lower_90", greatest(lit(0.0), col(predCol) - col("_c_q90") * col("_c_sigma")))
      .withColumn("upper_90", col(predCol) + col("_c_q90") * col("_c_sigma"))
      .withColumn("lower_95", greatest(lit(0.0), col(predCol) - col("_c_q95") * col("_c_sigma")))
      .withColumn("upper_95", col(predCol) + col("_c_q95") * col("_c_sigma"))
      .withColumn("g_lower_90", greatest(lit(0.0), col(predCol) - lit(cal.rawQ90Global)))
      .withColumn("g_upper_90", col(predCol) + lit(cal.rawQ90Global))
      .withColumn("g_lower_95", greatest(lit(0.0), col(predCol) - lit(cal.rawQ95Global)))
      .withColumn("g_upper_95", col(predCol) + lit(cal.rawQ95Global))
      .drop("_c_sigma", "_c_q90", "_c_q95")
  }

  // =========================================================================
  // Internal Training Helper: LR + RF + GBT (single fit, predicts valBlend/valCal/test)
  // =========================================================================

  private def assembleFeatures(df: DataFrame, cols: Array[String], outputCol: String = "features"): DataFrame = {
    val active = cols.filter(df.columns.contains).distinct
    val assembler = new VectorAssembler()
      .setInputCols(active)
      .setOutputCol(outputCol)
      .setHandleInvalid("skip")
    assembler.transform(df.drop(outputCol))
  }

  private def fitAndPredictBaseModels3(
      trainRaw: DataFrame,
      valBlendRaw: DataFrame,
      valCalRaw: DataFrame,
      testRaw: DataFrame,
      featureCols: Array[String],
      labelCol: String,
      rfTrees: Int,
      rfDepth: Int,
      gbtIter: Int,
      gbtDepth: Int,
      seed: Long,
      tag: String
  ): (DataFrame, DataFrame, DataFrame, Array[String], Array[Double], Array[Double], Double, Double, Double) = {
    val activeCols = featureCols.filter(trainRaw.columns.contains).distinct
    val sc = trainRaw.sparkSession.sparkContext

    val trainAssembled = assembleFeatures(trainRaw, activeCols).persist(StorageLevel.MEMORY_AND_DISK)
    val vbAssembled = assembleFeatures(valBlendRaw, activeCols)
    val vcAssembled = assembleFeatures(valCalRaw, activeCols)
    val teAssembled = assembleFeatures(testRaw, activeCols)

    try {
      sc.setJobDescription(s"[$tag] Fit LR")
      val t0 = System.nanoTime()
      val lrModel = new LinearRegression()
        .setLabelCol(labelCol)
        .setFeaturesCol("features")
        .setMaxIter(100)
        .setRegParam(0.01)
        .setElasticNetParam(0.0)
        .fit(trainAssembled)
      val lrTime = (System.nanoTime() - t0) / 1e9

      sc.setJobDescription(s"[$tag] Fit RF ($rfTrees trees, depth $rfDepth)")
      val t1 = System.nanoTime()
      val rfModel = new RandomForestRegressor()
        .setLabelCol(labelCol)
        .setFeaturesCol("features")
        .setNumTrees(rfTrees)
        .setMaxDepth(rfDepth)
        .setFeatureSubsetStrategy("auto")
        .setSeed(seed)
        .fit(trainAssembled)
      val rfTime = (System.nanoTime() - t1) / 1e9

      sc.setJobDescription(s"[$tag] Fit GBT ($gbtIter iter, depth $gbtDepth)")
      val t2 = System.nanoTime()
      val gbtModel = new GBTRegressor()
        .setLabelCol(labelCol)
        .setFeaturesCol("features")
        .setMaxIter(gbtIter)
        .setMaxDepth(gbtDepth)
        .setStepSize(0.1)
        .setSeed(seed)
        .fit(trainAssembled)
      val gbtTime = (System.nanoTime() - t2) / 1e9

      def predictAll(df: DataFrame): DataFrame =
        gbtModel
          .transform(
            rfModel
              .transform(lrModel.transform(df).withColumnRenamed("prediction", "pred_lr"))
              .withColumnRenamed("prediction", "pred_rf")
          )
          .withColumnRenamed("prediction", "pred_gbt")
          .drop("features")

      (
        predictAll(vbAssembled),
        predictAll(vcAssembled),
        predictAll(teAssembled),
        activeCols,
        rfModel.featureImportances.toArray,
        gbtModel.featureImportances.toArray,
        lrTime,
        rfTime,
        gbtTime
      )
    } finally {
      trainAssembled.unpersist()
    }
  }

  /** Export COMPLETE household-timestamp panel residuals (no mid-household truncation!) for valid
    * panel Diebold-Mariano, ACI, Rolling 14d, and WAPE/Skill post-processing.
    */
  private def writePanelResidualsCsv(
      testPreds: DataFrame,
      labelCol: String,
      path: String,
      targetHouseholds: Int
  ): (Long, Int) = {
    val persistName = resolvePersistCol(testPreds)

    val hhMeta = testPreds
      .select(
        col("LCLid"),
        coalesce(col("acorn_group"), lit("Unknown")).alias("_ag"),
        coalesce(col("is_tou").cast(IntegerType), lit(0)).alias("_tou")
      )
      .distinct()
      .collect()
      .map(r => (r.getString(0), r.getString(1), r.getInt(2)))

    val totalHh = hhMeta.length
    val chosenSet: Set[String] =
      if (targetHouseholds <= 0 || totalHh <= targetHouseholds) {
        hhMeta.map(_._1).toSet
      } else {
        // Deterministic stratified selection across (acorn_group, is_tou)
        val byStratum = hhMeta.groupBy(x => (x._2, x._3)).mapValues(_.map(_._1).sorted)
        val picked = scala.collection.mutable.LinkedHashSet[String]()
        val frac = targetHouseholds.toDouble / totalHh.toDouble
        byStratum.toSeq.sortBy(_._1).foreach { case (_, hhs) =>
          val k = math.max(1, math.round(hhs.length * frac).toInt)
          picked ++= hhs.take(k)
        }
        // Top up or trim deterministically to exact targetHouseholds
        val remaining = hhMeta.map(_._1).sorted.filterNot(picked.contains)
        var rIdx = 0
        while (picked.size < targetHouseholds && rIdx < remaining.length) {
          picked += remaining(rIdx)
          rIdx += 1
        }
        picked.toSeq.take(targetHouseholds).toSet
      }

    val panel = testPreds.filter(col("LCLid").isin(chosenSet.toSeq: _*))

    val out = panel
      .select(
        col("LCLid").alias("household_id"),
        col("timestamp"),
        coalesce(col("regime_id"), lit("global")).alias("regime_id"),
        coalesce(col("acorn_group"), lit("Unknown")).alias("acorn_group"),
        coalesce(col("is_tou").cast(IntegerType), lit(0)).alias("is_tou"),
        col(labelCol).cast(DoubleType).alias("actual_kwh"),
        col(persistName).cast(DoubleType).alias("pred_persist_t"),
        col("pred_lr").cast(DoubleType),
        col("pred_rf").cast(DoubleType),
        col("pred_gbt").cast(DoubleType),
        col("pred_equal").cast(DoubleType),
        col("pred_global_nnls").cast(DoubleType),
        col("prediction").cast(DoubleType).alias("pred_regime_nnls"),
        col("lower_90").cast(DoubleType),
        col("upper_90").cast(DoubleType),
        col("lower_95").cast(DoubleType),
        col("upper_95").cast(DoubleType),
        col("g_lower_90").cast(DoubleType),
        col("g_upper_90").cast(DoubleType),
        col("g_lower_95").cast(DoubleType),
        col("g_upper_95").cast(DoubleType)
      )
      .orderBy("timestamp", "household_id")

    val rowsWritten = Evaluator.writeDataFrameToCsv(out, path)
    (rowsWritten, chosenSet.size)
  }

  /** Export per-household RMSE across ALL households (299 in full mode) for exact win rate + Wilcoxon test. */
  private def writeHouseholdRmseCsv(
      testPreds: DataFrame,
      labelCol: String,
      path: String
  ): Long = {
    val persistName = resolvePersistCol(testPreds)
    val hhRmse = testPreds
      .withColumn("_y", col(labelCol).cast(DoubleType))
      .filter(col("_y").isNotNull && !isnan(col("_y")))
      .groupBy(
        col("LCLid").alias("household_id"),
        coalesce(col("acorn_group"), lit("Unknown")).alias("acorn_group"),
        coalesce(col("is_tou").cast(IntegerType), lit(0)).alias("is_tou")
      )
      .agg(
        count(lit(1L)).alias("n_test"),
        sqrt(avg(pow(col("_y") - col(persistName).cast(DoubleType), 2))).alias("rmse_persist_t"),
        sqrt(avg(pow(col("_y") - col("pred_lr").cast(DoubleType), 2))).alias("rmse_lr"),
        sqrt(avg(pow(col("_y") - col("pred_rf").cast(DoubleType), 2))).alias("rmse_rf"),
        sqrt(avg(pow(col("_y") - col("pred_gbt").cast(DoubleType), 2))).alias("rmse_gbt"),
        sqrt(avg(pow(col("_y") - col("pred_equal").cast(DoubleType), 2))).alias("rmse_equal"),
        sqrt(avg(pow(col("_y") - col("pred_global_nnls").cast(DoubleType), 2))).alias("rmse_global_nnls"),
        sqrt(avg(pow(col("_y") - col("prediction").cast(DoubleType), 2))).alias("rmse_regime_nnls")
      )
      .orderBy("household_id")

    Evaluator.writeDataFrameToCsv(hhRmse, path)
  }

  // =========================================================================
  // 4a. Main Multi-Horizon Suite (h in {1, 2, 12, 48})
  // =========================================================================

  def runMainMultiHorizon(
      split: ChronoSplit,
      regimeModel: HouseholdRegimeModel,
      featureGroups: FeatureGroups,
      cfg: ExperimentConfig,
      onHorizonPreds: Option[(Int, DataFrame) => Unit] = None
  ): Map[Int, Map[String, PointMetrics]] = {
    val mainRows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val impRows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val confRows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val errRows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val jsonHorizonBlocks = scala.collection.mutable.ArrayBuffer[String]()
    val summaryMetrics = scala.collection.mutable.Map[Int, Map[String, PointMetrics]]()

    println()
    println("=" * 84)
    println(s"  MAIN MULTI-HORIZON SUITE v4.1 (dryRun=${cfg.dryRun}, ${cfg.modelConfigTag})")
    println(s"  Split: 70% Train / 5% Val-Blend (NNLS+sigma) / 5% Val-Cal (q90,q95) / 20% Test")
    println("=" * 84)

    val trainBase = stratifiedSubsample(split.train, cfg.effectiveTrainRows, cfg.seed)
      .persist(StorageLevel.MEMORY_AND_DISK)
    val rawTrainCount = trainBase.count()
    println(s"  Stratified training rows: $rawTrainCount")

    try {
      cfg.horizons.foreach { h =>
        val th0 = System.nanoTime()
        val targetCol = s"target_h$h"
        val hCols = featureGroups.forHorizon(h).allBaseCols.filter(split.train.columns.contains)
        val peakColOpt = resolvePeakCol(split.train, h)
        println(f"\n  --- Horizon h=$h (${h * 0.5}%.1f h ahead | ${hCols.length} feats | peak=$peakColOpt) ---")

        val trainH = attachRegimes(filterHorizonTarget(trainBase, h, Some(split.ts70Epoch)), regimeModel, peakColOpt = peakColOpt)
        val vbH = attachRegimes(filterHorizonTarget(split.valBlend, h, Some(split.ts75Epoch)), regimeModel, peakColOpt = peakColOpt)
        val vcH = attachRegimes(filterHorizonTarget(split.valCal, h, Some(split.ts80Epoch)), regimeModel, peakColOpt = peakColOpt)
        val testH = attachRegimes(filterHorizonTarget(split.test, h, None), regimeModel, peakColOpt = peakColOpt)

        val (vbRawP, vcRawP, testRawP, usedCols, rfImp, gbtImp, lrT, rfT, gbtT) =
          fitAndPredictBaseModels3(
            trainH, vbH, vcH, testH, hCols, targetCol,
            cfg.mainRfTrees, cfg.mainRfDepth, cfg.mainGbtIter, cfg.mainGbtDepth,
            cfg.seed, s"Main h=$h"
          )

        val vbC = vbRawP.persist(StorageLevel.MEMORY_AND_DISK)
        val vcC = vcRawP.persist(StorageLevel.MEMORY_AND_DISK)
        val teC = testRawP.persist(StorageLevel.MEMORY_AND_DISK)

        try {
          val nValBlend = vbC.count()
          val nValCal = vcC.count()
          val (globalW, regimeW) = fitNnlsWeights(vbC, targetCol, cfg.effectiveMinRegimeCount)
          println(f"  Global NNLS (valBlend n=$nValBlend, valCal n=$nValCal): LR=${globalW.wLr}%.4f RF=${globalW.wRf}%.4f GBT=${globalW.wGbt}%.4f")

          val vbEns = applyEnsembleWeights(vbC, globalW, regimeW).persist(StorageLevel.MEMORY_AND_DISK)
          val vcEns = applyEnsembleWeights(vcC, globalW, regimeW).persist(StorageLevel.MEMORY_AND_DISK)
          val teEns = applyEnsembleWeights(teC, globalW, regimeW)

          try {
            // Strict split conformal: scales fitted on valBlend, quantiles fitted on independent valCal!
            val conformalCal = fitConformalSplit(vbEns, vcEns, targetCol, "prediction", cfg.effectiveMinRegimeCount)
            val testFull = applyConformal(teEns, conformalCal, "prediction").persist(StorageLevel.MEMORY_AND_DISK)

            try {
              val persistName = resolvePersistCol(testFull)
              val mPersist = Evaluator.computePointMetrics(testFull, targetCol, persistName)
              val mLr = Evaluator.computePointMetrics(testFull, targetCol, "pred_lr")
              val mRf = Evaluator.computePointMetrics(testFull, targetCol, "pred_rf")
              val mGbt = Evaluator.computePointMetrics(testFull, targetCol, "pred_gbt")
              val mEq = Evaluator.computePointMetrics(testFull, targetCol, "pred_equal")
              val mGlobal = Evaluator.computePointMetrics(testFull, targetCol, "pred_global_nnls")
              val mRegime = Evaluator.computePointMetrics(testFull, targetCol, "prediction")

              summaryMetrics(h) = Map(
                "Persistence_current_t" -> mPersist,
                "LR" -> mLr,
                "RF" -> mRf,
                "GBT" -> mGbt,
                "Equal_Ensemble" -> mEq,
                "Global_NNLS" -> mGlobal,
                "Regime_NNLS" -> mRegime
              )

              val modelRows = Seq(
                ("LR", mLr, lrT),
                ("RF", mRf, rfT),
                ("GBT", mGbt, gbtT),
                ("Equal_Ensemble", mEq, 0.0),
                ("Global_NNLS", mGlobal, 0.0),
                ("Regime_NNLS", mRegime, 0.0)
              )
              println(f"    ${"Persistence_t (lag_0)"}%-22s RMSE=${mPersist.rmse}%.4f MAE=${mPersist.mae}%.4f WAPE=${mPersist.wape}%.2f%%")
              modelRows.foreach { case (name, m, t) =>
                val skill = Evaluator.skillVsPersist(m.rmse, mPersist.rmse)
                println(f"    $name%-22s RMSE=${m.rmse}%.4f MAE=${m.mae}%.4f R2=${m.r2}%.4f WAPE=${m.wape}%.2f%% Skill=${skill}%.4f (${t}%.1fs)")
                mainRows += Seq(
                  h, h * 0.5, cfg.seed, name, cfg.modelConfigTag,
                  m.rmse, m.mae, m.r2, m.mape, m.wape, skill,
                  m.n, rawTrainCount, nValBlend, nValCal, t
                )
              }

              usedCols.zip(rfImp).sortBy(-_._2).zipWithIndex.foreach { case ((feat, imp), idx) =>
                impRows += Seq(h, "RF", feat, imp, idx + 1)
              }
              usedCols.zip(gbtImp).sortBy(-_._2).zipWithIndex.foreach { case ((feat, imp), idx) =>
                impRows += Seq(h, "GBT", feat, imp, idx + 1)
              }

              val yRange = Evaluator.computeYRange(testFull, targetCol)
              val r90Reg = Evaluator.computeIntervalMetrics(testFull, targetCol, "lower_90", "upper_90", 0.10, yRange)
              val r95Reg = Evaluator.computeIntervalMetrics(testFull, targetCol, "lower_95", "upper_95", 0.05, yRange)
              val g90Raw = Evaluator.computeIntervalMetrics(testFull, targetCol, "g_lower_90", "g_upper_90", 0.10, yRange)
              val g95Raw = Evaluator.computeIntervalMetrics(testFull, targetCol, "g_lower_95", "g_upper_95", 0.05, yRange)

              println(f"    Conformal 90%% (regime, valCal): PICP=${r90Reg.picp * 100}%.2f%% PINAW=${r90Reg.pinaw}%.4f Winkler=${r90Reg.winkler}%.4f")
              println(f"    Conformal 95%% (regime, valCal): PICP=${r95Reg.picp * 100}%.2f%% PINAW=${r95Reg.pinaw}%.4f Winkler=${r95Reg.winkler}%.4f")

              confRows += Seq(h, "regime_normalized", "ALL", 0.90, r90Reg.picp, r90Reg.pinaw, r90Reg.winkler, r90Reg.avgWidth, yRange, r90Reg.n)
              confRows += Seq(h, "regime_normalized", "ALL", 0.95, r95Reg.picp, r95Reg.pinaw, r95Reg.winkler, r95Reg.avgWidth, yRange, r95Reg.n)
              confRows += Seq(h, "global_unnormalized", "ALL", 0.90, g90Raw.picp, g90Raw.pinaw, g90Raw.winkler, g90Raw.avgWidth, yRange, g90Raw.n)
              confRows += Seq(h, "global_unnormalized", "ALL", 0.95, g95Raw.picp, g95Raw.pinaw, g95Raw.winkler, g95Raw.avgWidth, yRange, g95Raw.n)

              val regimesOnTest = testFull.select("regime_id").distinct().collect().map(_.getString(0)).sorted
              regimesOnTest.foreach { rid =>
                val sub = testFull.filter(col("regime_id") === lit(rid))
                val c90 = Evaluator.computeIntervalMetrics(sub, targetCol, "lower_90", "upper_90", 0.10, yRange)
                val c95 = Evaluator.computeIntervalMetrics(sub, targetCol, "lower_95", "upper_95", 0.05, yRange)
                confRows += Seq(h, "regime_normalized", rid, 0.90, c90.picp, c90.pinaw, c90.winkler, c90.avgWidth, yRange, c90.n)
                confRows += Seq(h, "regime_normalized", rid, 0.95, c95.picp, c95.pinaw, c95.winkler, c95.avgWidth, yRange, c95.n)
              }

              errRows ++= Evaluator.computeErrorDecomposition(testFull, targetCol, "prediction", h, "Regime_NNLS")

              // Complete household-timestamp panel residuals (for panel DM + ACI + WAPE/Skill)
              val resPath = s"${cfg.resultsDir}/residuals_h$h.csv"
              val (resWritten, hhCount) = writePanelResidualsCsv(testFull, targetCol, resPath, cfg.effectivePanelHouseholds)
              println(s"    Wrote $resWritten complete panel rows ($hhCount HHs) to $resPath")

              // Full 299-HH RMSE table (for exact household win rate + Wilcoxon signed-rank test)
              val hhRmsePath = s"${cfg.resultsDir}/household_rmse_h$h.csv"
              val hhRows = writeHouseholdRmseCsv(testFull, targetCol, hhRmsePath)
              println(s"    Wrote $hhRows household RMSE rows to $hhRmsePath")

              // Optional streaming MongoDB write (h=1 overwrite, others append)
              onHorizonPreds.foreach(fn => fn(h, testFull))

              val clusterJson = regimeModel.clusterSummaries
                .map(cs =>
                  s"""{"cluster":${cs.clusterId},"mean_kwh":${Evaluator.jsonDouble(cs.meanKwh)},"std_kwh":${Evaluator.jsonDouble(cs.stdKwh)},"peak_ratio":${Evaluator.jsonDouble(cs.peakRatio)},"n_households":${cs.nHouseholds}}"""
                )
                .mkString(",")

              val regJson = regimeW.keys.toSeq.sorted
                .map { rid =>
                  val w = regimeW(rid)
                  val cp = conformalCal.perRegime.getOrElse(rid, conformalCal.globalParams.copy(n = 0L, fallbackUsed = true))
                  s""""${Evaluator.jsonEscape(rid)}":{"n_val_blend":${w.n},"n_val_cal":${cp.n},"fallback":${w.fallbackUsed || cp.fallbackUsed},"w_lr":${Evaluator.jsonDouble(w.wLr)},"w_rf":${Evaluator.jsonDouble(w.wRf)},"w_gbt":${Evaluator.jsonDouble(w.wGbt)},"sigma":${Evaluator.jsonDouble(cp.sigma)},"q90":${Evaluator.jsonDouble(cp.q90)},"q95":${Evaluator.jsonDouble(cp.q95)}}"""
                }
                .mkString(",")

              val gp = conformalCal.globalParams
              jsonHorizonBlocks +=
                s""""$h":{"n_val_blend":$nValBlend,"n_val_cal":$nValCal,"min_regime_count":${cfg.effectiveMinRegimeCount},"global_weights":{"w_lr":${Evaluator.jsonDouble(globalW.wLr)},"w_rf":${Evaluator.jsonDouble(globalW.wRf)},"w_gbt":${Evaluator.jsonDouble(globalW.wGbt)}},"global_conformal":{"sigma_source":"valBlend","quantile_source":"valCal","sigma":${Evaluator.jsonDouble(gp.sigma)},"q90":${Evaluator.jsonDouble(gp.q90)},"q95":${Evaluator.jsonDouble(gp.q95)},"raw_q90":${Evaluator.jsonDouble(conformalCal.rawQ90Global)},"raw_q95":${Evaluator.jsonDouble(conformalCal.rawQ95Global)}},"kmeans_clusters":[$clusterJson],"regimes":{$regJson}}"""

              println(f"  Horizon h=$h complete in ${(System.nanoTime() - th0) / 1e9}%.1f s")
            } finally {
              testFull.unpersist()
            }
          } finally {
            vbEns.unpersist()
            vcEns.unpersist()
          }
        } finally {
          vbC.unpersist()
          vcC.unpersist()
          teC.unpersist()
        }
      }
    } finally {
      trainBase.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/main_multi_horizon.csv",
      Seq("horizon", "hours_ahead", "seed", "model", "model_config", "rmse", "mae", "r2", "mape", "wape", "skill_vs_persist", "n_test", "n_train", "n_val_blend", "n_val_cal", "train_s"),
      mainRows.toSeq
    )
    Evaluator.writeCsv(
      s"${cfg.resultsDir}/feature_importances.csv",
      Seq("horizon", "model", "feature", "importance", "rank"),
      impRows.toSeq
    )
    Evaluator.writeCsv(
      s"${cfg.resultsDir}/conformal_coverage.csv",
      Seq("horizon", "method", "regime_id", "confidence", "picp", "pinaw", "winkler", "avg_width", "y_range", "n_test"),
      confRows.toSeq
    )
    Evaluator.writeCsv(
      s"${cfg.resultsDir}/error_decomposition.csv",
      Seq("horizon", "model", "dimension", "bucket", "rmse", "mae", "r2", "n"),
      errRows.toSeq
    )
    Evaluator.writeText(
      s"${cfg.resultsDir}/regime_weights.json",
      s"""{"version":"v4.1","split_scheme":"70/5/5/20","seed":${cfg.seed},"dry_run":${cfg.dryRun},"model_config":"${Evaluator.jsonEscape(cfg.modelConfigTag)}","horizons":{${jsonHorizonBlocks.mkString(",")}}}"""
    )

    summaryMetrics.toMap
  }

  // =========================================================================
  // 4b. Fair Same-Split Baselines (h in {1, 2, 12, 48})
  // =========================================================================

  def runBaselines(
      split: ChronoSplit,
      cfg: ExperimentConfig,
      mainSummary: Map[Int, Map[String, PointMetrics]] = Map.empty
  ): Unit = {
    println()
    println("=" * 84)
    println("  FAIR SAME-SPLIT BASELINES v4.1 (target-time calendar + issue-time weather)")
    println("=" * 84)

    val rows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val trainSub = stratifiedSubsample(split.train, cfg.effectiveTrainRows, cfg.seed)
      .persist(StorageLevel.MEMORY_AND_DISK)

    try {
      cfg.horizons.foreach { h =>
        val targetCol = s"target_h$h"
        val testH = filterHorizonTarget(split.test, h, None).persist(StorageLevel.MEMORY_AND_DISK)
        val trainH = filterHorizonTarget(trainSub, h, Some(split.ts70Epoch))
        val aliCols = (FeatureEngineering.calendarColsForHorizon(h) ++ FeatureEngineering.weatherCols)
          .distinct
          .filter(split.train.columns.contains)
          .toArray
        val aliTag = s"target_cal_h$h+issue_weather_t"

        val aliTrain = assembleFeatures(trainH, aliCols, "ali_features").persist(StorageLevel.MEMORY_AND_DISK)
        val aliTest = assembleFeatures(testH, aliCols, "ali_features")

        try {
          val persistColName = resolvePersistCol(testH)
          val mPersistT = Evaluator.computePointMetrics(testH, targetCol, persistColName)
          val pRmse = mPersistT.rmse

          val naiveCols = Seq(
            ("Persistence_current_t", persistColName, "lag_0"),
            ("Persistence_lag1", "lag_1", "lag_1"),
            ("Seasonal_lag48", "lag_48", "lag_48"),
            ("Weekly_lag288", "lag_288", "lag_288"),
            ("Weekly_lag336", "lag_336", "lag_336"),
            ("Causal_MA24h", "rolling_avg_48", "rolling_avg_48[-47,0]")
          )

          naiveCols.foreach { case (name, cName, fSet) =>
            if (testH.columns.contains(cName)) {
              val m = Evaluator.computePointMetrics(testH, targetCol, cName)
              val skill = Evaluator.skillVsPersist(m.rmse, pRmse)
              rows += Seq(h, name, fSet, m.rmse, m.mae, m.r2, m.mape, m.wape, skill, m.n, 0.0)
              println(f"  h=$h%-2d $name%-24s RMSE=${m.rmse}%.4f WAPE=${m.wape}%.2f%% Skill=${skill}%.4f")
            }
          }

          val tLr0 = System.nanoTime()
          val aliLr = new LinearRegression()
            .setLabelCol(targetCol)
            .setFeaturesCol("ali_features")
            .setMaxIter(100)
            .setRegParam(0.01)
            .fit(aliTrain)
          val aliLrTime = (System.nanoTime() - tLr0) / 1e9
          val mAliLr = Evaluator.computePointMetrics(aliLr.transform(aliTest), targetCol, "prediction")
          rows += Seq(h, "Ali2024_LR", aliTag, mAliLr.rmse, mAliLr.mae, mAliLr.r2, mAliLr.mape, mAliLr.wape, Evaluator.skillVsPersist(mAliLr.rmse, pRmse), mAliLr.n, aliLrTime)
          println(f"  h=$h%-2d ${"Ali2024_LR"}%-24s RMSE=${mAliLr.rmse}%.4f WAPE=${mAliLr.wape}%.2f%% (${aliLrTime}%.1fs)")

          val tDt0 = System.nanoTime()
          val aliDt = new DecisionTreeRegressor()
            .setLabelCol(targetCol)
            .setFeaturesCol("ali_features")
            .setMaxDepth(if (cfg.dryRun) 6 else 10)
            .setSeed(cfg.seed)
            .fit(aliTrain)
          val aliDtTime = (System.nanoTime() - tDt0) / 1e9
          val mAliDt = Evaluator.computePointMetrics(aliDt.transform(aliTest), targetCol, "prediction")
          rows += Seq(h, "Ali2024_DT", aliTag, mAliDt.rmse, mAliDt.mae, mAliDt.r2, mAliDt.mape, mAliDt.wape, Evaluator.skillVsPersist(mAliDt.rmse, pRmse), mAliDt.n, aliDtTime)
          println(f"  h=$h%-2d ${"Ali2024_DT"}%-24s RMSE=${mAliDt.rmse}%.4f WAPE=${mAliDt.wape}%.2f%% (${aliDtTime}%.1fs)")

          val tPoly0 = System.nanoTime()
          val polyExp = new PolynomialExpansion()
            .setInputCol("ali_features")
            .setOutputCol("ali_poly_features")
            .setDegree(2)
          val polyTrain = polyExp.transform(aliTrain)
          val polyTest = polyExp.transform(aliTest)
          val aliPoly = new LinearRegression()
            .setLabelCol(targetCol)
            .setFeaturesCol("ali_poly_features")
            .setMaxIter(100)
            .setRegParam(0.05)
            .fit(polyTrain)
          val aliPolyTime = (System.nanoTime() - tPoly0) / 1e9
          val mAliPoly = Evaluator.computePointMetrics(aliPoly.transform(polyTest), targetCol, "prediction")
          rows += Seq(h, "Ali2024_Poly2", s"$aliTag+poly2", mAliPoly.rmse, mAliPoly.mae, mAliPoly.r2, mAliPoly.mape, mAliPoly.wape, Evaluator.skillVsPersist(mAliPoly.rmse, pRmse), mAliPoly.n, aliPolyTime)
          println(f"  h=$h%-2d ${"Ali2024_Poly2"}%-24s RMSE=${mAliPoly.rmse}%.4f WAPE=${mAliPoly.wape}%.2f%% (${aliPolyTime}%.1fs)")

          mainSummary.get(h).foreach { map =>
            Seq(
              ("Syed2020_RF", "RF", cfg.modelConfigTag),
              ("Syed2020_GBT", "GBT", cfg.modelConfigTag),
              ("Equal_Ensemble", "Equal_Ensemble", "full_v4.1"),
              ("Global_NNLS", "Global_NNLS", "full_v4.1"),
              ("Regime_NNLS", "Regime_NNLS", "full_v4.1")
            ).foreach { case (outName, key, tag) =>
              map.get(key).foreach { m =>
                rows += Seq(h, outName, tag, m.rmse, m.mae, m.r2, m.mape, m.wape, Evaluator.skillVsPersist(m.rmse, pRmse), m.n, 0.0)
              }
            }
          }
        } finally {
          aliTrain.unpersist()
          testH.unpersist()
        }
      }
    } finally {
      trainSub.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/baselines.csv",
      Seq("horizon", "model", "feature_set", "rmse", "mae", "r2", "mape", "wape", "skill_vs_persist", "n_test", "train_s"),
      rows.toSeq
    )
  }

  // =========================================================================
  // 4c. Incremental Ablation Ladder (h=1 and h=48, strict 4-way split)
  // =========================================================================

  def runAblationLadder(
      split: ChronoSplit,
      regimeModel: HouseholdRegimeModel,
      featureGroups: FeatureGroups,
      cfg: ExperimentConfig,
      horizons: Seq[Int] = Seq(1, 48)
  ): Unit = {
    println()
    println("=" * 84)
    println(s"  INCREMENTAL ABLATION LADDER v4.1 (h=${horizons.mkString(",")}, ${cfg.fastModelConfigTag})")
    println("=" * 84)

    val rows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val trainSub = stratifiedSubsample(split.train, cfg.effectiveAblationRows, cfg.seed)
      .persist(StorageLevel.MEMORY_AND_DISK)

    val anomCol = resolveAnomalyCol(split.train, featureGroups.anomalyCol)
    println(s"  Ablation step 6 anomaly column: ${if (anomCol.isEmpty) "NONE" else anomCol}")

    try {
      horizons.foreach { h =>
        val targetCol = s"target_h$h"
        val fgH = featureGroups.forHorizon(h)
        val peakColOpt = resolvePeakCol(split.train, h)

        val ladder: Seq[(String, Array[String])] = Seq(
          ("1_lags", fgH.lagCols),
          ("2_plus_causal_rolling", fgH.lagCols ++ fgH.rollingCols),
          ("3_plus_calendar_holidays", fgH.lagCols ++ fgH.rollingCols ++ fgH.calendarCols),
          ("4_plus_weather", fgH.lagCols ++ fgH.rollingCols ++ fgH.calendarCols ++ fgH.weatherCols),
          ("5_plus_acorn_tou", fgH.lagCols ++ fgH.rollingCols ++ fgH.calendarCols ++ fgH.weatherCols ++ fgH.demoCols),
          (
            "6_plus_anomaly_regime",
            (fgH.lagCols ++ fgH.rollingCols ++ fgH.calendarCols ++ fgH.weatherCols ++ fgH.demoCols) ++
              (if (anomCol.nonEmpty) Array(anomCol) else Array.empty[String])
          )
        )

        val trainH = attachRegimes(filterHorizonTarget(trainSub, h, Some(split.ts70Epoch)), regimeModel, peakColOpt = peakColOpt)
          .persist(StorageLevel.MEMORY_AND_DISK)
        val vbH = attachRegimes(filterHorizonTarget(split.valBlend, h, Some(split.ts75Epoch)), regimeModel, peakColOpt = peakColOpt)
          .persist(StorageLevel.MEMORY_AND_DISK)
        val vcH = attachRegimes(filterHorizonTarget(split.valCal, h, Some(split.ts80Epoch)), regimeModel, peakColOpt = peakColOpt)
          .persist(StorageLevel.MEMORY_AND_DISK)
        val testH = attachRegimes(filterHorizonTarget(split.test, h, None), regimeModel, peakColOpt = peakColOpt)
          .persist(StorageLevel.MEMORY_AND_DISK)

        try {
          val pRmse = Evaluator.computePointMetrics(testH, targetCol, resolvePersistCol(testH)).rmse
          var lastVb: Option[DataFrame] = None
          var lastVc: Option[DataFrame] = None
          var lastTe: Option[DataFrame] = None
          var lastGW: Option[SimplexWeights] = None
          var lastRW: Option[Map[String, SimplexWeights]] = None

          ladder.zipWithIndex.foreach { case ((stepName, cols), idx) =>
            val active = cols.filter(trainH.columns.contains).distinct
            val (vbRawP, vcRawP, teRawP, _, _, _, lrT, rfT, gbtT) =
              fitAndPredictBaseModels3(
                trainH, vbH, vcH, testH, active, targetCol,
                cfg.fastRfTrees, cfg.fastRfDepth, cfg.fastGbtIter, cfg.fastGbtDepth,
                cfg.seed, s"Ablation h=$h $stepName"
              )

            val vbC = vbRawP.persist(StorageLevel.MEMORY_AND_DISK)
            val vcC = vcRawP.persist(StorageLevel.MEMORY_AND_DISK)
            val teC = teRawP.persist(StorageLevel.MEMORY_AND_DISK)
            try {
              val (gW, rW) = fitNnlsWeights(vbC, targetCol, cfg.effectiveMinRegimeCount)
              val tEns = applyEnsembleWeights(teC, gW, rW)
              val mGlobal = Evaluator.computePointMetrics(tEns, targetCol, "pred_global_nnls")
              val mRf = Evaluator.computePointMetrics(tEns, targetCol, "pred_rf")
              val mGbt = Evaluator.computePointMetrics(tEns, targetCol, "pred_gbt")
              val totalT = lrT + rfT + gbtT

              rows += Seq(h, idx + 1, stepName, active.length, mGlobal.rmse, mGlobal.mae, mGlobal.r2, mGlobal.mape, mGlobal.wape, Evaluator.skillVsPersist(mGlobal.rmse, pRmse), mRf.rmse, mGbt.rmse, Double.NaN, Double.NaN, mGlobal.n, totalT)
              println(f"  h=$h%-2d $stepName%-26s feats=${active.length}%2d GlobalNNLS=${mGlobal.rmse}%.4f WAPE=${mGlobal.wape}%.2f%% (${totalT}%.1fs)")

              if (idx == ladder.length - 1) {
                lastVb = Some(vbC.persist(StorageLevel.MEMORY_AND_DISK))
                lastVc = Some(vcC.persist(StorageLevel.MEMORY_AND_DISK))
                lastTe = Some(teC.persist(StorageLevel.MEMORY_AND_DISK))
                lastGW = Some(gW)
                lastRW = Some(rW)
              }
            } finally {
              vbC.unpersist()
              vcC.unpersist()
              teC.unpersist()
            }
          }

          for {
            vbBase <- lastVb
            vcBase <- lastVc
            teBase <- lastTe
            gW <- lastGW
            rW <- lastRW
          } {
            try {
              val vbReg = applyEnsembleWeights(vbBase, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
              val vcReg = applyEnsembleWeights(vcBase, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
              val teReg = applyEnsembleWeights(teBase, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
              try {
                val mReg = Evaluator.computePointMetrics(teReg, targetCol, "prediction")
                val mRf = Evaluator.computePointMetrics(teReg, targetCol, "pred_rf")
                val mGbt = Evaluator.computePointMetrics(teReg, targetCol, "pred_gbt")
                val skill = Evaluator.skillVsPersist(mReg.rmse, pRmse)
                rows += Seq(h, 7, "7_plus_regime_nnls", -1, mReg.rmse, mReg.mae, mReg.r2, mReg.mape, mReg.wape, skill, mRf.rmse, mGbt.rmse, Double.NaN, Double.NaN, mReg.n, 0.0)
                println(f"  h=$h%-2d ${"7_plus_regime_nnls"}%-26s          RegimeNNLS=${mReg.rmse}%.4f WAPE=${mReg.wape}%.2f%%")

                val cal = fitConformalSplit(vbReg, vcReg, targetCol, "prediction", cfg.effectiveMinRegimeCount)
                val tConf = applyConformal(teReg, cal, "prediction")
                val yRange = Evaluator.computeYRange(tConf, targetCol)
                val im90 = Evaluator.computeIntervalMetrics(tConf, targetCol, "lower_90", "upper_90", 0.10, yRange)
                val im95 = Evaluator.computeIntervalMetrics(tConf, targetCol, "lower_95", "upper_95", 0.05, yRange)
                rows += Seq(h, 8, "8_plus_conformal", -1, mReg.rmse, mReg.mae, mReg.r2, mReg.mape, mReg.wape, skill, mRf.rmse, mGbt.rmse, im90.picp, im95.picp, mReg.n, 0.0)
                println(f"  h=$h%-2d ${"8_plus_conformal"}%-26s          PICP90=${im90.picp * 100}%.2f%% PICP95=${im95.picp * 100}%.2f%%")
              } finally {
                vbReg.unpersist()
                vcReg.unpersist()
                teReg.unpersist()
              }
            } finally {
              vbBase.unpersist()
              vcBase.unpersist()
              teBase.unpersist()
            }
          }
        } finally {
          trainH.unpersist()
          vbH.unpersist()
          vcH.unpersist()
          testH.unpersist()
        }
      }
    } finally {
      trainSub.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/ablation_ladder.csv",
      Seq("horizon", "step_idx", "step_name", "n_features", "rmse", "mae", "r2", "mape", "wape", "skill_vs_persist", "rf_rmse", "gbt_rmse", "picp_90", "picp_95", "n_test", "train_s"),
      rows.toSeq
    )
  }

  // =========================================================================
  // 4d. Anomaly Coupling Experiment (raw vs winsorized train vs anomaly-gated regime)
  // =========================================================================

  def runAnomalyCoupling(
      split: ChronoSplit,
      regimeModel: HouseholdRegimeModel,
      featureGroups: FeatureGroups,
      cfg: ExperimentConfig,
      horizons: Seq[Int] = Seq(1, 48)
  ): Unit = {
    println()
    println("=" * 84)
    println(s"  ANOMALY COUPLING EXPERIMENT v4.1 (h=${horizons.mkString(",")})")
    println("=" * 84)

    val rows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val anomCol = resolveAnomalyCol(split.train, featureGroups.anomalyCol)
    println(s"  Anomaly coupling gating column: ${if (anomCol.isEmpty) "NONE" else anomCol}")

    val trainSub = stratifiedSubsample(split.train, cfg.effectiveAblationRows, cfg.seed)
      .persist(StorageLevel.MEMORY_AND_DISK)

    val hhFences = trainSub
      .groupBy("LCLid")
      .agg(
        percentile_approx(col("energy_kwh"), lit(0.25), lit(1000)).alias("_wq1"),
        percentile_approx(col("energy_kwh"), lit(0.75), lit(1000)).alias("_wq3")
      )
      .withColumn("_wiqr", col("_wq3") - col("_wq1"))
      .withColumn("_wlo", greatest(lit(0.0), col("_wq1") - lit(1.5) * col("_wiqr")))
      .withColumn("_whi", col("_wq3") + lit(1.5) * col("_wiqr"))
      .select("LCLid", "_wlo", "_whi")
      .persist(StorageLevel.MEMORY_AND_DISK)

    try {
      horizons.foreach { h =>
        val targetCol = s"target_h$h"
        val hCols = featureGroups.forHorizon(h).allBaseCols.filter(split.train.columns.contains)
        val peakColOpt = resolvePeakCol(split.train, h)

        val trainH = attachRegimes(filterHorizonTarget(trainSub, h, Some(split.ts70Epoch)), regimeModel, peakColOpt = peakColOpt)
        val vbH = attachRegimes(filterHorizonTarget(split.valBlend, h, Some(split.ts75Epoch)), regimeModel, peakColOpt = peakColOpt)
        val vcH = attachRegimes(filterHorizonTarget(split.valCal, h, Some(split.ts80Epoch)), regimeModel, peakColOpt = peakColOpt)
        val testH = attachRegimes(filterHorizonTarget(split.test, h, None), regimeModel, peakColOpt = peakColOpt)

        def recordSlices(strategy: String, dfPred: DataFrame, trainS: Double): Unit = {
          val mAll = Evaluator.computePointMetrics(dfPred, targetCol, "prediction")
          rows += Seq(h, strategy, "all", mAll.rmse, mAll.mae, mAll.r2, mAll.mape, mAll.wape, mAll.n, trainS)
          if (anomCol.nonEmpty && dfPred.columns.contains(anomCol)) {
            val mNorm = Evaluator.computePointMetrics(dfPred.filter(col(anomCol) < 0.5), targetCol, "prediction")
            val mAnom = Evaluator.computePointMetrics(dfPred.filter(col(anomCol) >= 0.5), targetCol, "prediction")
            rows += Seq(h, strategy, "normal", mNorm.rmse, mNorm.mae, mNorm.r2, mNorm.mape, mNorm.wape, mNorm.n, trainS)
            rows += Seq(h, strategy, "anomaly", mAnom.rmse, mAnom.mae, mAnom.r2, mAnom.mape, mAnom.wape, mAnom.n, trainS)
            println(f"  h=$h%-2d $strategy%-22s ALL=${mAll.rmse}%.4f NORM=${mNorm.rmse}%.4f ANOM=${mAnom.rmse}%.4f (${trainS}%.1fs)")
          } else {
            println(f"  h=$h%-2d $strategy%-22s ALL=${mAll.rmse}%.4f (${trainS}%.1fs)")
          }
        }

        val (vbRawP, _, teRawP, _, _, _, lrT, rfT, gbtT) =
          fitAndPredictBaseModels3(
            trainH, vbH, vcH, testH, hCols, targetCol,
            cfg.fastRfTrees, cfg.fastRfDepth, cfg.fastGbtIter, cfg.fastGbtDepth,
            cfg.seed, s"Anomaly raw h=$h"
          )
        val vbRawC = vbRawP.persist(StorageLevel.MEMORY_AND_DISK)
        val teRawC = teRawP.persist(StorageLevel.MEMORY_AND_DISK)
        try {
          val (gW, rW) = fitNnlsWeights(vbRawC, targetCol, cfg.effectiveMinRegimeCount)
          recordSlices("raw_train", applyEnsembleWeights(teRawC, gW, rW), lrT + rfT + gbtT)

          val vbGated =
            if (anomCol.nonEmpty && vbRawC.columns.contains(anomCol))
              vbRawC.withColumn("regime_id", concat(col("regime_id"), lit("_a"), when(col(anomCol) >= 0.5, 1).otherwise(0)))
            else vbRawC
          val teGated =
            if (anomCol.nonEmpty && teRawC.columns.contains(anomCol))
              teRawC.withColumn("regime_id", concat(col("regime_id"), lit("_a"), when(col(anomCol) >= 0.5, 1).otherwise(0)))
            else teRawC
          val (gWg, rWg) = fitNnlsWeights(vbGated, targetCol, cfg.effectiveMinRegimeCount)
          recordSlices("anomaly_gated_regime", applyEnsembleWeights(teGated, gWg, rWg), 0.0)
        } finally {
          vbRawC.unpersist()
          teRawC.unpersist()
        }

        val winLabel = "_target_win"
        val trainWin = trainH
          .join(broadcast(hhFences), Seq("LCLid"), "left")
          .withColumn(
            winLabel,
            when(col("_wlo").isNotNull && col("_whi").isNotNull, least(col("_whi"), greatest(col("_wlo"), col(targetCol))))
              .otherwise(col(targetCol))
          )
          .drop("_wlo", "_whi")

        val (vbWinP, _, teWinP, _, _, _, lrTw, rfTw, gbtTw) =
          fitAndPredictBaseModels3(
            trainWin, vbH, vcH, testH, hCols, winLabel,
            cfg.fastRfTrees, cfg.fastRfDepth, cfg.fastGbtIter, cfg.fastGbtDepth,
            cfg.seed, s"Anomaly winsor h=$h"
          )
        val vbWinC = vbWinP.persist(StorageLevel.MEMORY_AND_DISK)
        val teWinC = teWinP.persist(StorageLevel.MEMORY_AND_DISK)
        try {
          val (gWw, rWw) = fitNnlsWeights(vbWinC, targetCol, cfg.effectiveMinRegimeCount)
          recordSlices("winsorized_train", applyEnsembleWeights(teWinC, gWw, rWw), lrTw + rfTw + gbtTw)
        } finally {
          vbWinC.unpersist()
          teWinC.unpersist()
        }
      }
    } finally {
      hhFences.unpersist()
      trainSub.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/anomaly_forecast_impact.csv",
      Seq("horizon", "strategy", "slice", "rmse", "mae", "r2", "mape", "wape", "n_test", "train_s"),
      rows.toSeq
    )
  }

  // =========================================================================
  // 4e. Cross-ACORN Generalization (Affluent+Comfortable -> Unseen Adversity + NRMSE)
  // =========================================================================

  def runCrossAcorn(
      split: ChronoSplit,
      featureGroups: FeatureGroups,
      cfg: ExperimentConfig,
      horizons: Seq[Int] = Seq(1, 48)
  ): Unit = {
    println()
    println("=" * 84)
    println("  CROSS-ACORN GENERALIZATION v4.1 (Train: Affluent+Comfortable -> Test: Unseen Adversity)")
    println("=" * 84)

    val rows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()

    val seenTrainRaw = split.train.filter(col("acorn_idx").isin(0, 1))
    val seenValBlendRaw = split.valBlend.filter(col("acorn_idx").isin(0, 1))
    val seenValCalRaw = split.valCal.filter(col("acorn_idx").isin(0, 1))
    val seenTestRaw = split.test.filter(col("acorn_idx").isin(0, 1))
    val unseenAdvTestRaw = split.test.filter(col("acorn_idx") === 2)

    val seenTrainSub = stratifiedSubsample(seenTrainRaw, cfg.effectiveAblationRows, cfg.seed)
      .persist(StorageLevel.MEMORY_AND_DISK)

    val crossRegimeModel = fitHouseholdRegimes(seenTrainSub, cfg.kClusters, cfg.seed)

    try {
      horizons.foreach { h =>
        val targetCol = s"target_h$h"
        val hCols = featureGroups.forHorizon(h).allBaseCols.filter(split.train.columns.contains)
        val peakColOpt = resolvePeakCol(split.train, h)

        val trH = attachRegimes(filterHorizonTarget(seenTrainSub, h, Some(split.ts70Epoch)), crossRegimeModel, peakColOpt = peakColOpt)
        val vbH = attachRegimes(filterHorizonTarget(seenValBlendRaw, h, Some(split.ts75Epoch)), crossRegimeModel, peakColOpt = peakColOpt)
        val vcH = attachRegimes(filterHorizonTarget(seenValCalRaw, h, Some(split.ts80Epoch)), crossRegimeModel, peakColOpt = peakColOpt)
        val teSeenH = attachRegimes(filterHorizonTarget(seenTestRaw, h, None), crossRegimeModel, peakColOpt = peakColOpt)
        val teUnseenH = attachRegimes(filterHorizonTarget(unseenAdvTestRaw, h, None), crossRegimeModel, peakColOpt = peakColOpt)

        val taggedTest = teSeenH.withColumn("_is_unseen", lit(0))
          .unionByName(teUnseenH.withColumn("_is_unseen", lit(1)))

        val (vbPreds, vcPreds, combinedTestPreds, _, _, _, lrT, rfT, gbtT) =
          fitAndPredictBaseModels3(
            trH, vbH, vcH, taggedTest, hCols, targetCol,
            cfg.fastRfTrees, cfg.fastRfDepth, cfg.fastGbtIter, cfg.fastGbtDepth,
            cfg.seed, s"CrossACORN h=$h"
          )
        println(f"  h=$h%-2d Base fit complete (LR=${lrT}%.1fs RF=${rfT}%.1fs GBT=${gbtT}%.1fs)")

        val cVb = vbPreds.persist(StorageLevel.MEMORY_AND_DISK)
        val cVc = vcPreds.persist(StorageLevel.MEMORY_AND_DISK)
        val cTe = combinedTestPreds.persist(StorageLevel.MEMORY_AND_DISK)
        try {
          val (gW, rW) = fitNnlsWeights(cVb, targetCol, cfg.effectiveMinRegimeCount)
          val vbEns = applyEnsembleWeights(cVb, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
          val vcEns = applyEnsembleWeights(cVc, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
          val teEns = applyEnsembleWeights(cTe, gW, rW).persist(StorageLevel.MEMORY_AND_DISK)
          try {
            val cal = fitConformalSplit(vbEns, vcEns, targetCol, "prediction", cfg.effectiveMinRegimeCount)
            val vcConf = applyConformal(vcEns, cal, "prediction")
            val teConf = applyConformal(teEns, cal, "prediction")

            val slices = Seq(
              ("seen_val_cal_aff_comf", vcConf),
              ("seen_test_aff_comf", teConf.filter(col("_is_unseen") === 0)),
              ("unseen_test_adversity", teConf.filter(col("_is_unseen") === 1))
            )

            slices.foreach { case (sliceName, sdf) =>
              val m = Evaluator.computePointMetrics(sdf, targetCol, "prediction")
              val (meanY, stdY) = Evaluator.computeTargetStats(sdf, targetCol)
              val nrmseMean = if (!meanY.isNaN && meanY > 1e-12) m.rmse / meanY else Double.NaN
              val nrmseStd = if (!stdY.isNaN && stdY > 1e-12) m.rmse / stdY else Double.NaN
              val yRange = Evaluator.computeYRange(sdf, targetCol)
              val c90 = Evaluator.computeIntervalMetrics(sdf, targetCol, "lower_90", "upper_90", 0.10, yRange)
              val c95 = Evaluator.computeIntervalMetrics(sdf, targetCol, "lower_95", "upper_95", 0.05, yRange)
              rows += Seq(h, sliceName, m.rmse, m.mae, m.r2, m.mape, m.wape, meanY, stdY, nrmseMean, nrmseStd, c90.picp, c90.pinaw, c95.picp, c95.pinaw, m.n)
              println(f"  h=$h%-2d $sliceName%-24s RMSE=${m.rmse}%.4f NRMSE(mean)=${nrmseMean}%.4f NRMSE(std)=${nrmseStd}%.4f PICP90=${c90.picp * 100}%.2f%% PICP95=${c95.picp * 100}%.2f%%")
            }
          } finally {
            vbEns.unpersist()
            vcEns.unpersist()
            teEns.unpersist()
          }
        } finally {
          cVb.unpersist()
          cVc.unpersist()
          cTe.unpersist()
        }
      }
    } finally {
      crossRegimeModel.householdClusterDF.unpersist()
      seenTrainSub.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/cross_acorn.csv",
      Seq("horizon", "eval_split", "rmse", "mae", "r2", "mape", "wape", "mean_y", "std_y", "nrmse_mean", "nrmse_std", "picp_90", "pinaw_90", "picp_95", "pinaw_95", "n"),
      rows.toSeq
    )
  }

  // =========================================================================
  // 4f. Multi-Seed Stability (h=1 and h=48, seeds 42, 123, 2025; reuses seed 42)
  // =========================================================================

  def runMultiSeed(
      split: ChronoSplit,
      regimeModel: HouseholdRegimeModel,
      featureGroups: FeatureGroups,
      cfg: ExperimentConfig,
      mainSummary: Map[Int, Map[String, PointMetrics]] = Map.empty,
      seeds: Seq[Long] = Seq(42L, 123L, 2025L),
      horizons: Seq[Int] = Seq(1, 48)
  ): Unit = {
    println()
    println("=" * 84)
    println(s"  MULTI-SEED STABILITY v4.1 (seeds=${seeds.mkString(",")}, h=${horizons.mkString(",")})")
    println("=" * 84)

    val rows = scala.collection.mutable.ArrayBuffer[Seq[Any]]()

    horizons.foreach { h =>
      val targetCol = s"target_h$h"
      val hCols = featureGroups.forHorizon(h).allBaseCols.filter(split.train.columns.contains)
      val peakColOpt = resolvePeakCol(split.train, h)

      val vbH = attachRegimes(filterHorizonTarget(split.valBlend, h, Some(split.ts75Epoch)), regimeModel, peakColOpt = peakColOpt)
        .persist(StorageLevel.MEMORY_AND_DISK)
      val vcH = attachRegimes(filterHorizonTarget(split.valCal, h, Some(split.ts80Epoch)), regimeModel, peakColOpt = peakColOpt)
        .persist(StorageLevel.MEMORY_AND_DISK)
      val testH = attachRegimes(filterHorizonTarget(split.test, h, None), regimeModel, peakColOpt = peakColOpt)
        .persist(StorageLevel.MEMORY_AND_DISK)

      try {
        val pRmse = Evaluator.computePointMetrics(testH, targetCol, resolvePersistCol(testH)).rmse

        seeds.foreach { s =>
          if (s == cfg.seed && mainSummary.contains(h)) {
            mainSummary(h).filterKeys(_ != "Persistence_current_t").foreach { case (mName, m) =>
              rows += Seq(h, s, mName, m.rmse, m.mae, m.r2, m.mape, m.wape, Evaluator.skillVsPersist(m.rmse, pRmse), m.n, "reused_main")
            }
            val mr = mainSummary(h)("Regime_NNLS")
            println(f"  h=$h%-2d seed=$s%-5d [reused main] Regime_NNLS RMSE=${mr.rmse}%.4f WAPE=${mr.wape}%.2f%%")
          } else {
            val trainSub = stratifiedSubsample(split.train, cfg.effectiveTrainRows, s)
            val trainH = attachRegimes(filterHorizonTarget(trainSub, h, Some(split.ts70Epoch)), regimeModel, peakColOpt = peakColOpt)

            val (vbRawP, _, teRawP, _, _, _, _, _, _) =
              fitAndPredictBaseModels3(
                trainH, vbH, vcH, testH, hCols, targetCol,
                cfg.mainRfTrees, cfg.mainRfDepth, cfg.mainGbtIter, cfg.mainGbtDepth,
                s, s"MultiSeed h=$h s=$s"
              )

            val vbC = vbRawP.persist(StorageLevel.MEMORY_AND_DISK)
            val teC = teRawP.persist(StorageLevel.MEMORY_AND_DISK)
            try {
              val (gW, rW) = fitNnlsWeights(vbC, targetCol, cfg.effectiveMinRegimeCount)
              val tEns = applyEnsembleWeights(teC, gW, rW)
              Seq(
                ("LR", "pred_lr"),
                ("RF", "pred_rf"),
                ("GBT", "pred_gbt"),
                ("Equal_Ensemble", "pred_equal"),
                ("Global_NNLS", "pred_global_nnls"),
                ("Regime_NNLS", "prediction")
              ).foreach { case (mName, pCol) =>
                val m = Evaluator.computePointMetrics(tEns, targetCol, pCol)
                rows += Seq(h, s, mName, m.rmse, m.mae, m.r2, m.mape, m.wape, Evaluator.skillVsPersist(m.rmse, pRmse), m.n, "fresh")
                if (mName == "Regime_NNLS") {
                  println(f"  h=$h%-2d seed=$s%-5d [fresh]       Regime_NNLS RMSE=${m.rmse}%.4f WAPE=${m.wape}%.2f%%")
                }
              }
            } finally {
              vbC.unpersist()
              teC.unpersist()
            }
          }
        }
      } finally {
        vbH.unpersist()
        vcH.unpersist()
        testH.unpersist()
      }
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/multiseed_stats.csv",
      Seq("horizon", "seed", "model", "rmse", "mae", "r2", "mape", "wape", "skill_vs_persist", "n_test", "source"),
      rows.toSeq
    )
  }

  // =========================================================================
  // 4g. Apples-to-Apples Spark 3-Block Parity Benchmark vs pandas/sklearn
  // =========================================================================

  /** Run exact RF(20, maxDepth=8, seed=42) + LR(reg=0.01) on 3-block DataFrame (`block_2, block_62, block_78`)
    * with 400K stratified train rows on h=1 (`target_h1`) to match sklearn_vs_spark.csv apples-to-apples.
    */
  def runSpark3bParity(
      df: DataFrame,
      cfg: ExperimentConfig,
      etlSeconds: Double = 0.0
  ): Unit = {
    println()
    println("=" * 84)
    println("  SPARK 3-BLOCK PARITY BENCHMARK (RF 20x8 + LR reg=0.01, h=1, apples-to-apples vs sklearn)")
    println("=" * 84)

    val targetCol = "target_h1"
    val split = chronologicalSplit(df)
    val totalRows = df.count()
    val cols = DefaultFeatureGroups.forHorizon(1).allBaseCols.filter(df.columns.contains)
    val trainSub = stratifiedSubsample(split.train, cfg.effectiveTrainRows, cfg.seed)
    val trainH = filterHorizonTarget(trainSub, 1, Some(split.ts70Epoch))
    val testH = filterHorizonTarget(split.test, 1, None)

    val trAss = assembleFeatures(trainH, cols).persist(StorageLevel.MEMORY_AND_DISK)
    val teAss = assembleFeatures(testH, cols).persist(StorageLevel.MEMORY_AND_DISK)
    val rowsOut = scala.collection.mutable.ArrayBuffer[Seq[Any]]()

    try {
      val trainRows = trAss.count()
      val testRows = teAss.count()

      // LR / Ridge equivalent
      val tLr0 = System.nanoTime()
      val lrM = new LinearRegression()
        .setLabelCol(targetCol)
        .setFeaturesCol("features")
        .setMaxIter(100)
        .setRegParam(0.01)
        .setElasticNetParam(0.0)
        .fit(trAss)
      val lrPred = lrM.transform(teAss)
      val mLr = Evaluator.computePointMetrics(lrPred, targetCol, "prediction")
      val lrTrainS = (System.nanoTime() - tLr0) / 1e9
      rowsOut += Seq("Spark_LR_reg0.01", totalRows, trainRows, testRows, etlSeconds, lrTrainS, etlSeconds + lrTrainS, mLr.rmse, mLr.mae, mLr.r2, mLr.mape, mLr.wape)
      println(f"  Spark_LR_reg0.01  train=$trainRows test=$testRows RMSE=${mLr.rmse}%.4f R2=${mLr.r2}%.4f WAPE=${mLr.wape}%.2f%% train=${lrTrainS}%.1fs total=${etlSeconds + lrTrainS}%.1fs")

      // RF(20, maxDepth=8, seed=42) exact parity with sklearn
      val tRf0 = System.nanoTime()
      val rfM = new RandomForestRegressor()
        .setLabelCol(targetCol)
        .setFeaturesCol("features")
        .setNumTrees(20)
        .setMaxDepth(8)
        .setSeed(cfg.seed)
        .fit(trAss)
      val rfPred = rfM.transform(teAss)
      val mRf = Evaluator.computePointMetrics(rfPred, targetCol, "prediction")
      val rfTrainS = (System.nanoTime() - tRf0) / 1e9
      rowsOut += Seq("Spark_RF_20x8", totalRows, trainRows, testRows, etlSeconds, rfTrainS, etlSeconds + rfTrainS, mRf.rmse, mRf.mae, mRf.r2, mRf.mape, mRf.wape)
      println(f"  Spark_RF_20x8     train=$trainRows test=$testRows RMSE=${mRf.rmse}%.4f R2=${mRf.r2}%.4f WAPE=${mRf.wape}%.2f%% train=${rfTrainS}%.1fs total=${etlSeconds + rfTrainS}%.1fs")
    } finally {
      trAss.unpersist()
      teAss.unpersist()
    }

    Evaluator.writeCsv(
      s"${cfg.resultsDir}/spark_3b_parity.csv",
      Seq("model", "rows", "train_rows", "test_rows", "etl_s", "train_s", "total_s", "rmse", "mae", "r2", "mape", "wape"),
      rowsOut.toSeq
    )
  }

  /** Legacy backward-compatible entry point. */
  def run(
      df: DataFrame,
      spark: SparkSession,
      useWeather: Boolean = false,
      runSensitivity: Boolean = false
  ): DataFrame = {
    val split = chronologicalSplit(df)
    val regimeModel = fitHouseholdRegimes(split.train)
    val targetCol = if (df.columns.contains("target_h1")) "target_h1" else "energy_kwh"
    val fg = DefaultFeatureGroups.forHorizon(1)
    val cols = fg.lagCols ++ fg.rollingCols ++ fg.calendarCols ++
      (if (useWeather) fg.weatherCols else Array.empty[String]) ++ fg.demoCols
    val tr = attachRegimes(split.train, regimeModel)
    val vb = attachRegimes(split.valBlend, regimeModel)
    val vc = attachRegimes(split.valCal, regimeModel)
    val te = attachRegimes(split.test, regimeModel)
    val (vbP, vcP, teP, _, _, _, _, _, _) =
      fitAndPredictBaseModels3(tr, vb, vc, te, cols, targetCol, 60, 10, 30, 5, 42L, "Legacy")
    val (gW, rW) = fitNnlsWeights(vbP, targetCol)
    val vbEns = applyEnsembleWeights(vbP, gW, rW)
    val vcEns = applyEnsembleWeights(vcP, gW, rW)
    val cal = fitConformalSplit(vbEns, vcEns, targetCol)
    val tEns = applyEnsembleWeights(teP, gW, rW)
    applyConformal(tEns, cal)
  }
}
