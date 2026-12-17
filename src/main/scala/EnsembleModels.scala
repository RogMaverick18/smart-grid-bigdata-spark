import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.regression._
import org.apache.spark.ml.evaluation.RegressionEvaluator
import org.apache.spark.sql._
import org.apache.spark.sql.functions._

object EnsembleModels {

  val featureCols = Array(
    "lag_1",
    "lag_2",
    "lag_48",
    "lag_336",
    "rolling_avg_48",
    "rolling_std_48",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month",
    "is_weekend",
    "half_hour"
  )

  // Weather feature columns — appended when weather data is available
  val weatherCols = Array(
    "temperature",
    "humidity",
    "wind_speed",
    "apparent_temperature"
  )

  /** Main entry point: trains all 3 models and returns ensemble predictions.
    * @param useWeather
    *   if true, include weather features (requires weather join upstream)
    * @param runSensitivity
    *   if true, run weight sensitivity and hyperparameter sensitivity after
    *   training
    */
  def run(
      df: DataFrame,
      spark: SparkSession,
      useWeather: Boolean = false,
      runSensitivity: Boolean = false
  ): DataFrame = {

    val sc = spark.sparkContext
    val activeCols = if (useWeather) featureCols ++ weatherCols else featureCols

    // Assemble feature vector
    sc.setJobDescription("Step 4a: Assembling feature vectors")
    val assembler = new VectorAssembler()
      .setInputCols(activeCols)
      .setOutputCol("features")
      .setHandleInvalid("skip")

    val assembled = assembler.transform(df)

    // Chronological train/test split
    sc.setJobDescription("Step 4b: Computing train/test split timestamp")
    val splitTimestamp = assembled
      .selectExpr("percentile_approx(timestamp, 0.8) as ts")
      .first()
      .getTimestamp(0)

    val trainDF = assembled.filter(col("timestamp") <= lit(splitTimestamp))
    val testDF = assembled.filter(col("timestamp") > lit(splitTimestamp))

    // Cache train/test splits
    sc.setJobDescription("Step 4c: Caching train/test splits")
    val finalTrainDF = trainDF.cache()
    val trainCount = finalTrainDF.count()
    println(s"  Training rows: $trainCount")
    val cachedTestDF = testDF.cache()
    val testCount = cachedTestDF.count()
    println(s"  Test rows: $testCount")

    // ===== Model 1: Linear Regression =====
    sc.setJobDescription("Step 4d: Training Linear Regression model")
    println("  Training Linear Regression...")
    val t0lr = System.nanoTime()

    val lr = new LinearRegression()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setMaxIter(100)
      .setRegParam(0.01)
      .setElasticNetParam(0.0)

    val lrModel = lr.fit(finalTrainDF)
    val lrTime = (System.nanoTime() - t0lr) / 1e9
    println(f"  Linear Regression complete. (${lrTime}%.1f s)")

    sc.setJobDescription("Step 4d: Generating LR predictions on test set")
    val lrPreds = lrModel
      .transform(cachedTestDF)
      .withColumnRenamed("prediction", "pred_lr")

    // ===== Model 2: Random Forest =====
    sc.setJobDescription(
      "Step 4e: Training Random Forest model (100 trees, depth 10)"
    )
    println("  Training Random Forest (100 trees)...")
    val t0rf = System.nanoTime()

    val rf = new RandomForestRegressor()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setNumTrees(100)
      .setMaxDepth(10)
      .setFeatureSubsetStrategy("auto")
      .setSeed(42)

    val rfModel = rf.fit(finalTrainDF)
    val rfTime = (System.nanoTime() - t0rf) / 1e9
    println(f"  Random Forest complete. (${rfTime}%.1f s)")

    // Print feature importances
    println()
    println("=" * 55)
    println("  FEATURE IMPORTANCE (Random Forest)")
    println("=" * 55)
    val importances = rfModel.featureImportances.toArray
    val ranked = activeCols.zip(importances).sortBy(-_._2)
    println(f"  ${"Feature"}%-22s ${"Importance"}%12s ${"Rank"}%6s")
    println("-" * 42)
    ranked.zipWithIndex.foreach { case ((name, imp), idx) =>
      println(f"  $name%-22s ${imp}%12.4f ${idx + 1}%6d")
    }
    println("=" * 55)
    println()

    sc.setJobDescription("Step 4e: Generating RF predictions on test set")
    val rfPreds = rfModel
      .transform(lrPreds)
      .withColumnRenamed("prediction", "pred_rf")

    // ===== Model 3: Gradient Boosted Trees =====
    sc.setJobDescription(
      "Step 4f: Training Gradient Boosted Trees (50 iterations, depth 6)"
    )
    println("  Training Gradient Boosted Trees (50 iterations)...")
    val t0gbt = System.nanoTime()

    val gbt = new GBTRegressor()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setMaxIter(50)
      .setMaxDepth(6)
      .setStepSize(0.1)
      .setSeed(42)

    val gbtModel = gbt.fit(finalTrainDF)
    val gbtTime = (System.nanoTime() - t0gbt) / 1e9
    println(f"  Gradient Boosted Trees complete. (${gbtTime}%.1f s)")

    // Print GBT feature importances too
    println()
    println("=" * 55)
    println("  FEATURE IMPORTANCE (Gradient Boosted Trees)")
    println("=" * 55)
    val gbtImportances = gbtModel.featureImportances.toArray
    val gbtRanked = activeCols.zip(gbtImportances).sortBy(-_._2)
    println(f"  ${"Feature"}%-22s ${"Importance"}%12s ${"Rank"}%6s")
    println("-" * 42)
    gbtRanked.zipWithIndex.foreach { case ((name, imp), idx) =>
      println(f"  $name%-22s ${imp}%12.4f ${idx + 1}%6d")
    }
    println("=" * 55)
    println()

    // Print training time summary
    println("=" * 55)
    println("  TRAINING TIME SUMMARY")
    println("=" * 55)
    println(f"  Linear Regression:       ${lrTime}%8.1f seconds")
    println(f"  Random Forest:           ${rfTime}%8.1f seconds")
    println(f"  Gradient Boosted Trees:  ${gbtTime}%8.1f seconds")
    println(
      f"  Total Training Time:     ${lrTime + rfTime + gbtTime}%8.1f seconds"
    )
    println("=" * 55)
    println()

    sc.setJobDescription("Step 4f: Generating GBT predictions on test set")
    val gbtPreds = gbtModel
      .transform(rfPreds)
      .withColumnRenamed("prediction", "pred_gbt")

    // ===== Weighted Ensemble =====
    sc.setJobDescription("Step 4g: Computing weighted ensemble predictions")
    println("  Computing weighted ensemble...")
    val w_gbt = 0.50
    val w_rf = 0.35
    val w_lr = 0.15

    val ensemblePreds = gbtPreds
      .withColumn(
        "prediction",
        col("pred_gbt") * w_gbt +
          col("pred_rf") * w_rf +
          col("pred_lr") * w_lr
      )

    val cachedEnsemblePreds = ensemblePreds.cache()

    // ===== Sensitivity Analysis (optional) =====
    if (runSensitivity) {
      runWeightSensitivity(cachedEnsemblePreds, sc)
      runHyperparameterSensitivity(finalTrainDF, cachedTestDF, activeCols, sc)
    }

    cachedEnsemblePreds
  }

  /** Weight sensitivity: grid search over (wGbt, wRf, wLr) combinations. */
  private def runWeightSensitivity(
      preds: DataFrame,
      sc: org.apache.spark.SparkContext
  ): Unit = {
    sc.setJobDescription("Step 4h: Weight sensitivity analysis")
    println()
    println("=" * 70)
    println("  WEIGHT SENSITIVITY ANALYSIS")
    println("=" * 70)
    println(f"  ${"w_GBT"}%-8s ${"w_RF"}%-8s ${"w_LR"}%-8s ${"RMSE"}%10s")
    println("-" * 36)

    val eval = new RegressionEvaluator()
      .setLabelCol("energy_kwh")
      .setMetricName("rmse")

    val weightCombos = for {
      wGbt <- Seq(0.30, 0.40, 0.50, 0.60, 0.70)
      wRf <- Seq(0.10, 0.20, 0.30, 0.35, 0.40, 0.50)
      wLr <- Seq(0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
      if math.abs(wGbt + wRf + wLr - 1.0) < 0.011
    } yield (wGbt, wRf, wLr)

    var bestRmse = Double.MaxValue
    var bestWeights = (0.0, 0.0, 0.0)

    weightCombos.foreach { case (wGbt, wRf, wLr) =>
      val temp = preds
        .withColumn(
          "weighted_pred",
          col("pred_gbt") * wGbt + col("pred_rf") * wRf + col("pred_lr") * wLr
        )
      val rmse =
        eval.setPredictionCol("weighted_pred").evaluate(temp)
      if (rmse < bestRmse) {
        bestRmse = rmse
        bestWeights = (wGbt, wRf, wLr)
      }
      println(
        f"  ${wGbt}%-8.2f ${wRf}%-8.2f ${wLr}%-8.2f ${rmse}%10.4f"
      )
    }

    println("-" * 36)
    println(
      f"  Best: ${bestWeights._1}%.2f / ${bestWeights._2}%.2f / ${bestWeights._3}%.2f  RMSE = ${bestRmse}%.4f"
    )
    println("=" * 70)
    println()
  }

  /** Hyperparameter sensitivity: test different RF/GBT configurations. */
  private def runHyperparameterSensitivity(
      trainDF: DataFrame,
      testDF: DataFrame,
      cols: Array[String],
      sc: org.apache.spark.SparkContext
  ): Unit = {
    println()
    println("=" * 75)
    println("  HYPERPARAMETER SENSITIVITY STUDY")
    println("=" * 75)

    val eval = new RegressionEvaluator()
      .setLabelCol("energy_kwh")
      .setMetricName("rmse")

    // RF configurations
    println("  --- Random Forest Configurations ---")
    println(
      f"  ${"Config"}%-12s ${"Trees"}%-8s ${"Depth"}%-8s ${"RMSE"}%10s ${"Time(s)"}%10s"
    )
    println("-" * 50)

    val rfConfigs = Seq(
      ("RF-Light", 50, 8),
      ("RF-Default", 100, 10),
      ("RF-Heavy", 200, 12),
      ("RF-Deep", 100, 15)
    )

    rfConfigs.foreach { case (name, trees, depth) =>
      sc.setJobDescription(s"Sensitivity: $name ($trees trees, depth $depth)")
      val t0 = System.nanoTime()
      val rfTest = new RandomForestRegressor()
        .setLabelCol("energy_kwh")
        .setFeaturesCol("features")
        .setNumTrees(trees)
        .setMaxDepth(depth)
        .setFeatureSubsetStrategy("auto")
        .setSeed(42)
      val model = rfTest.fit(trainDF)
      val preds = model.transform(testDF)
      val rmse = eval.setPredictionCol("prediction").evaluate(preds)
      val elapsed = (System.nanoTime() - t0) / 1e9
      println(f"  $name%-12s $trees%-8d $depth%-8d ${rmse}%10.4f ${elapsed}%10.1f")
    }

    println()

    // GBT configurations
    println("  --- Gradient Boosted Trees Configurations ---")
    println(
      f"  ${"Config"}%-12s ${"Iter"}%-6s ${"Depth"}%-8s ${"Step"}%-8s ${"RMSE"}%10s ${"Time(s)"}%10s"
    )
    println("-" * 60)

    val gbtConfigs = Seq(
      ("GBT-Light", 30, 4, 0.10),
      ("GBT-Default", 50, 6, 0.10),
      ("GBT-Heavy", 100, 8, 0.05),
      ("GBT-Deep", 50, 10, 0.10)
    )

    gbtConfigs.foreach { case (name, iter, depth, step) =>
      sc.setJobDescription(
        s"Sensitivity: $name ($iter iter, depth $depth, step $step)"
      )
      val t0 = System.nanoTime()
      val gbtTest = new GBTRegressor()
        .setLabelCol("energy_kwh")
        .setFeaturesCol("features")
        .setMaxIter(iter)
        .setMaxDepth(depth)
        .setStepSize(step)
        .setSeed(42)
      val model = gbtTest.fit(trainDF)
      val preds = model.transform(testDF)
      val rmse = eval.setPredictionCol("prediction").evaluate(preds)
      val elapsed = (System.nanoTime() - t0) / 1e9
      println(
        f"  $name%-12s $iter%-6d $depth%-8d ${step}%-8.2f ${rmse}%10.4f ${elapsed}%10.1f"
      )
    }

    println("=" * 75)
    println()
  }
}
