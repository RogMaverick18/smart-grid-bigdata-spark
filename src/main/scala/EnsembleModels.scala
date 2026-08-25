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

  def run(df: DataFrame, spark: SparkSession): DataFrame = {

    val sc = spark.sparkContext

    // Assemble feature vector — MLlib requires single "features" column
    sc.setJobDescription("Step 4a: Assembling feature vectors")
    val assembler = new VectorAssembler()
      .setInputCols(featureCols)
      .setOutputCol("features")
      .setHandleInvalid("skip")

    val assembled = assembler.transform(df)

    // Time-based train/test split — critical for time series
    // NEVER use random split on time series data — it leaks future data into training
    // Use 80% earliest timestamps for training, 20% latest for testing
    sc.setJobDescription("Step 4b: Computing train/test split timestamp")
    val splitTimestamp = assembled
      .selectExpr("percentile_approx(timestamp, 0.8) as ts")
      .first()
      .getTimestamp(0)

    val trainDF = assembled.filter(col("timestamp") <= lit(splitTimestamp))
    val testDF = assembled.filter(col("timestamp") > lit(splitTimestamp))

    // Cache the train/test splits for reuse across 3 models
    sc.setJobDescription("Step 4c: Caching train/test splits")
    val finalTrainDF = trainDF.cache()
    val trainCount = finalTrainDF.count()
    println(s"  Training rows: $trainCount")
    val cachedTestDF = testDF.cache()
    val testCount = cachedTestDF.count()
    println(s"  Test rows: $testCount")

    // Model 1: Linear Regression (baseline, matches base paper)
    sc.setJobDescription("Step 4d: Training Linear Regression model")
    println("  Training Linear Regression...")
    val lr = new LinearRegression()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setMaxIter(100)
      .setRegParam(0.01) // L2 regularization to prevent overfitting
      .setElasticNetParam(0.0)

    val lrModel = lr.fit(finalTrainDF)

    sc.setJobDescription("Step 4d: Generating LR predictions on test set")
    val lrPreds = lrModel
      .transform(cachedTestDF)
      .withColumnRenamed("prediction", "pred_lr")
    println("  Linear Regression training complete.")

    // Model 2: Random Forest
    // numTrees=100: standard for production RF; more trees = diminishing returns past 100
    // maxDepth=10: deep enough for non-linear patterns, not so deep it memorizes noise
    // featureSubsetStrategy="auto": uses sqrt(numFeatures) per tree — standard RF rule
    sc.setJobDescription(
      "Step 4e: Training Random Forest model (100 trees, depth 10)"
    )
    println("  Training Random Forest (100 trees)...")
    val rf = new RandomForestRegressor()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setNumTrees(100)
      .setMaxDepth(10)
      .setFeatureSubsetStrategy("auto")
      .setSeed(42)

    val rfModel = rf.fit(finalTrainDF)

    sc.setJobDescription("Step 4e: Generating RF predictions on test set")
    val rfPreds = rfModel
      .transform(lrPreds)
      .withColumnRenamed("prediction", "pred_rf")
    println("  Random Forest training complete.")

    // Model 3: Gradient Boosted Trees
    // maxIter=50: GBT is sequential, more iterations = slower but better accuracy
    // maxDepth=6: shallower than RF because GBT builds on residuals — deep trees overfit
    // stepSize=0.1: learning rate; smaller = more robust generalization
    sc.setJobDescription(
      "Step 4f: Training Gradient Boosted Trees (50 iterations, depth 6)"
    )
    println("  Training Gradient Boosted Trees (50 iterations)...")
    val gbt = new GBTRegressor()
      .setLabelCol("energy_kwh")
      .setFeaturesCol("features")
      .setMaxIter(50)
      .setMaxDepth(6)
      .setStepSize(0.1)
      .setSeed(42)

    val gbtModel = gbt.fit(finalTrainDF)

    sc.setJobDescription("Step 4f: Generating GBT predictions on test set")
    val gbtPreds = gbtModel
      .transform(rfPreds)
      .withColumnRenamed("prediction", "pred_gbt")
    println("  Gradient Boosted Trees training complete.")

    // Weighted Ensemble
    // Weights based on expected validation performance:
    // GBT typically best on tabular time-series, RF second, LR third
    sc.setJobDescription("Step 4g: Computing weighted ensemble predictions")
    println("  Computing weighted ensemble...")
    val w_gbt = 0.5
    val w_rf = 0.35
    val w_lr = 0.15

    gbtPreds
      .withColumn(
        "prediction",
        col("pred_gbt") * w_gbt +
          col("pred_rf") * w_rf +
          col("pred_lr") * w_lr
      )
  }
}
