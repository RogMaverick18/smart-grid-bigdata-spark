import org.apache.spark.sql.SparkSession

object Main extends App {

  val spark = SparkSession
    .builder()
    .appName("SmartGridEnsemble")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config("spark.sql.shuffle.partitions", "200")
    .config("spark.local.dir", "g:/spark-temp")
    .config("spark.mongodb.connection.uri", "mongodb://localhost:27017")
    .getOrCreate()

  spark.sparkContext.setLogLevel("WARN")

  val DATA_PATH =
    "g:/Amrita Vishwa Vidyapeetham/Semester 6/Big Data/smart_grid_data"

  // =========================================================================
  // EXPERIMENT CONFIGURATION
  // =========================================================================
  val BLOCK_COUNT = 1            // 1 = dry run (~1.2M rows), 10 = medium, 0 = all
  val USE_WEATHER = true         // Join weather features (temperature, humidity, etc.)
  val RUN_SENSITIVITY = true     // Run weight + hyperparameter sensitivity analysis
  val RUN_SCALABILITY = false    // Run scalability benchmark across block counts
  // =========================================================================

  if (RUN_SCALABILITY) {
    runScalabilityBenchmark()
  } else {
    runFullPipeline()
  }

  def runFullPipeline(): Unit = {
    val pipelineStart = System.nanoTime()

    // Step 1: Data Ingestion
    spark.sparkContext.setJobDescription("Step 1: Loading CSV data")
    println("Step 1: Loading data...")
    val t0 = System.nanoTime()
    var rawDF = DataLoader.load(spark, DATA_PATH, BLOCK_COUNT)
    val loadedCount = rawDF.count()
    val t1 = System.nanoTime()
    println(f"  Loaded $loadedCount rows (${(t1 - t0) / 1e9}%.1f s)")

    // Step 1b: Weather Join (optional)
    var weatherTime = 0.0
    if (USE_WEATHER) {
      spark.sparkContext.setJobDescription("Step 1b: Loading and joining weather data")
      println("Step 1b: Joining weather data...")
      val tw0 = System.nanoTime()
      val weatherDF = DataLoader.loadWeather(spark, DATA_PATH)
      rawDF = DataLoader.joinWeather(rawDF, weatherDF)
      val tw1 = System.nanoTime()
      weatherTime = (tw1 - tw0) / 1e9
      println(f"  Weather join complete ($weatherTime%.1f s)")
    }

    // Step 2: Feature Engineering
    spark.sparkContext.setJobDescription("Step 2: Feature engineering (window functions)")
    println("Step 2: Feature engineering...")
    val t2 = System.nanoTime()
    val featDF = FeatureEngineering.engineer(rawDF)
    val t3 = System.nanoTime()
    println(f"  Feature engineering complete (${(t3 - t2) / 1e9}%.1f s)")

    // Step 3: Anomaly Detection
    spark.sparkContext.setJobDescription("Step 3: Anomaly detection (IQR per household)")
    println("Step 3: Anomaly detection...")
    val t4 = System.nanoTime()
    val anomalyDF = AnomalyDetection.flagAnomalies(featDF)
    val anomalyCount = anomalyDF.filter("is_anomaly = 1").count()
    val totalPostFilter = anomalyDF.count()
    val t5 = System.nanoTime()
    println(f"  Anomalies detected: $anomalyCount (${"%.2f".format(anomalyCount.toDouble / totalPostFilter * 100)}%%) (${(t5 - t4) / 1e9}%.1f s)")

    // Step 4: Model Training
    println("Step 4: Training ensemble models...")
    val t6 = System.nanoTime()
    val predictions =
      EnsembleModels.run(anomalyDF, spark, USE_WEATHER, RUN_SENSITIVITY)
    val t7 = System.nanoTime()
    println(f"  All models trained (${(t7 - t6) / 1e9}%.1f s)")

    // Step 5: Evaluation
    println("Step 5: Evaluation (Ablation Study + Error Decomposition)...")
    val t8 = System.nanoTime()
    Evaluator.evaluate(predictions)
    val t9 = System.nanoTime()
    println(f"  Evaluation complete (${(t9 - t8) / 1e9}%.1f s)")

    // Step 6: MongoDB Write
    spark.sparkContext.setJobDescription("Step 6: Writing predictions to MongoDB")
    println("Step 6: Writing to MongoDB...")
    val t10 = System.nanoTime()
    MongoWriter.write(predictions, "mongodb://localhost:27017")
    val t11 = System.nanoTime()
    println(f"  MongoDB write complete (${(t11 - t10) / 1e9}%.1f s)")

    val pipelineEnd = System.nanoTime()

    // Print overall timing summary
    println()
    println("=" * 60)
    println("  PIPELINE TIMING SUMMARY")
    println("=" * 60)
    println(f"  Data Ingestion:         ${(t1 - t0) / 1e9}%8.1f s")
    if (USE_WEATHER) println(f"  Weather Join:           $weatherTime%8.1f s")
    println(f"  Feature Engineering:    ${(t3 - t2) / 1e9}%8.1f s")
    println(f"  Anomaly Detection:      ${(t5 - t4) / 1e9}%8.1f s")
    println(f"  Model Training:         ${(t7 - t6) / 1e9}%8.1f s")
    println(f"  Evaluation:             ${(t9 - t8) / 1e9}%8.1f s")
    println(f"  MongoDB Write:          ${(t11 - t10) / 1e9}%8.1f s")
    println(f"  Total Pipeline Time:    ${(pipelineEnd - pipelineStart) / 1e9}%8.1f s")
    println("=" * 60)

    println()
    println("=" * 60)
    println("  Pipeline complete! Spark UI was running at http://localhost:4040")
    println("=" * 60)
    if (System.console() != null) {
      println("  Press ENTER to stop Spark and exit...")
      scala.io.StdIn.readLine()
    }

    spark.stop()
  }

  /** Scalability benchmark: runs ingestion + feature engineering + anomaly detection
    * across increasing data sizes to measure throughput scaling.
    */
  def runScalabilityBenchmark(): Unit = {
    println()
    println("=" * 70)
    println("  SCALABILITY BENCHMARK")
    println("=" * 70)
    println(
      f"  ${"Blocks"}%-8s ${"Rows"}%-14s ${"Ingest(s)"}%10s ${"FeatEng(s)"}%12s ${"Anomaly(s)"}%12s ${"Total(s)"}%10s"
    )
    println("-" * 70)

    val blockCounts = Seq(1, 2, 5, 10, 20)

    blockCounts.foreach { bc =>
      spark.sparkContext.setJobDescription(
        s"Scalability: Loading $bc blocks"
      )
      val t0 = System.nanoTime()
      val df = DataLoader.load(spark, DATA_PATH, bc)
      val rowCount = df.count()
      val t1 = System.nanoTime()

      spark.sparkContext.setJobDescription(
        s"Scalability: Feature eng $bc blocks"
      )
      val feat = FeatureEngineering.engineer(df)
      feat.count() // force materialization
      val t2 = System.nanoTime()

      spark.sparkContext.setJobDescription(
        s"Scalability: Anomaly det $bc blocks"
      )
      val anomaly = AnomalyDetection.flagAnomalies(feat)
      anomaly.count() // force materialization
      val t3 = System.nanoTime()

      val ingestT = (t1 - t0) / 1e9
      val featT = (t2 - t1) / 1e9
      val anomalyT = (t3 - t2) / 1e9
      val totalT = (t3 - t0) / 1e9

      println(
        f"  $bc%-8d $rowCount%-14d ${ingestT}%10.1f ${featT}%12.1f ${anomalyT}%12.1f ${totalT}%10.1f"
      )

      // Unpersist cached data from FeatureEngineering to free memory for next iteration
      feat.unpersist()
    }

    println("=" * 70)
    println()

    spark.stop()
  }
}
