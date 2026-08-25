import org.apache.spark.sql.SparkSession

object Main extends App {

  val spark = SparkSession
    .builder()
    .appName("SmartGridEnsemble")
    .master("local[*]")
    // Memory config — critical for 167M rows
    .config("spark.driver.memory", "8g")
    .config("spark.executor.memory", "8g")
    .config(
      "spark.sql.shuffle.partitions",
      "200"
    )
    // Use G: drive (SSD) for temp/shuffle files — path must have NO SPACES
    .config("spark.local.dir", "g:/spark-temp")
    .config("spark.mongodb.connection.uri", "mongodb://localhost:27017")
    .getOrCreate()

  spark.sparkContext.setLogLevel("WARN")

  val DATA_PATH =
    "g:/Amrita Vishwa Vidyapeetham/Semester 6/Big Data/smart_grid_data/halfhourly_dataset"

  // =========================================================================
  // BLOCK_COUNT: How many block CSV files to load (~1.2M rows each)
  //   1  = dry run       (~1.2M rows,  ~1 GB temp,  ~25 min)
  //  10  = medium run    (~12M rows,   ~4 GB temp,  ~1-2 hrs)
  //  20  = large run     (~24M rows,   ~8 GB temp,  ~2-3 hrs)
  //   0  = ALL 112 files (~167M rows, ~35+ GB temp, needs cluster)
  // =========================================================================
  val BLOCK_COUNT = 1

  spark.sparkContext.setJobDescription("Step 1: Loading CSV data")
  println("Step 1: Loading data...")
  val rawDF = DataLoader.load(spark, DATA_PATH, BLOCK_COUNT)
  println(s"Loaded ${rawDF.count()} rows")

  spark.sparkContext.setJobDescription(
    "Step 2: Feature engineering (window functions)"
  )
  println("Step 2: Feature engineering...")
  val featDF = FeatureEngineering.engineer(rawDF)

  spark.sparkContext.setJobDescription(
    "Step 3: Anomaly detection (IQR per household)"
  )
  println("Step 3: Anomaly detection...")
  val anomalyDF = AnomalyDetection.flagAnomalies(featDF)
  val anomalyCount = anomalyDF.filter("is_anomaly = 1").count()
  println(s"Anomalies detected: $anomalyCount")

  println("Step 4: Training ensemble models...")
  val predictions = EnsembleModels.run(anomalyDF, spark)

  println("Step 5: Evaluation (Ablation Study)...")
  Evaluator.evaluate(predictions)

  spark.sparkContext.setJobDescription("Step 6: Writing predictions to MongoDB")
  println("Step 6: Writing to MongoDB...")
  MongoWriter.write(predictions, "mongodb://localhost:27017")

  println()
  println("=" * 60)
  println("  Pipeline complete! Spark UI is still running at:")
  println("  http://localhost:4040")
  println("  Press ENTER to stop Spark and exit...")
  println("=" * 60)
  scala.io.StdIn.readLine()

  spark.stop()
}
