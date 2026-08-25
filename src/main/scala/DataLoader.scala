import org.apache.spark.sql._
import org.apache.spark.sql.types._
import org.apache.spark.sql.functions._

object DataLoader {

  /** Load energy consumption data from CSV files.
    * @param blockCount
    *   Number of block files to load (0 = all). Each block has ~1.2M rows. Use
    *   1 for dry run, 10 for medium, 0 for full.
    */
  def load(
      spark: SparkSession,
      dataPath: String,
      blockCount: Int = 0
  ): DataFrame = {

    // Explicit schema — avoids full pre-scan of 167M rows for type inference
    val schema = StructType(
      Array(
        StructField("LCLid", StringType, nullable = false),
        StructField(
          "tstp",
          StringType,
          nullable = false
        ),
        StructField("energy(kWh/hh)", DoubleType, nullable = true)
      )
    )

    val fullPath = s"$dataPath/halfhourly_dataset"
    val dir = new java.io.File(fullPath)
    if (!dir.exists() || !dir.isDirectory) {
      throw new IllegalArgumentException(
        s"Data directory does not exist: $fullPath"
      )
    }

    val allFiles = dir
      .listFiles()
      .filter(f =>
        f.isFile && f.getName.startsWith("block_") && f.getName.endsWith(".csv")
      )
      .sortBy(_.getName)
      .map(_.getAbsolutePath)

    if (allFiles.isEmpty) {
      throw new IllegalArgumentException(
        s"No block CSV files found in $fullPath"
      )
    }

    val selectedFiles = if (blockCount > 0) {
      allFiles.take(blockCount)
    } else {
      allFiles
    }

    val rawDF = spark.read
      .option("header", "true")
      .option("mode", "DROPMALFORMED")
      .schema(schema)
      .csv(selectedFiles: _*)

    rawDF
      .withColumnRenamed("energy(kWh/hh)", "energy_kwh")
      .withColumn(
        "timestamp",
        to_timestamp(col("tstp"))
      )
      .filter(
        col("timestamp").isNotNull
      )
      .filter(col("energy_kwh") >= 0.0) // negative energy is a sensor error
      .filter(
        col("energy_kwh") < 5.0
      ) // >5 kWh per half-hour is physically impossible
  }
}
