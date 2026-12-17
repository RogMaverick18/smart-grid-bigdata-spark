import org.apache.spark.sql._
import org.apache.spark.sql.types._
import org.apache.spark.sql.functions._

object DataLoader {

  /** Load energy consumption data from CSV files.
    * @param blockCount
    *   Number of block files to load (0 = all). Each block has ~1.2M rows.
    */
  def load(
      spark: SparkSession,
      dataPath: String,
      blockCount: Int = 0
  ): DataFrame = {

    val schema = StructType(
      Array(
        StructField("LCLid", StringType, nullable = false),
        StructField("tstp", StringType, nullable = false),
        StructField("energy(kWh/hh)", DoubleType, nullable = true)
      )
    )

    val nestedPath = s"$dataPath/halfhourly_dataset/halfhourly_dataset"
    val singlePath = s"$dataPath/halfhourly_dataset"
    val dir = if (new java.io.File(nestedPath).exists() && new java.io.File(nestedPath).isDirectory) {
      new java.io.File(nestedPath)
    } else {
      new java.io.File(singlePath)
    }

    if (!dir.exists() || !dir.isDirectory) {
      throw new IllegalArgumentException(
        s"Data directory does not exist: ${dir.getAbsolutePath}"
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
        s"No block CSV files found in ${dir.getAbsolutePath}"
      )
    }

    val selectedFiles = if (blockCount > 0) {
      allFiles.take(blockCount)
    } else {
      allFiles
    }

    println(
      s"  Loading ${selectedFiles.length} of ${allFiles.length} block files"
    )

    val rawDF = spark.read
      .option("header", "true")
      .option("mode", "DROPMALFORMED")
      .schema(schema)
      .csv(selectedFiles: _*)

    rawDF
      .withColumnRenamed("energy(kWh/hh)", "energy_kwh")
      .withColumn("timestamp", to_timestamp(col("tstp")))
      .filter(col("timestamp").isNotNull)
      .filter(col("energy_kwh") >= 0.0)
      .filter(col("energy_kwh") < 5.0)
  }

  /** Load hourly weather data from DarkSky CSV and resample to half-hourly
    * by forward-filling. Returns a DataFrame with columns:
    * weather_ts, temperature, humidity, wind_speed, apparent_temperature
    */
  def loadWeather(spark: SparkSession, dataPath: String): DataFrame = {
    import spark.implicits._

    val weatherPath = s"$dataPath/weather_hourly_darksky.csv"
    val weatherFile = new java.io.File(weatherPath)
    if (!weatherFile.exists()) {
      throw new IllegalArgumentException(
        s"Weather file not found: $weatherPath"
      )
    }

    println(s"  Loading weather data from $weatherPath")

    val weatherRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(weatherPath)

    // Select relevant weather columns and parse timestamp
    // The weather data is hourly; energy data is half-hourly
    // We'll round energy timestamps to nearest hour for the join
    weatherRaw
      .select(
        to_timestamp(col("time")).alias("weather_ts"),
        col("temperature").cast(DoubleType),
        col("humidity").cast(DoubleType),
        col("windSpeed").cast(DoubleType).alias("wind_speed"),
        col("apparentTemperature")
          .cast(DoubleType)
          .alias("apparent_temperature")
      )
      .filter(col("weather_ts").isNotNull)
      .filter(col("temperature").isNotNull)
  }

  /** Join energy data with weather data on rounded hourly timestamp. */
  def joinWeather(
      energyDF: DataFrame,
      weatherDF: DataFrame
  ): DataFrame = {
    // Round energy timestamp down to the nearest hour to match weather granularity
    val energyWithHour = energyDF.withColumn(
      "weather_hour",
      date_trunc("hour", col("timestamp"))
    )

    val joined = energyWithHour
      .join(weatherDF, energyWithHour("weather_hour") === weatherDF("weather_ts"), "left")
      .drop("weather_hour", "weather_ts")

    // Fill any missing weather values with column averages (single pass)
    val avgRow = joined.agg(
      avg("temperature"),
      avg("humidity"),
      avg("wind_speed"),
      avg("apparent_temperature")
    ).first()

    val avgTemp = if (avgRow.isNullAt(0)) 10.0 else avgRow.getDouble(0)
    val avgHumidity = if (avgRow.isNullAt(1)) 0.8 else avgRow.getDouble(1)
    val avgWind = if (avgRow.isNullAt(2)) 4.0 else avgRow.getDouble(2)
    val avgApparent = if (avgRow.isNullAt(3)) 10.0 else avgRow.getDouble(3)

    joined
      .na
      .fill(
        Map(
          "temperature" -> avgTemp,
          "humidity" -> avgHumidity,
          "wind_speed" -> avgWind,
          "apparent_temperature" -> avgApparent
        )
      )
  }
}
