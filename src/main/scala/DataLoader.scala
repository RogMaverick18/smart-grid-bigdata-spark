import java.io.File
import org.apache.spark.sql._
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

/** Train-split weather imputation statistics (fitted strictly on trainDF). */
case class WeatherMeans(
    temperature: Double,
    humidity: Double,
    windSpeed: Double,
    apparentTemperature: Double
)

object DataLoader {

  /** Primary 6 balanced ACORN + ToU blocks (2 Affluent, 2 Comfortable, 2 Adversity). */
  val PrimaryBlocks: Seq[String] = Seq(
    "block_2", "block_16",
    "block_62", "block_63",
    "block_78", "block_79"
  )

  /** Additional 6 balanced blocks for 12-block scalability experiments. */
  val ExtendedExtraBlocks: Seq[String] = Seq(
    "block_37", "block_41",
    "block_64", "block_72",
    "block_106", "block_80"
  )

  /** Extended 12 balanced ACORN + ToU blocks. */
  val ExtendedBlocks: Seq[String] = PrimaryBlocks ++ ExtendedExtraBlocks

  /**
   * Canonical UK (England & Wales) bank holiday dates for 2011-2014 (ISO yyyy-MM-dd).
   * Corrects the swapped DD/MM/YYYY entries present in the raw Kaggle CSV for 2012 & 2013
   * and adds 2011 bank holidays (dataset begins Nov 2011, covering Boxing Day / substitute).
   */
  val CanonicalUkBankHolidays: Seq[String] = Seq(
    // 2011 (England & Wales)
    "2011-01-03", "2011-04-22", "2011-04-25", "2011-04-29",
    "2011-05-02", "2011-05-30", "2011-08-29", "2011-12-26", "2011-12-27",
    // 2012 (corrected swapped DD/MM dates from raw uk_bank_holidays.csv)
    "2012-01-02", // raw: 2012-02-01 New Year's Day (substitute)
    "2012-04-06", // raw: 2012-06-04 Good Friday
    "2012-04-09", // raw: 2012-09-04 Easter Monday
    "2012-05-07", // raw: 2012-07-05 Early May bank holiday
    "2012-06-04", // raw: 2012-04-06 Spring bank holiday (substitute)
    "2012-06-05", // raw: 2012-05-06 Queen's Diamond Jubilee
    "2012-08-27", "2012-12-25", "2012-12-26",
    // 2013 (corrected swapped DD/MM dates from raw uk_bank_holidays.csv)
    "2013-01-01", "2013-03-29",
    "2013-04-01", // raw: 2013-01-04 Easter Monday
    "2013-05-06", // raw: 2013-06-05 Early May bank holiday
    "2013-05-27", "2013-08-26", "2013-12-25", "2013-12-26",
    // 2014
    "2014-01-01", "2014-04-18", "2014-04-21", "2014-05-05",
    "2014-05-26", "2014-08-25", "2014-12-25", "2014-12-26"
  )

  private def ensureUtc(spark: SparkSession): Unit = {
    spark.conf.set("spark.sql.session.timeZone", "UTC")
  }

  private def resolveBlockDir(dataPath: String): File = {
    val nestedPath = s"$dataPath/halfhourly_dataset/halfhourly_dataset"
    val singlePath = s"$dataPath/halfhourly_dataset"
    val nested = new File(nestedPath)
    val dir = if (nested.exists() && nested.isDirectory) nested else new File(singlePath)
    if (!dir.exists() || !dir.isDirectory) {
      throw new IllegalArgumentException(s"Data directory does not exist: ${dir.getAbsolutePath}")
    }
    dir
  }

  private def readEnergyCsvs(spark: SparkSession, files: Seq[String]): DataFrame = {
    ensureUtc(spark)
    val schema = StructType(
      Array(
        StructField("LCLid", StringType, nullable = false),
        StructField("tstp", StringType, nullable = false),
        StructField("energy(kWh/hh)", DoubleType, nullable = true)
      )
    )

    spark.read
      .option("header", "true")
      .option("mode", "DROPMALFORMED")
      .schema(schema)
      .csv(files: _*)
      .withColumnRenamed("energy(kWh/hh)", "energy_kwh")
      .withColumn("timestamp", to_timestamp(col("tstp")))
      .filter(col("timestamp").isNotNull)
      .filter(col("energy_kwh").isNotNull)
      .filter(col("energy_kwh") >= 0.0 && col("energy_kwh") < 5.0)
      .select(col("LCLid"), col("timestamp"), col("energy_kwh"))
  }

  /**
   * Load an explicit list of block IDs (e.g., Seq("block_2", "block_16")).
   * Accepts IDs with or without the ".csv" suffix.
   */
  def loadBlocks(
      spark: SparkSession,
      dataPath: String,
      blockIds: Seq[String]
  ): DataFrame = {
    if (blockIds.isEmpty) {
      throw new IllegalArgumentException("blockIds must be non-empty")
    }
    val dir = resolveBlockDir(dataPath)
    val files = blockIds.map { rawId =>
      val clean = rawId.trim
      val fileName = if (clean.endsWith(".csv")) clean else s"$clean.csv"
      val f = new File(dir, fileName)
      if (!f.exists() || !f.isFile) {
        throw new IllegalArgumentException(s"Block CSV not found: ${f.getAbsolutePath}")
      }
      f.getAbsolutePath
    }
    println(s"  Loading ${files.length} explicit blocks: ${blockIds.mkString(", ")}")
    readEnergyCsvs(spark, files)
  }

  /**
   * Backward-compatible loader by block count (0 = all sorted blocks).
   */
  def load(
      spark: SparkSession,
      dataPath: String,
      blockCount: Int = 0
  ): DataFrame = {
    val dir = resolveBlockDir(dataPath)
    val allFiles = dir
      .listFiles()
      .filter(f => f.isFile && f.getName.startsWith("block_") && f.getName.endsWith(".csv"))
      .sortBy(_.getName)
      .map(_.getAbsolutePath)

    if (allFiles.isEmpty) {
      throw new IllegalArgumentException(s"No block CSV files found in ${dir.getAbsolutePath}")
    }

    val selectedFiles = if (blockCount > 0) allFiles.take(blockCount) else allFiles
    println(s"  Loading ${selectedFiles.length} of ${allFiles.length} block files")
    readEnergyCsvs(spark, selectedFiles)
  }

  /**
   * Load household metadata (stdorToU -> is_tou, Acorn_grouped -> acorn_group & acorn_idx).
   * acorn_idx: 0 = Affluent, 1 = Comfortable, 2 = Adversity, 3 = Other.
   */
  def loadHouseholds(spark: SparkSession, dataPath: String): DataFrame = {
    ensureUtc(spark)
    val path = s"$dataPath/informations_households.csv"
    val file = new File(path)
    if (!file.exists()) {
      throw new IllegalArgumentException(s"Households metadata file not found: $path")
    }
    println(s"  Loading household metadata from $path")

    val raw = spark.read
      .option("header", "true")
      .option("inferSchema", "false")
      .csv(path)

    val normAcorn = trim(col("Acorn_grouped"))
    raw
      .select(
        trim(col("LCLid")).alias("LCLid"),
        when(lower(trim(col("stdorToU"))) === "tou", lit(1.0))
          .otherwise(lit(0.0))
          .alias("is_tou"),
        when(normAcorn.isin("Affluent", "Comfortable", "Adversity"), normAcorn)
          .otherwise(lit("Other"))
          .alias("acorn_group"),
        when(normAcorn === "Affluent", lit(0))
          .when(normAcorn === "Comfortable", lit(1))
          .when(normAcorn === "Adversity", lit(2))
          .otherwise(lit(3))
          .alias("acorn_idx")
      )
      .dropDuplicates("LCLid")
  }

  /** Broadcast-join household metadata onto energy DataFrame. */
  def joinHouseholds(energyDF: DataFrame, householdsDF: DataFrame): DataFrame = {
    energyDF
      .join(broadcast(householdsDF), Seq("LCLid"), "left")
      .withColumn("is_tou", coalesce(col("is_tou"), lit(0.0)))
      .withColumn("acorn_group", coalesce(col("acorn_group"), lit("Other")))
      .withColumn("acorn_idx", coalesce(col("acorn_idx"), lit(3)))
  }

  /**
   * Load and explicitly sanitize uk_bank_holidays.csv to canonical ISO yyyy-MM-dd dates.
   * Fixes swapped DD/MM/YYYY entries in 2012 & 2013 and unions verified 2011-2014 UK bank holidays.
   */
  def loadHolidays(spark: SparkSession, dataPath: String): DataFrame = {
    ensureUtc(spark)
    import spark.implicits._

    val path = s"$dataPath/uk_bank_holidays.csv"
    val file = new File(path)
    if (!file.exists()) {
      throw new IllegalArgumentException(s"UK bank holidays file not found: $path")
    }
    println(s"  Loading & sanitizing UK bank holidays from $path")

    val raw = spark.read
      .option("header", "true")
      .option("inferSchema", "false")
      .csv(path)

    val rawDate = trim(col("Bank holidays"))
    val rawType = lower(trim(coalesce(col("Type"), lit(""))))

    val sanitizedFromCsv = raw
      .select(
        when(rawDate === "2012-05-06" && rawType.contains("jubilee"), lit("2012-06-05"))
          .when(rawDate === "2012-04-06" && rawType.contains("spring"), lit("2012-06-04"))
          .when(rawDate === "2012-07-05" && rawType.contains("early may"), lit("2012-05-07"))
          .when(rawDate === "2012-09-04" && rawType.contains("easter"), lit("2012-04-09"))
          .when(rawDate === "2012-06-04" && rawType.contains("good friday"), lit("2012-04-06"))
          .when(rawDate === "2012-02-01" && rawType.contains("new year"), lit("2012-01-02"))
          .when(rawDate === "2013-06-05" && rawType.contains("early may"), lit("2013-05-06"))
          .when(rawDate === "2013-01-04" && rawType.contains("easter"), lit("2013-04-01"))
          .otherwise(rawDate)
          .alias("date_str")
      )
      .withColumn("holiday_date", to_date(col("date_str"), "yyyy-MM-dd"))
      .filter(col("holiday_date").isNotNull)
      .select(col("holiday_date"))

    val canonicalDF = CanonicalUkBankHolidays
      .toDF("date_str")
      .select(to_date(col("date_str"), "yyyy-MM-dd").alias("holiday_date"))

    sanitizedFromCsv.union(canonicalDF).distinct()
  }

  /** Broadcast-join sanitized bank holiday flag (is_holiday: 1.0 or 0.0). */
  def joinHolidays(energyDF: DataFrame, holidaysDF: DataFrame): DataFrame = {
    energyDF
      .join(
        broadcast(holidaysDF.withColumn("_is_hol_flag", lit(1.0))),
        to_date(col("timestamp")) === col("holiday_date"),
        "left"
      )
      .withColumn("is_holiday", coalesce(col("_is_hol_flag"), lit(0.0)))
      .drop("holiday_date", "_is_hol_flag")
  }

  /**
   * Load hourly weather data from DarkSky CSV under UTC timezone.
   * Does NOT impute missing values — use fitWeatherMeans(trainDF) + applyWeatherImputation post-split.
   */
  def loadWeather(spark: SparkSession, dataPath: String): DataFrame = {
    ensureUtc(spark)
    val weatherPath = s"$dataPath/weather_hourly_darksky.csv"
    val weatherFile = new File(weatherPath)
    if (!weatherFile.exists()) {
      throw new IllegalArgumentException(s"Weather file not found: $weatherPath")
    }
    println(s"  Loading weather data from $weatherPath")

    spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(weatherPath)
      .select(
        to_timestamp(col("time")).alias("weather_ts"),
        col("temperature").cast(DoubleType).alias("temperature"),
        col("humidity").cast(DoubleType).alias("humidity"),
        col("windSpeed").cast(DoubleType).alias("wind_speed"),
        col("apparentTemperature").cast(DoubleType).alias("apparent_temperature")
      )
      .filter(col("weather_ts").isNotNull)
      .dropDuplicates("weather_ts")
  }

  /**
   * Left-join hourly weather onto energy data on date_trunc("hour", timestamp).
   * Intentionally computes NO full-dataset averages to prevent train/test leakage.
   */
  def joinWeather(energyDF: DataFrame, weatherDF: DataFrame): DataFrame = {
    val energyWithHour = energyDF.withColumn(
      "weather_hour",
      date_trunc("hour", col("timestamp"))
    )

    energyWithHour
      .join(
        broadcast(weatherDF),
        energyWithHour("weather_hour") === weatherDF("weather_ts"),
        "left"
      )
      .drop("weather_hour", "weather_ts")
  }

  /** Fit weather imputation means strictly on trainDF (single aggregation pass). */
  def fitWeatherMeans(trainDF: DataFrame): WeatherMeans = {
    val row = trainDF
      .agg(
        avg(col("temperature")),
        avg(col("humidity")),
        avg(col("wind_speed")),
        avg(col("apparent_temperature"))
      )
      .first()

    def safeMean(idx: Int, fallback: Double): Double = {
      if (row.isNullAt(idx)) fallback
      else {
        val v = row.getDouble(idx)
        if (v.isNaN || v.isInfinite) fallback else v
      }
    }

    WeatherMeans(
      temperature = safeMean(0, 10.0),
      humidity = safeMean(1, 0.8),
      windSpeed = safeMean(2, 4.0),
      apparentTemperature = safeMean(3, 10.0)
    )
  }

  /** Apply pre-fitted trainDF weather means (fills both nulls and NaNs). */
  def applyWeatherImputation(df: DataFrame, means: WeatherMeans): DataFrame = {
    df.na.fill(
      Map(
        "temperature" -> means.temperature,
        "humidity" -> means.humidity,
        "wind_speed" -> means.windSpeed,
        "apparent_temperature" -> means.apparentTemperature
      )
    )
  }

  /** Convenience helper joining households, sanitized holidays, and raw (unimputed) weather. */
  def enrichAll(
      spark: SparkSession,
      dataPath: String,
      energyDF: DataFrame
  ): DataFrame = {
    val households = loadHouseholds(spark, dataPath)
    val holidays = loadHolidays(spark, dataPath)
    val weather = loadWeather(spark, dataPath)
    val withHH = joinHouseholds(energyDF, households)
    val withHol = joinHolidays(withHH, holidays)
    joinWeather(withHol, weather)
  }

  /**
   * Audit households present in raw block CSVs that were dropped after cleaning/feature filters
   * (e.g., < 337 valid observations required for lag_336).
   * Returns columns: LCLid, acorn_group, is_tou, raw_rows, valid_rows, raw_min_ts, raw_max_ts, drop_reason.
   */
  def droppedHouseholdReport(
      spark: SparkSession,
      dataPath: String,
      blockIds: Seq[String],
      afterDF: DataFrame
  ): DataFrame = {
    ensureUtc(spark)
    val dir = resolveBlockDir(dataPath)
    val files = blockIds.map { rawId =>
      val clean = rawId.trim
      val fileName = if (clean.endsWith(".csv")) clean else s"$clean.csv"
      val f = new File(dir, fileName)
      if (!f.exists() || !f.isFile) {
        throw new IllegalArgumentException(s"Block CSV not found: ${f.getAbsolutePath}")
      }
      f.getAbsolutePath
    }

    val schema = StructType(
      Array(
        StructField("LCLid", StringType, nullable = false),
        StructField("tstp", StringType, nullable = false),
        StructField("energy(kWh/hh)", DoubleType, nullable = true)
      )
    )

    val rawUnfiltered = spark.read
      .option("header", "true")
      .option("mode", "DROPMALFORMED")
      .schema(schema)
      .csv(files: _*)
      .withColumnRenamed("energy(kWh/hh)", "energy_kwh")
      .withColumn("timestamp", to_timestamp(col("tstp")))

    val households = loadHouseholds(spark, dataPath)
    val rawSummary = rawUnfiltered
      .groupBy("LCLid")
      .agg(
        count(lit(1)).alias("raw_rows"),
        sum(
          when(
            col("timestamp").isNotNull &&
              col("energy_kwh").isNotNull &&
              col("energy_kwh") >= 0.0 &&
              col("energy_kwh") < 5.0,
            lit(1L)
          ).otherwise(lit(0L))
        ).alias("valid_rows"),
        min(col("timestamp")).alias("raw_min_ts"),
        max(col("timestamp")).alias("raw_max_ts")
      )

    val keptIds = afterDF.select(col("LCLid")).distinct().withColumn("_kept", lit(1))

    rawSummary
      .join(keptIds, Seq("LCLid"), "left")
      .filter(col("_kept").isNull)
      .join(broadcast(households), Seq("LCLid"), "left")
      .withColumn("acorn_group", coalesce(col("acorn_group"), lit("Other")))
      .withColumn("is_tou", coalesce(col("is_tou"), lit(0.0)))
      .withColumn(
        "drop_reason",
        when(col("valid_rows") === 0L, lit("no_valid_readings"))
          .when(col("valid_rows") <= 336L, lit("insufficient_history_for_lag336"))
          .otherwise(lit("dropped_by_downstream_filter"))
      )
      .select(
        col("LCLid"),
        col("acorn_group"),
        col("is_tou"),
        col("raw_rows"),
        col("valid_rows"),
        col("raw_min_ts"),
        col("raw_max_ts"),
        col("drop_reason")
      )
      .orderBy(col("LCLid"))
  }
}
