import java.io.File
import java.nio.file.{Files, Paths}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.storage.StorageLevel

object Main {

  val DefaultDataPath =
    "g:/Amrita Vishwa Vidyapeetham/Semester 6/Big Data/smart_grid_data"
  val DefaultMongoUri = "mongodb://localhost:27017"
  val Scale3Blocks: Seq[String] = Seq("block_2", "block_62", "block_78")

  case class RunConfig(
      dryRun: Boolean,
      master: String,
      runMode: String,
      blockList: Seq[String],
      resultsDir: String,
      dataPath: String,
      mongoUri: String,
      mongoDb: String,
      mongoCollection: String,
      writeMongo: Boolean,
      mongoMaxRows: Int,
      forceRerun: Boolean,
      interactive: Boolean,
      sparkMemory: String,
      shufflePartitions: String,
      localDir: String,
      cacheDir: String,
      dryRunHhPerBlock: Int,
      seed: Long
  )

  private def parseArgs(args: Array[String]): Map[String, String] = {
    val map = scala.collection.mutable.Map[String, String]()
    var i = 0
    while (i < args.length) {
      val a = args(i)
      if (a.startsWith("--") && a.contains("=")) {
        val idx = a.indexOf('=')
        map(a.substring(2, idx).trim.toUpperCase.replace('-', '_')) = a.substring(idx + 1).trim
      } else if (a.startsWith("--") && i + 1 < args.length) {
        map(a.substring(2).trim.toUpperCase.replace('-', '_')) = args(i + 1).trim
        i += 1
      } else if (a.contains("=")) {
        val idx = a.indexOf('=')
        map(a.substring(0, idx).trim.toUpperCase.replace('-', '_')) = a.substring(idx + 1).trim
      }
      i += 1
    }
    map.toMap
  }

  private def getParam(cli: Map[String, String], key: String, default: String): String = {
    cli.get(key)
      .orElse(sys.env.get(key))
      .filter(_.nonEmpty)
      .getOrElse(default)
  }

  private def getBool(cli: Map[String, String], key: String, default: Boolean): Boolean = {
    cli.get(key).orElse(sys.env.get(key)).map(_.trim.toLowerCase) match {
      case Some("true" | "1" | "yes" | "y")  => true
      case Some("false" | "0" | "no" | "n")  => false
      case _                                 => default
    }
  }

  private def parseConfig(args: Array[String]): RunConfig = {
    val cli = parseArgs(args)
    val dryRun = getBool(cli, "DRY_RUN", default = false)
    val master = getParam(cli, "MASTER", "local[*]")
    val runMode = getParam(cli, "RUN_MODE", "full").toLowerCase

    val defaultBlocks =
      if (dryRun) Scale3Blocks
      else DataLoader.PrimaryBlocks

    val blockList = cli.get("BLOCK_LIST").orElse(sys.env.get("BLOCK_LIST")) match {
      case Some(raw) if raw.trim.nonEmpty =>
        raw.split(",").map(_.trim).filter(_.nonEmpty).toSeq
      case _ => defaultBlocks
    }

    val defaultResultsDir = if (dryRun) "results_dryrun" else "results"
    val resultsDir = getParam(cli, "RESULTS_DIR", defaultResultsDir)
    val dataPath = getParam(cli, "DATA_PATH", DefaultDataPath)
    val mongoUri = getParam(cli, "MONGO_URI", DefaultMongoUri)
    val mongoDb = getParam(cli, "MONGO_DB", if (dryRun) "smart_grid_dryrun" else MongoWriter.DefaultDatabase)
    val mongoCollection = getParam(cli, "MONGO_COLLECTION", MongoWriter.DefaultCollection)
    val writeMongo = getBool(cli, "WRITE_MONGO", default = !dryRun)
    val mongoMaxRows = getParam(cli, "MONGO_MAX_ROWS", if (dryRun) "5000" else "250000").toInt
    val forceRerun = getBool(cli, "FORCE_RERUN", default = false)
    val interactive = getBool(cli, "INTERACTIVE", default = false)
    val sparkMemory = getParam(cli, "SPARK_MEM", "8g")
    val shufflePartitions = getParam(cli, "SHUFFLE_PARTITIONS", if (dryRun) "24" else "120")
    val localDir = getParam(cli, "SPARK_LOCAL_DIR", new File("spark-temp").getAbsolutePath)
    val cacheDir = getParam(cli, "CACHE_DIR", new File("spark-temp").getAbsolutePath)
    val dryRunHhPerBlock = getParam(cli, "DRY_RUN_HH_PER_BLOCK", if (dryRun) "6" else "0").toInt
    val seed = getParam(cli, "SEED", "42").toLong

    RunConfig(
      dryRun = dryRun,
      master = master,
      runMode = runMode,
      blockList = blockList,
      resultsDir = resultsDir,
      dataPath = dataPath,
      mongoUri = mongoUri,
      mongoDb = mongoDb,
      mongoCollection = mongoCollection,
      writeMongo = writeMongo,
      mongoMaxRows = mongoMaxRows,
      forceRerun = forceRerun,
      interactive = interactive,
      sparkMemory = sparkMemory,
      shufflePartitions = shufflePartitions,
      localDir = localDir,
      cacheDir = cacheDir,
      dryRunHhPerBlock = dryRunHhPerBlock,
      seed = seed
    )
  }

  private def buildSpark(cfg: RunConfig): SparkSession = {
    new File(cfg.localDir).mkdirs()
    new File(cfg.cacheDir).mkdirs()
    val spark = SparkSession
      .builder()
      .appName(s"SmartGridEnsemble-v4-${cfg.runMode}")
      .master(cfg.master)
      .config("spark.driver.memory", cfg.sparkMemory)
      .config("spark.executor.memory", cfg.sparkMemory)
      .config("spark.sql.shuffle.partitions", cfg.shufflePartitions)
      .config("spark.sql.session.timeZone", "UTC")
      .config("spark.local.dir", cfg.localDir)
      .config("spark.mongodb.connection.uri", cfg.mongoUri)
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    spark
  }

  private def parseCoresFromMaster(master: String): Int = {
    val m = master.trim.toLowerCase
    val rx = """local\[(\*|\d+)\]""".r
    m match {
      case rx("*") => Runtime.getRuntime.availableProcessors()
      case rx(n)   => n.toInt
      case "local" => 1
      case _       => Runtime.getRuntime.availableProcessors()
    }
  }

  private def allExist(resultsDir: String, files: String*): Boolean =
    files.forall(f => Files.exists(Paths.get(resultsDir, f)))

  private def isWinutilsOrNativeIoError(t: Throwable): Boolean = {
    var cur: Throwable = t
    while (cur != null) {
      val msg = Option(cur.getMessage).getOrElse("").toLowerCase
      val cls = cur.getClass.getName.toLowerCase
      if (
        cls.contains("unsatisfiedlinkerror") ||
        msg.contains("winutils") ||
        msg.contains("hadoop.home") ||
        msg.contains("hadoop_home") ||
        msg.contains("nativeio") ||
        msg.contains("could not locate executable")
      ) return true
      cur = cur.getCause
    }
    false
  }

  private def cachePathFor(cfg: RunConfig): String = {
    val tag =
      if (cfg.dryRun) {
        s"dryrun_${cfg.blockList.length}b_hh${cfg.dryRunHhPerBlock}"
      } else if (cfg.blockList == DataLoader.PrimaryBlocks) {
        "6b"
      } else if (cfg.blockList == DataLoader.ExtendedBlocks) {
        "12b"
      } else {
        s"${cfg.blockList.length}b_${math.abs(cfg.blockList.mkString(",").hashCode)}"
      }
    new File(cfg.cacheDir, s"v41_features_$tag.parquet").getAbsolutePath
  }

  private def balancedDryRunHouseholdSubset(
      spark: SparkSession,
      df: DataFrame,
      hhPerBlock: Int
  ): DataFrame = {
    if (hhPerBlock <= 0) return df
    val perTou = math.max(1, hhPerBlock / 2)
    val perStd = math.max(1, hhPerBlock - perTou)
    val hhSummary = df
      .select("LCLid", "acorn_group", "is_tou")
      .distinct()
      .orderBy("acorn_group", "is_tou", "LCLid")

    import spark.implicits._
    val picked = hhSummary
      .collect()
      .groupBy(r => (r.getString(1), r.getDouble(2)))
      .flatMap { case ((_, isTou), rows) =>
        val limit = if (isTou >= 0.5) perTou else perStd
        rows.take(limit).map(_.getString(0))
      }
      .toSeq
      .distinct

    println(f"  [DRY_RUN] Selected ${picked.length} balanced households across ACORN x ToU (target ~$hhPerBlock/block)")
    val pickedDF = picked.toDF("LCLid")
    df.join(broadcast(pickedDF), Seq("LCLid"), "inner")
  }

  /** Builds pre-split engineered DataFrame (NO weather imputation, NO IQR fitting — strictly causal!).
    * Persists/reuses Parquet snapshot when winutils.exe is available, with graceful in-memory fallback.
    */
  private def loadOrBuildFeatures(
      spark: SparkSession,
      cfg: RunConfig
  ): (DataFrame, Boolean, Double) = {
    val path = cachePathFor(cfg)
    val cacheFile = new File(path)
    val hasSuccess = new File(cacheFile, "_SUCCESS").exists()

    if (hasSuccess && !cfg.forceRerun) {
      val t0 = System.nanoTime()
      try {
        println(s"  [CACHE HIT] Loading pre-split feature Parquet: $path")
        val cached = spark.read.parquet(path).persist(StorageLevel.MEMORY_AND_DISK)
        val n = cached.count()
        val dt = (System.nanoTime() - t0) / 1e9
        println(f"  [CACHE HIT] Loaded $n%,d rows in $dt%.1f s")
        return (cached, true, dt)
      } catch {
        case e: Throwable if isWinutilsOrNativeIoError(e) =>
          println(s"  [WARN] Parquet read unavailable on Windows (${e.getMessage}); rebuilding in memory.")
        case e: Throwable =>
          println(s"  [WARN] Parquet cache read failed (${e.getMessage}); rebuilding.")
      }
    }

    val t0 = System.nanoTime()
    println(s"  [PREP] Loading ${cfg.blockList.length} blocks: ${cfg.blockList.mkString(", ")}")
    val rawDF = DataLoader.loadBlocks(spark, cfg.dataPath, cfg.blockList)
    val rawCount = rawDF.count()
    val t1 = System.nanoTime()
    println(f"  [PREP] Ingested $rawCount%,d raw rows (${(t1 - t0) / 1e9}%.1f s)")

    println("  [PREP] Joining households, sanitized UK bank holidays, and weather (NO imputation)...")
    val householdsDF = DataLoader.loadHouseholds(spark, cfg.dataPath)
    val holidaysDF = DataLoader.loadHolidays(spark, cfg.dataPath)
    val weatherDF = DataLoader.loadWeather(spark, cfg.dataPath)
    val enrichedBase = DataLoader.joinWeather(
      DataLoader.joinHolidays(
        DataLoader.joinHouseholds(rawDF, householdsDF),
        holidaysDF
      ),
      weatherDF
    )
    val enrichedDF =
      if (cfg.dryRun && cfg.dryRunHhPerBlock > 0)
        balancedDryRunHouseholdSubset(spark, enrichedBase, cfg.dryRunHhPerBlock)
      else
        enrichedBase
    val t2 = System.nanoTime()
    println(f"  [PREP] Enrichment join complete (${(t2 - t1) / 1e9}%.1f s)")

    println("  [PREP] Engineering strictly causal features + multi-horizon targets...")
    val featDF = FeatureEngineering.engineer(enrichedDF, cacheResult = false)
    val t3 = System.nanoTime()

    println("  [PREP] Computing strictly causal rolling MAD anomaly flag (rowsBetween(-336, -1))...")
    val withMad = AnomalyDetection.flagCausalRollingMAD(featDF)
    val readyPreSplit = withMad.persist(StorageLevel.MEMORY_AND_DISK)
    val featCount = readyPreSplit.count()
    val t4 = System.nanoTime()
    println(f"  [PREP] Feature + causal MAD complete: $featCount%,d rows (feat+MAD: ${(t4 - t2) / 1e9}%.1f s)")

    // Attempt Parquet snapshot write; fall back cleanly if Windows winutils.exe is missing
    try {
      val tw0 = System.nanoTime()
      readyPreSplit.write.mode("overwrite").parquet(path)
      val tw1 = System.nanoTime()
      println(f"  [CACHE SAVE] Wrote Parquet snapshot to $path (${(tw1 - tw0) / 1e9}%.1f s)")
    } catch {
      case e: Throwable if isWinutilsOrNativeIoError(e) =>
        println(s"  [WARN] Skipping Parquet cache save (missing winutils.exe/NativeIO on Windows); continuing with in-memory cache.")
      case e: Throwable =>
        println(s"  [WARN] Could not write Parquet cache ($path): ${e.getMessage}; continuing with in-memory cache.")
    }

    val totalPrepS = (System.nanoTime() - t0) / 1e9
    (readyPreSplit, false, totalPrepS)
  }

  /** Performs leak-free 4-way chronological split (70/5/5/20), fits weather means + IQR fences + KMeans strictly on trainDF. */
  private def prepareLeakFreeSplit(
      preSplitDF: DataFrame,
      expCfg: ExperimentConfig
  ): (ChronoSplit, HouseholdRegimeModel, WeatherMeans) = {
    val t0 = System.nanoTime()
    val splitRaw = EnsembleModels.chronologicalSplit(preSplitDF)

    val weatherMeans = DataLoader.fitWeatherMeans(splitRaw.train)
    println(
      f"  [SPLIT] Train-only weather means: temp=${weatherMeans.temperature}%.2f, " +
        f"hum=${weatherMeans.humidity}%.3f, wind=${weatherMeans.windSpeed}%.2f, appT=${weatherMeans.apparentTemperature}%.2f"
    )

    val trainImp = DataLoader.applyWeatherImputation(splitRaw.train, weatherMeans)
    val valBlendImp = DataLoader.applyWeatherImputation(splitRaw.valBlend, weatherMeans)
    val valCalImp = DataLoader.applyWeatherImputation(splitRaw.valCal, weatherMeans)
    val testImp = DataLoader.applyWeatherImputation(splitRaw.test, weatherMeans)

    val iqrStats = AnomalyDetection.fitIqrStats(trainImp).persist(StorageLevel.MEMORY_AND_DISK)
    val hhCount = iqrStats.count()
    println(f"  [SPLIT] Fitted train-only IQR fences for $hhCount households")

    val trainClean = AnomalyDetection.applyIqrFences(trainImp, iqrStats, winsorize = false)
      .persist(StorageLevel.MEMORY_AND_DISK)
    val valBlendClean = AnomalyDetection.applyIqrFences(valBlendImp, iqrStats, winsorize = false)
      .persist(StorageLevel.MEMORY_AND_DISK)
    val valCalClean = AnomalyDetection.applyIqrFences(valCalImp, iqrStats, winsorize = false)
      .persist(StorageLevel.MEMORY_AND_DISK)
    val testClean = AnomalyDetection.applyIqrFences(testImp, iqrStats, winsorize = false)
      .persist(StorageLevel.MEMORY_AND_DISK)

    val nTrain = trainClean.count()
    val nValBlend = valBlendClean.count()
    val nValCal = valCalClean.count()
    val nTest = testClean.count()
    val nAnomIqrTrain = trainClean.filter(col("is_anomaly") === 1).count()
    val nAnomMadTrain =
      if (trainClean.columns.contains("is_anomaly_mad")) trainClean.filter(col("is_anomaly_mad") === 1).count()
      else 0L
    iqrStats.unpersist()

    println(
      f"  [SPLIT] 70/5/5/20 rows: train=$nTrain%,d (ts <= ${splitRaw.ts70}), " +
        f"valBlend=$nValBlend%,d (ts <= ${splitRaw.ts75}), " +
        f"valCal=$nValCal%,d (ts <= ${splitRaw.ts80}), test=$nTest%,d"
    )
    println(
      f"  [SPLIT] Train anomalies: IQR=$nAnomIqrTrain%,d (${nAnomIqrTrain.toDouble / math.max(1L, nTrain) * 100}%.2f%%), " +
        f"CausalMAD=$nAnomMadTrain%,d (${nAnomMadTrain.toDouble / math.max(1L, nTrain) * 100}%.2f%%)"
    )

    val regimeModel = EnsembleModels.fitHouseholdRegimes(trainClean, k = expCfg.kClusters, seed = expCfg.seed)
    val dt = (System.nanoTime() - t0) / 1e9
    println(f"  [SPLIT] Leak-free 4-way split + weather + IQR + KMeans ready (${dt}%.1f s)")

    val split = ChronoSplit(
      train = trainClean,
      valBlend = valBlendClean,
      valCal = valCalClean,
      test = testClean,
      ts70Epoch = splitRaw.ts70Epoch,
      ts75Epoch = splitRaw.ts75Epoch,
      ts80Epoch = splitRaw.ts80Epoch,
      ts70 = splitRaw.ts70,
      ts75 = splitRaw.ts75,
      ts80 = splitRaw.ts80
    )
    (split, regimeModel, weatherMeans)
  }

  /** Apples-to-apples 3-block Spark parity runner (matches sklearn block_2, block_62, block_78 RF(20,8) + LR). */
  private def runSpark3bParityMode(spark: SparkSession, cfg: RunConfig): Unit = {
    val expCfg = ExperimentConfig(
      resultsDir = cfg.resultsDir,
      horizons = Seq(1),
      dryRun = cfg.dryRun,
      seed = cfg.seed
    )
    new File(cfg.resultsDir).mkdirs()
    val blocks = Scale3Blocks
    println()
    println("=" * 78)
    println(s"  SPARK 3-BLOCK PARITY RUN (blocks=${blocks.mkString(",")}, dryRun=${cfg.dryRun})")
    println("=" * 78)

    val t0 = System.nanoTime()
    val rawDF = DataLoader.loadBlocks(spark, cfg.dataPath, blocks)
    val hhDF = DataLoader.loadHouseholds(spark, cfg.dataPath)
    val holDF = DataLoader.loadHolidays(spark, cfg.dataPath)
    val wDF = DataLoader.loadWeather(spark, cfg.dataPath)
    val joinedBase = DataLoader.joinWeather(
      DataLoader.joinHolidays(DataLoader.joinHouseholds(rawDF, hhDF), holDF),
      wDF
    )
    val joined =
      if (cfg.dryRun && cfg.dryRunHhPerBlock > 0)
        balancedDryRunHouseholdSubset(spark, joinedBase, cfg.dryRunHhPerBlock)
      else joinedBase
    val featDF = FeatureEngineering.engineer(joined, cacheResult = false).persist(StorageLevel.MEMORY_AND_DISK)
    val featCount = featDF.count()
    val splitQuick = EnsembleModels.chronologicalSplit(featDF)
    val wMeans = DataLoader.fitWeatherMeans(splitQuick.train)
    val readyDF = DataLoader.applyWeatherImputation(featDF, wMeans).persist(StorageLevel.MEMORY_AND_DISK)
    readyDF.count()
    val etlS = (System.nanoTime() - t0) / 1e9
    featDF.unpersist()
    println(f"  [PARITY] Prepared $featCount%,d rows in $etlS%.1f s")

    try {
      EnsembleModels.runSpark3bParity(readyDF, expCfg, etlSeconds = etlS)
    } finally {
      readyDF.unpersist()
    }
  }

  private def runScaleBlocks(spark: SparkSession, cfg: RunConfig): Unit = {
    val outPath = new File(cfg.resultsDir, "scalability_blocks.csv").getAbsolutePath
    val header = Seq(
      "n_blocks", "blocks", "rows", "ingest_s", "join_s", "feat_s",
      "anomaly_s", "total_s", "rows_per_sec", "master", "shuffle_partitions", "dry_run"
    )
    val tiers: Seq[Seq[String]] =
      if (cfg.dryRun) Seq(Seq("block_2"), Scale3Blocks)
      else Seq(Seq("block_2"), Scale3Blocks, DataLoader.PrimaryBlocks, DataLoader.ExtendedBlocks)

    println()
    println("=" * 78)
    println(s"  SCALABILITY BENCHMARK: BLOCKS (dryRun=${cfg.dryRun}, master=${cfg.master})")
    println("=" * 78)

    val rowsBuf = scala.collection.mutable.ArrayBuffer[Seq[Any]]()
    val householdsDF = DataLoader.loadHouseholds(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    val holidaysDF = DataLoader.loadHolidays(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    val weatherDF = DataLoader.loadWeather(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    householdsDF.count(); holidaysDF.count(); weatherDF.count()

    try {
      tiers.foreach { blocks =>
        val (nRows, ingestS, joinS, featS, anomS, totalS, rps) =
          benchmarkOneBlockSet(spark, cfg, blocks, householdsDF, holidaysDF, weatherDF)
        rowsBuf += Seq(
          blocks.length, blocks.mkString(";"), nRows,
          ingestS, joinS, featS, anomS, totalS, rps,
          cfg.master, cfg.shufflePartitions, cfg.dryRun
        )
        println(
          f"  blocks=${blocks.length}%-2d rows=$nRows%,10d ingest=$ingestS%6.1fs join=$joinS%5.1fs " +
            f"feat=$featS%6.1fs anom=$anomS%6.1fs total=$totalS%6.1fs rps=$rps%,.0f"
        )
      }
      Evaluator.writeCsv(outPath, header, rowsBuf)
      println(s"  Saved $outPath")
    } finally {
      householdsDF.unpersist()
      holidaysDF.unpersist()
      weatherDF.unpersist()
    }
  }

  private def runScaleCores(spark: SparkSession, cfg: RunConfig): Unit = {
    val outPath = new File(cfg.resultsDir, "scalability_cores.csv").getAbsolutePath
    val header = Seq(
      "master", "cores", "n_blocks", "blocks", "rows", "ingest_s", "join_s",
      "feat_s", "anomaly_s", "total_s", "rows_per_sec", "shuffle_partitions", "dry_run"
    )
    val cores = parseCoresFromMaster(cfg.master)
    val blocks = Scale3Blocks

    println()
    println("=" * 78)
    println(s"  SCALABILITY BENCHMARK: CORES (master=${cfg.master}, cores=$cores, blocks=${blocks.mkString(",")})")
    println("=" * 78)

    val householdsDF = DataLoader.loadHouseholds(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    val holidaysDF = DataLoader.loadHolidays(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    val weatherDF = DataLoader.loadWeather(spark, cfg.dataPath).persist(StorageLevel.MEMORY_AND_DISK)
    householdsDF.count(); holidaysDF.count(); weatherDF.count()

    try {
      val (nRows, ingestS, joinS, featS, anomS, totalS, rps) =
        benchmarkOneBlockSet(spark, cfg, blocks, householdsDF, holidaysDF, weatherDF)
      val row = Seq(
        cfg.master, cores, blocks.length, blocks.mkString(";"), nRows,
        ingestS, joinS, featS, anomS, totalS, rps,
        cfg.shufflePartitions, cfg.dryRun
      )
      if (cfg.forceRerun && cores == 1) {
        Evaluator.writeCsv(outPath, header, Seq(row))
      } else {
        Evaluator.appendCsvRow(outPath, header, row)
      }
      println(
        f"  master=${cfg.master}%-10s cores=$cores%-2d rows=$nRows%,10d ingest=$ingestS%6.1fs join=$joinS%5.1fs " +
          f"feat=$featS%6.1fs anom=$anomS%6.1fs total=$totalS%6.1fs rps=$rps%,.0f"
      )
      println(s"  Appended row to $outPath")
    } finally {
      householdsDF.unpersist()
      holidaysDF.unpersist()
      weatherDF.unpersist()
    }
  }

  private def benchmarkOneBlockSet(
      spark: SparkSession,
      cfg: RunConfig,
      blocks: Seq[String],
      householdsDF: DataFrame,
      holidaysDF: DataFrame,
      weatherDF: DataFrame
  ): (Long, Double, Double, Double, Double, Double, Double) = {
    val t0 = System.nanoTime()
    spark.sparkContext.setJobDescription(s"Scale ingest ${blocks.length}b")
    val rawDF = DataLoader.loadBlocks(spark, cfg.dataPath, blocks).persist(StorageLevel.MEMORY_AND_DISK)
    val rawCount = rawDF.count()
    val t1 = System.nanoTime()

    spark.sparkContext.setJobDescription(s"Scale join ${blocks.length}b")
    val joinedBase = DataLoader.joinWeather(
      DataLoader.joinHolidays(
        DataLoader.joinHouseholds(rawDF, householdsDF),
        holidaysDF
      ),
      weatherDF
    )
    val joinedRaw =
      if (cfg.dryRun && cfg.dryRunHhPerBlock > 0)
        balancedDryRunHouseholdSubset(spark, joinedBase, cfg.dryRunHhPerBlock)
      else joinedBase
    val joinedDF = joinedRaw.persist(StorageLevel.MEMORY_AND_DISK)
    val joinedCount = joinedDF.count()
    val t2 = System.nanoTime()
    rawDF.unpersist()

    spark.sparkContext.setJobDescription(s"Scale feat ${blocks.length}b")
    val featDF = FeatureEngineering.engineer(joinedDF, cacheResult = false).persist(StorageLevel.MEMORY_AND_DISK)
    val featCount = featDF.count()
    val t3 = System.nanoTime()
    joinedDF.unpersist()

    spark.sparkContext.setJobDescription(s"Scale anomaly ${blocks.length}b")
    // Strictly causal anomaly timing: train-slice IQR fit/apply + causal rolling MAD
    val splitQuick = EnsembleModels.chronologicalSplit(featDF)
    val iqrStats = AnomalyDetection.fitIqrStats(splitQuick.train).persist(StorageLevel.MEMORY_AND_DISK)
    iqrStats.count()
    val withIqr = AnomalyDetection.applyIqrFences(featDF, iqrStats, winsorize = false)
    val withMad = AnomalyDetection.flagCausalRollingMAD(withIqr)
    val finalCount = withMad.count()
    val t4 = System.nanoTime()
    iqrStats.unpersist()
    featDF.unpersist()

    val ingestS = (t1 - t0) / 1e9
    val joinS = (t2 - t1) / 1e9
    val featS = (t3 - t2) / 1e9
    val anomS = (t4 - t3) / 1e9
    val totalS = (t4 - t0) / 1e9
    val effectiveRows = if (cfg.dryRun && cfg.dryRunHhPerBlock > 0) finalCount else math.max(rawCount, math.max(joinedCount, featCount))
    val rps = if (totalS > 0.0) effectiveRows.toDouble / totalS else 0.0
    (effectiveRows, ingestS, joinS, featS, anomS, totalS, rps)
  }

  private def runExperimentSuite(spark: SparkSession, cfg: RunConfig): Unit = {
    val suiteStart = System.nanoTime()
    val expCfg = ExperimentConfig(
      resultsDir = cfg.resultsDir,
      horizons = Seq(1, 2, 12, 48),
      dryRun = cfg.dryRun,
      seed = cfg.seed
    )
    new File(cfg.resultsDir).mkdirs()

    val timings = scala.collection.mutable.ListBuffer[(String, Double)]()
    val (preSplitDF, cacheHit, prepS) = loadOrBuildFeatures(spark, cfg)
    timings += ((if (cacheHit) "prep_cache_load" else "prep_build", prepS))

    // Deterministic household-drop audit (Item 3d: explains 300 -> 299 households)
    if (!cfg.dryRun || cfg.dryRunHhPerBlock <= 0) {
      val dropPath = new File(cfg.resultsDir, "dropped_households.csv").getAbsolutePath
      try {
        val droppedDF = DataLoader.droppedHouseholdReport(spark, cfg.dataPath, cfg.blockList, preSplitDF)
        val nDropped = Evaluator.writeDataFrameToCsv(droppedDF, dropPath)
        println(s"  [AUDIT] Dropped households logged: $nDropped -> $dropPath")
      } catch {
        case e: Throwable =>
          println(s"  [WARN] Could not write dropped_households.csv: ${e.getMessage}")
      }
    }

    if (cfg.runMode == "prep") {
      preSplitDF.unpersist()
      printTimingSummary(timings, (System.nanoTime() - suiteStart) / 1e9)
      return
    }

    val ts0 = System.nanoTime()
    val (split, regimeModel, _) = prepareLeakFreeSplit(preSplitDF, expCfg)
    val splitS = (System.nanoTime() - ts0) / 1e9
    timings += (("split_iqr_kmeans", splitS))
    preSplitDF.unpersist()

    val featureGroups = EnsembleModels.DefaultFeatureGroups
    var mainSummary: Map[Int, Map[String, PointMetrics]] = Map.empty

    val shouldRunMain = cfg.runMode == "full" || cfg.runMode == "main"
    val shouldRunBaselines = cfg.runMode == "full" || cfg.runMode == "baselines"
    val shouldRunAblation = cfg.runMode == "full" || cfg.runMode == "ablation"
    val shouldRunAnomaly = cfg.runMode == "full" || cfg.runMode == "anomaly"
    val shouldRunCrossAcorn = cfg.runMode == "full" || cfg.runMode == "cross_acorn"
    val shouldRunMultiSeed = cfg.runMode == "full" || cfg.runMode == "multiseed"

    val mongoOnline = cfg.writeMongo && shouldRunMain && MongoWriter.isReachable(cfg.mongoUri)
    if (cfg.writeMongo && shouldRunMain && !mongoOnline) {
      println(s"  [WARN] MongoDB unreachable at ${cfg.mongoUri}; skipping MongoDB persistence.")
    }

    val mongoCallback: Option[(Int, DataFrame) => Unit] =
      if (mongoOnline) {
        Some { (h: Int, predsDF: DataFrame) =>
          val mode = if (h == expCfg.horizons.head) "overwrite" else "append"
          MongoWriter.writeHorizon(
            predsDF,
            cfg.mongoUri,
            horizon = h,
            mode = mode,
            database = cfg.mongoDb,
            collection = cfg.mongoCollection,
            maxRows = cfg.mongoMaxRows
          )
        }
      } else None

    try {
      // 1. Main multi-horizon suite
      if (shouldRunMain) {
        val mainDone = allExist(
          cfg.resultsDir,
          "main_multi_horizon.csv",
          "feature_importances.csv",
          "regime_weights.json",
          "conformal_coverage.csv",
          "error_decomposition.csv",
          "residuals_h1.csv",
          "residuals_h2.csv",
          "residuals_h12.csv",
          "residuals_h48.csv",
          "household_rmse_h1.csv",
          "household_rmse_h2.csv",
          "household_rmse_h12.csv",
          "household_rmse_h48.csv"
        )
        if (mainDone && !cfg.forceRerun) {
          println("  [SKIP] main stage checkpoints already exist (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          mainSummary = EnsembleModels.runMainMultiHorizon(
            split, regimeModel, featureGroups, expCfg, onHorizonPreds = mongoCallback
          )
          if (mongoOnline) {
            MongoWriter.createIndexes(cfg.mongoUri, cfg.mongoDb, cfg.mongoCollection)
          }
          timings += (("main_multi_horizon", (System.nanoTime() - t0) / 1e9))
        }
      }

      // 2. Fair same-split baselines
      if (shouldRunBaselines) {
        if (allExist(cfg.resultsDir, "baselines.csv") && !cfg.forceRerun) {
          println("  [SKIP] baselines.csv already exists (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          EnsembleModels.runBaselines(split, expCfg, mainSummary = mainSummary)
          timings += (("baselines", (System.nanoTime() - t0) / 1e9))
        }
      }

      // 3. Incremental ablation ladder
      if (shouldRunAblation) {
        if (allExist(cfg.resultsDir, "ablation_ladder.csv") && !cfg.forceRerun) {
          println("  [SKIP] ablation_ladder.csv already exists (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          EnsembleModels.runAblationLadder(split, regimeModel, featureGroups, expCfg, horizons = Seq(1, 48))
          timings += (("ablation_ladder", (System.nanoTime() - t0) / 1e9))
        }
      }

      // 4. Anomaly coupling experiment
      if (shouldRunAnomaly) {
        if (allExist(cfg.resultsDir, "anomaly_forecast_impact.csv") && !cfg.forceRerun) {
          println("  [SKIP] anomaly_forecast_impact.csv already exists (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          EnsembleModels.runAnomalyCoupling(split, regimeModel, featureGroups, expCfg, horizons = Seq(1, 48))
          timings += (("anomaly_coupling", (System.nanoTime() - t0) / 1e9))
        }
      }

      // 5. Cross-ACORN generalization (Adversity strictly held out)
      if (shouldRunCrossAcorn) {
        if (allExist(cfg.resultsDir, "cross_acorn.csv") && !cfg.forceRerun) {
          println("  [SKIP] cross_acorn.csv already exists (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          EnsembleModels.runCrossAcorn(split, featureGroups, expCfg, horizons = Seq(1, 48))
          timings += (("cross_acorn", (System.nanoTime() - t0) / 1e9))
        }
      }

      // 6. Multi-seed stability
      if (shouldRunMultiSeed) {
        if (allExist(cfg.resultsDir, "multiseed_stats.csv") && !cfg.forceRerun) {
          println("  [SKIP] multiseed_stats.csv already exists (set FORCE_RERUN=true to rerun).")
        } else {
          val t0 = System.nanoTime()
          EnsembleModels.runMultiSeed(
            split, regimeModel, featureGroups, expCfg,
            mainSummary = mainSummary,
            seeds = Seq(42L, 123L, 2025L),
            horizons = Seq(1, 48)
          )
          timings += (("multiseed", (System.nanoTime() - t0) / 1e9))
        }
      }
    } finally {
      split.train.unpersist()
      split.valBlend.unpersist()
      split.valCal.unpersist()
      split.test.unpersist()
    }

    printTimingSummary(timings, (System.nanoTime() - suiteStart) / 1e9)
  }

  private def printTimingSummary(timings: Seq[(String, Double)], totalS: Double): Unit = {
    println()
    println("=" * 70)
    println("  V4 PIPELINE TIMING SUMMARY")
    println("=" * 70)
    timings.foreach { case (stage, secs) =>
      println(f"  $stage%-28s ${secs}%8.1f s  (${secs / 60.0}%5.2f min)")
    }
    println("-" * 70)
    println(f"  ${"TOTAL"}%-28s ${totalS}%8.1f s  (${totalS / 60.0}%5.2f min)")
    println("=" * 70)
  }

  def main(args: Array[String]): Unit = {
    val cfg = parseConfig(args)
    println("=" * 78)
    println(s"  SMART GRID SPARK v4.1 ORCHESTRATOR")
    println(s"  RUN_MODE=${cfg.runMode} | DRY_RUN=${cfg.dryRun} | MASTER=${cfg.master}")
    println(s"  BLOCKS (${cfg.blockList.length})=${cfg.blockList.mkString(",")}")
    println(s"  RESULTS_DIR=${cfg.resultsDir} | FORCE_RERUN=${cfg.forceRerun} | MEM=${cfg.sparkMemory} | PARTITIONS=${cfg.shufflePartitions}")
    println(s"  WRITE_MONGO=${cfg.writeMongo} (${cfg.mongoDb}.${cfg.mongoCollection}, maxRows=${cfg.mongoMaxRows}) | INTERACTIVE=${cfg.interactive}")
    println("=" * 78)

    val spark = buildSpark(cfg)
    try {
      cfg.runMode match {
        case "scale_blocks"    => runScaleBlocks(spark, cfg)
        case "scale_cores"     => runScaleCores(spark, cfg)
        case "spark_3b_parity" => runSpark3bParityMode(spark, cfg)
        case "full" | "prep" | "main" | "baselines" | "ablation" | "anomaly" | "cross_acorn" | "multiseed" =>
          runExperimentSuite(spark, cfg)
        case other =>
          throw new IllegalArgumentException(
            s"Unknown RUN_MODE='$other'. Expected: full|prep|main|baselines|ablation|anomaly|cross_acorn|multiseed|spark_3b_parity|scale_blocks|scale_cores"
          )
      }

      if (cfg.interactive && System.console() != null) {
        println("  Press ENTER to stop Spark and exit...")
        scala.io.StdIn.readLine()
      }
    } finally {
      spark.stop()
    }
  }
}
