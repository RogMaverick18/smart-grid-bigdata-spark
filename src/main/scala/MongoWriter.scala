import org.apache.spark.sql._
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

object MongoWriter {

  val DefaultDatabase = "smart_grid"
  val DefaultCollection = "predictions"

  /** Backward-compatible writer (single horizon=1, overwrite mode). */
  def write(predictions: DataFrame, mongoUri: String): Unit = {
    writeHorizon(predictions, mongoUri, horizon = 1, mode = "overwrite")
  }

  /** Persist multi-horizon predictions into MongoDB smart_grid.predictions (v4.1 schema).
    * Precomputes `is_breach_90`, `is_breach_95`, and `sq_error` for indexed Q3/Q4 queries.
    * Use mode="overwrite" on the first horizon (h=1) and mode="append" on
    * subsequent horizons so all horizons coexist cleanly without OOM.
    */
  def writeHorizon(
      predictions: DataFrame,
      mongoUri: String,
      horizon: Int,
      mode: String = "append",
      database: String = DefaultDatabase,
      collection: String = DefaultCollection,
      maxRows: Int = 0
  ): Long = {
    val cols = predictions.columns.toSet
    def optCol(name: String, dtype: DataType, defaultLit: Any = null): Column = {
      if (cols.contains(name)) col(name).cast(dtype)
      else lit(defaultLit).cast(dtype)
    }

    val actualColName = if (cols.contains(s"target_h$horizon")) s"target_h$horizon" else "energy_kwh"
    val base = if (maxRows > 0) predictions.limit(maxRows) else predictions

    val actualExpr = col(actualColName).cast(DoubleType)
    val predExpr = optCol("prediction", DoubleType, 0.0)
    val lo90Expr = optCol("lower_90", DoubleType, null)
    val hi90Expr = optCol("upper_90", DoubleType, null)
    val lo95Expr = optCol("lower_95", DoubleType, null)
    val hi95Expr = optCol("upper_95", DoubleType, null)

    val outputDF = base.select(
      lit(horizon).alias("horizon"),
      col("LCLid").alias("household_id"),
      col("timestamp"),
      actualExpr.alias("actual_kwh"),
      predExpr.alias("predicted_kwh"),
      optCol("pred_lr", DoubleType, null).alias("lr_prediction"),
      optCol("pred_rf", DoubleType, null).alias("rf_prediction"),
      optCol("pred_gbt", DoubleType, null).alias("gbt_prediction"),
      optCol("pred_global_nnls", DoubleType, null).alias("global_nnls_pred"),
      lo90Expr.alias("lower_90"),
      hi90Expr.alias("upper_90"),
      lo95Expr.alias("lower_95"),
      hi95Expr.alias("upper_95"),
      when(
        lo90Expr.isNotNull && hi90Expr.isNotNull,
        actualExpr < lo90Expr || actualExpr > hi90Expr
      ).otherwise(lit(false)).cast(BooleanType).alias("is_breach_90"),
      when(
        lo95Expr.isNotNull && hi95Expr.isNotNull,
        actualExpr < lo95Expr || actualExpr > hi95Expr
      ).otherwise(lit(false)).cast(BooleanType).alias("is_breach_95"),
      optCol("regime_id", StringType, "global").alias("regime_id"),
      optCol("acorn_group", StringType, "Unknown").alias("acorn_group"),
      optCol("is_tou", DoubleType, 0.0).alias("is_tou"),
      optCol("is_anomaly", IntegerType, 0).alias("is_anomaly"),
      optCol("hour", IntegerType, 0).alias("hour"),
      optCol("month", IntegerType, 1).alias("month"),
      optCol("dow", IntegerType, 1).alias("day_of_week"),
      optCol("is_weekend", DoubleType, 0.0).alias("is_weekend"),
      abs(actualExpr - predExpr).alias("absolute_error"),
      pow(actualExpr - predExpr, 2).alias("sq_error")
    )

    val rowCount = outputDF.count()

    outputDF.write
      .format("mongodb")
      .option("spark.mongodb.connection.uri", mongoUri)
      .option("database", database)
      .option("collection", collection)
      .mode(mode)
      .save()

    println(
      s"  MongoDB [$mode] horizon=h$horizon: wrote $rowCount records to $database.$collection"
    )
    rowCount
  }

  /** Create recommended v4.1 compound & covering indexes via the MongoDB Java driver.
    * Safe to call repeatedly (idempotent). Logs a warning instead of throwing if MongoDB is unreachable.
    */
  def createIndexes(
      mongoUri: String,
      database: String = DefaultDatabase,
      collection: String = DefaultCollection
  ): Boolean = {
    import com.mongodb.client.MongoClients
    import com.mongodb.client.model.Indexes
    var client: com.mongodb.client.MongoClient = null
    try {
      client = MongoClients.create(mongoUri)
      val coll = client.getDatabase(database).getCollection(collection)
      coll.createIndex(Indexes.ascending("household_id", "timestamp"))
      coll.createIndex(Indexes.ascending("horizon", "is_anomaly", "hour"))
      coll.createIndex(Indexes.ascending("horizon", "is_breach_95"))
      coll.createIndex(Indexes.ascending("horizon", "acorn_group", "is_tou", "regime_id", "sq_error"))
      println(s"  MongoDB v4.1 indexes ensured on $database.$collection")
      true
    } catch {
      case e: Exception =>
        println(s"  [WARN] Could not create MongoDB indexes at $mongoUri: ${e.getMessage}")
        false
    } finally {
      if (client != null) {
        try client.close() catch { case _: Exception => () }
      }
    }
  }

  /** Lightweight connectivity probe before attempting bulk MongoDB writes. */
  def isReachable(mongoUri: String): Boolean = {
    import com.mongodb.client.MongoClients
    import org.bson.Document
    var client: com.mongodb.client.MongoClient = null
    try {
      client = MongoClients.create(mongoUri)
      client.getDatabase("admin").runCommand(new Document("ping", 1))
      true
    } catch {
      case _: Exception => false
    } finally {
      if (client != null) {
        try client.close() catch { case _: Exception => () }
      }
    }
  }
}
