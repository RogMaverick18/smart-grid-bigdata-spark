import org.apache.spark.ml.evaluation.RegressionEvaluator
import org.apache.spark.sql._

object Evaluator {

  def evaluate(predictions: DataFrame, label: String = "energy_kwh"): Unit = {

    val sc = predictions.sparkSession.sparkContext

    def metrics(predCol: String): (Double, Double, Double) = {
      val eval = new RegressionEvaluator()
        .setLabelCol(label)
        .setPredictionCol(predCol)
      val rmse = eval.setMetricName("rmse").evaluate(predictions)
      val mae = eval.setMetricName("mae").evaluate(predictions)
      val r2 = eval.setMetricName("r2").evaluate(predictions)
      (rmse, mae, r2)
    }

    // =============================================
    // ABLATION STUDY — Individual Model Performance
    // =============================================
    println()
    println("=" * 65)
    println("  ABLATION STUDY — Individual vs Ensemble Performance")
    println("=" * 65)
    println(f"  ${"Model"}%-25s ${"RMSE"}%10s ${"MAE"}%10s ${"R²"}%10s")
    println("-" * 65)

    val modelConfigs = Seq(
      ("pred_lr",    "Linear Regression"),
      ("pred_rf",    "Random Forest"),
      ("pred_gbt",   "Gradient Boosted Trees"),
      ("prediction", "Weighted Ensemble")
    )

    modelConfigs.foreach { case (predCol, name) =>
      sc.setJobDescription(s"Step 5: Evaluating $name")
      val (rmse, mae, r2) = metrics(predCol)
      println(f"  $name%-25s ${rmse}%10.4f ${mae}%10.4f ${r2}%10.4f")
    }

    println("-" * 65)
    println(f"  ${"Base Paper (Reference)"}%-25s ${"0.3729"}%10s ${"-"}%10s ${"-"}%10s")
    println("=" * 65)
    println()
  }
}
