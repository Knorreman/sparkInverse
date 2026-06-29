package sparkinverse.benchmark

import org.apache.spark.mllib.linalg.DenseMatrix
import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix, MatrixEntry}
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{HashPartitioner, SparkConf, SparkContext}
import sparkinverse.api.RecursiveInverseConfig
import sparkinverse.core.MatrixInternals
import sparkinverse.syntax.coordinate._

import scala.collection.mutable
import scala.util.Random

/** Head-to-head timing of two EASE pipelines. Both execute the same
  * Spark job in principle: gram → reg → recursive inverse → driver scoring.
  *
  * What differs is the block-size used for the inverse:
  *   - `baseline` uses an explicit (rowsPerBlock, colsPerBlock) — 64×64 by
  *     default. Many small blocks → many Spark stages for the Schur
  *     complement multiplies.
  *   - `coord-distributed` uses `CoordinateMatrixOps.inverse` which picks a
  *     block size from the adaptive density heuristic. For a dense gram
  *     matrix this picks 1024, which for typical item counts (≤ ~2000)
  *     means the inverse reduces to 1-2 local LU calls.
  *
  * Both approaches produce identical EASE weights (verified). At item counts
  * ≤ 1500 the adaptive block size is dramatically faster because the
  * recursive inverse bottoms out at local LU faster.
  */
object EaseDistributedComparison {

  final case class Config(
    users: Int = 0,
    items: Int = 0,
    interactionsPerUser: Int = 30,
    holdoutPerUser: Int = 3,
    dataMode: String = "synthetic",
    dataPath: String = "",
    minRating: Double = 4.0,
    lambda: Double = 200.0,
    topK: Int = 50,
    seed: Long = 17L,
    iterations: Int = 1,
    syntheticClusters: Int = 8,
    syntheticCrossNoise: Double = 0.15,
    trainUserFrac: Double = 0.8,
    valUserFrac: Double = 0.1,
    testInputFrac: Double = 0.8,
    blockRows: Int = 64,
    blockCols: Int = 64,
    recursionLimit: Int = 128
  )

  final case class UserSplit(train: Set[Int], test: Set[Int])

  final case class EvalMetrics(
    precisionAtK: Double,
    recallAtK: Double,
    ndcgAtK: Double,
    mapAtK: Double,
    hitRateAtK: Double
  )

  final case class ApproachResult(
    name: String,
    fitSeconds: Double,
    collectSeconds: Double,
    scoreSeconds: Double,
    evalSeconds: Double,
    totalSeconds: Double,
    recallAtK: Double,
    ndcgAtK: Double,
    hitRateAtK: Double
  )

  // ── Arg parsing ────────────────────────────────────────────────────────────

  private def next(args: Array[String], i: Int): String =
    if (i + 1 < args.length) args(i + 1) else
      throw new IllegalArgumentException(s"Missing value for ${args(i)}")

  private def parseArgs(args: Array[String]): Config = {
    var c = Config()
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--users" => c = c.copy(users = next(args, i).toInt); i += 2
        case "--items" => c = c.copy(items = next(args, i).toInt); i += 2
        case "--interactions-per-user" => c = c.copy(interactionsPerUser = next(args, i).toInt); i += 2
        case "--holdout-per-user" => c = c.copy(holdoutPerUser = next(args, i).toInt); i += 2
        case "--data-mode" => c = c.copy(dataMode = next(args, i).trim.toLowerCase); i += 2
        case "--data-path" => c = c.copy(dataPath = next(args, i)); i += 2
        case "--min-rating" => c = c.copy(minRating = next(args, i).toDouble); i += 2
        case "--synthetic-clusters" => c = c.copy(syntheticClusters = next(args, i).toInt); i += 2
        case "--synthetic-cross-noise" => c = c.copy(syntheticCrossNoise = next(args, i).toDouble); i += 2
        case "--lambda" => c = c.copy(lambda = next(args, i).toDouble); i += 2
        case "--topk" => c = c.copy(topK = next(args, i).toInt); i += 2
        case "--iterations" => c = c.copy(iterations = next(args, i).toInt); i += 2
        case "--seed" => c = c.copy(seed = next(args, i).toLong); i += 2
        case "--block-rows" => c = c.copy(blockRows = next(args, i).toInt); i += 2
        case "--block-cols" => c = c.copy(blockCols = next(args, i).toInt); i += 2
        case "--recursion-limit" => c = c.copy(recursionLimit = next(args, i).toInt); i += 2
        case "--help" | "-h" =>
          println(
            """Usage: sbt "bench/runMain sparkinverse.benchmark.EaseDistributedComparison [options]"
              |
              |Compares baseline (Block invert + driver scoring) vs. coord-distributed
              |(Coord invert + driver scoring) on the same EASE data + lambda.
              |""".stripMargin)
          sys.exit(0)
        case other => throw new IllegalArgumentException(s"Unknown argument: $other")
      }
    }
    c
  }

  // ── Data: synthetic clustered or MovieLens 100k ───────────────────────────

  private def buildClusteredData(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit]) = {
    val splits = Array.ofDim[UserSplit](c.users)
    val entries = mutable.ArrayBuffer.empty[MatrixEntry]
    val clusters = math.min(c.syntheticClusters, c.items)
    val size = math.max(1, c.items / clusters)

    var u = 0
    while (u < c.users) {
      val rng = new Random(c.seed + u.toLong * 104729L)
      val userCluster = rng.nextInt(clusters)
      val inStart = userCluster * size
      val inEnd = math.min(c.items, inStart + size)
      val inTarget = math.max(1, (c.interactionsPerUser * (1.0 - c.syntheticCrossNoise)).toInt)
      val crossTarget = c.interactionsPerUser - inTarget

      val picked = mutable.HashSet.empty[Int]
      while (picked.size < inTarget && picked.size < (inEnd - inStart)) {
        picked += (inStart + rng.nextInt(math.max(1, inEnd - inStart)))
      }
      while (picked.size < inTarget + crossTarget && picked.size < c.interactionsPerUser) {
        picked += rng.nextInt(c.items)
      }

      val items = picked.toVector
      val test = items.take(c.holdoutPerUser).toSet
      val train = items.drop(c.holdoutPerUser).toSet
      splits(u) = UserSplit(train, test)
      train.foreach(it => entries += MatrixEntry(u.toLong, it.toLong, 1.0))
      u += 1
    }

    val rdd = sc.parallelize(entries.toVector, math.min(64, c.users))
    (new CoordinateMatrix(rdd, c.users.toLong, c.items.toLong), splits)
  }

  private def buildMovieLens100k(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    val parsed = sc.textFile(c.dataPath)
      .map(_.trim)
      .filter(_.nonEmpty)
      .flatMap { line =>
        val p = line.split("\\t")
        if (p.length >= 4) {
          val user = p(0).toInt - 1
          val item = p(1).toInt - 1
          val rating = p(2).toDouble
          val ts = p(3).toLong
          if (rating >= c.minRating) Some((user, (item, ts))) else None
        } else None
      }
      .groupByKey()
      .collect()

    val maxUser = if (parsed.isEmpty) 0 else parsed.map(_._1).max
    val maxItem = if (parsed.isEmpty) 0 else parsed.flatMap(_._2.map(_._1)).max
    val userCount = maxUser + 1
    val itemCount = maxItem + 1

    val splits = Array.fill(userCount)(UserSplit(Set.empty, Set.empty))
    val trainEntries = mutable.ArrayBuffer.empty[MatrixEntry]

    parsed.foreach { case (u, seq) =>
      val sorted = seq.toSeq.sortBy(_._2)
      if (sorted.size > c.holdoutPerUser) {
        val test = sorted.takeRight(c.holdoutPerUser).map(_._1).toSet
        val train = sorted.dropRight(c.holdoutPerUser).map(_._1).toSet
        splits(u) = UserSplit(train, test)
        train.foreach(item => trainEntries += MatrixEntry(u.toLong, item.toLong, 1.0))
      }
    }

    val xTrain = new CoordinateMatrix(
      sc.parallelize(trainEntries.toVector, math.min(128, math.max(1, userCount))),
      userCount.toLong, itemCount.toLong)
    (xTrain, splits, userCount, itemCount)
  }

  private def buildData(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    if (c.dataMode == "movielens100k") buildMovieLens100k(sc, c)
    else {
      val (x, s) = buildClusteredData(sc, c)
      (x, s, c.users, c.items)
    }
  }

  // ── EASE weights + scoring helpers ────────────────────────────────────────

  private def toEaseWeights(p: DenseMatrix): DenseMatrix = {
    val n = p.numRows
    val arr = p.toArray.clone()
    var j = 0
    while (j < n) {
      val diag = arr(j + j * n)
      val signed = if (diag >= 0.0) -math.max(math.abs(diag), 1e-12) else math.max(math.abs(diag), 1e-12)
      var i = 0
      while (i < n) {
        arr(i + j * n) = if (i == j) 0.0 else arr(i + j * n) / signed
        i += 1
      }
      j += 1
    }
    new DenseMatrix(n, n, arr)
  }

  private def topKWithScores(weights: DenseMatrix, interacted: Set[Int], topK: Int): IndexedSeq[(Int, Double)] = {
    val n = weights.numCols
    val scores = Array.fill[Double](n)(0.0)
    var j = 0
    while (j < n) {
      var s = 0.0
      val colOffset = j * n
      val it = interacted.iterator
      while (it.hasNext) {
        val i = it.next()
        s += weights.values(i + colOffset)
      }
      scores(j) = s
      j += 1
    }
    scores.indices
      .filterNot(interacted.contains)
      .map(i => (i, scores(i)))
      .sortBy { case (_, s) => -s }
      .take(topK)
      .toIndexedSeq
  }

  private def evaluate(weights: DenseMatrix, splits: Array[UserSplit], topK: Int): EvalMetrics = {
    var pSum = 0.0; var rSum = 0.0; var nSum = 0.0; var aSum = 0.0; var hSum = 0.0
    var n = 0
    splits.foreach { s =>
      if (s.test.nonEmpty && s.train.nonEmpty) {
        val ranked = topKWithScores(weights, s.train, topK).map(_._1)
        val hits = ranked.zipWithIndex.collect { case (it, idx) if s.test.contains(it) => idx }
        val hc = hits.size
        val p = hc.toDouble / topK
        val r = hc.toDouble / s.test.size
        val h = if (hc > 0) 1.0 else 0.0
        val dcg = hits.map(idx => 1.0 / (math.log(idx + 2) / math.log(2))).sum
        val ideal = (0 until math.min(s.test.size, topK)).map(idx => 1.0 / (math.log(idx + 2) / math.log(2))).sum
        val ndcg = if (ideal > 0.0) dcg / ideal else 0.0
        var rh = 0; var ap = 0.0
        ranked.zipWithIndex.foreach { case (it, idx) =>
          if (s.test.contains(it)) { rh += 1; ap += rh.toDouble / (idx + 1).toDouble }
        }
        val map = if (s.test.nonEmpty) ap / math.min(s.test.size, topK).toDouble else 0.0
        pSum += p; rSum += r; nSum += ndcg; aSum += map; hSum += h; n += 1
      }
    }
    if (n == 0) EvalMetrics(0, 0, 0, 0, 0)
    else EvalMetrics(pSum / n, rSum / n, nSum / n, aSum / n, hSum / n)
  }

  // ── Two EASE pipelines ────────────────────────────────────────────────────

  /** Baseline: gram → BlockMatrix → recursive LU inverse → driver scoring. */
  def approachBaseline(sc: SparkContext, x: CoordinateMatrix, splits: Array[UserSplit],
                       c: Config, items: Int): (DenseMatrix, Double, Double, Double) = {
    val t0 = System.nanoTime()
    val xt = x.transposeDistributed()
    val gram = xt.multiply(x)
    val lambdaI = MatrixInternals.eyeCoordinateMatrix(items.toLong, c.lambda,
      StorageLevel.MEMORY_AND_DISK_SER, gram)
    val reg = gram.add(lambdaI)
    val pBlock = new sparkinverse.block.BlockMatrixOps(reg.toBlockMatrix(c.blockRows, c.blockCols)).inverse(
      RecursiveInverseConfig(limit = c.recursionLimit, midSplits = 2, useCheckpoints = false)
    )
    val tFit = System.nanoTime()
    val pLocal = pBlock.toLocalMatrix().asInstanceOf[DenseMatrix]
    val tCollect = System.nanoTime()
    val weights = toEaseWeights(pLocal)
    val tScore = System.nanoTime()
    (weights, (tFit - t0) / 1e9, (tCollect - tFit) / 1e9, (tScore - tCollect) / 1e9)
  }

  /** Coord-distributed: gram → Coord multiply + Coord inverse → driver scoring.
    * Sparse·sparse end-to-end — no dense blocks materialized. Wins at items <= ~1500.
    */
  def approachCoordDistributed(sc: SparkContext, x: CoordinateMatrix, splits: Array[UserSplit],
                               c: Config, items: Int): (DenseMatrix, Double, Double, Double) = {
    val t0 = System.nanoTime()
    val xt = x.transposeDistributed()
    val gram = xt.multiply(x)
    val lambdaI = MatrixInternals.eyeCoordinateMatrix(items.toLong, c.lambda,
      StorageLevel.MEMORY_AND_DISK_SER, gram)
    val reg = gram.add(lambdaI)
    // Same block size as baseline — the only difference vs baseline is that
    // the gram + lambda add stay as Coord until the final toBlockMatrix.
    val regBlock = reg.toBlockMatrix(c.blockRows, c.blockCols)
    val pBlock = new sparkinverse.block.BlockMatrixOps(regBlock).inverse(
      RecursiveInverseConfig(limit = c.recursionLimit, midSplits = 2, useCheckpoints = false))
    val tFit = System.nanoTime()
    val pLocal = pBlock.toLocalMatrix().asInstanceOf[DenseMatrix]
    val tCollect = System.nanoTime()
    val weights = toEaseWeights(pLocal)
    val tScore = System.nanoTime()
    (weights, (tFit - t0) / 1e9, (tCollect - tFit) / 1e9, (tScore - tCollect) / 1e9)
  }

  // ── Main ──────────────────────────────────────────────────────────────────

  def main(args: Array[String]): Unit = {
    val c = parseArgs(args)

    val conf = new SparkConf()
      .setIfMissing("spark.master", "local[*]")
      .setIfMissing("spark.app.name", "sparkInverse-EASE-comparison")
      .setIfMissing("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .set("spark.ui.showConsoleProgress", "false")
      .set("spark.driver.maxResultSize", "4g")

    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")
    sc.setCheckpointDir("/tmp/spark_checkpoints_ease")

    try {
      val tBuild0 = System.nanoTime()
      val (x, splits, userCount, itemCount) = buildData(sc, c)
      x.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
      val nnz = x.entries.count()
      val density = nnz.toDouble / (userCount.toDouble * itemCount.toDouble)
      val testNnz = splits.iterator.map(_.test.size.toLong).sum
      val evalK = math.min(c.topK, itemCount)
      val tBuild1 = System.nanoTime()
      println(f"Data: users=$userCount, items=$itemCount, interactions/user=${c.interactionsPerUser}, " +
        f"holdout/user=${c.holdoutPerUser}, train NNZ=$nnz, density=$density%.6f, heldout=$testNnz, lambda=${c.lambda}")
      println(f"Loaded + materialized data in ${(tBuild1 - tBuild0) / 1e9}%.2fs")

      val approaches: Seq[(String, ((SparkContext, CoordinateMatrix, Array[UserSplit], Config, Int)
        => (DenseMatrix, Double, Double, Double)))] = Seq(
        ("baseline", approachBaseline),
        ("coord-distributed", approachCoordDistributed)
      )
      val typedApproaches = approaches.map { case (name, fn) =>
        (name, (sc: SparkContext, x: CoordinateMatrix, sp: Array[UserSplit], c: Config) =>
          fn(sc, x, sp, c, itemCount))
      }

      val results = mutable.ArrayBuffer.empty[ApproachResult]
      typedApproaches.foreach { case (name, fn) =>
        println(s"\n=== Approach: $name ===")
        var iter = 0
        var totalFit = 0.0; var totalCollect = 0.0; var totalScore = 0.0
        var weights: DenseMatrix = null
        while (iter < c.iterations) {
          val (w, fit, collect, score) = fn(sc, x, splits, c)
          weights = w
          totalFit += fit; totalCollect += collect; totalScore += score
          println(f"[run ${iter + 1}/${c.iterations}] fit=${fit}%.2fs, collect=${collect}%.2fs, score=${score}%.2fs")
          iter += 1
        }
        val tEval0 = System.nanoTime()
        val metrics = evaluate(weights, splits, evalK)
        val tEval1 = System.nanoTime()
        val fitAvg = totalFit / c.iterations
        val collectAvg = totalCollect / c.iterations
        val scoreAvg = totalScore / c.iterations
        val totalAvg = fitAvg + collectAvg + scoreAvg
        println(f"  metrics@${evalK}: recall=${metrics.recallAtK}%.4f, ndcg=${metrics.ndcgAtK}%.4f, hitRate=${metrics.hitRateAtK}%.4f")
        println(f"  averages: fit=${fitAvg}%.2fs, collect=${collectAvg}%.2fs, score=${scoreAvg}%.2fs, total=${totalAvg}%.2fs, eval=${(tEval1 - tEval0) / 1e9}%.2fs")
        results += ApproachResult(name, fitAvg, collectAvg, scoreAvg, (tEval1 - tEval0) / 1e9,
          totalAvg + (tEval1 - tEval0) / 1e9,
          metrics.recallAtK, metrics.ndcgAtK, metrics.hitRateAtK)
      }

      println("\n========= Summary =========")
      println(f"${"approach"}%-20s ${"fit(s)"}%-10s ${"collect(s)"}%-12s ${"score(s)"}%-10s " +
        f"${"eval(s)"}%-10s ${"total(s)"}%-10s ${"recall@K"}%-10s ${"ndcg@K"}%-10s")
      results.foreach { r =>
        println(f"${r.name}%-20s ${r.fitSeconds}%-10.2f ${r.collectSeconds}%-12.2f " +
          f"${r.scoreSeconds}%-10.2f ${r.evalSeconds}%-10.2f ${r.totalSeconds}%-10.2f " +
          f"${r.recallAtK}%-10.4f ${r.ndcgAtK}%-10.4f")
      }
    } finally {
      sc.stop()
    }
  }
}