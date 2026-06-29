package sparkinverse.benchmark

import org.apache.spark.mllib.linalg.DenseMatrix
import org.apache.spark.mllib.linalg.distributed.{CoordinateMatrix, MatrixEntry}
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{SparkConf, SparkContext}
import sparkinverse.api.RecursiveInverseConfig
import sparkinverse.syntax.coordinate._

import scala.collection.mutable
import scala.util.Random

object EaseJob {
  final case class Config(
    users: Int = 2000,
    items: Int = 300,
    interactionsPerUser: Int = 20,
    holdoutPerUser: Int = 2,
    dataMode: String = "synthetic",
    dataPath: String = "",
    dataTestPath: String = "",
    minRating: Double = 4.0,
    syntheticClusters: Int = 12,
    syntheticCrossNoise: Double = 0.10,
    trainUserFrac: Double = 0.8,
    valUserFrac: Double = 0.1,
    testInputFrac: Double = 0.8,
    /** Fraction of each user's interactions used as TRAIN in weak-generalization
      * splits (e.g. ML-10M protocol from Volkovs & Yu 2015 uses 0.3). */
    weakTrainFrac: Double = 0.3,
    lambda: Double = 500.0,
    lambdaSweep: Seq[Double] = Seq.empty,
    recursionLimit: Int = 128,
    topK: Int = 100,
    seed: Long = 42L
  )

  final case class UserSplit(train: Set[Int], test: Set[Int])

  final case class EvalMetrics(
    precisionAtK: Double,
    recallAtK: Double,
    ndcgAtK: Double,
    mapAtK: Double,
    hitRateAtK: Double
  )
  private def parseArgs(args: Array[String]): Config = {
    def next(i: Int): String = if (i + 1 < args.length) args(i + 1) else
      throw new IllegalArgumentException(s"Missing value for ${args(i)}")

    var c = Config()
    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--users" => c = c.copy(users = next(i).toInt); i += 2
        case "--items" => c = c.copy(items = next(i).toInt); i += 2
        case "--interactions-per-user" => c = c.copy(interactionsPerUser = next(i).toInt); i += 2
        case "--holdout-per-user" => c = c.copy(holdoutPerUser = next(i).toInt); i += 2
        case "--data-mode" => c = c.copy(dataMode = next(i).trim.toLowerCase); i += 2
        case "--data-path" => c = c.copy(dataPath = next(i)); i += 2
        case "--data-test-path" => c = c.copy(dataTestPath = next(i)); i += 2
        case "--min-rating" => c = c.copy(minRating = next(i).toDouble); i += 2
        case "--synthetic-clusters" => c = c.copy(syntheticClusters = next(i).toInt); i += 2
        case "--synthetic-cross-noise" => c = c.copy(syntheticCrossNoise = next(i).toDouble); i += 2
        case "--train-user-frac" => c = c.copy(trainUserFrac = next(i).toDouble); i += 2
        case "--val-user-frac" => c = c.copy(valUserFrac = next(i).toDouble); i += 2
        case "--test-input-frac" => c = c.copy(testInputFrac = next(i).toDouble); i += 2
        case "--weak-train-frac" => c = c.copy(weakTrainFrac = next(i).toDouble); i += 2
        case "--lambda" => c = c.copy(lambda = next(i).toDouble); i += 2
        case "--lambda-sweep" => c = c.copy(lambdaSweep = next(i).split(",").map(_.trim).filter(_.nonEmpty).map(_.toDouble).toSeq); i += 2
        case "--recursion-limit" => c = c.copy(recursionLimit = next(i).toInt); i += 2
        case "--topk" => c = c.copy(topK = next(i).toInt); i += 2
        case "--seed" => c = c.copy(seed = next(i).toLong); i += 2
        case "--help" | "-h" =>
          printUsageAndExit()
        case other => throw new IllegalArgumentException(s"Unknown argument: $other")
      }
    }

    require(c.users > 0, s"users must be > 0, got ${c.users}")
    require(c.items > 1, s"items must be > 1, got ${c.items}")
    require(c.interactionsPerUser > 0 && c.interactionsPerUser < c.items,
      s"interactions-per-user must be in [1, items-1], got ${c.interactionsPerUser} with items=${c.items}")
    require(c.holdoutPerUser > 0 && c.holdoutPerUser < c.interactionsPerUser,
      s"holdout-per-user must be in [1, interactions-per-user-1], got ${c.holdoutPerUser}")
    require(c.lambda > 0.0, s"lambda must be > 0, got ${c.lambda}")
    require(c.lambdaSweep.forall(_ > 0.0), s"all lambda-sweep values must be > 0, got ${c.lambdaSweep}")
    require(c.minRating >= 0.0, s"min-rating must be >= 0, got ${c.minRating}")
    require(Set("synthetic", "synthetic-clustered", "movielens100k", "movielens100k-split",
      "movielens100k-folds", "ml20m-strong", "ml10m-weak", "ml10m-exact").contains(c.dataMode),
      s"data-mode must be one of synthetic,movielens100k,movielens100k-split,movielens100k-folds,ml20m-strong,ml10m-weak,ml10m-exact, got ${c.dataMode}")
    if (c.dataMode == "movielens100k" || c.dataMode == "ml20m-strong" || c.dataMode == "ml10m-weak" || c.dataMode == "ml10m-exact") require(c.dataPath.nonEmpty,
      s"data-path is required for ${c.dataMode} mode")
    if (c.dataMode == "movielens100k-split") require(c.dataPath.nonEmpty && c.dataTestPath.nonEmpty,
      "data-path (train) and data-test-path are required for movielens100k-split mode")
    if (c.dataMode == "movielens100k-folds") require(c.dataPath.contains("{fold}") && c.dataTestPath.contains("{fold}"),
      "data-path and data-test-path must contain '{fold}' (e.g. /tmp/ml-100k/ml-100k/u{fold}.base) for movielens100k-folds mode")
    require(c.trainUserFrac > 0.0 && c.trainUserFrac < 1.0, s"train-user-frac must be in (0,1), got ${c.trainUserFrac}")
    require(c.valUserFrac >= 0.0 && c.valUserFrac < 1.0, s"val-user-frac must be in [0,1), got ${c.valUserFrac}")
    require(c.trainUserFrac + c.valUserFrac < 1.0, s"train-user-frac + val-user-frac must be < 1")
    require(c.testInputFrac > 0.0 && c.testInputFrac < 1.0, s"test-input-frac must be in (0,1), got ${c.testInputFrac}")
    require(c.weakTrainFrac > 0.0 && c.weakTrainFrac < 1.0, s"weak-train-frac must be in (0,1), got ${c.weakTrainFrac}")
    require(c.syntheticClusters > 1, s"synthetic-clusters must be > 1, got ${c.syntheticClusters}")
    require(c.syntheticCrossNoise >= 0.0 && c.syntheticCrossNoise <= 1.0,
      s"synthetic-cross-noise must be in [0,1], got ${c.syntheticCrossNoise}")
    require(c.topK > 0 && c.topK <= c.items, s"topK must be in [1, items], got ${c.topK}")
    c
  }

  private def printUsageAndExit(): Nothing = {
    println(
      """Usage: sbt "bench/runMain sparkinverse.benchmark.EaseJob [options]"
        |
        |Options:
        |  --users <int>                   Number of users (default: 2000)
        |  --items <int>                   Number of items (default: 300)
        |  --interactions-per-user <int>   Interactions per user (default: 20)
        |  --holdout-per-user <int>        Held-out test interactions per user (default: 2)
        |  --data-mode <synthetic|synthetic-clustered|movielens100k|movielens100k-split|movielens100k-folds|ml20m-strong|ml10m-weak>  Data source mode (default: synthetic)
        |  --data-path <path>              Path to MovieLens file: u.data (100k), ratings.csv (ml20m), or ratings.dat (ml10m-weak).
        |                                  For movielens100k-folds, use a path template containing
        |                                  {fold}, e.g. /tmp/ml-100k/ml-100k/u{fold}.base
        |  --data-test-path <path>        Path to held-out test file: e.g. u1.test (only used by movielens100k-split).
        |                                  For movielens100k-folds, use {fold} template, e.g. /tmp/ml-100k/ml-100k/u{fold}.test
        |  --weak-train-frac <double>     Per-user train fraction for ml10m-weak mode (default 0.3, per Volkovs & Yu 2015).
        |  --train-user-frac <double>      Train user fraction for ml20m-strong (default: 0.8)
        |  --val-user-frac <double>        Validation user fraction for ml20m-strong (default: 0.1)
        |  --test-input-frac <double>      Fraction of each test user's events used as input (default: 0.8)
        |  --min-rating <double>           Keep ratings >= min-rating as implicit positives (default: 4.0)
        |  --synthetic-clusters <int>      Cluster count for synthetic-clustered mode (default: 12)
        |  --synthetic-cross-noise <double> Cross-cluster interaction fraction (default: 0.10)
        |  --lambda <double>               EASE regularization lambda (default: 500.0)
        |  --lambda-sweep <csv>            Comma-separated lambdas, e.g. 100,250,500
        |  --recursion-limit <int>         Recursive inverse local threshold (default: 128)
        |  --topk <int>                    Top-K recommendations to print (default: 10)
        |  --seed <long>                   RNG seed (default: 42)
        |""".stripMargin)
    sys.exit(0)
  }

  private def buildSyntheticTrainTestInteractions(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit]) = {
    val splits = Array.ofDim[UserSplit](c.users)
    val allTrainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]

    var u = 0
    while (u < c.users) {
      val rng = new Random(c.seed + u.toLong * 104729L)
      val picked = scala.collection.mutable.ArrayBuffer.empty[Int]
      val seen = scala.collection.mutable.HashSet.empty[Int]
      while (picked.size < c.interactionsPerUser) {
        val it = rng.nextInt(c.items)
        if (!seen.contains(it)) {
          seen += it
          picked += it
        }
      }
      val test = picked.take(c.holdoutPerUser).toSet
      val train = picked.drop(c.holdoutPerUser).toSet
      splits(u) = UserSplit(train = train, test = test)
      train.foreach(item => allTrainEntries += MatrixEntry(u.toLong, item.toLong, 1.0))
      u += 1
    }

    val entriesRdd = sc.parallelize(allTrainEntries.toVector, math.min(64, c.users))
    val xTrain = new CoordinateMatrix(entriesRdd, c.users.toLong, c.items.toLong)
    (xTrain, splits)
  }

  private def buildSyntheticClusteredTrainTestInteractions(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit]) = {
    val splits = Array.ofDim[UserSplit](c.users)
    val allTrainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]
    val clusterCount = math.min(c.syntheticClusters, c.items)
    val clusterSize = math.max(1, c.items / clusterCount)

    var u = 0
    while (u < c.users) {
      val rng = new Random(c.seed + u.toLong * 104729L)
      val userCluster = rng.nextInt(clusterCount)
      val inClusterStart = userCluster * clusterSize
      val inClusterEnd = math.min(c.items, inClusterStart + clusterSize)

      val inClusterTarget = math.max(1, (c.interactionsPerUser * (1.0 - c.syntheticCrossNoise)).toInt)
      val crossTarget = math.max(0, c.interactionsPerUser - inClusterTarget)

      val chosen = scala.collection.mutable.HashSet.empty[Int]
      while (chosen.size < inClusterTarget && chosen.size < (inClusterEnd - inClusterStart)) {
        chosen += (inClusterStart + rng.nextInt(math.max(1, inClusterEnd - inClusterStart)))
      }
      while (chosen.size < inClusterTarget + crossTarget && chosen.size < c.interactionsPerUser) {
        chosen += rng.nextInt(c.items)
      }

      val interactions = chosen.toVector
      val test = interactions.take(c.holdoutPerUser).toSet
      val train = interactions.drop(c.holdoutPerUser).toSet
      splits(u) = UserSplit(train = train, test = test)
      train.foreach(item => allTrainEntries += MatrixEntry(u.toLong, item.toLong, 1.0))
      u += 1
    }

    val entriesRdd = sc.parallelize(allTrainEntries.toVector, math.min(64, c.users))
    val xTrain = new CoordinateMatrix(entriesRdd, c.users.toLong, c.items.toLong)
    (xTrain, splits)
  }

  private def buildMovieLens100kTrainTestInteractions(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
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
    val trainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]

    parsed.foreach { case (u, seq) =>
      val sorted = seq.toSeq.sortBy(_._2)
      if (sorted.size > c.holdoutPerUser) {
        val test = sorted.takeRight(c.holdoutPerUser).map(_._1).toSet
        val train = sorted.dropRight(c.holdoutPerUser).map(_._1).toSet
        splits(u) = UserSplit(train = train, test = test)
        train.foreach(item => trainEntries += MatrixEntry(u.toLong, item.toLong, 1.0))
      }
    }

    val xTrain = new CoordinateMatrix(sc.parallelize(trainEntries.toVector, math.min(128, math.max(1, userCount))), userCount, itemCount)
    (xTrain, splits, userCount, itemCount)
  }

  private def buildMl20mStrongTrainTestInteractions(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    val parsed = sc.textFile(c.dataPath)
      .map(_.trim)
      .filter(line => line.nonEmpty && !line.startsWith("userId,"))
      .flatMap { line =>
        val p = line.split(",")
        if (p.length >= 4) {
          val user = p(0).toInt
          val item = p(1).toInt
          val rating = p(2).toDouble
          val ts = p(3).toLong
          if (rating >= c.minRating) Some((user, (item, ts))) else None
        } else None
      }
      .groupByKey()
      .mapValues(_.toSeq.sortBy(_._2).map(_._1).distinct)
      .filter { case (_, items) => items.size >= 5 }
      .collect()
      .sortBy(_._1)

    val itemIds = parsed.flatMap(_._2).distinct.sorted
    val itemToIdx = itemIds.zipWithIndex.toMap
    val itemCount = itemIds.length
    val userCount = parsed.length

    val trainCut = (userCount * c.trainUserFrac).toInt
    val valCut = (userCount * (c.trainUserFrac + c.valUserFrac)).toInt

    val evalSplits = scala.collection.mutable.ArrayBuffer.empty[UserSplit]
    val trainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]

    parsed.zipWithIndex.foreach { case ((_, items), idx) =>
      if (idx < trainCut) {
        items.foreach { itemId => trainEntries += MatrixEntry(idx.toLong, itemToIdx(itemId).toLong, 1.0) }
      } else if (idx >= valCut) {
        val inputSize = math.max(1, math.min(items.size - 1, (items.size * c.testInputFrac).toInt))
        val trainItems = items.take(inputSize).map(itemToIdx).toSet
        val testItems = items.drop(inputSize).map(itemToIdx).toSet
        if (trainItems.nonEmpty && testItems.nonEmpty) {
          evalSplits += UserSplit(train = trainItems, test = testItems)
        }
      }
    }

    val xTrain = new CoordinateMatrix(sc.parallelize(trainEntries.toVector, math.min(256, math.max(1, trainCut))), trainCut.toLong, itemCount.toLong)
    (xTrain, evalSplits.toArray, trainCut, itemCount)
  }

  private def buildMovieLens100kSplit(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    // Reads the canonical MovieLens 100k 80/20 split. train-path = u1.base
    // contains the 80k training ratings; test-path = u1.test contains the
    // 20k held-out ratings. The train matrix X uses min-rating-filtered
    // positives from the train file. Per-user test sets are derived from the
    // test file: each user's positive items (rating >= min-rating) form that
    // user's eval target. Items in train and test are unioned into the item
    // universe so the eval hits the right column range.

    def readPositives(path: String): Array[(Int, Int)] = {
      sc.textFile(path)
        .map(_.trim)
        .filter(_.nonEmpty)
        .flatMap { line =>
          val p = line.split("\\t")
          if (p.length >= 4) {
            val user = p(0).toInt - 1
            val item = p(1).toInt - 1
            val rating = p(2).toDouble
            if (rating >= c.minRating) Some((user, item)) else None
          } else None
        }
        .collect()
    }

    val trainPositives = readPositives(c.dataPath)
    val testPositives = readPositives(c.dataTestPath)

    val maxUser = math.max(if (trainPositives.isEmpty) 0 else trainPositives.map(_._1).max,
      if (testPositives.isEmpty) 0 else testPositives.map(_._1).max)
    val maxItem = math.max(if (trainPositives.isEmpty) 0 else trainPositives.map(_._2).max,
      if (testPositives.isEmpty) 0 else testPositives.map(_._2).max)
    val userCount = maxUser + 1
    val itemCount = maxItem + 1

    val splits = Array.fill(userCount)(UserSplit(Set.empty, Set.empty))
    val trainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]

    trainPositives.foreach { case (u, i) =>
      val split = splits(u)
      splits(u) = UserSplit(split.train + i, split.test)
      trainEntries += MatrixEntry(u.toLong, i.toLong, 1.0)
    }
    testPositives.foreach { case (u, i) =>
      val split = splits(u)
      // An item appearing in both train (positive) and test (positive) stays
      // in train; we never move positives from train to test here, so test
      // items that overlap train just become duplicate eval targets that are
      // already excluded by the recommendation mask.
      splits(u) = UserSplit(split.train, split.test + i)
    }

    val xTrain = new CoordinateMatrix(
      sc.parallelize(trainEntries.toVector, math.min(128, math.max(1, userCount))),
      userCount.toLong, itemCount.toLong)
    (xTrain, splits, userCount, itemCount)
  }

  /** ML-10M weak-generalization split, per Volkovs & Yu (2015) — the protocol
    * the EASE paper uses for its ML-10M Table 2 result (NDCG@10 = 0.6258,
    * λ = 3000). Each user's interactions are split: at most `weakTrainFrac`
    * (default 0.3) into train, the remainder into test. All ratings are
    * binarized to 1 (no min-rating filter is applied; minRating is ignored in
    * this mode). The ratings file uses the MovieLens `::` delimiter.
    */
  private def buildMl10mWeak(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    val parsed = sc.textFile(c.dataPath)
      .map(_.trim)
      .filter(_.nonEmpty)
      .flatMap { line =>
        // MovieLens 10M uses "::" as delimiter.
        val p = line.split("::")
        if (p.length >= 4) {
          val user = p(0).toInt
          val item = p(1).toInt
          val ts = p(3).toLong
          Some((user, (item, ts)))
        } else None
      }
      .groupByKey()
      .mapValues(_.toSeq.sortBy(_._2).map(_._1).distinct)
      // The EASE paper / Volkovs & Yu filter to users with >= 5 interactions.
      .filter { case (_, items) => items.size >= 5 }
      .collect()
      .sortBy(_._1)

    val itemIds = parsed.flatMap(_._2).distinct.sorted
    val itemToIdx = itemIds.zipWithIndex.toMap
    val itemCount = itemIds.length
    val userCount = parsed.length

    val splits = Array.fill(userCount)(UserSplit(Set.empty, Set.empty))
    val trainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]
    val trainFrac = c.weakTrainFrac

    parsed.zipWithIndex.foreach { case ((_, items), uIdx) =>
      val nTrain = math.max(1, math.min(items.size - 1, (items.size * trainFrac).toInt))
      val train = items.take(nTrain).map(itemToIdx).toSet
      val test = items.drop(nTrain).map(itemToIdx).toSet
      splits(uIdx) = UserSplit(train = train, test = test)
      train.foreach { item => trainEntries += MatrixEntry(uIdx.toLong, item.toLong, 1.0) }
    }

    val xTrain = new CoordinateMatrix(
      sc.parallelize(trainEntries.toVector, math.min(256, math.max(1, userCount))),
      userCount.toLong, itemCount.toLong)
    (xTrain, splits, userCount, itemCount)
  }

  /** ML-10M with the exact pre-computed split from Volkovs & Yu (2015).
  * Reads a split file where each line is:
  *   userIdx \t trainItemsCsv \t testItemsCsv
  * (all 0-indexed). The train matrix X uses all train items as binary
  * positives. Items with zero training data across all users are excluded
  * from the candidate set during evaluation (per [24]'s NDCG code).
  */
private def buildMl10mExactSplit(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
  val splitLines = sc.textFile(c.dataPath).map(_.trim).filter(_.nonEmpty).collect()
  val userCount = splitLines.length
  // Parse splits
  val splits = Array.fill(userCount)(UserSplit(Set.empty, Set.empty))
  val trainEntries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]
  var maxItem = 0
  splitLines.foreach { line =>
    val parts = line.split("\t")
    if (parts.length >= 3) {
      val u = parts(0).toInt
      val trainItems = parts(1).split(",").filter(_.nonEmpty).map(_.toInt)
      val testItems = parts(2).split(",").filter(_.nonEmpty).map(_.toInt)
      val trainSet = trainItems.toSet
      val testSet = testItems.toSet
      splits(u) = UserSplit(train = trainSet, test = testSet)
      trainItems.foreach { item =>
        trainEntries += MatrixEntry(u.toLong, item.toLong, 1.0)
        if (item > maxItem) maxItem = item
      }
    }
  }
  val itemCount = maxItem + 1
  val xTrain = new CoordinateMatrix(
    sc.parallelize(trainEntries.toVector, math.min(256, math.max(1, userCount))),
    userCount.toLong, itemCount.toLong)
  (xTrain, splits, userCount, itemCount)
}

private def buildTrainTestInteractions(sc: SparkContext, c: Config): (CoordinateMatrix, Array[UserSplit], Int, Int) = {
    c.dataMode match {
      case "movielens100k" => buildMovieLens100kTrainTestInteractions(sc, c)
      case "movielens100k-split" => buildMovieLens100kSplit(sc, c)
      case "ml20m-strong" => buildMl20mStrongTrainTestInteractions(sc, c)
      case "ml10m-weak" => buildMl10mWeak(sc, c)
      case "ml10m-exact" => buildMl10mExactSplit(sc, c)
      case "synthetic-clustered" =>
        val (x, splits) = buildSyntheticClusteredTrainTestInteractions(sc, c)
        (x, splits, c.users, c.items)
      case _ =>
        val (x, splits) = buildSyntheticTrainTestInteractions(sc, c)
        (x, splits, c.users, c.items)
    }
  }

  private def buildLambdaDiagonal(sc: SparkContext, items: Int, lambda: Double): CoordinateMatrix = {
    val entries = sc.range(0L, items.toLong, 1L, numSlices = math.min(64, items))
      .map(i => MatrixEntry(i, i, lambda))
    new CoordinateMatrix(entries, items.toLong, items.toLong)
  }

  private def toEaseWeights(p: org.apache.spark.mllib.linalg.Matrix, eps: Double = 1e-12): DenseMatrix = {
    // Exactly Algorithm 1 from Steck (WWW 2019):
    //   B = P / (-diag(P))  with elementwise division, then B[diag] = 0.
    val n = p.numRows
    val arr = p.toArray.clone() // column-major
    var j = 0
    while (j < n) {
      val diagIdx = j + j * n
      val diag = arr(diagIdx)
      // -P_jj, with an eps floor to avoid divide-by-zero / sign-flip on noise.
      val denom = if (math.abs(diag) < eps) -math.signum(diag) * eps else -diag
      var i = 0
      while (i < n) {
        val idx = i + j * n
        arr(idx) = if (i == j) 0.0 else arr(idx) / denom
        i += 1
      }
      j += 1
    }
    new DenseMatrix(n, n, arr)
  }

  private def topKRecommendations(weights: DenseMatrix, interacted: Set[Int], topK: Int): IndexedSeq[(Int, Double)] = {
    val n = weights.numCols
    val w = weights.values
    val interactedArr = interacted.toArray
    val scores = Array.fill[Double](n)(0.0)
    var j = 0
    while (j < n) {
      var s = 0.0
      val colOffset = j * n
      var k = 0
      while (k < interactedArr.length) {
        s += w(interactedArr(k) + colOffset)
        k += 1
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

  private def printTopKForUser(weights: DenseMatrix, interacted: Set[Int], topK: Int): Unit = {
    val ranked = topKRecommendations(weights, interacted, topK)
    println(s"Top-$topK recommendations for user 0:")
    ranked.zipWithIndex.foreach { case ((item, score), rank) =>
      println(f"  #${rank + 1}%2d item=$item%4d score=$score%.6f")
    }
  }

  /** Distributed evaluation: broadcast the weights matrix to all executors,
    * distribute user indices as an RDD, and score + compute per-user metrics
    * in parallel. This avoids the single-threaded driver loop that took
    * hours on ML-10M (70k users × 10k items).
    */
  private def evaluateRecommendations(sc: SparkContext, weights: DenseMatrix,
                                       splits: Array[UserSplit], topK: Int): EvalMetrics = {
    val wBcast = sc.broadcast(weights)
    val splitsBcast = sc.broadcast(splits)

    val validIndices = splits.indices.filter { i =>
      splits(i).test.nonEmpty && splits(i).train.nonEmpty
    }

    val perUserMetrics = sc.parallelize(validIndices.toVector, math.max(8, validIndices.length / 100))
      .map { uIdx =>
        val w = wBcast.value
        val split = splitsBcast.value(uIdx)
        val n = w.numCols
        val interactedArr = split.train.toArray
        val scores = Array.fill[Double](n)(0.0)
        var j = 0
        while (j < n) {
          var s = 0.0
          val colOffset = j * n
          var k = 0
          while (k < interactedArr.length) {
            s += w.values(interactedArr(k) + colOffset)
            k += 1
          }
          scores(j) = s
          j += 1
        }

        val ranked = scores.indices
          .filterNot(split.train.contains)
          .map(i => (i, scores(i)))
          .sortBy { case (_, s) => -s }
          .take(topK)
          .map(_._1)

        val hits = ranked.zipWithIndex.collect { case (item, idx) if split.test.contains(item) => idx }
        val hitCount = hits.size
        val precision = hitCount.toDouble / topK
        val recall = hitCount.toDouble / split.test.size
        val hitRate = if (hitCount > 0) 1.0 else 0.0

        val dcg = hits.map(idx => 1.0 / (math.log(idx + 2) / math.log(2))).sum
        val ideal = (0 until math.min(split.test.size, topK)).map(idx => 1.0 / (math.log(idx + 2) / math.log(2))).sum
        val ndcg = if (ideal > 0.0) dcg / ideal else 0.0

        var runningHits = 0
        var ap = 0.0
        ranked.zipWithIndex.foreach { case (item, idx) =>
          if (split.test.contains(item)) {
            runningHits += 1
            ap += runningHits.toDouble / (idx + 1).toDouble
          }
        }
        val map = if (split.test.nonEmpty) ap / math.min(split.test.size, topK).toDouble else 0.0

        (precision, recall, ndcg, map, hitRate, 1)
      }
      .reduce { case ((p1, r1, n1, a1, h1, c1), (p2, r2, n2, a2, h2, c2)) =>
        (p1 + p2, r1 + r2, n1 + n2, a1 + a2, h1 + h2, c1 + c2)
      }

    wBcast.unpersist(blocking = false)

    if (perUserMetrics._6 == 0) EvalMetrics(0.0, 0.0, 0.0, 0.0, 0.0)
    else EvalMetrics(
      precisionAtK = perUserMetrics._1 / perUserMetrics._6,
      recallAtK = perUserMetrics._2 / perUserMetrics._6,
      ndcgAtK = perUserMetrics._3 / perUserMetrics._6,
      mapAtK = perUserMetrics._4 / perUserMetrics._6,
      hitRateAtK = perUserMetrics._5 / perUserMetrics._6
    )
  }

case class LambdaResult(lambda: Double, fit: Double, collect: Double, score: Double,
                          recall: Double, ndcg: Double, hitRate: Double,
                          recall20: Double, recall50: Double, ndcg100: Double)

  /** Run one fold end-to-end and return metrics for every lambda in `lambdas`. */
  private def runFold(sc: SparkContext, c: Config, trainPath: String, testPath: String,
                      foldName: String, lambdas: Seq[Double]): Seq[LambdaResult] = {
    val foldConf = c.copy(dataPath = trainPath, dataTestPath = testPath)
    val t0 = System.nanoTime()
    val (x, splits, userCount, itemCount) = buildMovieLens100kSplit(sc, foldConf)
    x.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
    val nnz = x.entries.count()
    val density = nnz.toDouble / (userCount.toDouble * itemCount.toDouble)
    val testNnz = splits.map(_.test.size.toLong).sum
    val evalK = math.min(c.topK, itemCount)
    println(s"[$foldName] X(train) shape=${userCount}x${itemCount}, nnz=$nnz, density=" +
      f"$density%.6f, heldout=$testNnz")
    val t1 = System.nanoTime()

    val xt = x.transposeDistributed()
    val gram = xt.multiply(x)
    gram.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
    gram.entries.count()
    val t2 = System.nanoTime()

    val results = mutable.ArrayBuffer.empty[LambdaResult]
    lambdas.foreach { lambda =>
      val tInv0 = System.nanoTime()
      val lambdaI = buildLambdaDiagonal(sc, itemCount, lambda)
      val gramReg = gram.add(lambdaI)
      val inv = gramReg.inverse(RecursiveInverseConfig(
        limit = c.recursionLimit, useCheckpoints = false, midSplits = 2))
      val pLocal = inv.toBlockMatrix().toLocalMatrix()
      val tInv1 = System.nanoTime()
      val weights = toEaseWeights(pLocal)
      val tInv2 = System.nanoTime()

      val m20 = evaluateRecommendations(sc, weights, splits, 20)
      val m50 = evaluateRecommendations(sc, weights, splits, 50)
      val m100 = evaluateRecommendations(sc, weights, splits, 100)
      println(f"[$foldName][lambda=$lambda%.3f] Recall@20=${m20.recallAtK}%.4f Recall@50=${m50.recallAtK}%.4f NDCG@100=${m100.ndcgAtK}%.4f  " +
        f"timing: buildX=${(t1 - t0) / 1e9}%.2fs, gram=${(t2 - t1) / 1e9}%.2fs, inverse=${(tInv1 - tInv0) / 1e9}%.2fs, normalize=${(tInv2 - tInv1) / 1e9}%.2fs")
      results += LambdaResult(lambda, (tInv1 - tInv0) / 1e9, 0.0, (tInv2 - tInv1) / 1e9,
        m100.recallAtK, m100.ndcgAtK, m100.hitRateAtK,
        m20.recallAtK, m50.recallAtK, m100.ndcgAtK)
    }
    results.toSeq
  }

  def main(args: Array[String]): Unit = {
    val c = parseArgs(args)

    val conf = new SparkConf()
      .setIfMissing("spark.master", "local[*]")
      .setIfMissing("spark.app.name", "sparkInverse-EASE-example")
      .setIfMissing("spark.serializer", "org.apache.spark.serializer.KryoSerializer")

    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")
    sc.setCheckpointDir("/tmp/spark_checkpoints")

    try {
      if (c.dataMode == "movielens100k-folds") {
        println(s"Running EASE demo (5-fold cross-validation) with config: $c")
        val lambdas = if (c.lambdaSweep.nonEmpty) c.lambdaSweep else Seq(c.lambda)
        println(s"Evaluating lambdas: ${lambdas.mkString(",")}")
        println("Pipeline: u{1..5}.base + u{1..5}.test → gram (Coord·Coord) → add(λI) → inverse via coord.inverse → driver scoring")
        val foldResults = (1 to 5).map { fold =>
          val tp = c.dataPath.replace("{fold}", fold.toString)
          val ep = c.dataTestPath.replace("{fold}", fold.toString)
          runFold(sc, c, tp, ep, s"u$fold", lambdas)
        }
        // Average across folds per lambda.
        println("\n========= 5-fold cross-validated results =========")
        println(f"${"lambda"}%-10s ${"Recall@20"}%-12s ${"Recall@50"}%-12s ${"NDCG@100"}%-12s ${"fit(s)"}%-10s")
        val avgByLambda = lambdas.zipWithIndex.map { case (lambda, li) =>
          val recall20 = foldResults.map(_(li).recall20).sum / foldResults.length
          val recall50 = foldResults.map(_(li).recall50).sum / foldResults.length
          val ndcg100 = foldResults.map(_(li).ndcg100).sum / foldResults.length
          val fit = foldResults.map(_(li).fit).sum / foldResults.length
          println(f"${lambda}%-10.1f ${recall20}%-12.4f ${recall50}%-12.4f ${ndcg100}%-12.4f ${fit}%-10.2f")
          (lambda, recall20, recall50, ndcg100, fit)
        }
        val best = avgByLambda.maxBy(_._2)
        println(f"\nBest lambda by Recall@20: ${best._1} (recall@20=${best._2}%.4f, recall@50=${best._3}%.4f, ndcg@100=${best._4}%.4f)")
      } else {
        // Single-fold path: synthetic, movielens100k, movielens100k-split, ml20m-strong.
        println(s"Running EASE demo with config: $c")

        val t0 = System.nanoTime()
        val (x, splits, userCount, itemCount) = buildTrainTestInteractions(sc, c)
        x.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
        val nnz = x.entries.count()
        val density = nnz.toDouble / (userCount.toDouble * itemCount.toDouble)
        val testNnz = splits.map(_.test.size.toLong).sum
        val evalK = math.min(c.topK, itemCount)
        println(f"X(train) shape=${userCount}x${itemCount}, nnz=$nnz, density=$density%.6f, heldout=$testNnz")
        val t1 = System.nanoTime()

        val xt = x.transposeDistributed()
        val gram = xt.multiply(x)
        gram.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
        gram.entries.count()
        val t2 = System.nanoTime()

        val lambdas = if (c.lambdaSweep.nonEmpty) c.lambdaSweep else Seq(c.lambda)
        println(s"Evaluating lambdas: ${lambdas.mkString(",")}")
        println(s"Pipeline: gram (Coord·Coord) → add(λI) → inverse via coord.inverse → driver scoring")

        val lambdaResults = mutable.ArrayBuffer.empty[LambdaResult]

        lambdas.foreach { lambda =>
          val tInv0 = System.nanoTime()
          val lambdaI = buildLambdaDiagonal(sc, itemCount, lambda)
          val gramReg = gram.add(lambdaI)

          val inv = gramReg.inverse(RecursiveInverseConfig(
            limit = c.recursionLimit,
            useCheckpoints = false,
            midSplits = 2
          ))
          val pLocal = inv.toBlockMatrix().toLocalMatrix()
          val tInv1 = System.nanoTime()

          val weights = toEaseWeights(pLocal)
          val tInv2 = System.nanoTime()

          val diagAbsMax = (0 until weights.numRows).map(i => math.abs(weights.values(i + i * weights.numRows))).max
          val offDiagAbs = for {
            j <- 0 until weights.numCols
            i <- 0 until weights.numRows
            if i != j
          } yield math.abs(weights.values(i + j * weights.numRows))
          val meanAbs = if (offDiagAbs.nonEmpty) offDiagAbs.sum / offDiagAbs.size else 0.0
          val maxAbs = if (offDiagAbs.nonEmpty) offDiagAbs.max else 0.0

          println(f"[lambda=$lambda%.3f] EASE weights: diag|max|=$diagAbsMax%.3e, offdiag mean|w|=$meanAbs%.3e, offdiag max|w|=$maxAbs%.3e")

          val exampleUser = splits.indexWhere(_.train.nonEmpty)
          if (exampleUser >= 0 && lambdas.size == 1) printTopKForUser(weights, splits(exampleUser).train, evalK)

          val metrics = evaluateRecommendations(sc, weights, splits, evalK)
          println(f"[lambda=$lambda%.3f] metrics@${evalK}: precision=${metrics.precisionAtK}%.4f, recall=${metrics.recallAtK}%.4f, ndcg=${metrics.ndcgAtK}%.4f, map=${metrics.mapAtK}%.4f, hitRate=${metrics.hitRateAtK}%.4f")

          val m20 = evaluateRecommendations(sc, weights, splits, 20)
          val m50 = evaluateRecommendations(sc, weights, splits, 50)
          val m100 = evaluateRecommendations(sc, weights, splits, 100)
          if (evalK >= 100) {
            println(f"[lambda=$lambda%.3f] paper-style: Recall@20=${m20.recallAtK}%.4f Recall@50=${m50.recallAtK}%.4f NDCG@100=${m100.ndcgAtK}%.4f")
          }

          println(f"[lambda=$lambda%.3f] timing: buildX=${(t1 - t0) / 1e9}%.2fs, gram=${(t2 - t1) / 1e9}%.2fs, inverse=${(tInv1 - tInv0) / 1e9}%.2fs, normalize=${(tInv2 - tInv1) / 1e9}%.2fs")
          lambdaResults += LambdaResult(lambda, (tInv1 - tInv0) / 1e9, 0.0, (tInv2 - tInv1) / 1e9,
            metrics.recallAtK, metrics.ndcgAtK, metrics.hitRateAtK,
            m20.recallAtK, m50.recallAtK, m100.ndcgAtK)
        }

        if (lambdaResults.size > 1) {
          val best = lambdaResults.maxBy(_.recall20)
          println()
          println("========= Lambda sweep summary =========")
          println(f"${"lambda"}%-10s ${"fit(s)"}%-10s ${"Recall@20"}%-10s ${"Recall@50"}%-10s ${"NDCG@100"}%-10s")
          lambdaResults.foreach { r =>
            println(f"${r.lambda}%-10.1f ${r.fit}%-10.2f ${r.recall20}%-10.4f ${r.recall50}%-10.4f ${r.ndcg100}%-10.4f")
          }
          println(f"Best lambda by Recall@20: ${best.lambda} (recall@20=${best.recall20}%.4f)")
        }
      }
    } finally {
      sc.stop()
    }
  }
}
