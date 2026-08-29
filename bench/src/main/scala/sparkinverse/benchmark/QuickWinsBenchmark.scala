package sparkinverse.benchmark

import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import org.apache.spark.rdd.RDD
import org.apache.spark.scheduler.{SparkListener, SparkListenerJobStart}
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{SparkConf, SparkContext}
import sparkinverse.api.{IterativeInverseConfig, RecursiveInverseConfig}
import sparkinverse.syntax.block._

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

/** Measures the quick-win fixes: materialize-before-unpersist (iterative),
  * stall stop, toArray-free add/norms, coordinate add shuffle.
  *
  * Run:  sbt "bench/runMain sparkinverse.benchmark.QuickWinsBenchmark --sizes 512,1024"
  * NOTE: only uses APIs that exist on both the old and new code (no
  * stallPatience / invertMany references) so the same binary source can be
  * benchmarked against HEAD via git stash.
  */
object QuickWinsBenchmark {
  def main(args: Array[String]): Unit = {
    val map = args.sliding(2, 2).collect { case Array(k, v) if k.startsWith("--") => k.drop(2) -> v }.toMap
    val sizes = map.get("sizes").map(_.split(",").filter(_.nonEmpty).map(_.toInt).toSeq).getOrElse(Seq(512, 1024))
    val reps = map.get("reps").map(_.toInt).getOrElse(1)

    val conf = new SparkConf()
      .setAppName("sparkInverse-quickwins-benchmark")
      .setIfMissing("spark.master", "local[*]")
      .set("spark.ui.enabled", "false")
      .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .registerKryoClasses(Array(classOf[org.apache.spark.mllib.linalg.DenseMatrix], classOf[org.apache.spark.mllib.linalg.SparseMatrix]))

    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    sc.setCheckpointDir(Files.createTempDirectory("sparkInverse-quickwins-checkpoints").toString)

    println(f"[bench] JVM max heap = ${Runtime.getRuntime.maxMemory / 1073741824.0}%.1f GiB")
    try {
      // Warm up JVM / Spark / OpenBLAS so first-case timings are not inflated.
      warmup(sc)

      for (n <- sizes) {
        benchIterative(sc, n, "well-conditioned", moderate = false)
        benchIterative(sc, n, "moderate-conditioned (tol=1e-15, maxIter=30)", moderate = true)
        benchRecursive(sc, n, reps)
      }

      // Audit #5: leaf-dominated cases. limit >= n => the whole matrix is one
      // executor-side LU leaf; limit = n/2 => recursion with two big leaves.
      benchLeafCase(sc, 2048, 64, limit = 2048)
      benchLeafCase(sc, 4096, 64, limit = 4096)
      benchLeafCase(sc, 4096, 64, limit = 2048)
      benchLeafCase(sc, 8192, 64, limit = 8192, verifyProduct = false)
      benchLeafCase(sc, 8192, 64, limit = 4096, verifyProduct = false)
      benchDriverLocal(sc, 2048, 64)
    } finally {
      sc.stop()
    }
  }

  private def warmup(sc: SparkContext): Unit = {
    val mat = wellConditioned(sc, 128, 32)
    val inv = mat.iterativeInverse(IterativeInverseConfig(maxIter = 10, tolerance = 1e-10))
    inv.blocks.count()
    inv.blocks.unpersist(true)
    mat.blocks.unpersist(true)
    System.gc()
  }

  private def benchIterative(sc: SparkContext, n: Int, label: String, moderate: Boolean): Unit = {
    val mat = if (moderate) moderateConditioned(sc, n, 64) else wellConditioned(sc, n, 64)
    try {
      println()
      println(s"=== iterativeInverse n=$n, $label ===")

      def run(name: String, config: IterativeInverseConfig): Unit = {
        val jobs = new AtomicInteger(0)
        val shuffleBytes = new java.util.concurrent.atomic.AtomicLong(0)
        val listener = new SparkListener {
          override def onJobStart(jobStart: SparkListenerJobStart): Unit = jobs.incrementAndGet()
          override def onTaskEnd(taskEnd: org.apache.spark.scheduler.SparkListenerTaskEnd): Unit =
            shuffleBytes.addAndGet(Option(taskEnd.taskMetrics)
              .map(_.shuffleWriteMetrics.bytesWritten).getOrElse(0L))
        }
        sc.addSparkListener(listener)
        val t0 = System.nanoTime()
        val inv = mat.iterativeInverse(config)
        inv.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
        inv.blocks.count()
        val ms = (System.nanoTime() - t0) / 1e6
        val jobCount = jobs.get()
        val shuffleMb = shuffleBytes.get() / (1024.0 * 1024.0)
        sc.removeSparkListener(listener)

        val product = mat.multiply(inv)
        val rmse = identityErrorRmse(product)
        product.blocks.unpersist(true)
        inv.blocks.unpersist(true)

        println(f"  $name%-24s time=${ms}%8.0f ms   jobs=$jobCount%4d   shuffle=$shuffleMb%7.1f MB   rmse=$rmse%.3e")
      }

      run("default (ckpt=on)",
        IterativeInverseConfig(maxIter = 30, tolerance = 1e-12, useCheckpoints = true))
      run("no checkpoints",
        IterativeInverseConfig(maxIter = 15, tolerance = 1e-12, useCheckpoints = false))
      run("interval=3 no ckpt",
        IterativeInverseConfig(maxIter = 12, tolerance = 1e-12, useCheckpoints = false,
          convergenceCheckInterval = 3))
      if (moderate) {
        run("tol=1e-15 maxIter=30",
          IterativeInverseConfig(maxIter = 30, tolerance = 1e-15, useCheckpoints = false))
      }
    } finally {
      mat.blocks.unpersist(true)
    }
  }

  private def benchLeafCase(sc: SparkContext, n: Int, blockSize: Int, limit: Int,
                            verifyProduct: Boolean = true): Unit = {
    val mat = wellConditioned(sc, n, blockSize)
    try {
      println(s"=== leaf-dominated inverse n=$n, blockSize=$blockSize, limit=$limit ===")
      val jobs = new AtomicInteger(0)
      val shuffleBytes = new java.util.concurrent.atomic.AtomicLong(0)
      val listener = new SparkListener {
        override def onJobStart(jobStart: SparkListenerJobStart): Unit = jobs.incrementAndGet()
        override def onTaskEnd(taskEnd: org.apache.spark.scheduler.SparkListenerTaskEnd): Unit =
          shuffleBytes.addAndGet(Option(taskEnd.taskMetrics)
            .map(_.shuffleWriteMetrics.bytesWritten).getOrElse(0L))
      }
      sc.addSparkListener(listener)
      val t0 = System.nanoTime()
      val inv = mat.inverse(RecursiveInverseConfig(limit = limit, useCheckpoints = false))
      inv.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      inv.blocks.count()
      val ms = (System.nanoTime() - t0) / 1e6
      val jobCount = jobs.get()
      val shuffleMb = shuffleBytes.get() / (1024.0 * 1024.0)
      sc.removeSparkListener(listener)

      val (rmse, productOrNone) =
        if (verifyProduct) {
          val product = mat.multiply(inv)
          val rmse = identityErrorRmse(product)
          product.blocks.unpersist(true)
          (rmse, None)
        } else {
          (sampledColumnError(mat, inv), None)
        }
      inv.blocks.unpersist(true)

      println(f"  inverse(limit=$limit%5d)    time=${ms}%8.0f ms   jobs=$jobCount%4d   shuffle=$shuffleMb%7.1f MB   rmse=$rmse%.3e")
    } finally {
      mat.blocks.unpersist(true)
    }
  }

  /** Cheap correctness check for large n: verify A · (A⁻¹ e_j) ≈ e_j for a few
    * random unit columns instead of the full n×n product (whose MLlib
    * multiply materializes O(n³/blockSize) partial-product blocks and OOMs
    * at n=8192 in a single JVM).
    * Returns the max abs error over the sampled columns.
    */
  private def sampledColumnError(mat: BlockMatrix, inv: BlockMatrix): Double = {
    val rng = new scala.util.Random(7)
    var maxErr = 0.0
    for (_ <- 0 until 4) {
      val j = rng.nextInt(mat.numCols().toInt)
      val colBlocks: RDD[((Int, Int), Matrix)] = inv.blocks
        .filter { case ((_, bj), m) => j >= bj * mat.colsPerBlock && j < (bj + 1) * mat.colsPerBlock }
        .map { case ((bi, bj), m) =>
          val off = (j - bj * mat.colsPerBlock).toInt
          val data = new Array[Double](m.numRows)
          var r = 0
          while (r < m.numRows) { data(r) = m.toArray(r + off * m.numRows); r += 1 }
          ((bi, 0), new DenseMatrix(m.numRows, 1, data).asInstanceOf[Matrix])
        }
      val colVec = new BlockMatrix(colBlocks, mat.rowsPerBlock, 1, mat.numRows(), 1)
      val colBlocksCached = colVec.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      colBlocksCached.count()
      // y = A · (A⁻¹ e_j); block-vector multiply via our own collect-free path is
      // private, so use a narrow per-mid aggregation: y(i) = Σ_j A(i,j) · x(j).
      val yBlocks = mat.blocks
        .map { case ((bi, bj), m) => (bj, (bi, m)) }
        .join(colBlocksCached.map { case ((bj, _), m) => (bj, m) })
        .map { case (_, ((bi, a), x)) =>
          val aArr = a.toArray
          val xArr = x.toArray
          val out = new Array[Double](a.numRows)
          var r = 0
          while (r < a.numRows) {
            var s = 0.0
            var c = 0
            while (c < a.numCols) { s += aArr(r + c * a.numRows) * xArr(c); c += 1 }
            out(r) = s
            r += 1
          }
          ((bi, 0), new DenseMatrix(a.numRows, 1, out))
        }
        .reduceByKey { (l, r) =>
          val out = java.util.Arrays.copyOf(l.values, l.values.length)
          var i = 0
          while (i < out.length) { out(i) += r.values(i); i += 1 }
          new DenseMatrix(l.numRows, 1, out)
        }
      val errs = yBlocks.map { case ((bi, _), m) =>
        val arr = m.toArray
        var r = 0
        var e = 0.0
        while (r < m.numRows) {
          val expected = if (bi * mat.rowsPerBlock + r == j) 1.0 else 0.0
          e = math.max(e, math.abs(arr(r) - expected))
          r += 1
        }
        e
      }.max()
      maxErr = math.max(maxErr, errs)
      colBlocksCached.unpersist(true)
    }
    maxErr
  }

  private def benchDriverLocal(sc: SparkContext, n: Int, blockSize: Int): Unit = {
    val mat = wellConditioned(sc, n, blockSize)
    try {
      println(s"=== driver localInverse n=$n, blockSize=$blockSize (collect + LU on driver) ===")
      val t0 = System.nanoTime()
      val inv = mat.localInverse()
      inv.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      inv.blocks.count()
      val ms = (System.nanoTime() - t0) / 1e6

      val product = mat.multiply(inv)
      val rmse = identityErrorRmse(product)
      product.blocks.unpersist(true)
      inv.blocks.unpersist(true)

      println(f"  localInverse            time=${ms}%8.0f ms   rmse=$rmse%.3e")
    } finally {
      mat.blocks.unpersist(true)
    }
  }

  private def benchRecursive(sc: SparkContext, n: Int, reps: Int = 1): Unit = {
    val mat = wellConditioned(sc, n, 32)
    try {
      println()
      println(s"=== recursive inverse n=$n, blockSize=32, limit=128 ($reps reps) ===")
      for (rep <- 0 until reps) {
      val jobs = new AtomicInteger(0)
      val shuffleBytes = new java.util.concurrent.atomic.AtomicLong(0)
      val listener = new SparkListener {
        override def onJobStart(jobStart: SparkListenerJobStart): Unit = jobs.incrementAndGet()
        override def onTaskEnd(taskEnd: org.apache.spark.scheduler.SparkListenerTaskEnd): Unit =
          shuffleBytes.addAndGet(Option(taskEnd.taskMetrics)
            .map(_.shuffleWriteMetrics.bytesWritten).getOrElse(0L))
      }
      sc.addSparkListener(listener)
      val t0 = System.nanoTime()
      val inv = mat.inverse(RecursiveInverseConfig(limit = 128, useCheckpoints = false))
      inv.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      inv.blocks.count()
      val ms = (System.nanoTime() - t0) / 1e6
      val jobCount = jobs.get()
      val shuffleMb = shuffleBytes.get() / (1024.0 * 1024.0)
      sc.removeSparkListener(listener)

      val product = mat.multiply(inv)
      val rmse = identityErrorRmse(product)
      product.blocks.unpersist(true)
      inv.blocks.unpersist(true)

      println(f"  recursive [rep $rep]     time=${ms}%8.0f ms   jobs=$jobCount%4d   shuffle=$shuffleMb%7.1f MB   rmse=$rmse%.3e")
      }
    } finally {
      mat.blocks.unpersist(true)
    }
  }

  private def identityErrorRmse(product: BlockMatrix): Double = {
    val rpb = product.rowsPerBlock
    val cpb = product.colsPerBlock
    val errSq = product.blocks.map { case ((bi, bj), mat) =>
      val arr = mat.toArray
      val rows = mat.numRows
      val cols = mat.numCols
      var sum = 0.0
      var c = 0
      while (c < cols) {
        var r = 0
        while (r < rows) {
          val expected = if (bi * rpb + r == bj * cpb + c) 1.0 else 0.0
          val e = arr(r + c * rows) - expected
          sum += e * e
          r += 1
        }
        c += 1
      }
      sum
    }.sum()
    math.sqrt(errSq) / product.numRows()
  }

  private def wellConditioned(sc: SparkContext, n: Int, blockSize: Int): BlockMatrix =
    build(sc, n, blockSize, seed = 42, diagBase = 10.0, diagSpan = 5.0, offBase = 0.0, offSpan = 0.3)

  private def moderateConditioned(sc: SparkContext, n: Int, blockSize: Int): BlockMatrix =
    build(sc, n, blockSize, seed = 123, diagBase = 2.0, diagSpan = 3.0, offBase = 0.5, offSpan = 0.5)

  private def build(sc: SparkContext, n: Int, blockSize: Int, seed: Int,
                    diagBase: Double, diagSpan: Double, offBase: Double, offSpan: Double): BlockMatrix = {
    val rng = new scala.util.Random(seed)
    val numBlocks = (n + blockSize - 1) / blockSize
    val blocks = (for {
      bi <- 0 until numBlocks
      bj <- 0 until numBlocks
    } yield {
      val startRow = bi * blockSize
      val startCol = bj * blockSize
      val rows = math.min(blockSize, n - startRow)
      val cols = math.min(blockSize, n - startCol)
      val data = new Array[Double](rows * cols)
      var idx = 0
      for (r <- 0 until rows; c <- 0 until cols) {
        data(idx) =
          if (startRow + r == startCol + c) diagBase + rng.nextDouble() * diagSpan
          else offBase + rng.nextDouble() * offSpan
        idx += 1
      }
      ((bi, bj), new DenseMatrix(rows, cols, data))
    }).toSeq
    val bm = new BlockMatrix(sc.parallelize(blocks, 4), blockSize, blockSize)
    bm.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
    bm.blocks.count()
    bm
  }
}