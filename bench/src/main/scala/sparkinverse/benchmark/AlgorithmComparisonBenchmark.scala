package sparkinverse.benchmark

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix, MatrixEntry}
import org.apache.spark.scheduler.{SparkListener, SparkListenerJobStart, SparkListenerStageCompleted}
import org.apache.spark.storage.StorageLevel
import sparkinverse.api.{CholeskyConfig, FsaiConfig, IterativeInverseConfig, IterativeMultiplyStrategy, MultiplyStrategy, NystromConfig, RecursiveInverseConfig, SpaiConfig}
import sparkinverse.block.BlockMatrixOps
import sparkinverse.syntax.block._
import sparkinverse.syntax.coordinate._

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicLong

object AlgorithmComparisonBenchmark {

  private final class Metrics(sc: SparkContext) {
    val jobs = new AtomicLong
    val tasks = new AtomicLong
    val shufW = new AtomicLong
    val shufR = new AtomicLong
    sc.addSparkListener(new SparkListener {
      override def onJobStart(e: SparkListenerJobStart): Unit = jobs.incrementAndGet()
      override def onStageCompleted(e: SparkListenerStageCompleted): Unit = {
        tasks.addAndGet(e.stageInfo.numTasks)
        shufW.addAndGet(e.stageInfo.taskMetrics.shuffleWriteMetrics.bytesWritten)
        shufR.addAndGet(e.stageInfo.taskMetrics.shuffleReadMetrics.totalBytesRead)
      }
    })
    def reset(): Unit = { jobs.set(0); tasks.set(0); shufW.set(0); shufR.set(0) }
  }

  private def makeGeneralDense(sc: SparkContext, n: Int, block: Int, parts: Int): BlockMatrix = {
    val grid = (n + block - 1) / block
    val rdd = sc.parallelize(0 until grid * grid, parts).map { idx =>
      val bi = idx / grid; val bj = idx % grid
      val r = math.min(block, n - bi * block)
      val c = math.min(block, n - bj * block)
      val rng = new java.util.Random(idx + 42L)
      val vals = Array.tabulate(r * c) { k =>
        val diag = bi * block + k % r == bj * block + k / r
        if (diag) 1.5 + rng.nextDouble() * 0.2
        else (rng.nextDouble() - 0.5) / math.sqrt(n)
      }
      ((bi, bj), new DenseMatrix(r, c, vals): Matrix)
    }.persist(StorageLevel.MEMORY_ONLY)
    val bm = new BlockMatrix(rdd, block, block, n.toLong, n.toLong)
    bm.blocks.count()
    bm
  }

  private def makeSpdDense(sc: SparkContext, n: Int, block: Int, parts: Int): BlockMatrix = {
    val grid = (n + block - 1) / block
    val rdd = sc.parallelize(0 until grid * grid, parts).map { idx =>
      val bi = idx / grid; val bj = idx % grid
      val r = math.min(block, n - bi * block)
      val c = math.min(block, n - bj * block)
      val vals = new Array[Double](r * c)
      var rr = 0
      while (rr < r) {
        var cc = 0
        while (cc < c) {
          val gi = bi * block + rr
          val gj = bj * block + cc
          val lo = math.min(gi, gj).toLong
          val hi = math.max(gi, gj).toLong
          var z = (lo * 0x9e3779b97f4a7c15L) ^ (hi * 0xbf58476d1ce4e5b9L) + 0x94d049bb133111ebL
          z = (z ^ (z >>> 30)) * 0xbf58476d1ce4e5b9L
          z = (z ^ (z >>> 27)) * 0x94d049bb133111ebL
          z = z ^ (z >>> 31)
          val u = ((z >>> 11).toDouble / (1L << 53).toDouble) - 0.5
          vals(rr + cc * r) = if (gi == gj) 3.0 + math.abs(u) * 0.2 else u / math.sqrt(n)
          cc += 1
        }
        rr += 1
      }
      ((bi, bj), new DenseMatrix(r, c, vals): Matrix)
    }.persist(StorageLevel.MEMORY_ONLY)
    val bm = new BlockMatrix(rdd, block, block, n.toLong, n.toLong)
    bm.blocks.count()
    bm
  }

  /** Build raw low-rank Gram K = W W^T (rank `rank`) without ridge μ. */
  private def makeLowRankGram(sc: SparkContext, n: Int, rank: Int, block: Int, parts: Int): BlockMatrix = {
    val rng = new java.util.Random(123L)
    val w = Array.ofDim[Double](n * rank)
    var i = 0
    while (i < w.length) {
      w(i) = rng.nextGaussian() / math.sqrt(rank)
      i += 1
    }
    val bcastW = sc.broadcast(w)
    val grid = (n + block - 1) / block
    val rdd = sc.parallelize(0 until grid * grid, parts).map { idx =>
      val bi = idx / grid; val bj = idx % grid
      val r0 = bi * block; val c0 = bj * block
      val r = math.min(block, n - r0); val c = math.min(block, n - c0)
      val wv = bcastW.value
      val vals = new Array[Double](r * c)
      var rr = 0
      while (rr < r) {
        val gOff = (r0 + rr) * rank
        var cc = 0
        while (cc < c) {
          val hOff = (c0 + cc) * rank
          var dot = 0.0
          var k = 0
          while (k < rank) { dot += wv(gOff + k) * wv(hOff + k); k += 1 }
          vals(rr + cc * r) = dot
          cc += 1
        }
        rr += 1
      }
      ((bi, bj), new DenseMatrix(r, c, vals): Matrix)
    }.persist(StorageLevel.MEMORY_ONLY)
    val bm = new BlockMatrix(rdd, block, block, n.toLong, n.toLong)
    bm.blocks.count()
    bcastW.unpersist(false)
    bm
  }

  private def addRidge(a: BlockMatrix, mu: Double): BlockMatrix = {
    val rdd = a.blocks.map { case (k @ (bi, bj), mat) =>
      if (bi != bj) (k, mat)
      else {
        val dm = BlockMatrixOps.densified(mat)
        val out = java.util.Arrays.copyOf(dm.values, dm.values.length)
        val d = math.min(dm.numRows, dm.numCols)
        var i = 0
        while (i < d) { out(i + i * dm.numRows) += mu; i += 1 }
        (k, new DenseMatrix(dm.numRows, dm.numCols, out).asInstanceOf[Matrix])
      }
    }.persist(StorageLevel.MEMORY_ONLY)
    val bm = new BlockMatrix(rdd, a.rowsPerBlock, a.colsPerBlock, a.numRows(), a.numCols())
    bm.blocks.count()
    bm
  }

  /** 2D-grid-like sparse SPD stencil (5-point Laplacian + diagonal shift). */
  private def makeSparseSpd(sc: SparkContext, n: Int, parts: Int, diag: Double = 6.0): CoordinateMatrix = {
    val width = math.max(1, math.round(math.sqrt(n.toDouble)).toInt)
    val rdd = sc.parallelize(0 until n, parts).flatMap { i =>
      val out = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]
      out += MatrixEntry(i.toLong, i.toLong, diag)
      val r = i / width; val c = i % width
      if (c + 1 < width && i + 1 < n) {
        out += MatrixEntry(i.toLong, (i + 1).toLong, -1.0)
        out += MatrixEntry((i + 1).toLong, i.toLong, -1.0)
      }
      if (i + width < n) {
        out += MatrixEntry(i.toLong, (i + width).toLong, -1.0)
        out += MatrixEntry((i + width).toLong, i.toLong, -1.0)
      }
      out.iterator
    }.persist(StorageLevel.MEMORY_ONLY)
    val cm = new CoordinateMatrix(rdd, n.toLong, n.toLong)
    cm.entries.count()
    cm
  }

  /** Sampled max column error on 4 probe columns of `A * X - I` via distributed BlockMatrix multiply. */
  private def probeError(sc: SparkContext, a: BlockMatrix, x: BlockMatrix): Double = {
    val n = a.numRows().toInt
    val probeCols = Array(0, n / 3, (2 * n) / 3, n - 1)
    val bpb = a.colsPerBlock
    val blocks = x.blocks.filter { case ((_, bj), _) =>
      val cStart = bj * bpb
      val cEnd = cStart + bpb
      probeCols.exists(pc => pc >= cStart && pc < cEnd)
    }.collect()
    val xCols = new Array[Double](n * 4)
    blocks.foreach { case ((bi, bj), mat) =>
      val dm = BlockMatrixOps.densified(mat)
      val r0 = bi * a.rowsPerBlock
      val c0 = bj * bpb
      var p = 0
      while (p < 4) {
        val pc = probeCols(p)
        if (pc >= c0 && pc < c0 + dm.numCols) {
          val localC = pc - c0
          var r = 0
          while (r < dm.numRows) {
            xCols(r0 + r + p * n) = dm.values(r + localC * dm.numRows)
            r += 1
          }
        }
        p += 1
      }
    }
    val bcastX = sc.broadcast(xCols)
    val axCols = a.blocks.map { case ((bi, bj), mat) =>
      val dm = BlockMatrixOps.densified(mat)
      val xv = bcastX.value
      val r0 = bi * a.rowsPerBlock
      val c0 = bj * bpb
      val partial = new Array[Double](dm.numRows * 4)
      var p = 0
      while (p < 4) {
        var r = 0
        while (r < dm.numRows) {
          var s = 0.0
          var c = 0
          while (c < dm.numCols) {
            s += dm.values(r + c * dm.numRows) * xv(c0 + c + p * n)
            c += 1
          }
          partial(r + p * dm.numRows) = s
          r += 1
        }
        p += 1
      }
      (bi, partial)
    }.reduceByKey { (u, v) =>
      val out = new Array[Double](u.length)
      var i = 0; while (i < u.length) { out(i) = u(i) + v(i); i += 1 }
      out
    }.collect()
    bcastX.unpersist(false)
    var maxE = 0.0
    axCols.foreach { case (bi, arr) =>
      val r0 = bi * a.rowsPerBlock
      val rows = arr.length / 4
      var p = 0
      while (p < 4) {
        var r = 0
        while (r < rows) {
          val target = if (r0 + r == probeCols(p)) 1.0 else 0.0
          val e = math.abs(arr(r + p * rows) - target)
          if (e > maxE) maxE = e
          r += 1
        }
        p += 1
      }
    }
    maxE
  }

  private def probeErrorFromApply(sc: SparkContext, a: BlockMatrix, nw: sparkinverse.algorithms.NystromWoodburyResult): Double = {
    val n = a.numRows().toInt
    val probeCols = Array(0, n / 3, (2 * n) / 3, n - 1)
    val bpb = a.rowsPerBlock
    val numRB = (n + bpb - 1) / bpb
    val rhsSeq = (0 until numRB).map { bi =>
      val r0 = bi * bpb
      val rows = math.min(bpb, n - r0)
      val data = new Array[Double](rows * 4)
      var p = 0
      while (p < 4) {
        val pc = probeCols(p)
        if (pc >= r0 && pc < r0 + rows) data((pc - r0) + p * rows) = 1.0
        p += 1
      }
      ((bi, 0), new DenseMatrix(rows, 4, data): Matrix)
    }
    val rhs = new BlockMatrix(sc.parallelize(rhsSeq, math.min(numRB, 16)), bpb, 4, n.toLong, 4L)
    val x = nw.applyTo(rhs)
    val xMap = x.blocks.collect().toMap
    val xCols = new Array[Double](n * 4)
    xMap.foreach { case ((bi, _), m) =>
      val dm = BlockMatrixOps.densified(m)
      val r0 = bi * bpb
      var p = 0
      while (p < 4) {
        var r = 0
        while (r < dm.numRows) { xCols(r0 + r + p * n) = dm.values(r + p * dm.numRows); r += 1 }
        p += 1
      }
    }
    val bcastX = sc.broadcast(xCols)
    val axCols = a.blocks.map { case ((bi, bj), mat) =>
      val dm = BlockMatrixOps.densified(mat)
      val xv = bcastX.value
      val c0 = bj * a.colsPerBlock
      val partial = new Array[Double](dm.numRows * 4)
      var p = 0
      while (p < 4) {
        var r = 0
        while (r < dm.numRows) {
          var s = 0.0
          var c = 0
          while (c < dm.numCols) { s += dm.values(r + c * dm.numRows) * xv(c0 + c + p * n); c += 1 }
          partial(r + p * dm.numRows) = s
          r += 1
        }
        p += 1
      }
      (bi, partial)
    }.reduceByKey { (u, v) =>
      val out = new Array[Double](u.length)
      var i = 0; while (i < u.length) { out(i) = u(i) + v(i); i += 1 }
      out
    }.collect()
    bcastX.unpersist(false)
    var maxE = 0.0
    axCols.foreach { case (bi, arr) =>
      val r0 = bi * bpb
      val rows = arr.length / 4
      var p = 0
      while (p < 4) {
        var r = 0
        while (r < rows) {
          val target = if (r0 + r == probeCols(p)) 1.0 else 0.0
          val e = math.abs(arr(r + p * rows) - target)
          if (e > maxE) maxE = e
          r += 1
        }
        p += 1
      }
    }
    maxE
  }

  /** Fast local-independent residual on sparse CoordinateMatrix `A * M - I` (sampled Frobenius / sqrt(n)). */
  private def sparseResidual(a: CoordinateMatrix, m: CoordinateMatrix): Double = {
    val n = a.numRows().toInt
    val cols = m.entries.map(e => (e.j.toInt, (e.i.toInt, e.value)))
      .filter { case (j, _) => j % math.max(1, n / 64) == 0 }
      .collect()
      .groupBy(_._1)
      .map { case (j, vs) => (j, vs.map(_._2)) }
    val sc = a.entries.sparkContext
    val bcast = sc.broadcast(cols)
    val aCols = a.entries.filter(e => bcast.value.exists(_._2.exists(_._1 == e.j.toInt)))
      .map(e => (e.j.toInt, (e.i.toInt, e.value)))
      .collect()
      .groupBy(_._1)
      .map { case (j, vs) => (j, vs.map(_._2)) }
    var sqSum = 0.0
    cols.foreach { case (j, mj) =>
      val acc = scala.collection.mutable.HashMap.empty[Int, Double]
      mj.foreach { case (k, mkj) =>
        aCols.get(k).foreach(_.foreach { case (i, aik) =>
          acc.put(i, acc.getOrElse(i, 0.0) + aik * mkj)
        })
      }
      acc.put(j, acc.getOrElse(j, 0.0) - 1.0)
      acc.values.foreach(v => sqSum += v * v)
    }
    bcast.unpersist(false)
    math.sqrt(sqSum / math.max(1, cols.size))
  }

  private def measure(sc: SparkContext, m: Metrics, regime: String, alg: String, n: Int,
                      computeErr: BlockMatrix => Double)(fn: => BlockMatrix): Unit = {
    Thread.sleep(100)
    m.reset()
    val t0 = System.nanoTime()
    val res = fn
    if (res.blocks.getStorageLevel == StorageLevel.NONE) res.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
    res.blocks.count()
    val sec = (System.nanoTime() - t0) / 1e9
    Thread.sleep(100)
    val jobs = m.jobs.get(); val tasks = m.tasks.get()
    val sw = m.shufW.get() / 1048576.0; val sr = m.shufR.get() / 1048576.0
    val err = computeErr(res)
    res.blocks.unpersist(true)
    println(f"CMP regime=$regime%-10s n=$n%5d alg=$alg%-24s sec=$sec%7.3f jobs=$jobs%3d tasks=$tasks%4d shufW=$sw%7.2fMiB shufR=$sr%7.2fMiB err=$err%.3g")
  }

  def main(args: Array[String]): Unit = {
    val sc = new SparkContext(new SparkConf()
      .setAppName("AlgorithmComparisonBenchmark")
      .setMaster("local[8]")
      .set("spark.ui.enabled", "false"))
    sc.setLogLevel("ERROR")
    sc.setCheckpointDir(Files.createTempDirectory("alg-bench-ckpt").toString)
    val m = new Metrics(sc)
    val parts = 16

    try {
      // Warmup
      val w = makeSpdDense(sc, 256, 64, 8)
      w.choleskyInverse(CholeskyConfig(limit = 128, useCheckpoints = false)).blocks.count()
      w.blocks.unpersist(true)

      // ── Regime A: General dense (n=2048, block=64, limit=512 -> multi-level distributed!) ──
      {
        val n = 2048; val b = 64; val lim = 512
        val a = makeGeneralDense(sc, n, b, parts)
        val errFn = (x: BlockMatrix) => probeError(sc, a, x)
        measure(sc, m, "general", "Schur-Grid(ckpt=T)", n, errFn)(
          a.inverse(RecursiveInverseConfig(limit = lim, useCheckpoints = true, multiplyStrategy = MultiplyStrategy.Grid)))
        measure(sc, m, "general", "Schur-Grid(ckpt=F)", n, errFn)(
          a.inverse(RecursiveInverseConfig(limit = lim, useCheckpoints = false, multiplyStrategy = MultiplyStrategy.Grid)))
        measure(sc, m, "general", "NewtonSchulz-2D-CF", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.CollectFree)))
        measure(sc, m, "general", "NewtonSchulz-2D-Grid", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid)))
        measure(sc, m, "general", "NewtonSchulz-2.5D(c=2)", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid25D(2))))
        measure(sc, m, "general", "NewtonSchulz-2.5D(c=4)", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid25D(4))))
        a.blocks.unpersist(true)
      }

      // ── Regime B: SPD dense (n=2048 b=64 lim=512 AND n=4096 b=64 lim=1024) ──
      for ((n, b, lim) <- Seq((2048, 64, 512), (4096, 64, 1024))) {
        val a = makeSpdDense(sc, n, b, parts)
        val errFn = (x: BlockMatrix) => probeError(sc, a, x)
        measure(sc, m, "spd-dense", "Schur-Grid(ckpt=T)", n, errFn)(
          a.inverse(RecursiveInverseConfig(limit = lim, useCheckpoints = true, multiplyStrategy = MultiplyStrategy.Grid)))
        measure(sc, m, "spd-dense", "Cholesky(ckpt=T)", n, errFn)(
          a.choleskyInverse(CholeskyConfig(limit = lim, useCheckpoints = true)))
        measure(sc, m, "spd-dense", "Cholesky(ckpt=F)", n, errFn)(
          a.choleskyInverse(CholeskyConfig(limit = lim, useCheckpoints = false)))
        measure(sc, m, "spd-dense", "NewtonSchulz-2D-Grid", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid)))
        measure(sc, m, "spd-dense", "NewtonSchulz-2.5D(c=2)", n, errFn)(
          a.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-12, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid25D(2))))
        a.blocks.unpersist(true)
      }

      // ── Regime C: Low-rank + ridge SPD kernel (n=2048, rank=32, mu=0.05) ──
      {
        val n = 2048; val b = 64; val lim = 512; val rank = 32; val mu = 0.05
        val kMat = makeLowRankGram(sc, n, rank, b, parts)
        val aMat = addRidge(kMat, mu)
        val errFn = (x: BlockMatrix) => probeError(sc, aMat, x)

        Thread.sleep(100); m.reset()
        val t0 = System.nanoTime()
        val nw = kMat.nystromWoodburyInverse(NystromConfig(rank = 40, oversampling = 12, powerIterations = 1, ridgeLambda = mu))
        val nwErr = probeErrorFromApply(sc, aMat, nw)
        val nwSec = (System.nanoTime() - t0) / 1e9
        println(f"CMP regime=lowrank    n=$n%5d alg=Nystrom-Factor+Apply     sec=$nwSec%7.3f jobs=${m.jobs.get()}%3d tasks=${m.tasks.get()}%4d shufW=${m.shufW.get()/1048576.0}%7.2fMiB shufR=${m.shufR.get()/1048576.0}%7.2fMiB err=$nwErr%.3g")

        measure(sc, m, "lowrank", "Nystrom-Materialized", n, errFn)(nw.toBlockMatrix())
        measure(sc, m, "lowrank", "Cholesky(ckpt=F)", n, errFn)(
          aMat.choleskyInverse(CholeskyConfig(limit = lim, useCheckpoints = false)))
        measure(sc, m, "lowrank", "Schur-Grid(ckpt=F)", n, errFn)(
          aMat.inverse(RecursiveInverseConfig(limit = lim, useCheckpoints = false, multiplyStrategy = MultiplyStrategy.Grid)))
        measure(sc, m, "lowrank", "NewtonSchulz-2.5D(c=2)", n, errFn)(
          aMat.iterativeInverse(IterativeInverseConfig(order = 2, maxIter = 30, tolerance = 1e-10, useCheckpoints = false,
            multiplyStrategy = IterativeMultiplyStrategy.Grid25D(2))))

        kMat.blocks.unpersist(true)
        aMat.blocks.unpersist(true)
      }

      // ── Regime D: Large sparse SPD 5-point stencil (n=2048, 4096, 8192) ──
      for (n <- Seq(2048, 4096, 8192)) {
        val aCoord = makeSparseSpd(sc, n, parts, diag = 6.0)
        // SPAI
        Thread.sleep(100); m.reset()
        val tSp = System.nanoTime()
        val mSpai = aCoord.spaiInverse(SpaiConfig(maxPatternPerCol = 16, useTwoHopPattern = true))
        mSpai.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
        mSpai.entries.count()
        val secSp = (System.nanoTime() - tSp) / 1e9
        val errSp = sparseResidual(aCoord, mSpai)
        println(f"CMP regime=sparse-spd n=$n%5d alg=SPAI(pat=16,2hop)        sec=$secSp%7.3f jobs=${m.jobs.get()}%3d tasks=${m.tasks.get()}%4d shufW=${m.shufW.get()/1048576.0}%7.2fMiB shufR=${m.shufR.get()/1048576.0}%7.2fMiB err=$errSp%.3g")
        mSpai.entries.unpersist(true)

        // FSAI
        Thread.sleep(100); m.reset()
        val tFs = System.nanoTime()
        val gFsai = aCoord.fsaiInverse(FsaiConfig(maxPatternPerRow = 16))
        gFsai.entries.persist(StorageLevel.MEMORY_AND_DISK_SER)
        gFsai.entries.count()
        val secFs = (System.nanoTime() - tFs) / 1e9
        // Materialize G^T G only for n <= 4096 to report residual
        val errFsStr = if (n <= 4096) {
          val gBm = gFsai.toBlockMatrix(64, 64)
          val gtg = gBm.transpose.multiply(gBm)
          val aBm = aCoord.toBlockMatrix(64, 64)
          f"${probeError(sc, aBm, gtg)}%.3g"
        } else "n/a"
        println(f"CMP regime=sparse-spd n=$n%5d alg=FSAI(pat=16,factor)      sec=$secFs%7.3f jobs=${m.jobs.get()}%3d tasks=${m.tasks.get()}%4d shufW=${m.shufW.get()/1048576.0}%7.2fMiB shufR=${m.shufR.get()/1048576.0}%7.2fMiB err=$errFsStr")
        gFsai.entries.unpersist(true)

        // Compare against dense exact on n=2048
        if (n == 2048) {
          val aBm = aCoord.toBlockMatrix(64, 64).persist(StorageLevel.MEMORY_ONLY)
          aBm.blocks.count()
          val errFn = (x: BlockMatrix) => probeError(sc, aBm, x)
          measure(sc, m, "sparse-spd", "Cholesky(ckpt=F)", n, errFn)(
            aBm.choleskyInverse(CholeskyConfig(limit = 512, useCheckpoints = false)))
          measure(sc, m, "sparse-spd", "Schur-Grid(ckpt=F)", n, errFn)(
            aBm.inverse(RecursiveInverseConfig(limit = 512, useCheckpoints = false, multiplyStrategy = MultiplyStrategy.Grid)))
          aBm.blocks.unpersist(true)
        }
        aCoord.entries.unpersist(true)
      }
    } finally {
      sc.stop()
    }
  }
}
