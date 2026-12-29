package sparkinverse.algorithms

import breeze.linalg.{DenseMatrix => BDM, inv => BINV}
import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix, MatrixEntry}
import org.apache.spark.{SparkConf, SparkContext}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite
import sparkinverse.api.{CholeskyConfig, FsaiConfig, IterativeInverseConfig, IterativeMultiplyStrategy, NystromConfig, SpaiConfig}
import sparkinverse.syntax.block._
import sparkinverse.syntax.coordinate._

import java.nio.file.Files

class AlgorithmComparisonTest extends AnyFunSuite with BeforeAndAfterAll {
  private var sc: SparkContext = _
  private var ownsContext: Boolean = false

  override def beforeAll(): Unit = {
    super.beforeAll()
    val conf = new SparkConf()
      .setAppName("AlgorithmComparisonTest")
      .setMaster("local[4]")
      .set("spark.ui.enabled", "false")
    sc = SparkContext.getOrCreate(conf)
    ownsContext = sc.appName == "AlgorithmComparisonTest"
    if (ownsContext) sc.setLogLevel("ERROR")
    if (sc.getCheckpointDir.isEmpty) {
      sc.setCheckpointDir(Files.createTempDirectory("alg-cmp-ckpt").toString)
    }
  }

  override def afterAll(): Unit = {
    if (ownsContext && sc != null) sc.stop()
    super.afterAll()
  }

  private def toBreeze(m: Matrix): BDM[Double] = new BDM[Double](m.numRows, m.numCols, m.toArray)

  private def maxErr(a: BDM[Double], b: BDM[Double]): Double = {
    var m = 0.0
    for (i <- 0 until a.rows; j <- 0 until a.cols) {
      val d = math.abs(a(i, j) - b(i, j))
      if (d > m) m = d
    }
    m
  }

  private def makeSpdBlockMatrix(n: Int, blockSize: Int, diagBoost: Double = 8.0, parts: Int = 4): BlockMatrix = {
    val grid = (n + blockSize - 1) / blockSize
    val raw = Array.ofDim[Double](n, n)
    val rng = new java.util.Random(7L)
    for (i <- 0 until n; j <- i until n) {
      val v = if (i == j) diagBoost + rng.nextDouble() else (rng.nextDouble() - 0.5) * 0.2
      raw(i)(j) = v
      raw(j)(i) = v
    }
    val blocks = for (bi <- 0 until grid; bj <- 0 until grid) yield {
      val r0 = bi * blockSize; val c0 = bj * blockSize
      val rows = math.min(blockSize, n - r0); val cols = math.min(blockSize, n - c0)
      val data = new Array[Double](rows * cols)
      for (r <- 0 until rows; c <- 0 until cols) data(r + c * rows) = raw(r0 + r)(c0 + c)
      ((bi, bj), new DenseMatrix(rows, cols, data): Matrix)
    }
    new BlockMatrix(sc.parallelize(blocks, parts), blockSize, blockSize, n.toLong, n.toLong)
  }

  private def makeLowRankSpd(n: Int, rank: Int, mu: Double, blockSize: Int): BlockMatrix = {
    val rng = new java.util.Random(19L)
    val w = Array.tabulate(n, rank)((_, _) => rng.nextGaussian() / math.sqrt(rank))
    val grid = (n + blockSize - 1) / blockSize
    val blocks = for (bi <- 0 until grid; bj <- 0 until grid) yield {
      val r0 = bi * blockSize; val c0 = bj * blockSize
      val rows = math.min(blockSize, n - r0); val cols = math.min(blockSize, n - c0)
      val data = new Array[Double](rows * cols)
      for (r <- 0 until rows; c <- 0 until cols) {
        var dot = 0.0
        var k = 0
        while (k < rank) { dot += w(r0 + r)(k) * w(c0 + c)(k); k += 1 }
        if (r0 + r == c0 + c) dot += mu
        data(r + c * rows) = dot
      }
      ((bi, bj), new DenseMatrix(rows, cols, data): Matrix)
    }
    new BlockMatrix(sc.parallelize(blocks, 4), blockSize, blockSize, n.toLong, n.toLong)
  }

  private def makeSparseSpd(n: Int, diag: Double = 6.0): CoordinateMatrix = {
    val entries = scala.collection.mutable.ArrayBuffer.empty[MatrixEntry]
    for (i <- 0 until n) {
      entries += MatrixEntry(i.toLong, i.toLong, diag)
      if (i + 1 < n) {
        entries += MatrixEntry(i.toLong, (i + 1).toLong, -1.0)
        entries += MatrixEntry((i + 1).toLong, i.toLong, -1.0)
      }
      if (i + 4 < n) {
        entries += MatrixEntry(i.toLong, (i + 4).toLong, -0.5)
        entries += MatrixEntry((i + 4).toLong, i.toLong, -0.5)
      }
    }
    new CoordinateMatrix(sc.parallelize(entries.toSeq, 4), n.toLong, n.toLong)
  }

  test("SPAI approximates sparse SPD inverse accurately") {
    val n = 32
    val a = makeSparseSpd(n, diag = 6.0)
    val aB = toBreeze(a.toBlockMatrix(8, 8).toLocalMatrix())
    val m = a.spaiInverse(SpaiConfig(maxPatternPerCol = 16, useTwoHopPattern = true))
    val mB = toBreeze(m.toBlockMatrix(8, 8).toLocalMatrix())
    val res = breeze.linalg.norm((aB * mB - BDM.eye[Double](n)).toDenseVector) / math.sqrt(n)
    assert(res < 0.05, s"SPAI normalized residual too high: $res")
  }

  test("FSAI produces symmetric positive-definite G^T G approximating A^-1") {
    val n = 32
    val a = makeSparseSpd(n, diag = 6.0)
    val aB = toBreeze(a.toBlockMatrix(8, 8).toLocalMatrix())
    val g = a.fsaiInverse(FsaiConfig(maxPatternPerRow = 16))
    val gB = toBreeze(g.toBlockMatrix(8, 8).toLocalMatrix())
    val approxInv = gB.t * gB
    val symErr = maxErr(approxInv, approxInv.t)
    val res = breeze.linalg.norm((aB * approxInv - BDM.eye[Double](n)).toDenseVector) / math.sqrt(n)
    assert(symErr < 1e-12, s"FSAI inverse not symmetric: $symErr")
    assert(res < 0.15, s"FSAI normalized residual too high: $res")
  }

  test("CholeskyInverse matches exact inverse on multi-level SPD matrix and odd grid") {
    val n = 20
    val a = makeSpdBlockMatrix(n, blockSize = 5, diagBoost = 10.0)
    val expected = BINV(toBreeze(a.toLocalMatrix()))
    val inv = a.choleskyInverse(CholeskyConfig(limit = 5, useCheckpoints = true))
    val err = maxErr(toBreeze(inv.toLocalMatrix()), expected)
    assert(err < 1e-11, s"CholeskyInverse max error too high: $err")
  }

  test("NystromWoodburyInverse accurately inverts low-rank + ridge matrix") {
    val n = 64
    val rank = 8
    val mu = 0.05
    val a = makeLowRankSpd(n, rank, mu, blockSize = 16)
    val aB = toBreeze(a.toLocalMatrix())
    val expected = BINV(aB)
    val nw = NystromWoodburyInverse.invert(a, NystromConfig(rank = 12, oversampling = 8, powerIterations = 1, ridgeLambda = mu))
    // Note: matrix passed already includes +mu*I, so pass raw low-rank K to Nyström!
    val kOnly = makeLowRankSpd(n, rank, mu = 0.0, blockSize = 16)
    val nwK = kOnly.nystromWoodburyInverse(NystromConfig(rank = 12, oversampling = 8, powerIterations = 1, ridgeLambda = mu))
    val kMat = nwK.toBlockMatrix()
    val err = maxErr(toBreeze(kMat.toLocalMatrix()), BINV(toBreeze(kOnly.toLocalMatrix()) + BDM.eye[Double](n) * mu))
    assert(err < 1e-6, s"NystromWoodbury max error too high: $err")
    // Verify fast applyTo matches explicit multiply
    val rhsBlocks = sc.parallelize((0 until 4).map { bi =>
      val data = Array.tabulate(16 * 2)(i => if ((bi * 16 + i) % 7 == 0) 1.0 else 0.1)
      ((bi, 0), new DenseMatrix(16, 2, data): Matrix)
    }, 2)
    val rhs = new BlockMatrix(rhsBlocks, 16, 2, n.toLong, 2L)
    val applied = toBreeze(nwK.applyTo(rhs).toLocalMatrix())
    val direct = BINV(toBreeze(kOnly.toLocalMatrix()) + BDM.eye[Double](n) * mu) * toBreeze(rhs.toLocalMatrix())
    assert(maxErr(applied, direct) < 1e-6)
    assert(nw.eigenvalues.length == 12)
  }

  test("Multiply25D and 2.5D Newton-Schulz match exact product and inverse") {
    val n = 32
    val a = makeSpdBlockMatrix(n, blockSize = 8, diagBoost = 10.0, parts = 4)
    val aB = toBreeze(a.toLocalMatrix())
    val prod25D = toBreeze(Multiply25D.multiply(a, a, replication = 2).toLocalMatrix())
    assert(maxErr(prod25D, aB * aB) < 1e-10)

    val prod1 = toBreeze(Multiply25D.multiply(a, a, replication = 1).toLocalMatrix())
    assert(maxErr(prod1, aB * aB) < 1e-10)

    val inv25D = a.iterativeInverse(IterativeInverseConfig(
      order = 2, maxIter = 30, tolerance = 1e-10, useCheckpoints = true,
      multiplyStrategy = IterativeMultiplyStrategy.Grid25D(2)))
    val err = maxErr(toBreeze(inv25D.toLocalMatrix()), BINV(aB))
    assert(err < 1e-8, s"2.5D Newton-Schulz max error too high: $err")

    val invGrid = a.iterativeInverse(IterativeInverseConfig(
      order = 2, maxIter = 30, tolerance = 1e-10, useCheckpoints = false,
      multiplyStrategy = IterativeMultiplyStrategy.Grid))
    assert(maxErr(toBreeze(invGrid.toLocalMatrix()), BINV(aB)) < 1e-8)

    val invCF = a.iterativeInverse(IterativeInverseConfig(
      order = 2, maxIter = 30, tolerance = 1e-10, useCheckpoints = false,
      multiplyStrategy = IterativeMultiplyStrategy.CollectFree))
    assert(maxErr(toBreeze(invCF.toLocalMatrix()), BINV(aB)) < 1e-8)
  }
}
