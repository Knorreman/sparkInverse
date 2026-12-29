package sparkinverse.algorithms

import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import org.apache.spark.storage.StorageLevel
import sparkinverse.api.NystromConfig
import sparkinverse.block.BlockMatrixOps
import sparkinverse.core.MatrixInternals

/** Factorized inverse `(U Λ U^T + μ I)^-1 = (1/μ) I - U D U^T` where
  * `D_i = λ_i / (μ * (λ_i + μ))`. Allows fast `O(n·k)` matrix-vector or
  * matrix-matrix application without materializing the full `n × n` inverse.
  */
final class NystromWoodburyResult(
    val u: BlockMatrix,
    val d: Array[Double],
    val eigenvalues: Array[Double],
    val ridgeLambda: Double,
    val n: Long,
    val blockSize: Int
) {
  /** Apply `(A + μ I)^-1 * rhs` in `O(n·k·cols)` without forming an `n × n` matrix. */
  def applyTo(rhs: BlockMatrix): BlockMatrix = {
    require(rhs.rowsPerBlock == u.rowsPerBlock,
      s"rhs.rowsPerBlock (${rhs.rowsPerBlock}) must match u.rowsPerBlock (${u.rowsPerBlock}).")
    val invMu = 1.0 / ridgeLambda
    val utRhs = u.transpose.multiply(rhs)
    val dArr = d
    val scaled = utRhs.blocks.mapValues { mat =>
      val dm = BlockMatrixOps.densified(mat)
      val out = java.util.Arrays.copyOf(dm.values, dm.values.length)
      val rows = dm.numRows
      val cols = dm.numCols
      var c = 0
      while (c < cols) {
        val off = c * rows
        var r = 0
        while (r < rows) {
          out(off + r) *= dArr(r)
          r += 1
        }
        c += 1
      }
      new DenseMatrix(rows, cols, out).asInstanceOf[Matrix]
    }
    val dUtRhs = new BlockMatrix(scaled, utRhs.rowsPerBlock, utRhs.colsPerBlock, utRhs.numRows(), utRhs.numCols())
    val correction = u.multiply(dUtRhs)
    new BlockMatrixOps(rhs).scalarMultiply(invMu).subtract(correction)
  }

  /** Materialize `(1/μ) I - U D U^T` as a full `BlockMatrix` (only for comparison / small-medium n). */
  def toBlockMatrix(): BlockMatrix = {
    val invMu = 1.0 / ridgeLambda
    val dArr = d
    val k = dArr.length
    val uColsPerBlock = u.colsPerBlock
    val uScaledBlocks = u.blocks.map { case ((bi, bj), mat) =>
      val dm = BlockMatrixOps.densified(mat)
      val rows = dm.numRows
      val cols = dm.numCols
      val colOff = bj * uColsPerBlock
      val out = java.util.Arrays.copyOf(dm.values, dm.values.length)
      var c = 0
      while (c < cols) {
        val scale = dArr(colOff + c)
        val off = c * rows
        var r = 0
        while (r < rows) {
          out(off + r) *= scale
          r += 1
        }
        c += 1
      }
      ((bi, bj), new DenseMatrix(rows, cols, out).asInstanceOf[Matrix])
    }
    val uScaled = new BlockMatrix(uScaledBlocks, u.rowsPerBlock, u.colsPerBlock, n, k.toLong)
    val uDut = uScaled.multiply(u.transpose)
    val eye = MatrixInternals.eyeBlockMatrix(n, invMu, blockSize, blockSize, StorageLevel.MEMORY_AND_DISK_SER, u)
    val res = eye.subtract(uDut)
    eye.blocks.unpersist(false)
    res
  }
}

/** Stabilized Randomized Nyström + Sherman–Morrison–Woodbury inverse for
  * symmetric positive (semi-)definite matrices with ridge regularization
  * `(A + μ I)^-1` (Tropp et al., 2017).
  */
object NystromWoodburyInverse {

  private lazy val lapack: dev.ludovic.netlib.lapack.LAPACK =
    dev.ludovic.netlib.lapack.LAPACK.getInstance()

  def invert(matrix: BlockMatrix, config: NystromConfig = NystromConfig()): NystromWoodburyResult = {
    require(matrix.numRows() == matrix.numCols(), "Nyström-Woodbury requires a square matrix.")
    require(config.rank >= 1, s"rank must be >= 1, got ${config.rank}")
    require(config.ridgeLambda > 0.0, s"ridgeLambda must be > 0, got ${config.ridgeLambda}")

    val n = matrix.numRows().toInt
    val blockSize = matrix.rowsPerBlock
    val targetK = math.min(n, config.rank)
    val sketchL = math.min(n, targetK + math.max(0, config.oversampling))
    val sc = matrix.blocks.sparkContext
    val numRowBlocks = (n + blockSize - 1) / blockSize
    val seed = config.seed

    // Generate distributed tall-skinny Gaussian sketch Ω (n × l) in one block-column.
    val omegaBlocks = sc.parallelize(0 until numRowBlocks, math.max(1, math.min(numRowBlocks, matrix.blocks.getNumPartitions))).map { bi =>
      val rStart = bi * blockSize
      val rows = math.min(blockSize, n - rStart)
      val rng = new java.util.Random(seed + bi * 1000003L)
      val data = new Array[Double](rows * sketchL)
      var idx = 0
      while (idx < data.length) {
        data(idx) = rng.nextGaussian()
        idx += 1
      }
      ((bi, 0), new DenseMatrix(rows, sketchL, data).asInstanceOf[Matrix])
    }
    omegaBlocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
    val omega = new BlockMatrix(omegaBlocks, blockSize, sketchL, n.toLong, sketchL.toLong)

    // Distributed sketch Y = A * Ω (with optional power iterations for slower spectral decay).
    var qMap = omegaBlocks.collect().toMap
    val oLocal = qMap
    var yBlocks = multiplyByTallSkinny(matrix, qMap, n, blockSize, sketchL)
    var q = 0
    while (q < config.powerIterations) {
      val prevMap = yBlocks.collect().toMap
      // Orthonormalize prevMap via Cholesky of its l×l Gram matrix (prev * R^-T).
      val gram = gramTallSkinny(prevMap, sketchL)
      val info = new org.netlib.util.intW(0)
      var d = 0
      while (d < sketchL) { gram(d + d * sketchL) += 1e-12; d += 1 }
      lapack.dpotrf("L", sketchL, gram, sketchL, info)
      if (info.`val` == 0) {
        lapack.dtrtri("L", "N", sketchL, gram, sketchL, info)
        var rr = 0
        while (rr < sketchL) {
          var cc = rr + 1
          while (cc < sketchL) { gram(rr + cc * sketchL) = 0.0; cc += 1 }
          rr += 1
        }
        val blas = dev.ludovic.netlib.blas.BLAS.getInstance()
        qMap = prevMap.map { case (k, ym) =>
          val dm = BlockMatrixOps.densified(ym)
          val rows = dm.numRows
          val out = new Array[Double](rows * sketchL)
          blas.dgemm("N", "T", rows, sketchL, sketchL, 1.0, dm.values, rows, gram, sketchL, 0.0, out, rows)
          (k, new DenseMatrix(rows, sketchL, out).asInstanceOf[Matrix])
        }
      } else {
        qMap = prevMap
      }
      yBlocks = multiplyByTallSkinny(matrix, qMap, n, blockSize, sketchL)
      q += 1
    }

    // Collect the tall-skinny sketch (n × l) blocks needed for B = Q^T Y (l × l).
    val yLocal = yBlocks.collect().toMap
    val oUse = if (config.powerIterations == 0) oLocal else qMap

    // Compute B = Q^T Y and shift ν = sqrt(n) * eps * ||Y||_F (Tropp 2017 stabilization).
    val bMat = new Array[Double](sketchL * sketchL)
    var yFrobSq = 0.0
    yLocal.foreach { case ((bi, _), ym) =>
      val ydm = BlockMatrixOps.densified(ym)
      val odm = BlockMatrixOps.densified(oUse(bi, 0))
      val rows = ydm.numRows
      val yv = ydm.values
      val ov = odm.values
      var idx = 0
      while (idx < yv.length) { yFrobSq += yv(idx) * yv(idx); idx += 1 }
      val blas = dev.ludovic.netlib.blas.BLAS.getInstance()
      blas.dgemm("T", "N", sketchL, sketchL, rows, 1.0, ov, rows, yv, rows, 1.0, bMat, sketchL)
    }
    val nu = math.max(1e-14, 1e-12 * math.sqrt(yFrobSq))
    // Add shift ν * Q^T Q into B.
    val oGram = gramTallSkinny(oUse, sketchL)
    var i = 0
    while (i < bMat.length) {
      bMat(i) += nu * oGram(i)
      i += 1
    }
    // Symmetrize B.
    var r = 0
    while (r < sketchL) {
      var c = r + 1
      while (c < sketchL) {
        val avg = 0.5 * (bMat(r + c * sketchL) + bMat(c + r * sketchL))
        bMat(r + c * sketchL) = avg
        bMat(c + r * sketchL) = avg
        c += 1
      }
      r += 1
    }

    // Cholesky B_ν = C C^T.
    val cChol = java.util.Arrays.copyOf(bMat, sketchL * sketchL)
    val info = new org.netlib.util.intW(0)
    lapack.dpotrf("L", sketchL, cChol, sketchL, info)
    if (info.`val` != 0) {
      var d = 0
      while (d < sketchL) { bMat(d + d * sketchL) += 1e-10; d += 1 }
      System.arraycopy(bMat, 0, cChol, 0, sketchL * sketchL)
      lapack.dpotrf("L", sketchL, cChol, sketchL, info)
    }
    // Invert lower-triangular C: C^-1
    lapack.dtrtri("L", "N", sketchL, cChol, sketchL, info)
    // Zero upper triangle of C^-1.
    r = 0
    while (r < sketchL) {
      var c = r + 1
      while (c < sketchL) { cChol(r + c * sketchL) = 0.0; c += 1 }
      r += 1
    }

    // Form Z = (Y + ν Q) C^-T and compute G_Z = Z^T Z (l × l).
    val cInv = cChol
    val blas = dev.ludovic.netlib.blas.BLAS.getInstance()
    val zLocal = yLocal.map { case (key @ (bi, _), ym) =>
      val ydm = BlockMatrixOps.densified(ym)
      val odm = BlockMatrixOps.densified(oUse(bi, 0))
      val rows = ydm.numRows
      val yNu = new Array[Double](rows * sketchL)
      var idx = 0
      while (idx < yNu.length) {
        yNu(idx) = ydm.values(idx) + nu * odm.values(idx)
        idx += 1
      }
      val zArr = new Array[Double](rows * sketchL)
      blas.dgemm("N", "T", rows, sketchL, sketchL, 1.0, yNu, rows, cInv, sketchL, 0.0, zArr, rows)
      (key, new DenseMatrix(rows, sketchL, zArr).asInstanceOf[Matrix])
    }
    omegaBlocks.unpersist(false)

    // Symmetric eigendecomposition of Z^T Z = V Σ^2 V^T (ascending eigenvalues).
    val zGram = gramTallSkinny(zLocal, sketchL)
    val w = new Array[Double](sketchL)
    val workQuery = new Array[Double](1)
    lapack.dsyev("V", "L", sketchL, zGram, sketchL, w, workQuery, -1, info)
    val lwork = math.max(1, workQuery(0).toInt)
    val work = new Array[Double](lwork)
    lapack.dsyev("V", "L", sketchL, zGram, sketchL, w, work, lwork, info)
    require(info.`val` == 0, s"LAPACK dsyev failed with info=${info.`val`}")

    // Keep top `targetK` eigenpairs (descending order).
    val lambdas = new Array[Double](targetK)
    val dFactors = new Array[Double](targetK)
    val vTopScaled = new Array[Double](sketchL * targetK) // V_k * diag(1/sqrt(sigma_sq))
    val mu = config.ridgeLambda
    var k = 0
    while (k < targetK) {
      val srcCol = sketchL - 1 - k
      val sigmaSq = math.max(0.0, w(srcCol))
      val lam = math.max(0.0, sigmaSq - nu)
      lambdas(k) = lam
      dFactors(k) = if (lam > 0.0) lam / (mu * (lam + mu)) else 0.0
      val invSigma = if (sigmaSq > 1e-18) 1.0 / math.sqrt(sigmaSq) else 0.0
      var row = 0
      while (row < sketchL) {
        vTopScaled(row + k * sketchL) = zGram(row + srcCol * sketchL) * invSigma
        row += 1
      }
      k += 1
    }

    // Build distributed U = Z * V_k * Σ_k^-1 (n × targetK) as a BlockMatrix.
    val uSeq = zLocal.toSeq.map { case ((bi, _), zm) =>
      val zdm = BlockMatrixOps.densified(zm)
      val rows = zdm.numRows
      val uArr = new Array[Double](rows * targetK)
      blas.dgemm("N", "N", rows, targetK, sketchL, 1.0, zdm.values, rows, vTopScaled, sketchL, 0.0, uArr, rows)
      ((bi, 0), new DenseMatrix(rows, targetK, uArr).asInstanceOf[Matrix])
    }
    val uRdd = sc.parallelize(uSeq, math.max(1, math.min(numRowBlocks, matrix.blocks.getNumPartitions)))
    val uMat = new BlockMatrix(uRdd, blockSize, targetK, n.toLong, targetK.toLong)

    new NystromWoodburyResult(uMat, dFactors, lambdas, mu, n.toLong, blockSize)
  }

  private def multiplyByTallSkinny(
      a: BlockMatrix,
      omegaMap: Map[(Int, Int), Matrix],
      n: Int,
      blockSize: Int,
      l: Int): org.apache.spark.rdd.RDD[((Int, Int), Matrix)] = {
    val sc = a.blocks.sparkContext
    val bcast = sc.broadcast(omegaMap)
    val hp = new org.apache.spark.HashPartitioner(math.max(1, a.blocks.getNumPartitions))
    val res = a.blocks.map { case ((bi, bj), mat) =>
      val adm = BlockMatrixOps.densified(mat)
      val odm = BlockMatrixOps.densified(bcast.value((bj, 0)))
      val prod = new Array[Double](adm.numRows * l)
      dev.ludovic.netlib.blas.BLAS.getInstance().dgemm(
        "N", "N", adm.numRows, l, adm.numCols, 1.0, adm.values, adm.numRows, odm.values, odm.numRows, 0.0, prod, adm.numRows)
      ((bi, 0), new DenseMatrix(adm.numRows, l, prod).asInstanceOf[Matrix])
    }.reduceByKey(hp, (x, y) => BlockMatrixOps.addBlocks(x, y))
    res.persist(StorageLevel.MEMORY_AND_DISK_SER)
    res.count()
    bcast.unpersist(false)
    res
  }

  private def gramTallSkinny(blocks: Map[(Int, Int), Matrix], l: Int): Array[Double] = {
    val blas = dev.ludovic.netlib.blas.BLAS.getInstance()
    val gram = new Array[Double](l * l)
    blocks.values.foreach { m =>
      val dm = BlockMatrixOps.densified(m)
      blas.dgemm("T", "N", l, l, dm.numRows, 1.0, dm.values, dm.numRows, dm.values, dm.numRows, 1.0, gram, l)
    }
    gram
  }
}
