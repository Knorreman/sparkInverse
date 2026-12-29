package sparkinverse.algorithms

import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import sparkinverse.api.CholeskyConfig
import sparkinverse.block.BlockMatrixOps
import sparkinverse.core.MatrixInternals

import scala.collection.mutable
import scala.collection.mutable.{ArrayBuffer, ListBuffer}

/** Symmetric Positive-Definite (SPD) block-recursive inverse using
  * Cholesky leaves (`dpotrf` + `dpotri`) and symmetry-exploiting Schur
  * complement:
  *
  *   Given SPD `A = [[E, G^T], [G, H]]`:
  *     1. `E^-1 = cholInv(E)`
  *     2. `W    = E^-1 * G^T`     (1 multiply instead of 2)
  *     3. `S    = H - G * W`      (1 fused multiply-subtract)
  *     4. `S^-1 = cholInv(S)`
  *     5. `V    = W * S^-1`       (1 multiply instead of 2; bottom-left is -V^T)
  *     6. `TL   = E^-1 + V * W^T` (1 fused multiply-add)
  *
  * Uses 4 multiplies per level instead of 6 (33% fewer FLOPs and ~33-50% fewer
  * shuffles than general Schur), plus ~2x faster SPD LAPACK leaves.
  */
object CholeskyInverse {

  private lazy val lapack: Option[dev.ludovic.netlib.lapack.LAPACK] =
    try Some(dev.ludovic.netlib.lapack.LAPACK.getInstance())
    catch { case _: Throwable => None }

  private val storageLevel = StorageLevel.MEMORY_AND_DISK_SER

  /** Invert a column-major SPD `n x n` matrix using native LAPACK `dpotrf` + `dpotri`.
    * Throws `IllegalArgumentException` if the matrix is not positive definite.
    */
  def invertSpdDense(colMajor: Array[Double], n: Int): Array[Double] = {
    val lap = lapack.getOrElse(
      throw new UnsupportedOperationException("LAPACK unavailable for Cholesky inversion"))
    val a = java.util.Arrays.copyOf(colMajor, n * n)
    val info = new org.netlib.util.intW(0)
    lap.dpotrf("L", n, a, n, info)
    if (info.`val` != 0) {
      throw new IllegalArgumentException(
        s"Matrix is not symmetric positive definite (dpotrf info=${info.`val`}, n=$n).")
    }
    lap.dpotri("L", n, a, n, info)
    if (info.`val` != 0) {
      throw new IllegalArgumentException(
        s"LAPACK dpotri failed with info=${info.`val`} (n=$n).")
    }
    // Mirror lower triangle to upper triangle so the inverse is a full symmetric array.
    var c = 0
    while (c < n) {
      val colOff = c * n
      var r = c + 1
      while (r < n) {
        a(c + r * n) = a(colOff + r)
        r += 1
      }
      c += 1
    }
    a
  }

  def invert(matrix: BlockMatrix, config: CholeskyConfig = CholeskyConfig()): BlockMatrix =
    invertInternal(matrix, config, depth = 0)

  private def invertInternal(matrix: BlockMatrix, config: CholeskyConfig, depth: Int): BlockMatrix = {
    require(!config.useCheckpoints || matrix.blocks.sparkContext.getCheckpointDir.isDefined,
      "Checkpoint directory must be configured when useCheckpoints=true.")
    require(matrix.numRows() == matrix.numCols(), "Cholesky inverse requires a square matrix.")
    require(matrix.rowsPerBlock == matrix.colsPerBlock, "Cholesky inverse requires square blocks.")

    val rpb = matrix.rowsPerBlock
    val cpb = matrix.colsPerBlock
    val n = matrix.numRows()
    val numBlockCols = ((n + cpb - 1) / cpb).toInt

    if (n <= config.limit || numBlockCols <= 1) {
      return invertSpdOnExecutor(matrix)
    }

    val m = (numBlockCols + 1) / 2
    val splitSize = math.min(n, m.toLong * rpb)
    val res = n - splitSize
    val numParts = math.max(1, matrix.blocks.getNumPartitions)
    val midSplits = math.max(1, config.midSplits)
    val cachedRDDs = ListBuffer.empty[RDD[_]]

    try {
      val blocks = matrix.blocks
      val inputCached = blocks.getStorageLevel != StorageLevel.NONE
      val source: RDD[((Int, Int), Matrix)] =
        if (inputCached) blocks
        else {
          blocks.persist(storageLevel)
          cachedRDDs += blocks
          blocks
        }

      // Only extract E (top-left), G (bottom-left), H (bottom-right).
      // Upper-right F = G^T is never needed by symmetry!
      val e = new BlockMatrix(
        source.filter { case ((i, j), _) => i < m && j < m },
        rpb, cpb, splitSize, splitSize)
      val g = new BlockMatrix(
        source.filter { case ((i, j), _) => i >= m && j < m }.map { case ((i, j), b) => ((i - m, j), b) },
        rpb, cpb, res, splitSize)
      val h = new BlockMatrix(
        source.filter { case ((i, j), _) => i >= m && j >= m }.map { case ((i, j), b) => ((i - m, j - m), b) },
        rpb, cpb, res, res)

      val eInv = invertInternal(e, config, depth + 1)
      eInv.blocks.persist(storageLevel)
      cachedRDDs += eInv.blocks

      // W = E^-1 * G^T  (1 multiply; GE^-1 = W^T!)
      val gT = transposeBlocks(g)
      val w = gridMultiply(eInv, gT, midSplits, base = None, productScale = 1.0)
      w.blocks.persist(storageLevel)
      cachedRDDs += w.blocks

      // S = H - G * W   (1 fused multiply-subtract)
      val schur = gridMultiply(g, w, midSplits, base = Some(h), productScale = -1.0)
      schur.blocks.persist(storageLevel)
      cachedRDDs += schur.blocks

      val sInv = invertInternal(schur, config, depth + 1)
      sInv.blocks.persist(storageLevel)
      cachedRDDs += sInv.blocks

      // V = W * S^-1    (1 multiply; top-right = -V, bottom-left = -V^T!)
      val v = gridMultiply(w, sInv, midSplits, base = None, productScale = 1.0)
      v.blocks.persist(storageLevel)
      cachedRDDs += v.blocks

      // Top-left = E^-1 + V * W^T  (1 fused multiply-add)
      val wT = transposeBlocks(w)
      val topLeft = gridMultiply(v, wT, midSplits, base = Some(eInv), productScale = 1.0)

      val negV = v.blocks.map { case ((i, j), b) => ((i, j + m), MatrixInternals.scaleDenseCopy(b, -1.0)) }
      val negVT = v.blocks.map { case ((i, j), b) => ((j + m, i), transposeScaledCopy(b, -1.0)) }
      val shiftedSInv = sInv.blocks.map { case ((i, j), b) => ((i + m, j + m), b) }

      val sc = matrix.blocks.sparkContext
      val unioned = sc.union(topLeft.blocks, negV, negVT, shiftedSInv)
      val targetParts = config.targetOutputPartitions.getOrElse(numParts)
      val outBlocks = MatrixInternals.maybeCoalesceNoShuffle(unioned, targetParts, config.unionCoalesceThreshold)
      val out = new BlockMatrix(outBlocks, rpb, cpb, n, n)

      out.blocks.persist(storageLevel)
      if (config.useCheckpoints) out.blocks.checkpoint()
      out.blocks.count()
      out
    } finally {
      cachedRDDs.foreach(_.unpersist(true))
    }
  }

  private def invertSpdOnExecutor(matrix: BlockMatrix): BlockMatrix = {
    val rpb = matrix.rowsPerBlock
    val cpb = matrix.colsPerBlock
    val n = matrix.numRows().toInt
    val single = if (matrix.blocks.getNumPartitions <= 1) matrix.blocks else matrix.blocks.coalesce(1)
    val invBlocks = single.mapPartitions { iter =>
      val full = new Array[Double](n * n)
      BlockMatrixOps.scatterBlocksToColumnMajor(iter, full, n, rpb, cpb)
      val inv = invertSpdDense(full, n)
      BlockMatrixOps.sliceColumnMajorToBlocks(inv, n, rpb, cpb).iterator
    }
    new BlockMatrix(invBlocks, rpb, cpb, n.toLong, n.toLong)
  }

  private def transposeScaledCopy(mat: Matrix, scale: Double): Matrix = {
    val dm = BlockMatrixOps.densified(mat)
    val rows = dm.numRows
    val cols = dm.numCols
    val src = dm.values
    val out = new Array[Double](rows * cols)
    var r = 0
    while (r < rows) {
      var c = 0
      while (c < cols) {
        out(c + r * cols) = scale * src(r + c * rows)
        c += 1
      }
      r += 1
    }
    new DenseMatrix(cols, rows, out).asInstanceOf[Matrix]
  }

  private def transposeBlocks(bm: BlockMatrix): BlockMatrix = {
    val transposed = bm.blocks.map { case ((i, j), b) =>
      ((j, i), transposeScaledCopy(b, 1.0))
    }
    new BlockMatrix(transposed, bm.colsPerBlock, bm.rowsPerBlock, bm.numCols(), bm.numRows())
  }

  private def gridMultiply(
      left: BlockMatrix,
      right: BlockMatrix,
      midSplits: Int,
      base: Option[BlockMatrix],
      productScale: Double): BlockMatrix = {
    val lRowBlocks = ((left.numRows() + left.rowsPerBlock - 1) / left.rowsPerBlock).toInt
    val rColBlocks = ((right.numCols() + right.colsPerBlock - 1) / right.colsPerBlock).toInt
    val baseParts = math.max(left.blocks.getNumPartitions, right.blocks.getNumPartitions)
    val numParts = math.max(1, baseParts * math.max(1, math.min(midSplits, BlockMatrixOps.MaxGridMidSplits)))
    val gridPart = BlockMatrixOps.GridPartitioner2(lRowBlocks, rColBlocks, numParts)
    val sc = left.blocks.sparkContext

    val rowBand = sc.broadcast(Array.tabulate(lRowBlocks) { i =>
      (0 until rColBlocks).iterator.map(k => gridPart.getPartition((i, k))).toArray.distinct
    })
    val colBand = sc.broadcast(Array.tabulate(rColBlocks) { k =>
      (0 until lRowBlocks).iterator.map(i => gridPart.getPartition((i, k))).toArray.distinct
    })

    val lt = left.blocks.flatMap { case ((i, j), blk) =>
      rowBand.value(i).iterator.map(p => (p, BlockMatrixOps.GridTaggedBlock(0.toByte, i, j, blk)))
    }
    val rt = right.blocks.flatMap { case ((j, k), blk) =>
      colBand.value(k).iterator.map(p => (p, BlockMatrixOps.GridTaggedBlock(1.toByte, k, j, blk)))
    }
    val unioned = base match {
      case Some(b) =>
        val bt = b.blocks.map { case ((i, k), blk) =>
          (gridPart.getPartition((i, k)), BlockMatrixOps.GridTaggedBlock(2.toByte, i, k, blk))
        }
        sc.union(lt, rt, bt)
      case None => lt.union(rt)
    }
    val hasBase = base.isDefined
    val prod = unioned.partitionBy(gridPart).mapPartitions({ iter =>
      val lByI = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      val rByK = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      val bByIK = if (hasBase) Some(mutable.HashMap.empty[(Int, Int), Matrix]) else None
      while (iter.hasNext) {
        val tb = iter.next()._2
        if (tb.role == 0.toByte) {
          lByI.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix])
            .put(tb.idxB, BlockMatrixOps.densified(tb.block))
        } else if (tb.role == 1.toByte) {
          rByK.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix])
            .put(tb.idxB, BlockMatrixOps.densified(tb.block))
        } else {
          bByIK.foreach(_.put((tb.idxA, tb.idxB), tb.block))
        }
      }
      val out = new ArrayBuffer[((Int, Int), Matrix)]()
      BlockMatrixOps.computeGridTileProduct(lByI, rByK, bByIK, productScale, (k, m) => out += ((k, m)))
      out.iterator
    }, preservesPartitioning = true)

    new BlockMatrix(prod, left.rowsPerBlock, right.colsPerBlock, left.numRows(), right.numCols())
  }
}
