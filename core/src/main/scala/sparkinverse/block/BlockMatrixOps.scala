package sparkinverse.block

import org.apache.spark.{HashPartitioner, Partitioner}
import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix, MatrixEntry}
import org.apache.spark.mllib.linalg.{DenseMatrix, DenseVector, Matrix, SparseMatrix}
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import sparkinverse.api.{AlphaStrategy, IterativeInverseConfig, MultiplyStrategy, PseudoInverseSide, RecursiveInverseConfig}
import sparkinverse.core.MatrixInternals

import scala.collection.mutable
import scala.collection.mutable.{ArrayBuffer, ListBuffer}
import org.slf4j.LoggerFactory

private[block] object BlockMatrixOps {
  final case class MidTaggedBlock(blockIndex: Int, block: Matrix, isLeftRole: Boolean)
  final case class MidBlockBuffers(left: ArrayBuffer[(Int, Matrix)], right: ArrayBuffer[(Int, Matrix)])

  def multiplyBlocks(left: Matrix, right: Matrix): Matrix = right match {
    case dense: DenseMatrix => left.multiply(dense)
    case sparse: SparseMatrix => left.multiply(sparse.toDense)
    case _ => throw new IllegalArgumentException(s"Unrecognized matrix type ${right.getClass}.")
  }

  def addBlocks(left: Matrix, right: Matrix): Matrix = {
    require(left.numRows == right.numRows && left.numCols == right.numCols,
      s"Cannot add blocks of different shapes: ${left.numRows}x${left.numCols} vs ${right.numRows}x${right.numCols}")
    val summed = left.toArray
    val rightValues = right.toArray
    var idx = 0
    while (idx < summed.length) {
      summed(idx) += rightValues(idx)
      idx += 1
    }
    new DenseMatrix(left.numRows, left.numCols, summed).asInstanceOf[Matrix]
  }

  // ── Executor-side dense inversion helpers ──────────────────────────────────
  // These operate on plain column-major flat arrays so they can run inside a
  // single Spark task (mapPartitions) on one executor, with no driver collect.

  /** LU inversion of a column-major n×n matrix. Throws IllegalArgumentException
    * on singular / near-singular input (mirrors `BlockMatrixOps.luInverse`).
    */
  private[block] def invertDenseLu(colMajor: Array[Double], n: Int): Array[Double] = {
    import org.apache.commons.math3.linear.{Array2DRowRealMatrix, LUDecomposition}
    val rows = Array.tabulate(n) { i =>
      Array.tabulate(n)(j => colMajor(i + j * n))
    }
    val realMatrix = new Array2DRowRealMatrix(rows, false)
    val lu = new LUDecomposition(realMatrix, 1e-12)
    if (!lu.getSolver.isNonSingular) {
      throw new IllegalArgumentException(
        s"Matrix is singular or near-singular (LU pivot threshold 1e-12). Matrix size: ${n}x${n}. " +
          s"Consider using SVD inverse or pseudo-inverse.")
    }
    val invRows = lu.getSolver.getInverse.getData
    val out = new Array[Double](n * n)
    var i = 0
    while (i < n) {
      val rowI = invRows(i)
      var j = 0
      while (j < n) {
        out(i + j * n) = rowI(j)
        j += 1
      }
      i += 1
    }
    out
  }

  /** SVD (pseudo-)inversion of a column-major n×n matrix via commons-math.
    * Does NOT throw on singular matrices; returns the Moore–Penrose
    * pseudo-inverse (tiny singular values are zeroed by the solver threshold).
    */
  private[block] def invertDenseSvd(colMajor: Array[Double], n: Int): Array[Double] = {
    import org.apache.commons.math3.linear.{Array2DRowRealMatrix, SingularValueDecomposition}
    val rows = Array.tabulate(n) { i =>
      Array.tabulate(n)(j => colMajor(i + j * n))
    }
    val realMatrix = new Array2DRowRealMatrix(rows, false)
    val svd = new SingularValueDecomposition(realMatrix)
    val invRows = svd.getSolver.getInverse.getData
    val out = new Array[Double](n * n)
    var i = 0
    while (i < n) {
      val rowI = invRows(i)
      var j = 0
      while (j < n) {
        out(i + j * n) = rowI(j)
        j += 1
      }
      i += 1
    }
    out
  }

  /** Invert a column-major n×n matrix: LU first, SVD fallback.
    * Mirrors the semantics of `BlockMatrixOps.localInverse` but runs entirely
    * locally (no Spark). Never throws: singular matrices fall back to the SVD
    * pseudo-inverse.
    */
  private[block] def invertDense(colMajor: Array[Double], n: Int): Array[Double] =
    try invertDenseLu(colMajor, n)
    catch { case _: IllegalArgumentException => invertDenseSvd(colMajor, n) }

  /** Slice a column-major n×n inverse array back into (rowsPerBlock ×
    * colsPerBlock) blocks, preserving the input block structure (including
    * partial edge blocks). Used by both the driver-side `luInverse` slicing
    * and the executor-side leaf inversion.
    */
  private[block] def sliceColumnMajorToBlocks(inv: Array[Double], n: Int,
                                               rowsPerBlock: Int, colsPerBlock: Int): Seq[((Int, Int), Matrix)] = {
    val numRowBlocks = (n + rowsPerBlock - 1) / rowsPerBlock
    val numColBlocks = (n + colsPerBlock - 1) / colsPerBlock
    (0 until numRowBlocks).flatMap { bi =>
      val rStart = bi * rowsPerBlock
      val rEnd = math.min(rStart + rowsPerBlock, n)
      (0 until numColBlocks).map { bj =>
        val cStart = bj * colsPerBlock
        val cEnd = math.min(cStart + colsPerBlock, n)
        val blockRows = rEnd - rStart
        val blockCols = cEnd - cStart
        val blockData = new Array[Double](blockRows * blockCols)
        var jj = 0
        while (jj < blockCols) {
          var ii = 0
          while (ii < blockRows) {
            blockData(ii + jj * blockRows) = inv((rStart + ii) + (cStart + jj) * n)
            ii += 1
          }
          jj += 1
        }
        ((bi, bj), new DenseMatrix(blockRows, blockCols, blockData).asInstanceOf[Matrix])
      }
    }
  }

  /** Minimal 2D grid partitioner (mirrors Spark MLlib's `GridPartitioner`, which
    * is `private[distributed]` and therefore not reusable from this package).
    *
    * Tiles a `rows x cols` block grid into cells of `rowsPerPart x colsPerPart`
    * blocks; `getPartition((i, j))` returns the cell id. For convenience it also
    * accepts a bare `Int` key and returns it unchanged, so the same partitioner
    * can cogroup records already keyed by cell id (identity).
    */
  final class GridPartitioner2(
      val rows: Int, val cols: Int, val rowsPerPart: Int, val colsPerPart: Int) extends Partitioner {
    val rowPartitions: Int = (rows + rowsPerPart - 1) / rowsPerPart
    val colPartitions: Int = (cols + colsPerPart - 1) / colsPerPart
    override val numPartitions: Int = rowPartitions * colPartitions
    override def getPartition(key: Any): Int = key match {
      case k: Int            => k
      case (i: Int, j: Int)  => (i / rowsPerPart) * colPartitions + (j / colsPerPart)
      case _                 => throw new IllegalArgumentException(s"Unsupported key $key")
    }
  }

  object GridPartitioner2 {
    /** Build a balanced 2D grid partitioner with roughly `numPartitions` cells. */
    def apply(rows: Int, cols: Int, numPartitions: Int): GridPartitioner2 = {
      require(rows > 0 && cols > 0 && numPartitions > 0,
        s"rows=$rows cols=$cols numPartitions=$numPartitions must all be > 0")
      val totalCells = rows.toLong * cols.toLong
      val target = math.max(1, math.min(numPartitions.toLong, totalCells).toInt)
      // Balance the grid around sqrt(target), weighted by the grid aspect ratio.
      val rp = math.max(1, math.min(rows, math.round(math.sqrt(target.toDouble * rows / cols)).toInt))
      val cp = math.max(1, math.min(cols, math.ceil(target.toDouble / rp).toInt))
      val rowsPerPart = (rows + rp - 1) / rp
      val colsPerPart = (cols + cp - 1) / cp
      new GridPartitioner2(rows, cols, rowsPerPart, colsPerPart)
    }
  }

  /** Carrier for a block routed to a grid partition in `multiplyGridPartitioned`.
    * `idxA`/`idxB` carry the indices that matter per role: left (i, j) ->
    * (idxA=i, idxB=j); right (j, k) -> (idxA=k, idxB=j).
    */
  final case class GridTaggedBlock(isLeft: Boolean, idxA: Int, idxB: Int, block: Matrix)
}

final class BlockMatrixOps private[sparkinverse] (val matrix: BlockMatrix) {
  private val logger = LoggerFactory.getLogger(classOf[BlockMatrixOps])
  private val iterativeStorageLevel = StorageLevel.MEMORY_AND_DISK_SER
  private val cachedMatrices: ListBuffer[BlockMatrix] = mutable.ListBuffer.empty
  private val cachedRDDs: ListBuffer[RDD[_]] = mutable.ListBuffer.empty

  private case class BlockQuadrants(e: BlockMatrix, f: BlockMatrix, g: BlockMatrix, h: BlockMatrix)

  private def withName(mat: BlockMatrix, name: String): BlockMatrix = {
    mat.blocks.setName(name)
    mat
  }

  private def shouldPersist(mat: BlockMatrix, threshold: Int = 1000000): Boolean = {
    val estimatedElements = mat.numRows() * mat.numCols()
    estimatedElements > threshold
  }

  private def persistAndTrack(mat: BlockMatrix, useCheckpoints: Boolean): BlockMatrix = {
    persistAndTrack(mat, useCheckpoints, shouldPersist(mat))
  }

  private def persistAndTrack(mat: BlockMatrix, useCheckpoints: Boolean, forcePersist: Boolean): BlockMatrix = {
    if (forcePersist) {
      if (useCheckpoints) {
        mat.blocks.persist(iterativeStorageLevel)
        mat.blocks.checkpoint()
      } else {
        mat.blocks.persist(iterativeStorageLevel)
      }
      cachedMatrices.addOne(mat)
    }
    mat
  }

  private def validateInverseInputs(useCheckpoints: Boolean): Unit = {
    require(!useCheckpoints || matrix.blocks.sparkContext.getCheckpointDir.isDefined,
      "Checkpoint directory must be configured when useCheckpoints=true. " +
      "Use sc.setCheckpointDir() to set the checkpoint directory.")
    require(matrix.numRows() == matrix.numCols(), 
      s"Matrix must be square for inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    require(matrix.colsPerBlock == matrix.rowsPerBlock, 
      s"Block dimensions must be square. Found rowsPerBlock=${matrix.rowsPerBlock} and colsPerBlock=${matrix.colsPerBlock}.")
    
    // Additional validation for iterative methods
    if (matrix.numRows() > 100000) {
      logger.warn("Large matrix detected ({}x{}). Consider using iterative methods for better performance.", 
        matrix.numRows(), matrix.numCols())
    }
  }

  private def effectiveMidDimSplits(requestedSplits: Int): Int = math.max(1, requestedSplits)

  private def persistIfNeeded(rdd: RDD[((Int, Int), Matrix)], storageLevel: StorageLevel): Boolean = {
    val shouldPersist = rdd.getStorageLevel == StorageLevel.NONE
    if (shouldPersist) {
      rdd.persist(storageLevel)
    }
    shouldPersist
  }

  private def splitQuadrants(m: Int, splitSize: Long, res: Long, materializeSharedSplit: Boolean): BlockQuadrants = {
    val rowsPerBlock = matrix.rowsPerBlock
    val colsPerBlock = matrix.colsPerBlock
    val blocks = matrix.blocks

    if (materializeSharedSplit) {
      // Compute quadrant classification once, cache it, then derive E/F/G/H as
      // lazy filters from the shared cached parent. The cached RDD is not
      // unpersisted here: the quadrant RDDs remain lazy and are consumed later
      // by inverseInternal, which materializes the final output before cleanup.
      val tagged: RDD[((Int, Int), ((Int, Int), Matrix))] = blocks.map { case ((i, j), block) =>
        val qi = if (i < m) 0 else 1
        val qj = if (j < m) 0 else 1
        val ni = if (qi == 0) i else i - m
        val nj = if (qj == 0) j else j - m
        ((qi, qj), ((ni, nj), block))
      }
      tagged.persist(iterativeStorageLevel)
      tagged.count()
      cachedRDDs.addOne(tagged)

      def quadrant(qi: Int, qj: Int): RDD[((Int, Int), Matrix)] =
        tagged.filter { case ((a, b), _) => a == qi && b == qj }
          .map { case (_, blockEntry) => blockEntry }

      BlockQuadrants(
        withName(new BlockMatrix(quadrant(0, 0), rowsPerBlock, colsPerBlock, splitSize, splitSize), "E"),
        withName(new BlockMatrix(quadrant(0, 1), rowsPerBlock, colsPerBlock, splitSize, res), "F"),
        withName(new BlockMatrix(quadrant(1, 0), rowsPerBlock, colsPerBlock, res, splitSize), "G"),
        withName(new BlockMatrix(quadrant(1, 1), rowsPerBlock, colsPerBlock, res, res), "H")
      )
    } else {
      val e = withName(new BlockMatrix(
        blocks.filter { case ((i, j), _) => i < m && j < m },
        rowsPerBlock, colsPerBlock, splitSize, splitSize), "E")
      val f = withName(new BlockMatrix(
        blocks.filter { case ((i, j), _) => i < m && j >= m }.map { case ((i, j), block) => ((i, j - m), block) },
        rowsPerBlock, colsPerBlock, splitSize, res), "F")
      val g = withName(new BlockMatrix(
        blocks.filter { case ((i, j), _) => i >= m && j < m }.map { case ((i, j), block) => ((i - m, j), block) },
        rowsPerBlock, colsPerBlock, res, splitSize), "G")
      val h = withName(new BlockMatrix(
        blocks.filter { case ((i, j), _) => i >= m && j >= m }.map { case ((i, j), block) => ((i - m, j - m), block) },
        rowsPerBlock, colsPerBlock, res, res), "H")

      BlockQuadrants(e, f, g, h)
    }
  }

  private def shiftAndScaleBlocks(blocks: RDD[((Int, Int), Matrix)], rowOffset: Int = 0, colOffset: Int = 0,
                                  scale: Double = 1.0): RDD[((Int, Int), Matrix)] = {
    if (rowOffset == 0 && colOffset == 0 && scale == 1.0) {
      blocks
    } else {
      blocks.map { case ((i, j), mat) =>
        val shiftedIndex = (i + rowOffset, j + colOffset)
        val adjusted = if (scale == 1.0) mat else MatrixInternals.scaleDenseCopy(mat, scale)
        (shiftedIndex, adjusted)
      }
    }
  }

  private def invertPartition(partition: BlockMatrix, partitionBlockSize: Int, recurseThresholdInBlocks: Int,
                              config: RecursiveInverseConfig, depth: Int, name: String): BlockMatrix = {
    val inv =
      if (partitionBlockSize > recurseThresholdInBlocks) {
        new BlockMatrixOps(partition).inverseInternal(config, depth + 1)
      } else {
        // Leaf of the recursion. By default invert the small matrix on a single
        // executor inside the RDD DAG (no driver collect), keeping the whole
        // recursion lazy. `driverLeafInverse` falls back to the original
        // driver-side `localInverse()` for A/B comparison.
        if (config.driverLeafInverse)
          new BlockMatrixOps(partition).localInverse()
        else
          new BlockMatrixOps(partition).localInverseOnExecutor()
      }
    persistAndTrack(withName(inv, name), config.useCheckpoints)
  }

  def svdInverse(): BlockMatrix = {
    val colsPerBlock = matrix.colsPerBlock
    val rowsPerBlock = matrix.rowsPerBlock
    val indexed = matrix.toIndexedRowMatrix()
    val n = indexed.numCols().toInt
    
    require(matrix.numRows() == matrix.numCols(), 
      s"Matrix must be square for SVD inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    
    val svd = indexed.computeSVD(n, computeU = true, rCond = 0)
    
    // Check for singular matrix
    if (svd.s.size < n) {
      val smallestSingularValue = if (svd.s.size > 0) svd.s.toArray.min else 0.0
      throw new IllegalArgumentException(
        s"Matrix is singular (rank deficiency detected). " +
        s"Matrix size: ${n}x${n}, Non-zero singular values: ${svd.s.size}, " +
        s"Smallest singular value: $smallestSingularValue. " +
        s"Consider using a pseudo-inverse or adding regularization.")
    }
    
    // Check for near-singular matrix
    val smallestSingularValue = svd.s.toArray.min
    val largestSingularValue = svd.s.toArray.max
    val conditionNumber = largestSingularValue / smallestSingularValue
    if (conditionNumber > 1e12) {
      logger.warn("Matrix is ill-conditioned (condition number ~{}). " +
        "SVD inverse may be numerically unstable. Consider using iterative methods with regularization.", 
        conditionNumber)
    }

    val invS = DenseMatrix.diag(new DenseVector(svd.s.toArray.map(x => math.pow(x, -1))))
    svd.U.multiply(invS).multiply(svd.V.transpose).toBlockMatrix(colsPerBlock, rowsPerBlock).transpose
  }

  /** LU-based local matrix inversion using Apache Commons Math.
    *
    * Uses LU decomposition with partial pivoting, which is ~2× faster than SVD
    * for the base case (matrices up to ~4096 elements / 64×64).
    *
    * On singular or near-singular matrices, throws IllegalArgumentException
    * (caller should fallback to SVD or pseudo-inverse).
    */
  def luInverse(): BlockMatrix = {
    import org.apache.commons.math3.linear.{LUDecomposition, Array2DRowRealMatrix, SingularMatrixException}

    val colsPerBlock = matrix.colsPerBlock
    val rowsPerBlock = matrix.rowsPerBlock
    val local = matrix.toLocalMatrix()
    val n = local.numRows

    require(matrix.numRows() == matrix.numCols(),
      s"Matrix must be square for LU inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    require(n == local.numCols,
      s"Local matrix must be square for LU inversion. Found ${n} rows and ${local.numCols} columns.")

    try {
      // Use 1e-12 singularity threshold (appropriate for double precision)
      val flatData = local.toArray.map(_.toDouble)
      val rowData = Array.tabulate(n)(i => flatData.slice(i * n, (i + 1) * n))
      val realMatrix = new Array2DRowRealMatrix(rowData, false)
      val luDecomp = new LUDecomposition(realMatrix, 1e-12)

      if (!luDecomp.getSolver.isNonSingular) {
        throw new IllegalArgumentException(
          s"Matrix is singular or near-singular (LU pivot threshold 1e-12). " +
          s"Matrix size: ${n}x${n}. Consider using SVD inverse or pseudo-inverse.")
      }

      val inverseData = luDecomp.getSolver.getInverse.getData
      val localInv = new DenseMatrix(n, n, inverseData.flatten)

      // Reconstruct as BlockMatrix with the SAME block sizing as the input,
      // slicing the local inverse into (rowsPerBlock × colsPerBlock) blocks.
      // Using a single block of size n×n when n > blockDim silently breaks
      // downstream multiplications against matrices with the original block
      // structure.
      val numRowBlocks = ((n + rowsPerBlock - 1) / rowsPerBlock).toInt
      val numColBlocks = ((n + colsPerBlock - 1) / colsPerBlock).toInt
      val sliced: Seq[((Int, Int), org.apache.spark.mllib.linalg.Matrix)] =
        (0 until numRowBlocks).flatMap { bi =>
          val rStart = bi * rowsPerBlock
          val rEnd = math.min(rStart + rowsPerBlock, n)
          (0 until numColBlocks).map { bj =>
            val cStart = bj * colsPerBlock
            val cEnd = math.min(cStart + colsPerBlock, n)
            val blockRows = rEnd - rStart
            val blockCols = cEnd - cStart
            val blockData = new Array[Double](blockRows * blockCols)
            var jj = 0
            while (jj < blockCols) {
              var ii = 0
              while (ii < blockRows) {
                blockData(ii + jj * blockRows) = localInv.values((rStart + ii) + (cStart + jj) * n)
                ii += 1
              }
              jj += 1
            }
            ((bi, bj), new DenseMatrix(blockRows, blockCols, blockData).asInstanceOf[org.apache.spark.mllib.linalg.Matrix])
          }
        }
      new BlockMatrix(matrix.blocks.sparkContext.parallelize(sliced, math.max(1, numRowBlocks * numColBlocks)),
        rowsPerBlock, colsPerBlock, n.toLong, n.toLong)

    } catch {
      case e: SingularMatrixException =>
        throw new IllegalArgumentException(
          s"Matrix is singular (LU decomposition failed). " +
          s"Matrix size: ${n}x${n}. Consider using SVD inverse or pseudo-inverse.", e)
    }
  }

  def localInverse(): BlockMatrix = {
    // Fast path: try LU decomposition first (~2× faster than SVD)
    try {
      luInverse()
    } catch {
      case _: IllegalArgumentException =>
        // Fallback to SVD for singular/ill-conditioned matrices
        logger.debug("LU inverse failed, falling back to SVD")
        svdInverse()
    }
  }

  /** Invert this (small, square) BlockMatrix entirely on a single executor,
    * inside the RDD DAG, WITHOUT triggering a driver action.
    *
    * All blocks are brought to one partition (repartition(1) when the blocks
    * are spread across more than one partition), then a single `mapPartitions`
    * task assembles the full n×n matrix, inverts it locally (LU with an SVD
    * pseudo-inverse fallback), and re-emits the result as blocks with the SAME
    * block sizing as the input.
    *
    * The returned BlockMatrix is lazy: no `toLocalMatrix`/`collect` happens on
    * the driver. This is what the recursive inverse uses at its leaves so the
    * whole recursion builds a single DAG and materializes via at most one final
    * action, instead of one driver action per leaf.
    */
  private[block] def localInverseOnExecutor(): BlockMatrix = {
    val rowsPerBlock = matrix.rowsPerBlock
    val colsPerBlock = matrix.colsPerBlock
    val nRows = matrix.numRows()
    val nCols = matrix.numCols()
    require(nRows == nCols,
      s"Matrix must be square for inversion. Found ${nRows} rows and ${nCols} columns.")
    require(rowsPerBlock == colsPerBlock,
      s"Block dimensions must be square. Found rowsPerBlock=${rowsPerBlock} and colsPerBlock=${colsPerBlock}.")
    val n = nRows.toInt

    val blocks = matrix.blocks
    // Bring all blocks to a single partition so one executor can invert the
    // whole matrix. repartition(1) is a shuffle *transformation* (not an
    // action), so no driver collect occurs. Skip the shuffle when the blocks
    // are already in a single partition.
    val singlePartition =
      if (blocks.getNumPartitions <= 1) blocks
      else blocks.repartition(1)

    val nCapture = n
    val rpbCapture = rowsPerBlock
    val cpbCapture = colsPerBlock
    val invertedBlocks = singlePartition.mapPartitions { iter =>
      val collected = iter.toArray
      val full = new Array[Double](nCapture * nCapture)
      var idx = 0
      while (idx < collected.length) {
        val ((bi, bj), m) = collected(idx)
        val rStart = bi * rpbCapture
        val cStart = bj * cpbCapture
        val arr = m.toArray
        val mRows = m.numRows
        val mCols = m.numCols
        var c = 0
        while (c < mCols) {
          var r = 0
          while (r < mRows) {
            full((rStart + r) + (cStart + c) * nCapture) = arr(r + c * mRows)
            r += 1
          }
          c += 1
        }
        idx += 1
      }
      val inv = BlockMatrixOps.invertDense(full, nCapture)
      BlockMatrixOps.sliceColumnMajorToBlocks(inv, nCapture, rpbCapture, cpbCapture).iterator
    }

    new BlockMatrix(invertedBlocks, rowsPerBlock, colsPerBlock, nRows, nCols)
  }

  def negate(): BlockMatrix = {
    val newBlocks = matrix.blocks.map { case ((i, j), mat) =>
      ((i, j), MatrixInternals.scaleDenseCopy(mat, -1.0))
    }
    new BlockMatrix(newBlocks, matrix.rowsPerBlock, matrix.colsPerBlock, matrix.numRows(), matrix.numCols())
  }

  def inverse(): BlockMatrix = inverse(RecursiveInverseConfig())

  def inverse(config: RecursiveInverseConfig): BlockMatrix = inverseInternal(config, depth = 0)

  private[block] def inverseInternal(config: RecursiveInverseConfig, depth: Int): BlockMatrix = {
    validateInverseInputs(config.useCheckpoints)
    require(config.regularizationLambda >= 0.0,
      s"Regularization lambda must be non-negative. Got regularizationLambda=${config.regularizationLambda}.")
    val colsPerBlock = matrix.colsPerBlock
    val rowsPerBlock = matrix.rowsPerBlock
    val midSplits = effectiveMidDimSplits(config.midSplits)
    val numBlockCols = ((matrix.numCols() + colsPerBlock - 1) / colsPerBlock).toInt
    if (matrix.numRows() <= config.limit || numBlockCols <= 1) {
      // Base case: the matrix is small enough to invert on a single executor.
      // Route through localInverseOnExecutor so that even the top-level base
      // case stays inside the RDD DAG (no driver collect), consistent with the
      // recursive leaves. `driverLeafInverse` selects the original driver
      // path for A/B comparison.
      return if (config.driverLeafInverse) localInverse() else localInverseOnExecutor()
    }
    val m = (numBlockCols + 1) / 2
    val splitSize = math.min(matrix.numRows(), m.toLong * rowsPerBlock)
    val numParts = matrix.blocks.getNumPartitions

    logger.info("Input matrix shape: {}, {} At depth={}", matrix.numRows(), matrix.numCols(), depth)

    val res = matrix.numRows() - splitSize
    val persistThreshold = config.minBlockSizeForPersistence
    val materializeSharedSplit = config.useCheckpoints || shouldPersist(matrix, persistThreshold)
    val BlockQuadrants(e, f, g, h) = splitQuadrants(m, splitSize, res, materializeSharedSplit)

    persistAndTrack(e, config.useCheckpoints, shouldPersist(e, persistThreshold))
    persistAndTrack(f, config.useCheckpoints, shouldPersist(f, persistThreshold))
    persistAndTrack(g, config.useCheckpoints, shouldPersist(g, persistThreshold))
    persistAndTrack(h, config.useCheckpoints, shouldPersist(h, persistThreshold))

    val recurseThresholdInBlocks = math.max(1, config.limit / colsPerBlock)
    // Local multiply selector. Default Auto picks Grid when its per-partition
    // working set is small enough, else CollectFree; Mllib is the collect-based
    // baseline for A/B benchmarking.
    def mul(left: BlockMatrix, right: BlockMatrix): BlockMatrix =
      config.multiplyStrategy match {
        case MultiplyStrategy.Mllib      => left.multiply(right, midSplits)
        case MultiplyStrategy.CollectFree => multiplyCollectFreeShuffle(left, right, midSplits)
        case MultiplyStrategy.Grid       => multiplyGridPartitioned(left, right, midSplits)
        case MultiplyStrategy.Auto       =>
          if (preferGridMultiply(left, right, midSplits)) multiplyGridPartitioned(left, right, midSplits)
          else multiplyCollectFreeShuffle(left, right, midSplits)
      }

    val eInv = invertPartition(e, m, recurseThresholdInBlocks, config, depth, "E_inv")
    val geInv = withName(mul(g, eInv), "GE_inv")
    val eInvF = withName(mul(eInv, f), "E_invF")
    persistAndTrack(geInv, config.useCheckpoints, shouldPersist(geInv, persistThreshold))
    persistAndTrack(eInvF, config.useCheckpoints, shouldPersist(eInvF, persistThreshold))

    val schur = withName(h.subtract(mul(g, eInvF)), "S")
    persistAndTrack(schur, config.useCheckpoints, shouldPersist(schur, persistThreshold))

    val sInv = invertPartition(schur, m, recurseThresholdInBlocks, config, depth, "S_inv")
    val sInvGeInv = withName(mul(sInv, geInv), "S_invGE_inv")
    val eInvFSInv = withName(mul(eInvF, sInv), "E_invFS_inv")
    persistAndTrack(sInvGeInv, config.useCheckpoints, shouldPersist(sInvGeInv, persistThreshold))
    persistAndTrack(eInvFSInv, config.useCheckpoints, shouldPersist(eInvFSInv, persistThreshold))

    val topLeft = eInv.add(mul(eInvFSInv, geInv))
    val sc = topLeft.blocks.sparkContext
    val unionedBlocks = sc.union(
      topLeft.blocks,
      shiftAndScaleBlocks(eInvFSInv.blocks, colOffset = m, scale = -1.0),
      shiftAndScaleBlocks(sInvGeInv.blocks, rowOffset = m, scale = -1.0),
      shiftAndScaleBlocks(sInv.blocks, rowOffset = m, colOffset = m)
    )
    val defaultOutputParts = math.max(numParts, math.min(unionedBlocks.getNumPartitions, numParts * 2))
    val outputParts = config.targetOutputPartitions.getOrElse(defaultOutputParts)
    val allBlocks = MatrixInternals.maybeCoalesceNoShuffle(unionedBlocks, outputParts, config.unionCoalesceThreshold)
    val bm = new BlockMatrix(allBlocks, rowsPerBlock, colsPerBlock, matrix.numRows(), matrix.numCols())

    // Spark RDDs are lazy: the returned BlockMatrix still depends on the
    // tracked intermediates above until an action materializes its blocks.
    // Persist + materialize the output before unpersisting those parents so
    // callers do not recompute from dropped caches, and so checkpoint() (when
    // enabled) is actually written before parent lineage is released.
    val shouldMaterializeOutput = config.useCheckpoints || cachedMatrices.nonEmpty || cachedRDDs.nonEmpty
    if (shouldMaterializeOutput) {
      bm.blocks.persist(iterativeStorageLevel)
    }
    if (config.useCheckpoints) {
      bm.blocks.checkpoint()
    }
    if (shouldMaterializeOutput) {
      bm.blocks.count()
    }

    cachedMatrices.foreach(cached => cached.blocks.unpersist(true))
    cachedRDDs.foreach(_.unpersist(true))
    bm
  }

  /** Compute ‖A‖₁, the maximum absolute column sum.
    * Cost: 1 shuffle + 1 distributed max action.
    */
  def normOne(): Double = {
    val cpb = matrix.colsPerBlock
    matrix.blocks.flatMap { case ((_, j), mat) =>
      val arr = mat.toArray
      val nRows = mat.numRows
      val nCols = mat.numCols
      val results = new Array[(Int, Double)](nCols)
      var c = 0
      while (c < nCols) {
        var colSum = 0.0
        var r = 0
        while (r < nRows) {
          colSum += math.abs(arr(r + c * nRows))
          r += 1
        }
        results(c) = (j * cpb + c, colSum)
        c += 1
      }
      results.iterator
    }.reduceByKey(_ + _).values.max()
  }

  /** Compute ‖A‖∞, the maximum absolute row sum.
    * Cost: 1 shuffle + 1 distributed max action.
    */
  def normInf(): Double = {
    val rpb = matrix.rowsPerBlock
    matrix.blocks.flatMap { case ((i, _), mat) =>
      val arr = mat.toArray
      val nRows = mat.numRows
      val nCols = mat.numCols
      val results = new Array[(Int, Double)](nRows)
      var r = 0
      while (r < nRows) {
        var rowSum = 0.0
        var c = 0
        while (c < nCols) {
          rowSum += math.abs(arr(r + c * nRows))
          c += 1
        }
        results(r) = (i * rpb + r, rowSum)
        r += 1
      }
      results.iterator
    }.reduceByKey(_ + _).values.max()
  }

  def frobeniusNormSquared(): Double = {
    matrix.blocks.map { case (_, mat) =>
      val arr = mat.toArray
      var i = 0
      var sum = 0.0
      while (i < arr.length) {
        val v = arr(i)
        sum += v * v
        i += 1
      }
      sum
    }.sum()
  }

  def scalarMultiply(scalar: Double): BlockMatrix = {
    val newBlocks = matrix.blocks.map { case ((i, j), mat) =>
      ((i, j), MatrixInternals.scaleDenseCopy(mat, scalar))
    }
    new BlockMatrix(newBlocks, matrix.rowsPerBlock, matrix.colsPerBlock, matrix.numRows(), matrix.numCols())
  }

  private def squareMultiply(source: BlockMatrix, midSplits: Int): BlockMatrix = {
    require(source.numRows() == source.numCols(), "Matrix has to be square!")
    require(source.colsPerBlock == source.rowsPerBlock, "Sub-matrices has to be square!")
    require(midSplits >= 1, s"midSplits must be >= 1, got $midSplits")
    val numBlockRows = ((source.numRows() + source.rowsPerBlock - 1) / source.rowsPerBlock).toInt
    val numBlockCols = ((source.numCols() + source.colsPerBlock - 1) / source.colsPerBlock).toInt
    val basePartitions = math.max(1, source.blocks.getNumPartitions)
    val midPartitions = math.max(basePartitions, math.min(numBlockCols * midSplits, basePartitions * midSplits))
    val outputPartitions = math.max(basePartitions, math.min(numBlockRows * numBlockCols, basePartitions * midSplits))
    val midPartitioner = new HashPartitioner(midPartitions)
    val outputPartitioner = new HashPartitioner(outputPartitions)

    val partialProducts = source.blocks
      .flatMap { case ((rowBlockIndex, colBlockIndex), block) =>
        Iterator(
          (colBlockIndex, BlockMatrixOps.MidTaggedBlock(rowBlockIndex, block, isLeftRole = true)),
          (rowBlockIndex, BlockMatrixOps.MidTaggedBlock(colBlockIndex, block, isLeftRole = false))
        )
      }
      .partitionBy(midPartitioner)
      .mapPartitions { iter =>
        val groupedByMid = mutable.HashMap.empty[Int, BlockMatrixOps.MidBlockBuffers]
        iter.foreach { case (midIndex, taggedBlock) =>
          val buffers = groupedByMid.getOrElseUpdate(
            midIndex,
            BlockMatrixOps.MidBlockBuffers(ArrayBuffer.empty[(Int, Matrix)], ArrayBuffer.empty[(Int, Matrix)])
          )
          if (taggedBlock.isLeftRole) {
            buffers.left += ((taggedBlock.blockIndex, taggedBlock.block))
          } else {
            buffers.right += ((taggedBlock.blockIndex, taggedBlock.block))
          }
        }
        groupedByMid.iterator.flatMap { case (_, buffers) =>
          for {
            (rowBlockIndex, leftBlock) <- buffers.left.iterator
            (colBlockIndex, rightBlock) <- buffers.right.iterator
          } yield ((rowBlockIndex, colBlockIndex), BlockMatrixOps.multiplyBlocks(leftBlock, rightBlock))
        }
      }

    val newBlocks = partialProducts.reduceByKey(outputPartitioner,
      (left, right) => BlockMatrixOps.addBlocks(left, right))
    new BlockMatrix(newBlocks, source.rowsPerBlock, source.colsPerBlock, source.numRows(), source.numCols())
  }

  /** Two-shuffle collect-free general block multiply (CollectFree strategy).
    * Same shuffle pattern as `squareMultiply` (flatMap -> partitionBy(mid) ->
    * mapPartitions -> reduceByKey). No driver action, but two shuffle stages and
    * a reduceByKey over all (i,k) partials. Kept for A/B benchmarking against
    * `multiplyGridPartitioned`.
    *
    * Requires `left.colsPerBlock == right.rowsPerBlock` (inner block dimension).
    */
  private def multiplyCollectFreeShuffle(left: BlockMatrix, right: BlockMatrix, midSplits: Int): BlockMatrix = {
    require(left.colsPerBlock == right.rowsPerBlock,
      s"Inner block dimension mismatch: left.colsPerBlock=${left.colsPerBlock} vs right.rowsPerBlock=${right.rowsPerBlock}")
    require(left.numCols() == right.numRows(),
      s"Inner matrix dimension mismatch: left.numCols=${left.numCols()} vs right.numRows=${right.numRows()}")
    require(midSplits >= 1, s"midSplits must be >= 1, got $midSplits")

    val lRowBlocks = ((left.numRows() + left.rowsPerBlock - 1) / left.rowsPerBlock).toInt
    val lColBlocks = ((left.numCols() + left.colsPerBlock - 1) / left.colsPerBlock).toInt
    val rColBlocks = ((right.numCols() + right.colsPerBlock - 1) / right.colsPerBlock).toInt

    val basePartitions = math.max(left.blocks.getNumPartitions, right.blocks.getNumPartitions)
    val midPartitions = math.max(basePartitions, math.min(lColBlocks * midSplits, basePartitions * midSplits))
    val outputPartitions = math.max(basePartitions, math.min(lRowBlocks * rColBlocks, basePartitions * midSplits))
    val midPartitioner = new HashPartitioner(midPartitions)
    val outputPartitioner = new HashPartitioner(outputPartitions)

    // Tag each block with the mid index it contributes to (its shared inner
    // block index). Left block (i, j) -> mid j; right block (j, k) -> mid j.
    val leftTagged = left.blocks.flatMap { case ((i, j), blk) =>
      Iterator((j, BlockMatrixOps.MidTaggedBlock(i, blk, isLeftRole = true)))
    }
    val rightTagged = right.blocks.flatMap { case ((j, k), blk) =>
      Iterator((j, BlockMatrixOps.MidTaggedBlock(k, blk, isLeftRole = false)))
    }

    val partialProducts = leftTagged
      .union(rightTagged)
      .partitionBy(midPartitioner)
      .mapPartitions { iter =>
        val groupedByMid = mutable.HashMap.empty[Int, BlockMatrixOps.MidBlockBuffers]
        iter.foreach { case (midIndex, taggedBlock) =>
          val buffers = groupedByMid.getOrElseUpdate(
            midIndex,
            BlockMatrixOps.MidBlockBuffers(ArrayBuffer.empty[(Int, Matrix)], ArrayBuffer.empty[(Int, Matrix)])
          )
          if (taggedBlock.isLeftRole) {
            buffers.left += ((taggedBlock.blockIndex, taggedBlock.block))
          } else {
            buffers.right += ((taggedBlock.blockIndex, taggedBlock.block))
          }
        }
        groupedByMid.iterator.flatMap { case (_, buffers) =>
          for {
            (rowBlockIndex, leftBlock) <- buffers.left.iterator
            (colBlockIndex, rightBlock) <- buffers.right.iterator
          } yield ((rowBlockIndex, colBlockIndex), BlockMatrixOps.multiplyBlocks(leftBlock, rightBlock))
        }
      }

    val newBlocks = partialProducts.reduceByKey(outputPartitioner,
      (l, r) => BlockMatrixOps.addBlocks(l, r))
    new BlockMatrix(newBlocks, left.rowsPerBlock, right.colsPerBlock, left.numRows(), right.numCols())
  }

  /** Heuristic for the Auto strategy: prefer the single-shuffle Grid multiply
    * when the estimated per-partition working set (left row-band + right
    * col-band blocks) fits comfortably in memory; otherwise the two-shuffle
    * CollectFree path avoids Grid's block replication and lower per-task memory.
    * Threshold is conservative so a cluster with many concurrent tasks per
    * executor does not blow the heap.
    */
  private def preferGridMultiply(left: BlockMatrix, right: BlockMatrix, midSplits: Int): Boolean = {
    val lRowBlocks = ((left.numRows() + left.rowsPerBlock - 1) / left.rowsPerBlock).toInt
    val lColBlocks = ((left.numCols() + left.colsPerBlock - 1) / left.colsPerBlock).toInt
    val rColBlocks = ((right.numCols() + right.colsPerBlock - 1) / right.colsPerBlock).toInt
    val basePartitions = math.max(left.blocks.getNumPartitions, right.blocks.getNumPartitions)
    val numPartitions = math.max(1, basePartitions * math.max(1, midSplits))
    val gp = BlockMatrixOps.GridPartitioner2.apply(lRowBlocks, rColBlocks, numPartitions)
    val perPartBlocks = gp.rowsPerPart.toLong * lColBlocks + gp.colsPerPart.toLong * lColBlocks
    val blockBytes = left.rowsPerBlock.toLong * left.colsPerBlock * 8L
    val perPartBytes = perPartBlocks * blockBytes
    // ~128 MiB per partition working set.
    perPartBytes <= 128L * 1024L * 1024L
  }

  /** SUMMA-style 2D grid multiply (Grid strategy), one shuffle stage, no driver
    * action and no final reduceByKey.
    *
    * Uses MLlib's `GridPartitioner` to tile the OUTPUT block grid (lRowBlocks x
    * rColBlocks) into a 2D array of partitions. Each left block (i, j) is
    * replicated to every partition in output-row i, and each right block (j, k)
    * to every partition in output-col k. A `cogroup` by grid partition then
    * brings, for each output tile, all A[i, *] and B[*, k] together so every
    * output block (i, k) is computed in exactly one partition (sum over j).
    *
    * Compared to `multiplyCollectFreeShuffle` this is a single shuffle and moves
    * O(n^2 * sqrt(P)) block-records instead of O(n^3) partials.
    *
    * Requires `left.colsPerBlock == right.rowsPerBlock` (inner block dimension).
    */
  private def multiplyGridPartitioned(left: BlockMatrix, right: BlockMatrix, midSplits: Int): BlockMatrix = {
    require(left.colsPerBlock == right.rowsPerBlock,
      s"Inner block dimension mismatch: left.colsPerBlock=${left.colsPerBlock} vs right.rowsPerBlock=${right.rowsPerBlock}")
    require(left.numCols() == right.numRows(),
      s"Inner matrix dimension mismatch: left.numCols=${left.numCols()} vs right.numRows=${right.numRows()}")
    require(midSplits >= 1, s"midSplits must be >= 1, got $midSplits")

    val lRowBlocks = ((left.numRows() + left.rowsPerBlock - 1) / left.rowsPerBlock).toInt
    val rColBlocks = ((right.numCols() + right.colsPerBlock - 1) / right.colsPerBlock).toInt

    val basePartitions = math.max(left.blocks.getNumPartitions, right.blocks.getNumPartitions)
    val numPartitions = math.max(1, basePartitions * math.max(1, midSplits))
    val gridPart = BlockMatrixOps.GridPartitioner2.apply(lRowBlocks, rColBlocks, numPartitions)

    // For each output row i, the distinct partitions in its row-band; for each
    // output col k, the distinct partitions in its col-band. A left block (i, j)
    // must reach every partition handling some (i, k); a right block (j, k) every
    // partition handling some (i, k).
    val rowBandPartitions: Array[Array[Int]] = Array.tabulate(lRowBlocks) { i =>
      (0 until rColBlocks).iterator.map(k => gridPart.getPartition((i, k))).toArray.distinct
    }
    val colBandPartitions: Array[Array[Int]] = Array.tabulate(rColBlocks) { k =>
      (0 until lRowBlocks).iterator.map(i => gridPart.getPartition((i, k))).toArray.distinct
    }

    val rowBandBcast = left.blocks.sparkContext.broadcast(rowBandPartitions)
    val colBandBcast = left.blocks.sparkContext.broadcast(colBandPartitions)

    // Tag left blocks (i, j) with their row-band partitions and right blocks
    // (j, k) with their col-band partitions, then group by partition id. Using a
    // case class gives a clean ClassTag for groupByKey. For left we store
    // (idxA=i, idxB=j); for right (idxA=k, idxB=j) so the per-partition step can
    // key lefts by i and rights by k.
    val leftTagged: RDD[(Int, BlockMatrixOps.GridTaggedBlock)] = left.blocks.flatMap { case ((i, j), blk) =>
      rowBandBcast.value(i).iterator.map(p => (p, BlockMatrixOps.GridTaggedBlock(isLeft = true, idxA = i, idxB = j, blk)))
    }
    val rightTagged: RDD[(Int, BlockMatrixOps.GridTaggedBlock)] = right.blocks.flatMap { case ((j, k), blk) =>
      colBandBcast.value(k).iterator.map(p => (p, BlockMatrixOps.GridTaggedBlock(isLeft = false, idxA = k, idxB = j, blk)))
    }

    val productBlocks = leftTagged.union(rightTagged).groupByKey(gridPart).flatMap { case (_, blocks) =>
      val leftByI = mutable.HashMap.empty[Int, mutable.HashMap[Int, Matrix]]
      val rightByK = mutable.HashMap.empty[Int, mutable.HashMap[Int, Matrix]]
      blocks.foreach { tb =>
        if (tb.isLeft) {
          leftByI.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, Matrix]).put(tb.idxB, tb.block)
        } else {
          rightByK.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, Matrix]).put(tb.idxB, tb.block)
        }
      }
      // Each output block (i, k) in this grid tile is computed exactly once:
      // C(i, k) = sum_j A(i, j) * B(j, k).
      (for (i <- leftByI.keys; k <- rightByK.keys) yield {
        val aRow = leftByI(i)
        val bCol = rightByK(k)
        var acc: Matrix = null
        aRow.foreach { case (j, a) =>
          bCol.get(j) match {
            case Some(b) =>
              val prod = BlockMatrixOps.multiplyBlocks(a, b)
              acc = if (acc == null) prod else BlockMatrixOps.addBlocks(acc, prod)
            case None =>
          }
        }
        ((i, k), acc)
      }).filter { case (_, m) => m != null }.iterator
    }

    new BlockMatrix(productBlocks, left.rowsPerBlock, right.colsPerBlock, left.numRows(), right.numCols())
  }

  private[sparkinverse] def squareBlocks(midSplits: Int): BlockMatrix =
    squareMultiply(matrix, midSplits)

  // Builds residual powers R^2 .. R^(maxExponent) using repeated squaring to
  // minimize multiply calls (e.g. R^4 = (R^2)^2 needs 2 multiplies instead of 3).
  // CoordinateMatrixOps uses sequential multiplication instead, which may
  // accumulate floating-point errors differently but is simpler for sparse data.
  private def buildHyperpowerPowers(residual: BlockMatrix, maxExponent: Int,
                                    midSplits: Int, storageLevel: StorageLevel): Seq[BlockMatrix] = {
    if (maxExponent < 2) {
      return Seq.empty
    }

    val powers = mutable.HashMap(1 -> residual)
    val builtPowers = ListBuffer.empty[BlockMatrix]
    var exponent = 2
    while (exponent <= maxExponent) {
      val nextPower =
        if (exponent % 2 == 0) {
          squareMultiply(powers(exponent / 2), midSplits)
        } else {
          val split = Integer.highestOneBit(exponent - 1)
          powers(split).multiply(powers(exponent - split), midSplits)
        }
      nextPower.blocks.persist(storageLevel)
      powers(exponent) = nextPower
      builtPowers += nextPower
      exponent += 1
    }
    builtPowers.toList
  }

  private def buildHyperpowerCorrection(eye: BlockMatrix, residual: BlockMatrix, order: Int,
                                        midSplits: Int, storageLevel: StorageLevel): (BlockMatrix, Seq[BlockMatrix]) = {
    require(order >= 2, "hyperpower order must be at least 2")
    // Classical hyperpower correction: C = I + R + R² + ... + R^{order-1}
    var correction = eye.add(residual)
    val extraPowers = buildHyperpowerPowers(residual, order - 1, midSplits, storageLevel)
    extraPowers.foreach { power =>
      correction = correction.add(power)
    }
    (correction, extraPowers)
  }

  private[sparkinverse] def hyperpowerCorrection(order: Int, midSplits: Int): BlockMatrix = {
    require(order >= 2, "hyperpower order must be at least 2")
    require(matrix.numRows() == matrix.numCols(), "Matrix has to be square!")
    require(matrix.colsPerBlock == matrix.rowsPerBlock, "Sub-matrices has to be square!")

    val eye = MatrixInternals.eyeBlockMatrix(
      matrix.numRows(),
      1.0,
      matrix.rowsPerBlock,
      matrix.colsPerBlock,
      iterativeStorageLevel,
      matrix
    )
    val (correction, extraPowers) = buildHyperpowerCorrection(
      eye,
      matrix,
      order,
      midSplits,
      iterativeStorageLevel
    )
    extraPowers.foreach(_.blocks.unpersist(false))
    correction
  }

  // ── Initial scaling computation ──────────────────────────────────────────

  /** Compute the initial scaling α for X₀ = α·Aᵀ using the chosen strategy. */
  private def computeInitialAlpha(config: IterativeInverseConfig): Double = {
    val midSplits = math.max(1, config.midSplits)

    config.alphaStrategy match {
      case AlphaStrategy.NormProduct =>
        // Original strategy: α = 1/(‖A‖₁ · ‖A‖_∞)
        // Cost: 2 shuffles + 2 actions (one per norm)
        val norm1 = normOne()
        val normInfValue = normInf()
        val alpha = 1.0 / (norm1 * normInfValue)
        logger.info("Alpha strategy=NormProduct: ||A||_1={}, ||A||_inf={}, alpha={}",
          norm1, normInfValue, alpha)
        alpha

      case AlphaStrategy.Frobenius =>
        // α = 1/‖A‖²_F since ‖A‖²_F = Σσᵢ² ≥ σ₁².
        // Cost: 1 Spark action (map + sum, no shuffle)
        val frobSq = frobeniusNormSquared()
        val alpha = 1.0 / frobSq
        logger.info("Alpha strategy=Frobenius: ||A||_F^2={}, alpha={}", frobSq, alpha)
        alpha

      case AlphaStrategy.PowerIteration(iters) =>
        // α = 1/σ₁² estimated via power iteration on AᵀA.
        // Cost: 2·iters distributed matrix multiplies.
        powerIterationAlpha(iters, midSplits)

      case AlphaStrategy.Adaptive =>
        // Start with Frobenius, then conservatively refine after first iteration.
        val frobSq = frobeniusNormSquared()
        val alpha0 = 1.0 / frobSq
        logger.info("Alpha strategy=Adaptive (initial): ||A||_F^2={}, alpha0={}", frobSq, alpha0)
        alpha0
    }
  }

  /** Estimate α = 1/σ₁² via power iteration on AᵀA.
    *
    * The power iteration v_{k+1} = AᵀA·v_k / ‖AᵀA·v_k‖ converges to
    * the dominant eigenvector of AᵀA with eigenvalue σ₁². The Rayleigh
    * quotient vᵀ(AᵀA)v / vᵀv estimates σ₁².
    */
  private def powerIterationAlpha(iterations: Int, midSplits: Int): Double = {
    require(iterations > 0, s"PowerIteration requires powerIterations > 0, got $iterations")

    val n = matrix.numRows()
    val at = matrix.transpose
    at.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)

    // Initialize with a random vector (deterministic seed for reproducibility).
    val seed = 42L
    val rpb = matrix.rowsPerBlock
    val cpb = matrix.colsPerBlock
    var v = MatrixInternals.randomBlockVector(n, cpb, rpb, matrix.blocks.sparkContext, seed)
    v.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
    v.blocks.count()

    var sigmaSqEstimate = 1.0
    var iter = 0
    while (iter < iterations) {
      val av = matrix.multiply(v, midSplits)
      av.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)

      val atav = at.multiply(av, midSplits)
      atav.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)

      val vDotV = blockVectorDot(v, v)
      val vDotAtav = blockVectorDot(v, atav)
      val atavFrobSq = new BlockMatrixOps(atav).frobeniusNormSquared()

      sigmaSqEstimate = if (vDotV > 0.0) vDotAtav / vDotV else 1.0
      if (sigmaSqEstimate <= 0.0 || atavFrobSq <= 0.0) {
        throw new IllegalArgumentException(
          s"PowerIteration failed to estimate a positive σ₁² (estimate=$sigmaSqEstimate, ||AᵀAv||²=$atavFrobSq)")
      }

      val vNew = new BlockMatrixOps(atav).scalarMultiply(1.0 / math.sqrt(atavFrobSq))
      vNew.blocks.setName(s"powerIteration_v_$iter")

      v.blocks.unpersist(true)
      av.blocks.unpersist(true)
      atav.blocks.unpersist(true)

      v = vNew
      v.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      v.blocks.count()
      iter += 1
    }

    v.blocks.unpersist(true)
    at.blocks.unpersist(true)

    val alpha = 1.0 / sigmaSqEstimate
    logger.info("Alpha strategy=PowerIteration(iter={}): sigma1_sq_est={}, alpha={}",
      iterations, sigmaSqEstimate, alpha)
    alpha
  }

  /** Dot product of two block vectors with identical block layout. */
  private def blockVectorDot(left: BlockMatrix, right: BlockMatrix): Double = {
    left.blocks.join(right.blocks).map { case (_, (l, r)) =>
      val la = l.toArray
      val ra = r.toArray
      require(la.length == ra.length, s"Cannot dot blocks of different sizes: ${la.length} vs ${ra.length}")
      var idx = 0
      var sum = 0.0
      while (idx < la.length) {
        sum += la(idx) * ra(idx)
        idx += 1
      }
      sum
    }.sum()
  }

  /** Conservatively refine α from the first-iteration residual.
    *
    * After one Newton-Schulz step with X₀ = α₀·Aᵀ, we have
    * A·X₀ = α₀·A·Aᵀ, whose squared Frobenius norm gives:
    *   ‖α₀·A·Aᵀ‖²_F = α₀² · ‖A·Aᵀ‖²_F
    *
    * The largest singular value σ₁² can be bounded by Gelfand's formula:
    *   σ₁² ≈ ‖(AᵀA)^k‖_F^{1/k}  for large k
    *
    * But a cheaper estimate from the first residual R₀ = I - α₀·A·Aᵀ is:
    *   σ₁²(A) ≈ 1/α₀ · max(1 - ε, 1 + ε)  where ε = ‖R₀‖_F/√n
    *
    * We use this to compute α_refined = 1/σ₁²_est.
    */
  private def refineAlphaAdaptive(alpha0: Double, residual: BlockMatrix, n: Long, iterationNum: Int): Double = {
    val resFrobSq = new BlockMatrixOps(residual).frobeniusNormSquared()
    val eps = math.sqrt(resFrobSq) / math.sqrt(n.toDouble)

    // The residual R = I - α₀·A·Aᵀ has singular values 1 - α₀·σᵢ².
    // If convergence is happening, the singular values of (I+R) are near 1.
    // We estimate σ₁² ≈ (1 + eps) / α₀ to get the refined alpha.
    // But we guard: if eps > 1, the initial alpha was way off.
    if (eps >= 1.0) {
      // The residual is too large for a reliable estimate.
      // Fall back to Frobenius estimate.
      logger.info("Adaptive alpha: residual norm too large (eps={}), keeping alpha0={}", eps, alpha0)
      return alpha0
    }

    // Singular values of α₀·AᵀA are in [1-ε, 1+ε].
    // So σᵢ²(A) are in [(1-ε)/α₀, (1+ε)/α₀].
    // The optimal α = 1/σ₁² ≈ 1/((1+ε)/α₀) = α₀/(1+ε)
    val alphaRefined = alpha0 / (1.0 + eps)
    // Guard against alpha getting too large (divergence risk)
    val safeAlpha = math.min(alphaRefined, alpha0 * 2.0)

    logger.info("Adaptive alpha refinement at iter={}: eps={}, alpha0={}, alphaRefined={}, safeAlpha={}",
      iterationNum, eps, alpha0, alphaRefined, safeAlpha)
    safeAlpha
  }

  // ── Main iterative inverse ──────────────────────────────────────────────────

  private def iterativeInverseInternal(config: IterativeInverseConfig): BlockMatrix = {
    val order = config.order
    val algorithmName = s"iterativeInverse(order=$order,alpha=${config.alphaStrategy})"
    require(order >= 2 && order <= 10,
      s"Iterative inverse order should be between 2 and 10 for numerical stability. Got order=$order.")
    require(!config.useCheckpoints || matrix.blocks.sparkContext.getCheckpointDir.isDefined,
      "Checkpoint directory must be configured when useCheckpoints=true. " +
      "Use sc.setCheckpointDir() to set the checkpoint directory.")
    require(matrix.numRows() == matrix.numCols(),
      s"Matrix must be square for inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    require(config.maxIter > 0, s"Maximum iterations must be positive. Got maxIter=${config.maxIter}.")
    require(config.tolerance > 0, s"Tolerance must be positive. Got tolerance=${config.tolerance}.")
    require(config.convergenceCheckInterval > 0,
      s"Convergence check interval must be positive. Got convergenceCheckInterval=${config.convergenceCheckInterval}.")

    val storageLevel = config.persistLevel
    val checkpointEvery = math.max(1, config.checkpointEvery)
    val midSplits = math.max(1, config.midSplits)
    val convergenceCheckInterval = config.convergenceCheckInterval
    val shouldPersistInput = matrix.blocks.getStorageLevel == StorageLevel.NONE
    if (shouldPersistInput) {
      matrix.blocks.persist(storageLevel)
      matrix.blocks.count()  // Force materialization before iterative loop starts
    }

    val n = matrix.numRows()
    val alpha = computeInitialAlpha(config)
    val maxOrder = order
    var currentOrder = order

    logger.info("{}: n={}, alpha={}, maxOrder={}{}", algorithmName, n, alpha, maxOrder,
      if (config.adaptiveOrder) ", adaptive=true" else "")

    var currentAlpha = alpha
    var x = new BlockMatrixOps(matrix.transpose).scalarMultiply(currentAlpha)
    x.blocks.persist(storageLevel)
    MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)

    val eye = MatrixInternals.eyeBlockMatrix(n, 1.0, matrix.rowsPerBlock, matrix.colsPerBlock, iterativeStorageLevel, matrix)

    var converged = false
    var iter = 0
    var lastMetric = Double.MaxValue

    while (iter < config.maxIter && !converged) {
      iter += 1
      val ax = matrix.multiply(x, midSplits)
      ax.blocks.persist(storageLevel)

      val residual = eye.subtract(ax)
      residual.blocks.persist(storageLevel)
      val shouldCheckConvergence = iter == 1 || iter % convergenceCheckInterval == 0
      val metricOpt = if (shouldCheckConvergence) {
        val metric = math.sqrt(new BlockMatrixOps(residual).frobeniusNormSquared()) / n
        logger.debug("{} iter={}: ||I - A*X||_F / n = {}", algorithmName, iter, metric)
        Some(metric)
      } else {
        logger.debug("{} iter={}: skipping convergence check (last checked metric={})",
          algorithmName, iter, lastMetric)
        None
      }

      // Adaptive alpha refinement: after first iteration, use the residual
      // to improve our estimate of σ₁² and thus α.
      if (iter == 1 && config.alphaStrategy == AlphaStrategy.Adaptive) {
        val metric = metricOpt.getOrElse(
          throw new IllegalStateException("Adaptive alpha requires a first-iteration convergence metric."))
        val refinedAlpha = refineAlphaAdaptive(currentAlpha, residual, n, iter)
        if (refinedAlpha != currentAlpha) {
          // Restart with refined alpha
          x.blocks.unpersist(true)
          currentAlpha = refinedAlpha
          x = new BlockMatrixOps(matrix.transpose).scalarMultiply(currentAlpha)
          x.blocks.persist(storageLevel)
          MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)

          // Recompute residual with new X
          val axNew = matrix.multiply(x, midSplits)
          axNew.blocks.persist(storageLevel)
          val residualNew = eye.subtract(axNew)
          residualNew.blocks.persist(storageLevel)
          val metricNew = math.sqrt(new BlockMatrixOps(residualNew).frobeniusNormSquared()) / n
          logger.info("{}: Adaptive alpha refined: alpha={} -> {}, metric={} -> {}",
            algorithmName, alpha, currentAlpha, metric, metricNew)

          if (metricNew > metric * 2) {
            logger.warn("{}: refined alpha worsened convergence at iter=1 (metric={} -> {}).",
              algorithmName, metric, metricNew)
          }

          ax.blocks.unpersist(true)
          residual.blocks.unpersist(true)

          // Replace ax, residual, metric with refined versions
          // We skip the convergence check since we just started
          if (metricNew < config.tolerance) {
            converged = true
          }

          if (!converged) {
            val (correction, extraPowers) = buildHyperpowerCorrection(
              eye, residualNew, currentOrder, midSplits, storageLevel)
            val xNew = x.multiply(correction, midSplits)
            val oldX = x
            x = xNew
            x.blocks.persist(storageLevel)
            if (iter % checkpointEvery == 0) {  // iter is 1 here
              MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)
              x.blocks.count()
            }
            oldX.blocks.unpersist(true)
            extraPowers.foreach(_.blocks.unpersist(true))
          }

          residualNew.blocks.unpersist(true)
          axNew.blocks.unpersist(true)

          // Continue to next iteration
          lastMetric = metricNew

        } else {
          // Alpha didn't change, proceed normally
          lastMetric = metric
          if (metric < config.tolerance) {
            converged = true
          }

          if (!converged) {
            val (correction, extraPowers) = buildHyperpowerCorrection(
              eye, residual, currentOrder, midSplits, storageLevel)
            val xNew = x.multiply(correction, midSplits)
            val oldX = x
            x = xNew
            x.blocks.persist(storageLevel)
            if (iter % checkpointEvery == 0) {
              MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)
              x.blocks.count()
            }
            oldX.blocks.unpersist(true)
            extraPowers.foreach(_.blocks.unpersist(true))
          }

          residual.blocks.unpersist(true)
          ax.blocks.unpersist(true)
        }
      } else {
        // Normal iteration (not first-iteration adaptive refinement)
        metricOpt.foreach { metric =>
          // Adaptive order: reduce hyperpower order as residual shrinks.
          // Use ||R||_F / sqrt(n) as a proxy for spectral radius rho(R).
          // The crossover where order 2 becomes more efficient than order 3
          // per matrix multiply is at rho ~ 0.67. Using sqrt(n) normalization
          // makes the threshold more dimension-independent.
          if (config.adaptiveOrder) {
            val scaledMetric = metric * math.sqrt(n.toDouble)
            currentOrder = if (scaledMetric > config.adaptiveOrderFallback) maxOrder else 2
          }
          // Divergence detection: if residual norm is growing significantly,
          // the iteration may be diverging due to poor initial scaling.
          // Guard with lastMetric > tolerance to avoid false positives near convergence.
          if (metric > lastMetric * 2 && lastMetric > config.tolerance) {
            logger.warn("{}: possible divergence detected at iter={} (metric={}, prev={}). " +
              "Consider using a smaller alpha or preconditioning.",
              algorithmName, iter, metric, lastMetric)
          }
          lastMetric = metric
          if (metric < config.tolerance) {
            converged = true
          }
        }

        if (!converged) {
          val (correction, extraPowers) = buildHyperpowerCorrection(
            eye, residual, currentOrder, midSplits, storageLevel)
          val xNew = x.multiply(correction, midSplits)
          val oldX = x
          x = xNew
          x.blocks.persist(storageLevel)
          if (iter % checkpointEvery == 0) {
            MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)
            x.blocks.count()
          }
          oldX.blocks.unpersist(true)
          extraPowers.foreach(_.blocks.unpersist(true))
        }

        residual.blocks.unpersist(true)
        ax.blocks.unpersist(true)
      }
    }

    if (!converged) {
      logger.warn("{} did not converge after {} iterations. Last checked metric: {}",
        algorithmName, config.maxIter, lastMetric)
    }

    if (shouldPersistInput) {
      matrix.blocks.unpersist(false)
    }

    x
  }

  def iterativeInverse(config: IterativeInverseConfig = IterativeInverseConfig()): BlockMatrix =
    iterativeInverseInternal(config)

  def pseudoInverse(side: PseudoInverseSide): BlockMatrix = pseudoInverse(side, RecursiveInverseConfig())

  def pseudoInverse(side: PseudoInverseSide, config: RecursiveInverseConfig): BlockMatrix = {
    val lambda = config.regularizationLambda
    val at = matrix.transpose
    val persistedAt = persistIfNeeded(at.blocks, iterativeStorageLevel)
    try {
      val midSplits = math.max(1, config.midSplits)
      val gram = side match {
        case PseudoInverseSide.Left => at.multiply(matrix, midSplits)
        case PseudoInverseSide.Right => matrix.multiply(at, midSplits)
      }
      val persistedGram = persistIfNeeded(gram.blocks, iterativeStorageLevel)
      try {
        val gramToInvert = if (lambda > 0.0) {
          // Tikhonov regularization: invert (Gram + λI) instead of Gram.
          // Damps small singular values: σᵢ/(σᵢ² + λ) instead of 1/σᵢ.
          // Improves condition number from κ(A)² to (σ₁²+λ)/(σₙ²+λ).
          val regEye = MatrixInternals.eyeBlockMatrix(
            gram.numRows(), lambda,
            gram.rowsPerBlock, gram.colsPerBlock,
            iterativeStorageLevel, gram)
          val regGram = gram.add(regEye)
          regEye.blocks.unpersist(false)
          regGram
        } else {
          gram
        }

        side match {
          case PseudoInverseSide.Left =>
            new BlockMatrixOps(gramToInvert).inverse(config).multiply(at, midSplits)
          case PseudoInverseSide.Right =>
            at.multiply(new BlockMatrixOps(gramToInvert).inverse(config), midSplits)
        }
      } finally {
        if (persistedGram) gram.blocks.unpersist(false)
      }
    } finally {
      if (persistedAt) at.blocks.unpersist(false)
    }
  }
}
