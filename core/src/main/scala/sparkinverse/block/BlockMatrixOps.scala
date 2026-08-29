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

private[sparkinverse] object BlockMatrixOps {
  /** Maximum n for APIs that factor or collect the whole n×n matrix locally on
    * the driver (`luInverse`, `svdInverse`): every copy of the matrix is
    * n² doubles, and both APIs hold several copies at once. Larger inputs
    * must use `inverse()`, `iterativeInverse()` or `pseudoInverse()`.
    */
  val MaxDriverFactoredSize: Int = 8192

  /** Upper bound on Grid-multiply mid-dimension splits (audit #15): each extra
    * split multiplies Grid's band replication volume; beyond a small bound it
    * only adds shuffle bytes without useful parallelism.
    */
  val MaxGridMidSplits: Int = 8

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
    (left, right) match {
      case (ld: DenseMatrix, rd: DenseMatrix) if !ld.isTransposed && !rd.isTransposed =>
        // Fast path: work directly on the backing column-major arrays.
        // Matrix.toArray clones every block through the unspecialized
        // foreachActive, boxing Int/Double per element on Scala 2.13.
        val summed = java.util.Arrays.copyOf(ld.values, ld.values.length)
        val rv = rd.values
        var idx = 0
        while (idx < summed.length) {
          summed(idx) += rv(idx)
          idx += 1
        }
        new DenseMatrix(left.numRows, left.numCols, summed).asInstanceOf[Matrix]
      case _ =>
        val summed = left.toArray
        val rightValues = right.toArray
        var idx = 0
        while (idx < summed.length) {
          summed(idx) += rightValues(idx)
          idx += 1
        }
        new DenseMatrix(left.numRows, left.numCols, summed).asInstanceOf[Matrix]
    }
  }

  /** True iff both RDDs have a partitioner and those partitioners place every
    * key identically. HashPartitioner keys by `key.hashCode % numPartitions`,
    * so two HashPartitioners with the same count co-partition even when they
    * are distinct instances (equals is not overridden on some Spark versions).
    */
  private[sparkinverse] def coPartitioned(
      left: RDD[((Int, Int), Matrix)],
      right: RDD[((Int, Int), Matrix)]): Boolean = {
    (left.partitioner, right.partitioner) match {
      case (Some(lp), Some(rp)) =>
        lp == rp ||
          (lp.isInstanceOf[HashPartitioner] &&
            rp.isInstanceOf[HashPartitioner] &&
            lp.numPartitions == rp.numPartitions)
      case _ => false
    }
  }

  /** Shuffle-free element-wise combine of two co-partitioned block RDDs.
    * A missing block is treated as zero and reported as `None` to `combine`.
    */
  private[sparkinverse] def narrowCombineBlocks(
      left: RDD[((Int, Int), Matrix)],
      right: RDD[((Int, Int), Matrix)],
      combine: (Option[Matrix], Option[Matrix]) => Matrix): RDD[((Int, Int), Matrix)] = {
    require(coPartitioned(left, right), "narrow combine requires co-partitioned inputs")
    left.zipPartitions(right, preservesPartitioning = true) { (li, ri) =>
      val pending = new scala.collection.mutable.HashMap[(Int, Int), Matrix]()
      ri.foreach { case (k, m) => pending.put(k, m) }
      li.flatMap { case (k, l) =>
        val r = pending.remove(k)
        Iterator.single((k, combine(Some(l), r)))
      } ++ pending.iterator.map { case (k, r) => (k, combine(None, Some(r))) }
    }
  }

  /** One-pass shuffle-free `correction = 2I - AX` together with the per-block
    * partial sums of `||I - AX||_F^2`. Missing blocks are treated as zero.
    */
  private[sparkinverse] def narrowFusedCorrection(
      eyeA: BlockMatrix, ax: BlockMatrix): RDD[((Int, Int), (Matrix, Double))] = {
    require(coPartitioned(eyeA.blocks, ax.blocks))
    eyeA.blocks.zipPartitions(ax.blocks, preservesPartitioning = true) { (li, ri) =>
      val pending = new scala.collection.mutable.HashMap[(Int, Int), Matrix]()
      ri.foreach { case (k, m) => pending.put(k, m) }
      li.flatMap { case (k, e) =>
        val r = pending.remove(k)
        val fused = r match {
          case Some(a) => fusedEyeAx(e, a)
          case None    => (MatrixInternals.scaleDenseCopy(e, 2.0), sumSq(e))
        }
        Iterator.single((k, fused))
      } ++ pending.iterator.map { case (k, a) =>
        (k, (MatrixInternals.scaleDenseCopy(a, -1.0), sumSq(a)))
      }
    }
  }

  /** Fused residual + correction for a matching (eye, AX) block pair.
    * Residual `r = e - a`; correction is `e + r` (NOT `2e - a`) so rounding
    * matches the old `eye.add(residual)` path.
    */
  private def fusedEyeAx(e: Matrix, a: Matrix): (Matrix, Double) = {
    def fuse(eV: Array[Double], aV: Array[Double]): (Matrix, Double) = {
      require(eV.length == aV.length,
        s"fusedEyeAx value-array length mismatch: ${eV.length} vs ${aV.length}")
      val c = new Array[Double](eV.length)
      var rSq = 0.0
      var i = 0
      while (i < eV.length) {
        val r = eV(i) - aV(i)
        c(i) = eV(i) + r
        rSq += r * r
        i += 1
      }
      (new DenseMatrix(e.numRows, e.numCols, c).asInstanceOf[Matrix], rSq)
    }
    (e, a) match {
      case (ed: DenseMatrix, ad: DenseMatrix) if !ed.isTransposed && !ad.isTransposed =>
        fuse(ed.values, ad.values)
      case _ =>
        fuse(e.toArray, a.toArray)
    }
  }

  /** Sum of squares of a block. Uses the dense non-transposed backing array
    * (read-only) when possible; falls back to `toArray` otherwise.
    */
  private[sparkinverse] def sumSq(m: Matrix): Double = {
    val v = MatrixInternals.blockValues(m)
    var s = 0.0
    var i = 0
    while (i < v.length) {
      val x = v(i)
      s += x * x
      i += 1
    }
    s
  }

  /** Element-wise `out(i) = ls*l(i) + rs*r(i)`. Dense non-transposed fast path
    * over the raw values arrays; `toArray` fallback mutates the fresh copies.
    */
  private[sparkinverse] def combineScaled(l: Matrix, r: Matrix, ls: Double, rs: Double): Matrix = {
    (l, r) match {
      case (ld: DenseMatrix, rd: DenseMatrix) if !ld.isTransposed && !rd.isTransposed =>
        val lv = ld.values
        val rv = rd.values
        val n = lv.length
        require(n == rv.length,
          s"combineScaled value-array length mismatch: $n vs ${rv.length}")
        val out = new Array[Double](n)
        var i = 0
        while (i < n) {
          out(i) = ls * lv(i) + rs * rv(i)
          i += 1
        }
        new DenseMatrix(l.numRows, l.numCols, out).asInstanceOf[Matrix]
      case _ =>
        val lv = l.toArray
        val rv = r.toArray
        val n = lv.length
        require(n == rv.length,
          s"combineScaled value-array length mismatch: $n vs ${rv.length}")
        var i = 0
        while (i < n) {
          lv(i) = ls * lv(i) + rs * rv(i)
          i += 1
        }
        new DenseMatrix(l.numRows, l.numCols, lv).asInstanceOf[Matrix]
    }
  }

  // ── Executor-side dense inversion helpers ──────────────────────────────────
  // These operate on plain column-major flat arrays so they can run inside a
  // single Spark task (mapPartitions) on one executor, with no driver collect.

  /** Native LAPACK instance for leaf inversion (`dgetrf`/`dgetri`), resolved
    * once per JVM. `dev.ludovic.netlib` is a transitive spark-mllib dependency:
    * `getInstance` returns a JNI/native implementation when the platform
    * library loads and a pure-Java (f2j) implementation otherwise. If
    * resolution fails entirely, `invertDenseLu` falls back to the historical
    * Commons-Math path.
    */
  private lazy val nativeLapack: Option[dev.ludovic.netlib.lapack.LAPACK] =
    try Some(dev.ludovic.netlib.lapack.LAPACK.getInstance())
    catch { case _: Throwable => None }

  private def singularLeafError(n: Int): IllegalArgumentException = new IllegalArgumentException(
    s"Matrix is singular or near-singular (LU pivot threshold 1e-12). Matrix size: ${n}x${n}. " +
      s"Consider using SVD inverse or pseudo-inverse.")

  /** LU inversion of a column-major n×n matrix. Throws IllegalArgumentException
    * on singular / near-singular input (mirrors `BlockMatrixOps.luInverse`).
    *
    * Fast path (audit finding #5): factor and invert IN PLACE with native
    * LAPACK (`dgetrf` + `dgetri`) on a single working copy of the input — no
    * `Array[Array[Double]]` conversion, no solver-internal copies, no
    * scatter/gather passes. The historical Commons-Math path held ~5 live
    * n×n copies per leaf and ran an unblocked pure-Java LU; it is kept as the
    * fallback when no LAPACK implementation resolves.
    */
  private[block] def invertDenseLu(colMajor: Array[Double], n: Int): Array[Double] = {
    require(n >= 1, s"invertDenseLu: n must be >= 1, got $n")
    require(colMajor.length >= n * n,
      s"invertDenseLu: array of length ${colMajor.length} too small for ${n}x${n}")

    nativeLapack match {
      case Some(lapack) =>
        // dgetrf/dgetri overwrite A with the LU factors / the inverse, so
        // work on a copy: exactly one n² buffer instead of the old ~5.
        val a = java.util.Arrays.copyOf(colMajor, n * n)
        val ipiv = new Array[Int](n)
        val info = new org.netlib.util.intW(0)
        lapack.dgetrf(n, n, a, n, ipiv, info)
        if (info.`val` > 0) {
          // info > 0: U(info,info) is exactly zero.
          throw singularLeafError(n)
        }
        if (info.`val` != 0) {
          throw new IllegalArgumentException(
            s"LAPACK dgetrf failed with info=${info.`val`}. Matrix size: ${n}x${n}.")
        }
        // Near-singular guard on the factored U diagonal; the absolute 1e-12
        // threshold mirrors the historical Commons-Math behaviour so
        // invertDense still falls back to the SVD pseudo-inverse.
        var i = 0
        var minPivot = Double.MaxValue
        while (i < n) {
          val p = math.abs(a(i + i * n))
          if (p < minPivot) minPivot = p
          i += 1
        }
        if (minPivot <= 1e-12) throw singularLeafError(n)

        // Workspace query, then invert from the factors in place.
        val workQuery = new Array[Double](1)
        lapack.dgetri(n, a, n, ipiv, workQuery, -1, info)
        val lwork = math.max(n, math.min(workQuery(0).toInt, 8 * n))
        val work = new Array[Double](lwork)
        lapack.dgetri(n, a, n, ipiv, work, lwork, info)
        if (info.`val` != 0) {
          throw new IllegalArgumentException(
            s"LAPACK dgetri failed with info=${info.`val`}. Matrix size: ${n}x${n}.")
        }
        a

      case None =>
        invertDenseLuCommons(colMajor, n)
    }
  }

  /** Historical Commons-Math LU inversion (row/col conversions + solver
    * copies). Kept as the fallback when native LAPACK cannot be resolved.
    */
  private[block] def invertDenseLuCommons(colMajor: Array[Double], n: Int): Array[Double] = {
    import org.apache.commons.math3.linear.{Array2DRowRealMatrix, LUDecomposition}
    val rows = Array.tabulate(n) { i =>
      Array.tabulate(n)(j => colMajor(i + j * n))
    }
    val realMatrix = new Array2DRowRealMatrix(rows, false)
    val lu = new LUDecomposition(realMatrix, 1e-12)
    if (!lu.getSolver.isNonSingular) {
      throw singularLeafError(n)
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

  private lazy val denseBlas: Option[dev.ludovic.netlib.blas.BLAS] =
    try Some(dev.ludovic.netlib.blas.BLAS.getInstance())
    catch { case _: Throwable => None }

  /** Densify a block into a non-transposed column-major DenseMatrix (identity
    * for blocks that already are). Used to feed raw dgemm.
    */
  private[sparkinverse] def densified(m: Matrix): DenseMatrix = m match {
    case d: DenseMatrix if !d.isTransposed => d
    case other => new DenseMatrix(other.numRows, other.numCols, other.toArray).asInstanceOf[DenseMatrix]
  }

  /** acc += a · b for column-major dense blocks via native dgemm with beta = 1
    * (audit #4: the Grid multiply used to allocate a fresh gemm output plus an
    * addBlocks clone for EVERY inner index instead of accumulating). `acc` is
    * mutated in place; it must be owned by the caller (a fresh multiplyBlocks
    * result), never a cached/shared block.
    */
  private[sparkinverse] def gemmAccumulate(a: DenseMatrix, b: DenseMatrix, acc: DenseMatrix): Unit = {
    require(a.numRows == acc.numRows && b.numCols == acc.numCols && a.numCols == b.numRows,
      s"gemmAccumulate shape mismatch: (${acc.numRows}x${acc.numCols}) += (${a.numRows}x${a.numCols})·(${b.numRows}x${b.numCols})")
    denseBlas.foreach(_.dgemm("N", "N", a.numRows, b.numCols, a.numCols, 1.0,
      a.values, a.numRows, b.values, b.numRows, 1.0, acc.values, acc.numRows))
  }

  /** Scatter blocks into a full column-major n×n array. Dense non-transposed
    * blocks copy per column with contiguous `System.arraycopy` instead of
    * cloning the block through the boxed `Matrix.toArray` (audit #5); sparse
    * or transposed blocks fall back to the elementwise copy.
    */
  private[sparkinverse] def scatterBlocksToColumnMajor(
      blocks: Iterator[((Int, Int), Matrix)],
      full: Array[Double],
      n: Int,
      rowsPerBlock: Int,
      colsPerBlock: Int): Unit = {
    blocks.foreach { case ((bi, bj), m) =>
      val rStart = bi * rowsPerBlock
      val cStart = bj * colsPerBlock
      val mRows = m.numRows
      val mCols = m.numCols
      m match {
        case d: DenseMatrix if !d.isTransposed =>
          val vals = d.values
          var c = 0
          while (c < mCols) {
            System.arraycopy(vals, c * mRows, full, (cStart + c) * n + rStart, mRows)
            c += 1
          }
        case other =>
          val arr = other.toArray
          var c = 0
          while (c < mCols) {
            var r = 0
            while (r < mRows) {
              full((rStart + r) + (cStart + c) * n) = arr(r + c * mRows)
              r += 1
            }
            c += 1
          }
      }
    }
  }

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

  /** Invert many small leaf BlockMatrices in a single executor-side job.
    *
    * Each leaf's blocks are tagged with a unique leaf id and shuffled once by
    * that id. A single `mapPartitions` then assembles and inverts every leaf
    * whose blocks landed in the partition (LU + SVD fallback, same semantics as
    * `localInverseOnExecutor`). The returned RDD is keyed by `(leafId, rowBlock,
    * colBlock)` and is still lazy: no driver action is triggered.
    */
  private[sparkinverse] def invertLeavesBatched(leaves: Seq[BlockMatrix]): RDD[((Int, Int, Int), Matrix)] = {
    require(leaves.nonEmpty, "Cannot batch-invert an empty leaf list.")
    val sc = leaves.head.blocks.sparkContext
    val rowsPerBlock = leaves.head.rowsPerBlock
    val colsPerBlock = leaves.head.colsPerBlock
    require(leaves.forall(_.rowsPerBlock == rowsPerBlock),
      s"All batched leaves must share rowsPerBlock=$rowsPerBlock")
    require(leaves.forall(_.colsPerBlock == colsPerBlock),
      s"All batched leaves must share colsPerBlock=$colsPerBlock")

    val tagged = sc.union(leaves.zipWithIndex.map { case (leaf, id) =>
      leaf.blocks.map { case ((i, j), block) => (id, ((i, j), block)) }
    }).partitionBy(new HashPartitioner(leaves.size))

    val rpb = rowsPerBlock
    val cpb = colsPerBlock
    tagged.mapPartitions { iter =>
      val byLeaf = iter.toArray.groupBy(_._1)
      byLeaf.iterator.flatMap { case (id, records) =>
        var n = 0
        records.foreach { case ((_, ((bi, bj), block))) =>
          val rowsHere = bi * rpb + block.numRows
          val colsHere = bj * cpb + block.numCols
          if (rowsHere > n) n = rowsHere
          if (colsHere > n) n = colsHere
        }
        val full = new Array[Double](n * n)
        scatterBlocksToColumnMajor(records.iterator.map(_._2), full, n, rpb, cpb)
        val inv = invertDense(full, n)
        sliceColumnMajorToBlocks(inv, n, rpb, cpb).map { case ((i, j), block) => ((id, i, j), block) }.iterator
      }
    }
  }
  /** Invert many independent square BlockMatrices in a single Spark job.
    *
    * All matrices are tagged with a unique id, shuffled once by id, and inverted
    * inside one `mapPartitions` pass (LU with an SVD pseudo-inverse fallback,
    * same semantics as `localInverseOnExecutor`). Returns one inverse per
    * input, in input order. Every matrix must be square and share the same
    * block sizing (`rowsPerBlock`/`colsPerBlock`); their dimensions may differ.
    *
    * Compared with inverting each matrix separately (one job each), this is one
    * shuffle + one `mapPartitions` for the whole batch.
    */
  private[sparkinverse] def invertMany(matrices: Seq[BlockMatrix]): Seq[BlockMatrix] = {
    require(matrices.nonEmpty, "Cannot batch-invert an empty matrix list.")
    require(matrices.forall(m => m.numRows() == m.numCols()),
      "Every matrix passed to invertMany must be square.")
    // Audit #11: every leaf is assembled and inverted on ONE executor task
    // (~2*n*n doubles at peak with native LAPACK). Refuse oversized leaves
    // instead of OOM-ing a task slot.
    matrices.foreach { m =>
      require(m.numRows() <= MaxDriverFactoredSize,
        s"invertMany leaf too large: ${m.numRows()}x${m.numRows()} (max ${MaxDriverFactoredSize}). " +
          "Invert it with inverse() (distributed recursion) instead.")
    }
    val rpb = matrices.head.rowsPerBlock
    val cpb = matrices.head.colsPerBlock

    val batched = invertLeavesBatched(matrices) // also validates shared block sizing
    // The batched RDD is one shuffle for the whole batch; persist it so building
    // one result BlockMatrix per input (each a filter of this RDD) does not
    // re-run that shuffle once per matrix. Matches `iterativeStorageLevel`.
    //
    // NOTE (audit #11, cleanup semantics): the results are LAZY filters over
    // this one cached parent — Spark's ContextCleaner unpersists the batch
    // once every reference to the returned BlockMatrices (their RDD lineage
    // keeps the parent alive) has been dropped. Persisting the results
    // yourself pins the parent until the context stops: unpersist your
    // results when done.
    batched.persist(StorageLevel.MEMORY_AND_DISK_SER)

    matrices.zipWithIndex.map { case (m, id) =>
      val blocks = batched.filter { case ((lid, _, _), _) => lid == id }
        .map { case ((_, i, j), b) => ((i, j), b) }
      new BlockMatrix(blocks, rpb, cpb, m.numRows(), m.numCols())
    }
  }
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
    // Audit #12: honor config.minBlockSizeForPersistence (the old 2-arg
    // overload hardcoded a 1e6-element threshold) so the tracked leaf is
    // persisted under the caller's knob, and always track child outputs so
    // inverseInternal's finally can release them.
    persistAndTrack(withName(inv, name), config.useCheckpoints, shouldPersist(inv, config.minBlockSizeForPersistence))
  }

  def svdInverse(): BlockMatrix = {
    val colsPerBlock = matrix.colsPerBlock
    val rowsPerBlock = matrix.rowsPerBlock
    val indexed = matrix.toIndexedRowMatrix()
    val n = indexed.numCols().toInt
    
    require(matrix.numRows() == matrix.numCols(), 
      s"Matrix must be square for SVD inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    
    // Spark's computeSVD(k = n, computeU = true) materializes the full
    // factorization locally (packed n(n+1)/2 Gram + driver LAPACK) for
    // n <= 15000, and throws from DistARPACK's k < n requirement above that;
    // fail fast with an actionable message instead of a driver OOM / ARPACK error.
    require(n <= BlockMatrixOps.MaxDriverFactoredSize,
      s"svdInverse factors the full ${n}x$n matrix locally on the driver; refusing n > " +
        s"${BlockMatrixOps.MaxDriverFactoredSize}. Use inverse() (distributed recursion), " +
        s"iterativeInverse(), or pseudoInverse() for larger matrices.")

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

  /** LU-based local matrix inversion, inverse of a driver-collected n×n matrix.
    *
    * Factors with native LAPACK (dgetrf/dgetri) when available and falls back
    * to an in-JVM LU otherwise. Refuses n beyond `MaxDriverFactoredSize`
    * (it collects and factors the whole matrix on the driver).
    *
    * On singular or near-singular matrices, throws IllegalArgumentException
    * (caller should fallback to SVD or pseudo-inverse).
    */
  def luInverse(): BlockMatrix = {
    val colsPerBlock = matrix.colsPerBlock
    val rowsPerBlock = matrix.rowsPerBlock

    // Guard BEFORE toLocalMatrix(): this collects and factors the full matrix
    // on the driver; it is a small-matrix / leaf A/B API.
    require(matrix.numRows() <= BlockMatrixOps.MaxDriverFactoredSize,
      s"luInverse collects and factors the full ${matrix.numRows()}x${matrix.numCols()} matrix on the driver; refusing n > " +
        s"${BlockMatrixOps.MaxDriverFactoredSize}. Use inverse() (distributed recursion), " +
        s"iterativeInverse(), or pseudoInverse() for larger matrices.")

    val local = matrix.toLocalMatrix()
    val n = local.numRows

    require(matrix.numRows() == matrix.numCols(),
      s"Matrix must be square for LU inversion. Found ${matrix.numRows()} rows and ${matrix.numCols()} columns.")
    require(n == local.numCols,
      s"Local matrix must be square for LU inversion. Found ${n} rows and ${local.numCols} columns.")

    // Shared with the executor-side leaf inversion (audit #5): native LAPACK
    // dgetrf/dgetri on the column-major array — one working copy instead of
    // the old row[][] conversion + solver + scatter passes (~5 live n×n
    // copies). Throws IllegalArgumentException on singular/near-singular
    // input (pivot threshold 1e-12), same contract as before.
    val invArray = BlockMatrixOps.invertDenseLu(local.toArray, n)

    // Reconstruct as BlockMatrix with the SAME block sizing as the input,
    // slicing the local inverse into (rowsPerBlock × colsPerBlock) blocks.
    // Using a single block of size n×n when n > blockDim silently breaks
    // downstream multiplications against matrices with the original block
    // structure.
    val numRowBlocks = ((n + rowsPerBlock - 1) / rowsPerBlock).toInt
    val numColBlocks = ((n + colsPerBlock - 1) / colsPerBlock).toInt
    val sliced: Seq[((Int, Int), org.apache.spark.mllib.linalg.Matrix)] =
      BlockMatrixOps.sliceColumnMajorToBlocks(invArray, n, rowsPerBlock, colsPerBlock)
    new BlockMatrix(matrix.blocks.sparkContext.parallelize(sliced, math.max(1, numRowBlocks * numColBlocks)),
      rowsPerBlock, colsPerBlock, n.toLong, n.toLong)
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
     * All blocks are brought to one partition (coalesce(1) when the blocks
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
  private[sparkinverse] def localInverseOnExecutor(): BlockMatrix = {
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
    // whole matrix. coalesce(1) is a narrow transformation (not an action),
    // so no driver collect occurs. Skip when already one partition.
    val singlePartition =
      if (blocks.getNumPartitions <= 1) blocks
      else blocks.coalesce(1)

    val nCapture = n
    val rpbCapture = rowsPerBlock
    val cpbCapture = colsPerBlock
    val invertedBlocks = singlePartition.mapPartitions { iter =>
      val collected = iter.toArray
      val full = new Array[Double](nCapture * nCapture)
      BlockMatrixOps.scatterBlocksToColumnMajor(collected.iterator, full, nCapture, rpbCapture, cpbCapture)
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

    var bmOut: BlockMatrix = null
    try {
    // Audit #12: when the shared split RDD is cached (materializeSharedSplit),
    // E/F/G/H are lazy filters over that cache — persisting them too would
    // double-cache every block. Persist them only on the narrow path, and
    // honor config.minBlockSizeForPersistence instead of a hardcoded threshold.
    val persistQuadrants = !materializeSharedSplit
    persistAndTrack(e, config.useCheckpoints, persistQuadrants && shouldPersist(e, persistThreshold))
    persistAndTrack(f, config.useCheckpoints, persistQuadrants && shouldPersist(f, persistThreshold))
    persistAndTrack(g, config.useCheckpoints, persistQuadrants && shouldPersist(g, persistThreshold))
    persistAndTrack(h, config.useCheckpoints, persistQuadrants && shouldPersist(h, persistThreshold))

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
    bmOut = bm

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
    } finally {
      // Audit #12: release tracked caches on the happy path (after the output
      // is materialized) and on ANY exception — the old happy-path-only tail
      // left full-matrix copies pinned in the BlockManager when a mid-recursion
      // multiply or child invert threw.
      cachedMatrices.foreach(cached => cached.blocks.unpersist(true))
      cachedRDDs.foreach(_.unpersist(true))
    }
    bmOut
  }

  /** Compute ‖A‖₁, the maximum absolute column sum.
    * Cost: 1 shuffle + 1 distributed max action.
    */
  def normOne(): Double = {
    val cpb = matrix.colsPerBlock
    matrix.blocks.flatMap { case ((_, j), mat) =>
      val arr = MatrixInternals.blockValues(mat)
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
      val arr = MatrixInternals.blockValues(mat)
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
      val arr = MatrixInternals.blockValues(mat)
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
    val clampedMidSplits = math.max(1, math.min(midSplits, BlockMatrixOps.MaxGridMidSplits))
    val numPartitions = math.max(1, basePartitions * clampedMidSplits)
    val gp = BlockMatrixOps.GridPartitioner2.apply(lRowBlocks, rColBlocks, numPartitions)
    val perPartBlocks = gp.rowsPerPart.toLong * lColBlocks + gp.colsPerPart.toLong * lColBlocks
    val blockBytes = left.rowsPerBlock.toLong * left.colsPerBlock * 8L
    val perPartBytes = perPartBlocks * blockBytes
    // ~128 MiB per partition working set.
    if (perPartBytes > 128L * 1024L * 1024L) {
      return false
    }
    // Audit #15: Grid replicates every left block across its output row-band
    // and every right block across its output col-band, so its total shuffle
    // volume grows with the grid and the partition count, while CollectFree
    // moves the tagged operands once plus map-side-combined partials. Fall
    // back to CollectFree when Grid would move more total bytes (typically
    // large grids driven by a high midSplits).
    val midPartitions =
      math.max(basePartitions.toLong,
        math.min(lColBlocks.toLong * clampedMidSplits, basePartitions.toLong * clampedMidSplits))
    val gridShuffleBlocks =
      lRowBlocks.toLong * lColBlocks * gp.colPartitions +
        lColBlocks.toLong * rColBlocks * gp.rowPartitions
    val collectFreeShuffleBlocks =
      2L * (lRowBlocks.toLong * lColBlocks + lColBlocks.toLong * rColBlocks) +
        midPartitions * lRowBlocks.toLong * rColBlocks
    gridShuffleBlocks <= collectFreeShuffleBlocks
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
    // Audit #15: bound Grid's replication — band-partition counts grow with
    // midSplits, and beyond a small bound they only add shuffle volume.
    val numPartitions = math.max(1, basePartitions * math.max(1, math.min(midSplits, BlockMatrixOps.MaxGridMidSplits)))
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
      val leftByI = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      val rightByK = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      blocks.foreach { tb =>
        // Densify once per (block, role): raw dgemm needs non-transposed
        // column-major operands (sparse/transposed blocks would otherwise be
        // re-densified per inner product inside multiplyBlocks).
        if (tb.isLeft) {
          leftByI.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix]).put(tb.idxB, BlockMatrixOps.densified(tb.block))
        } else {
          rightByK.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix]).put(tb.idxB, BlockMatrixOps.densified(tb.block))
        }
      }
      // Each output block (i, k) in this grid tile is computed exactly once:
      // C(i, k) = sum_j A(i, j) * B(j, k), accumulated into ONE gemm output
      // (beta = 1) instead of a fresh product + clone per inner index.
      val useGemm = BlockMatrixOps.denseBlas.isDefined
      (for (i <- leftByI.keys; k <- rightByK.keys) yield {
        val aRow = leftByI(i)
        val bCol = rightByK(k)
        var acc: DenseMatrix = null
        aRow.foreach { case (j, a) =>
          bCol.get(j) match {
            case Some(b) =>
              if (acc == null) {
                val prod = BlockMatrixOps.multiplyBlocks(a, b)
                acc = BlockMatrixOps.densified(prod)
              } else if (useGemm) {
                BlockMatrixOps.gemmAccumulate(a, b, acc)
              } else {
                acc = BlockMatrixOps.densified(BlockMatrixOps.addBlocks(acc, BlockMatrixOps.multiplyBlocks(a, b)))
              }
            case None =>
          }
        }
        ((i, k), acc: Matrix)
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
          multiplyCollectFreeShuffle(powers(split), powers(exponent - split), midSplits)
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
    try {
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
        // Release this step's caches before throwing so a failed run does not
        // leak the persisted intermediates in the BlockManager.
        av.blocks.unpersist(true)
        atav.blocks.unpersist(true)
        throw new IllegalArgumentException(
          s"PowerIteration failed to estimate a positive σ₁² (estimate=$sigmaSqEstimate, ||AᵀAv||²=$atavFrobSq)")
      }

      val vNew = new BlockMatrixOps(atav).scalarMultiply(1.0 / math.sqrt(atavFrobSq))
      vNew.blocks.setName(s"powerIteration_v_$iter")

      // persist() is lazy: materialize vNew BEFORE releasing v/av/atav,
      // otherwise the count below rebuilds both distributed multiplies through
      // the just-dropped caches.
      val oldV = v
      v = vNew
      v.blocks.persist(StorageLevel.MEMORY_AND_DISK_SER)
      v.blocks.count()

      oldV.blocks.unpersist(true)
      av.blocks.unpersist(true)
      atav.blocks.unpersist(true)
      iter += 1
      }
    } finally {
      v.blocks.unpersist(true)
      at.blocks.unpersist(true)
    }

    val alpha = 1.0 / sigmaSqEstimate
    logger.info("Alpha strategy=PowerIteration(iter={}): sigma1_sq_est={}, alpha={}",
      iterations, sigmaSqEstimate, alpha)
    alpha
  }

  /** Dot product of two block vectors with identical block layout. */
  private def blockVectorDot(left: BlockMatrix, right: BlockMatrix): Double = {
    left.blocks.join(right.blocks).map { case (_, (l, r)) =>
      val la = MatrixInternals.blockValues(l)
      val ra = MatrixInternals.blockValues(r)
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

    var eyeAligned: BlockMatrix = null

    def alignedEyeFor(operand: BlockMatrix): Option[BlockMatrix] = {
      operand.blocks.partitioner match {
        case Some(hp: HashPartitioner) =>
          if (eyeAligned == null || eyeAligned.blocks.getNumPartitions != hp.numPartitions) {
            if (eyeAligned != null) {
              eyeAligned.blocks.unpersist(true)
            }
            eyeAligned = new BlockMatrix(
              eye.blocks.partitionBy(new HashPartitioner(hp.numPartitions)),
              matrix.rowsPerBlock, matrix.colsPerBlock, n, n)
            eyeAligned.blocks.persist(storageLevel)
          }
          Some(eyeAligned)
        case _ => None
      }
    }

    def eyeCombine(operand: BlockMatrix, eyeScale: Double, operandScale: Double): BlockMatrix = {
      alignedEyeFor(operand) match {
        case Some(eyeA) =>
          val combined = BlockMatrixOps.narrowCombineBlocks(eyeA.blocks, operand.blocks,
            (eOpt: Option[Matrix], oOpt: Option[Matrix]) => (eOpt, oOpt) match {
              case (Some(e), Some(o)) => BlockMatrixOps.combineScaled(e, o, eyeScale, operandScale)
              case (Some(e), None)    => MatrixInternals.scaleDenseCopy(e, eyeScale)
              case (None, Some(o))    => MatrixInternals.scaleDenseCopy(o, operandScale)
              case (None, None)       =>
                throw new IllegalStateException("narrowCombineBlocks produced (None, None)")
            })
          new BlockMatrix(combined, matrix.rowsPerBlock, matrix.colsPerBlock, n, n)
        case None =>
          val scaledEye = if (eyeScale == 1.0) eye else MatrixInternals.scaleBlockMatrix(eye, eyeScale)
          // MLlib fallback. Preserve exact semantics for the scales in use
          // (1.0 / -1.0); implement the general case rather than silently
          // treating any non-1.0 scale as subtraction.
          operandScale match {
            case 1.0  => scaledEye.add(operand)
            case -1.0 => scaledEye.subtract(operand)
            case s    => scaledEye.add(MatrixInternals.scaleBlockMatrix(operand, s))
          }
      }
    }

    def stableAdd(l: BlockMatrix, r: BlockMatrix): BlockMatrix = {
      if (BlockMatrixOps.coPartitioned(l.blocks, r.blocks)) {
        val combined = BlockMatrixOps.narrowCombineBlocks(l.blocks, r.blocks,
          (aOpt: Option[Matrix], bOpt: Option[Matrix]) => (aOpt, bOpt) match {
            case (Some(a), Some(b)) => BlockMatrixOps.addBlocks(a, b)
            case (Some(a), None)    => a
            case (None, Some(b))    => b
            case (None, None)       =>
              throw new IllegalStateException("narrowCombineBlocks produced (None, None)")
          })
        new BlockMatrix(combined, matrix.rowsPerBlock, matrix.colsPerBlock, n, n)
      } else {
        l.add(r)
      }
    }

    def correctionFrom(residual: BlockMatrix, ord: Int): (BlockMatrix, Seq[BlockMatrix]) = {
      var correction = eyeCombine(residual, 1.0, 1.0)
      val powers = buildHyperpowerPowers(residual, ord - 1, midSplits, storageLevel)
      powers.foreach { p =>
        correction = stableAdd(correction, p)
      }
      (correction, powers)
    }

    var converged = false
    var stalled = false
    var iter = 0
    var lastMetric = Double.MaxValue
    var stallCount = 0

    // Advance the iterate X <- X · C. persist() alone is lazy: materialize the
    // new iterate with an action BEFORE unpersisting its parents, otherwise the
    // next iteration rebuilds X through caches that were just dropped — up to
    // the full iteration history when checkpointing is off. This matches the
    // recursive inverse's materialize-then-release discipline. Checkpointing
    // still only happens every `checkpointEvery` iterations; count() always
    // runs so the persisted cache is actually populated.
    def updateX(correction: BlockMatrix, extraPowers: Seq[BlockMatrix]): Unit = {
      val oldX = x
      x = multiplyCollectFreeShuffle(oldX, correction, midSplits)
      x.blocks.persist(storageLevel)
      if (iter % checkpointEvery == 0) {
        MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)
      }
      x.blocks.count()
      oldX.blocks.unpersist(true)
      extraPowers.foreach(_.blocks.unpersist(true))
    }

    var completed = false
    try {
    while (iter < config.maxIter && !converged && !stalled) {
      iter += 1
      // Per-iteration caches. The per-iteration finally below releases them:
      // no-ops on the happy path (the explicit unpersists already ran, after
      // updateX materialized the dependent iterate), best-effort releases on
      // any exception so a failed run does not pin full-matrix caches.
      var ax: BlockMatrix = null
      var residual: BlockMatrix = null
      var axNew: BlockMatrix = null
      var residualNew: BlockMatrix = null
      var extraPowers: Seq[BlockMatrix] = Seq.empty
      var fusedRef: Option[RDD[((Int, Int), (Matrix, Double))]] = None
      try {
        ax = multiplyCollectFreeShuffle(matrix, x, midSplits)
        ax.blocks.persist(storageLevel)
        val shouldCheckConvergence = iter == 1 || iter % convergenceCheckInterval == 0

      // Adaptive alpha refinement: after first iteration, use the residual
      // to improve our estimate of σ₁² and thus α. Needs a real residual
      // BlockMatrix (refineAlphaAdaptive consumes it), so never use the fused path.
      if (iter == 1 && config.alphaStrategy == AlphaStrategy.Adaptive) {
        residual = eyeCombine(ax, 1.0, -1.0)
        residual.blocks.persist(storageLevel)
        val metric = math.sqrt(new BlockMatrixOps(residual).frobeniusNormSquared()) / n
        logger.debug("{} iter={}: ||I - A*X||_F / n = {}", algorithmName, iter, metric)
        val refinedAlpha = refineAlphaAdaptive(currentAlpha, residual, n, iter)
        if (refinedAlpha != currentAlpha) {
          // Restart with refined alpha
          x.blocks.unpersist(true)
          currentAlpha = refinedAlpha
          x = new BlockMatrixOps(matrix.transpose).scalarMultiply(currentAlpha)
          x.blocks.persist(storageLevel)
          MatrixInternals.maybeCheckpoint(x.blocks, config.useCheckpoints)

          // Recompute residual with new X
          axNew = multiplyCollectFreeShuffle(matrix, x, midSplits)
          axNew.blocks.persist(storageLevel)
          residualNew = eyeCombine(axNew, 1.0, -1.0)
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
            val (correction, powers) = correctionFrom(residualNew, currentOrder)
            extraPowers = powers
            updateX(correction, powers)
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
            val (correction, powers) = correctionFrom(residual, currentOrder)
            extraPowers = powers
            updateX(correction, powers)
          }

          residual.blocks.unpersist(true)
          ax.blocks.unpersist(true)
        }
      } else {
        // Normal iteration (not first-iteration adaptive refinement)
        var correction: BlockMatrix = null
        var resFrobSq: Option[Double] = None

        if (currentOrder == 2) {
          alignedEyeFor(ax) match {
            case Some(eyeA) =>
              val fused = BlockMatrixOps.narrowFusedCorrection(eyeA, ax)
              fused.persist(storageLevel)
              correction = new BlockMatrix(
                fused.mapPartitions(it => it.map { case (k, (m, _)) => (k, m) }, preservesPartitioning = true),
                matrix.rowsPerBlock, matrix.colsPerBlock, n, n)
              if (shouldCheckConvergence) {
                resFrobSq = Some(fused.map(_._2._2).sum())
              }
              fusedRef = Some(fused)
            case None =>
              residual = eye.subtract(ax)
              residual.blocks.persist(storageLevel)
              correction = eye.add(residual)
          }
        } else {
          residual = eyeCombine(ax, 1.0, -1.0)
          residual.blocks.persist(storageLevel)
          val built = correctionFrom(residual, currentOrder)
          correction = built._1
          extraPowers = built._2
        }

        val metricOpt = if (shouldCheckConvergence) {
          val rSq = if (residual != null) {
            new BlockMatrixOps(residual).frobeniusNormSquared()
          } else {
            resFrobSq.getOrElse {
              fusedRef match {
                case Some(fused) => fused.map(_._2._2).sum()
                case None =>
                  throw new IllegalStateException("Convergence check requires residual or fused correction")
              }
            }
          }
          val metric = math.sqrt(rSq) / n
          logger.debug("{} iter={}: ||I - A*X||_F / n = {}", algorithmName, iter, metric)
          Some(metric)
        } else {
          logger.debug("{} iter={}: skipping convergence check (last checked metric={})",
            algorithmName, iter, lastMetric)
          None
        }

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
          // Stall stop: the metric must strictly decrease between consecutive
          // checks. At the floating-point noise floor (~u·κ) or under
          // divergence it no longer does, and the remaining iterations only
          // burn multiplies without getting closer to the tolerance. A
          // slowly-but-monotonically improving run (ill-conditioned plateau)
          // is never stopped.
          if (config.stallPatience > 0 && lastMetric != Double.MaxValue && lastMetric > config.tolerance) {
            if (metric < lastMetric) {
              stallCount = 0
            } else {
              stallCount += 1
              if (stallCount >= config.stallPatience) {
                logger.warn("{}: convergence metric failed to improve for {} consecutive checks " +
                  "(metric={}, prev={}). Stopping at iter={}; returning the best iterate so far.",
                  algorithmName, stallCount, metric, lastMetric, iter)
                stalled = true
              }
            }
          }
          lastMetric = metric
          if (metric < config.tolerance) {
            converged = true
          }
        }

        if (!converged && !stalled) {
          updateX(correction, extraPowers)
        } else {
          extraPowers.foreach(_.blocks.unpersist(true))
        }

        fusedRef.foreach(_.unpersist(true))
        if (residual != null) {
          residual.blocks.unpersist(true)
        }
        ax.blocks.unpersist(true)
      }
      } finally {
        // Happy path: no-ops (already explicitly unpersisted after updateX).
        // Exception path: releases this iteration's caches before rethrowing.
        fusedRef.foreach(_.unpersist(false))
        if (residual != null) {
          residual.blocks.unpersist(false)
        }
        if (axNew != null) {
          axNew.blocks.unpersist(false)
        }
        if (residualNew != null) {
          residualNew.blocks.unpersist(false)
        }
        extraPowers.foreach(_.blocks.unpersist(false))
        if (ax != null) {
          ax.blocks.unpersist(false)
        }
      }
    }
    completed = true
    } finally {
      eye.blocks.unpersist(false)
      if (eyeAligned != null) eyeAligned.blocks.unpersist(true)
      if (!completed) {
        // The run failed: release the current iterate so the rethrown
        // exception does not leave its full-matrix cache pinned.
        try { x.blocks.unpersist(false) } catch { case _: Throwable => () }
      }
    }

    if (stalled) {
      logger.warn("{} stopped early after {} iterations due to stall (stallPatience={}). " +
        "Last checked metric: {}. The returned iterate did not reach tolerance={}; " +
        "consider a better alpha strategy or regularization.",
        algorithmName, iter, config.stallPatience, lastMetric, config.tolerance)
    } else if (!converged) {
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
