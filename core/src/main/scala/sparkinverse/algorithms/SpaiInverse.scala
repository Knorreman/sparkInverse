package sparkinverse.algorithms

import org.apache.spark.HashPartitioner
import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix, MatrixEntry}
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import sparkinverse.api.{FsaiConfig, SpaiConfig}
import sparkinverse.block.BlockMatrixOps

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** Sparse Approximate Inverse (SPAI, Grote & Huckle 1997) and Factorized
  * Sparse Approximate Inverse (FSAI) for Apache Spark.
  *
  * Both algorithms decouple completely into independent per-column / per-row
  * small dense solves inside `mapPartitions`, eliminating the sequential
  * critical path of Schur-complement recursion.
  */
object SparseApproxInverse {

  private lazy val lapack: Option[dev.ludovic.netlib.lapack.LAPACK] =
    try Some(dev.ludovic.netlib.lapack.LAPACK.getInstance())
    catch { case _: Throwable => None }

  /** Extract non-zero entries `(row, col, value)` from a BlockMatrix. */
  def toEntries(bm: BlockMatrix, dropTol: Double = 0.0): RDD[(Int, Int, Double)] = {
    val rpb = bm.rowsPerBlock
    val cpb = bm.colsPerBlock
    bm.blocks.flatMap { case ((bi, bj), mat) =>
      val rOff = bi * rpb
      val cOff = bj * cpb
      val out = new ArrayBuffer[(Int, Int, Double)]()
      mat match {
        case sm: org.apache.spark.mllib.linalg.SparseMatrix =>
          val cp = sm.colPtrs
          val ri = sm.rowIndices
          val vs = sm.values
          var c = 0
          while (c < sm.numCols) {
            var p = cp(c)
            val end = cp(c + 1)
            while (p < end) {
              val v = vs(p)
              if (math.abs(v) > dropTol) {
                val (row, col) = if (sm.isTransposed) (c, ri(p)) else (ri(p), c)
                out += ((rOff + row, cOff + col, v))
              }
              p += 1
            }
            c += 1
          }
        case dm: DenseMatrix =>
          val vs = dm.values
          val nr = dm.numRows
          val nc = dm.numCols
          if (!dm.isTransposed) {
            var c = 0
            while (c < nc) {
              val base = c * nr
              var r = 0
              while (r < nr) {
                val v = vs(base + r)
                if (math.abs(v) > dropTol) out += ((rOff + r, cOff + c, v))
                r += 1
              }
              c += 1
            }
          } else {
            var r = 0
            while (r < nr) {
              val base = r * nc
              var c = 0
              while (c < nc) {
                val v = vs(base + c)
                if (math.abs(v) > dropTol) out += ((rOff + r, cOff + c, v))
                c += 1
              }
              r += 1
            }
          }
        case other =>
          val arr = other.toArray
          val nr = other.numRows
          val nc = other.numCols
          var c = 0
          while (c < nc) {
            var r = 0
            while (r < nr) {
              val v = arr(r + c * nr)
              if (math.abs(v) > dropTol) out += ((rOff + r, cOff + c, v))
              r += 1
            }
            c += 1
          }
      }
      out.iterator
    }
  }

  /** Compute SPAI `M ≈ A^-1` minimizing `||A M - I||_F` column-by-column.
    * Each column `j` solves `min ||A_{I_j, J_j} m_j - e_j||_2` independently
    * using native LAPACK `dgels` (with normal-equations fallback).
    */
  def spai(matrix: BlockMatrix, config: SpaiConfig = SpaiConfig()): CoordinateMatrix = {
    require(matrix.numRows() == matrix.numCols(), "SPAI requires a square matrix.")
    val n = matrix.numRows().toInt
    val entries = toEntries(matrix)
    spaiFromEntries(entries, n, math.max(1, matrix.blocks.getNumPartitions), config)
  }

  def spai(matrix: CoordinateMatrix, config: SpaiConfig): CoordinateMatrix = {
    require(matrix.numRows() == matrix.numCols(), "SPAI requires a square matrix.")
    val n = matrix.numRows().toInt
    val entries = matrix.entries.filter(e => e.value != 0.0).map(e => (e.i.toInt, e.j.toInt, e.value))
    spaiFromEntries(entries, n, math.max(1, matrix.entries.getNumPartitions), config)
  }

  private def spaiFromEntries(
      entries: RDD[(Int, Int, Double)],
      n: Int,
      numParts: Int,
      config: SpaiConfig): CoordinateMatrix = {
    require(config.maxPatternPerCol >= 1, s"maxPatternPerCol must be >= 1, got ${config.maxPatternPerCol}")
    val maxPat = config.maxPatternPerCol
    val reg = config.regularization
    val sc = entries.sparkContext
    val hp = new HashPartitioner(numParts)

    // Store columns of A: (col k -> Array[(row, value)])
    val cols = entries
      .map { case (r, c, v) => (c, (r, v)) }
      .groupByKey(hp)
      .mapValues(iter => iter.toArray)
    cols.persist(StorageLevel.MEMORY_AND_DISK_SER)

    // Initial pattern J_j for each column j: always includes j plus the
    // largest-magnitude row neighbors in column j (by |A_{k,j}|).
    val initialPatterns: RDD[(Int, Array[Int])] = cols.map { case (j, colEntries) =>
      val sorted = colEntries.filter(_._1 != j).sortBy(rv => -math.abs(rv._2))
      val takeCount = math.min(maxPat - 1, sorted.length)
      val pat = new Array[Int](1 + takeCount)
      pat(0) = j
      var t = 0
      while (t < takeCount) {
        pat(1 + t) = sorted(t)._1
        t += 1
      }
      java.util.Arrays.sort(pat)
      (j, pat)
    }

    val patterns: RDD[(Int, Array[Int])] = if (config.useTwoHopPattern) {
      // Expand each pattern by 1 hop using the top neighbors of each k in J_j.
      val needed = initialPatterns.flatMap { case (j, pat) => pat.iterator.map(k => (k, j)) }
      val twoHop = needed.join(cols, hp).map { case (_, (j, colK)) => (j, colK.map(_._1)) }
        .groupByKey(hp)
        .mapValues { nbrArrays =>
          val counts = new mutable.HashMap[Int, Int]()
          nbrArrays.foreach { arr =>
            var i = 0
            while (i < arr.length) {
              val r = arr(i)
              counts.put(r, counts.getOrElse(r, 0) + 1)
              i += 1
            }
          }
          counts
        }
      initialPatterns.join(twoHop, hp).map { case (j, (p0, counts)) =>
        val set = new mutable.HashSet[Int]()
        p0.foreach(set.add)
        val remaining = maxPat - set.size
        if (remaining > 0) {
          counts.toArray.filter(kv => !set.contains(kv._1)).sortBy(-_._2).take(remaining).foreach(kv => set.add(kv._1))
        }
        val out = set.toArray
        java.util.Arrays.sort(out)
        (j, out)
      }
    } else {
      initialPatterns
    }

    // Reverse lookup: (k -> (j, colPos)) so column k of A is sent only to the
    // target columns j whose pattern J_j contains k.
    val reverseReq: RDD[(Int, (Int, Int))] = patterns.flatMap { case (j, pat) =>
      val out = new Array[(Int, (Int, Int))](pat.length)
      var pos = 0
      while (pos < pat.length) {
        out(pos) = (pat(pos), (j, pos))
        pos += 1
      }
      out.iterator
    }

    val colSizes = patterns.mapValues(_.length)

    // Gather needed columns per j and solve min ||A_{I_j, J_j} m_j - e_j||_2.
    val gatheredCols: RDD[(Int, Iterable[((Int, Int), Array[(Int, Double)])])] =
      reverseReq.join(cols, hp)
        .map { case (k, ((j, pos), colEntries)) => (j, ((pos, k), colEntries)) }
        .groupByKey(hp)

    val resultEntries: RDD[MatrixEntry] = gatheredCols.join(colSizes, hp).flatMap { case (j, (kCols, patLen)) =>
      val colsArr = kCols.toArray
      val kIds = new Array[Int](patLen)
      val rowIndex = new mutable.HashMap[Int, Int]()
      // Ensure row j is included for the RHS e_j.
      rowIndex.put(j, 0)
      colsArr.foreach { case ((pos, k), colEntries) =>
        kIds(pos) = k
        var idx = 0
        while (idx < colEntries.length) {
          val r = colEntries(idx)._1
          if (!rowIndex.contains(r)) rowIndex.put(r, rowIndex.size)
          idx += 1
        }
      }
      val m = rowIndex.size
      val aSub = new Array[Double](m * patLen)
      colsArr.foreach { case ((pos, _), colEntries) =>
        val colOff = pos * m
        var idx = 0
        while (idx < colEntries.length) {
          val (r, v) = colEntries(idx)
          aSub(colOff + rowIndex(r)) = v
          idx += 1
        }
      }
      val rhs = new Array[Double](m)
      rhs(0) = 1.0 // e_j at rowIndex(j) == 0

      val sol = solveLeastSquares(aSub, m, patLen, rhs, reg)
      val out = new ArrayBuffer[MatrixEntry](patLen)
      var pos = 0
      while (pos < patLen) {
        val v = sol(pos)
        if (v != 0.0) out += MatrixEntry(kIds(pos).toLong, j.toLong, v)
        pos += 1
      }
      out.iterator
    }

    // Trigger evaluation only when caller uses it; keep lazy.
    // Note: ContextCleaner will unpersist `cols` once result is materialized/dropped.
    val cm = new CoordinateMatrix(resultEntries, n.toLong, n.toLong)
    cm
  }

  /** Compute FSAI lower-triangular factor `G` such that `G^T G ≈ A^-1` for SPD `A`.
    * Each row `i` independently solves `A_{J_i, J_i} g̃_i = e_i` over a lower-triangular
    * subset `J_i ⊆ {0..i}` and scales `g_i = g̃_i / sqrt(g̃_{i,i})`.
    */
  def fsai(matrix: BlockMatrix, config: FsaiConfig = FsaiConfig()): CoordinateMatrix = {
    require(matrix.numRows() == matrix.numCols(), "FSAI requires a square SPD matrix.")
    val n = matrix.numRows().toInt
    val entries = toEntries(matrix)
    fsaiFromEntries(entries, n, math.max(1, matrix.blocks.getNumPartitions), config)
  }

  def fsai(matrix: CoordinateMatrix, config: FsaiConfig): CoordinateMatrix = {
    require(matrix.numRows() == matrix.numCols(), "FSAI requires a square SPD matrix.")
    val n = matrix.numRows().toInt
    val entries = matrix.entries.filter(e => e.value != 0.0).map(e => (e.i.toInt, e.j.toInt, e.value))
    fsaiFromEntries(entries, n, math.max(1, matrix.entries.getNumPartitions), config)
  }

  private def fsaiFromEntries(
      entries: RDD[(Int, Int, Double)],
      n: Int,
      numParts: Int,
      config: FsaiConfig): CoordinateMatrix = {
    require(config.maxPatternPerRow >= 1, s"maxPatternPerRow must be >= 1, got ${config.maxPatternPerRow}")
    val maxPat = config.maxPatternPerRow
    val reg = config.regularization
    val hp = new HashPartitioner(numParts)

    // Store rows of A: (row r -> Array[(col, value)])
    val rows = entries
      .map { case (r, c, v) => (r, (c, v)) }
      .groupByKey(hp)
      .mapValues(_.toArray)
    rows.persist(StorageLevel.MEMORY_AND_DISK_SER)

    // Lower-triangular pattern J_i ⊆ {0..i}, always ending with i.
    val patterns: RDD[(Int, Array[Int])] = rows.map { case (i, rowEntries) =>
      val lower = rowEntries.filter(cv => cv._1 < i).sortBy(cv => -math.abs(cv._2))
      val takeCount = math.min(maxPat - 1, lower.length)
      val pat = new Array[Int](takeCount + 1)
      var t = 0
      while (t < takeCount) {
        pat(t) = lower(t)._1
        t += 1
      }
      pat(takeCount) = i
      java.util.Arrays.sort(pat)
      (i, pat)
    }

    // Request each needed row r ∈ J_i for target row i.
    val reverseReq: RDD[(Int, (Int, Array[Int]))] = patterns.flatMap { case (i, pat) =>
      pat.iterator.map(r => (r, (i, pat)))
    }

    val resultEntries: RDD[MatrixEntry] = reverseReq.join(rows, hp)
      .map { case (r, ((i, pat), rowEntries)) =>
        // Filter row r down to columns in J_i right on the map side to cut shuffle bytes.
        val patSet = new mutable.HashSet[Int]()
        var idx = 0
        while (idx < pat.length) { patSet.add(pat(idx)); idx += 1 }
        val filtered = rowEntries.filter(cv => patSet.contains(cv._1))
        (i, (r, filtered))
      }
      .groupByKey(hp)
      .join(patterns, hp)
      .flatMap { case (i, (subRows, pat)) =>
        val p = pat.length
        val posMap = new mutable.HashMap[Int, Int](p * 2, 0.75)
        var t = 0
        while (t < p) { posMap.put(pat(t), t); t += 1 }

        val aSub = new Array[Double](p * p)
        subRows.foreach { case (r, rowFiltered) =>
          val rPos = posMap(r)
          var idx = 0
          while (idx < rowFiltered.length) {
            val (c, v) = rowFiltered(idx)
            aSub(rPos + posMap(c) * p) = v
            idx += 1
          }
        }
        // Symmetrize & add tiny regularization for numerical safety.
        var r = 0
        while (r < p) {
          aSub(r + r * p) += reg
          var c = r + 1
          while (c < p) {
            val avg = 0.5 * (aSub(r + c * p) + aSub(c + r * p))
            aSub(r + c * p) = avg
            aSub(c + r * p) = avg
            c += 1
          }
          r += 1
        }
        val rhs = new Array[Double](p)
        val diagPos = posMap(i)
        rhs(diagPos) = 1.0

        val gTilde = solveSpdSystem(aSub, p, rhs)
        val diagVal = gTilde(diagPos)
        val scale = if (diagVal > 0.0) 1.0 / math.sqrt(diagVal) else 0.0
        val out = new ArrayBuffer[MatrixEntry](p)
        if (scale > 0.0) {
          t = 0
          while (t < p) {
            val v = gTilde(t) * scale
            if (v != 0.0) out += MatrixEntry(i.toLong, pat(t).toLong, v)
            t += 1
          }
        }
        out.iterator
      }

    new CoordinateMatrix(resultEntries, n.toLong, n.toLong)
  }

  /** Solve `min ||A x - b||_2` for column-major `A` (`m x k`, `m >= k`). */
  private[sparkinverse] def solveLeastSquares(
      a: Array[Double],
      m: Int,
      k: Int,
      b: Array[Double],
      reg: Double): Array[Double] = {
    if (k == 0) return Array.emptyDoubleArray
    if (m >= k) {
      lapack match {
        case Some(lap) =>
          val aCopy = java.util.Arrays.copyOf(a, m * k)
          val bCopy = java.util.Arrays.copyOf(b, math.max(m, k))
          val info = new org.netlib.util.intW(0)
          val workQuery = new Array[Double](1)
          lap.dgels("N", m, k, 1, aCopy, m, bCopy, math.max(m, k), workQuery, -1, info)
          val lwork = math.max(1, workQuery(0).toInt)
          val work = new Array[Double](lwork)
          lap.dgels("N", m, k, 1, aCopy, m, bCopy, math.max(m, k), work, lwork, info)
          if (info.`val` == 0) {
            return java.util.Arrays.copyOf(bCopy, k)
          }
        case None =>
      }
    }
    // Regularized normal equations fallback: (A^T A + reg*I) x = A^T b
    val ata = new Array[Double](k * k)
    val atb = new Array[Double](k)
    var c1 = 0
    while (c1 < k) {
      var dotB = 0.0
      var r = 0
      while (r < m) {
        dotB += a(r + c1 * m) * b(r)
        r += 1
      }
      atb(c1) = dotB
      var c2 = c1
      while (c2 < k) {
        var dot = 0.0
        r = 0
        while (r < m) {
          dot += a(r + c1 * m) * a(r + c2 * m)
          r += 1
        }
        ata(c1 + c2 * k) = dot
        ata(c2 + c1 * k) = dot
        c2 += 1
      }
      ata(c1 + c1 * k) += reg
      c1 += 1
    }
    solveSpdSystem(ata, k, atb)
  }

  /** Solve `A x = b` for SPD column-major `A` (`p x p`) using LAPACK `dposv`. */
  private[sparkinverse] def solveSpdSystem(a: Array[Double], p: Int, b: Array[Double]): Array[Double] = {
    if (p == 0) return Array.emptyDoubleArray
    if (p == 1) {
      return if (a(0) != 0.0) Array(b(0) / a(0)) else Array(0.0)
    }
    lapack match {
      case Some(lap) =>
        val aCopy = java.util.Arrays.copyOf(a, p * p)
        val bCopy = java.util.Arrays.copyOf(b, p)
        val info = new org.netlib.util.intW(0)
        lap.dposv("L", p, 1, aCopy, p, bCopy, p, info)
        if (info.`val` == 0) return bCopy
      case None =>
    }
    // Fallback to general LU solve via invertDense.
    val inv = BlockMatrixOps.invertDense(java.util.Arrays.copyOf(a, p * p), p)
    val out = new Array[Double](p)
    var r = 0
    while (r < p) {
      var s = 0.0
      var c = 0
      while (c < p) {
        s += inv(r + c * p) * b(c)
        c += 1
      }
      out(r) = s
      r += 1
    }
    out
  }
}
