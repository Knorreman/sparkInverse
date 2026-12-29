package sparkinverse.algorithms

import org.apache.spark.Partitioner
import org.apache.spark.mllib.linalg.{DenseMatrix, Matrix}
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import sparkinverse.block.BlockMatrixOps

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

/** 2.5D communication-avoiding matrix multiplication (`pr x pc x c` grid).
  *
  * Each layer `d in 0 until c` owns a disjoint slice of the inner index
  * (`j % c == d`) and a smaller 2D sub-grid (`pr x pc`), reducing operand
  * replication per layer by `sqrt(c)`. A final `reduceByKey(gridPart2D)`
  * merges the `c` partial sums onto the 2D output partitioner, preserving
  * partitioning for downstream shuffle-free fused correction in `iterativeInverse`.
  */
object Multiply25D {

  final class GridPartitioner3D(
      val rows: Int,
      val cols: Int,
      val rowsPerPart: Int,
      val colsPerPart: Int,
      val layers: Int
  ) extends Partitioner {
    val rowPartitions: Int = (rows + rowsPerPart - 1) / rowsPerPart
    val colPartitions: Int = (cols + colsPerPart - 1) / colsPerPart
    val planeSize: Int = rowPartitions * colPartitions
    override val numPartitions: Int = planeSize * layers

    def partition2D(i: Int, k: Int): Int =
      (i / rowsPerPart) * colPartitions + (k / colsPerPart)

    def partition3D(i: Int, k: Int, layer: Int): Int =
      layer * planeSize + partition2D(i, k)

    override def getPartition(key: Any): Int = key match {
      case p: Int => p
      case (i: Int, k: Int) if layers == 1 => partition2D(i, k)
      case _ => throw new IllegalArgumentException(s"Unsupported 3D grid key: $key")
    }
    override def equals(other: Any): Boolean = other match {
      case g: GridPartitioner3D =>
        rows == g.rows && cols == g.cols && rowsPerPart == g.rowsPerPart &&
          colsPerPart == g.colsPerPart && layers == g.layers
      case _ => false
    }
    override def hashCode(): Int = {
      var h = rows
      h = 31 * h + cols
      h = 31 * h + rowsPerPart
      h = 31 * h + colsPerPart
      h = 31 * h + layers
      h
    }
  }

  object GridPartitioner3D {
    def apply(rows: Int, cols: Int, totalPartitions: Int, requestedLayers: Int): GridPartitioner3D = {
      val layers = math.max(1, math.min(requestedLayers, totalPartitions))
      val perPlane = math.max(1, totalPartitions / layers)
      val gp2 = BlockMatrixOps.GridPartitioner2(rows, cols, perPlane)
      new GridPartitioner3D(rows, cols, gp2.rowsPerPart, gp2.colsPerPart, layers)
    }
  }

  def multiply(left: BlockMatrix, right: BlockMatrix, replication: Int = 2): BlockMatrix = {
    require(left.colsPerBlock == right.rowsPerBlock, "Inner block dimension mismatch.")
    require(left.numCols() == right.numRows(), "Inner matrix dimension mismatch.")
    require(replication >= 1, s"replication must be >= 1, got $replication")

    val lRB = ((left.numRows() + left.rowsPerBlock - 1) / left.rowsPerBlock).toInt
    val rCB = ((right.numCols() + right.colsPerBlock - 1) / right.colsPerBlock).toInt
    val totalParts = math.max(1, math.max(left.blocks.getNumPartitions, right.blocks.getNumPartitions))
    val gp3 = GridPartitioner3D(lRB, rCB, totalParts, replication)
    val gp2 = new BlockMatrixOps.GridPartitioner2(lRB, rCB, gp3.rowsPerPart, gp3.colsPerPart)
    val c = gp3.layers
    val sc = left.blocks.sparkContext

    val rowBand2D = sc.broadcast(Array.tabulate(lRB) { i =>
      (0 until rCB).iterator.map(k => gp2.getPartition((i, k))).toArray.distinct
    })
    val colBand2D = sc.broadcast(Array.tabulate(rCB) { k =>
      (0 until lRB).iterator.map(i => gp2.getPartition((i, k))).toArray.distinct
    })
    val planeSize = gp3.planeSize

    val lt = left.blocks.flatMap { case ((i, j), blk) =>
      val layerOff = (j % c) * planeSize
      rowBand2D.value(i).iterator.map(p2 => (layerOff + p2, BlockMatrixOps.GridTaggedBlock(0.toByte, i, j, blk)))
    }
    val rt = right.blocks.flatMap { case ((j, k), blk) =>
      val layerOff = (j % c) * planeSize
      colBand2D.value(k).iterator.map(p2 => (layerOff + p2, BlockMatrixOps.GridTaggedBlock(1.toByte, k, j, blk)))
    }

    val partials = lt.union(rt).partitionBy(gp3).mapPartitions({ iter =>
      val lByI = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      val rByK = mutable.HashMap.empty[Int, mutable.HashMap[Int, DenseMatrix]]
      while (iter.hasNext) {
        val tb = iter.next()._2
        if (tb.role == 0.toByte) {
          lByI.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix])
            .put(tb.idxB, BlockMatrixOps.densified(tb.block))
        } else {
          rByK.getOrElseUpdate(tb.idxA, mutable.HashMap.empty[Int, DenseMatrix])
            .put(tb.idxB, BlockMatrixOps.densified(tb.block))
        }
      }
      val out = new ArrayBuffer[((Int, Int), Matrix)]()
      BlockMatrixOps.computeGridTileProduct(lByI, rByK, None, 1.0, (k, m) => out += ((k, m)))
      out.iterator
    }, preservesPartitioning = (c == 1))

    val reduced =
      if (c == 1) partials
      else partials.reduceByKey(gp2, (a, b) => BlockMatrixOps.addBlocks(a, b))
    new BlockMatrix(reduced, left.rowsPerBlock, right.colsPerBlock, left.numRows(), right.numCols())
  }
}
