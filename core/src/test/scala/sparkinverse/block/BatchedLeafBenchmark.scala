package sparkinverse.block

import org.apache.spark.mllib.linalg.DenseMatrix
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import org.apache.spark.{SparkConf, SparkContext}
import org.scalatest.funsuite.AnyFunSuite

import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

import sparkinverse.syntax.block._

/** Benchmarks batched inversion (`invertMany`: one job for the whole batch)
  * against the naive "invert + collect each matrix separately" approach
  * (one driver action per matrix). NOT part of the regular suite; run via:
  *   SPARKINVERSE_RUN_BENCH=1 sbt "core/testOnly *BatchedLeafBenchmark"
  */
class BatchedLeafBenchmark extends AnyFunSuite {

  private var sc: SparkContext = _

  private def buildMatrix(n: Int, blockSize: Int, partitions: Int, seed: Double): BlockMatrix = {
    val blocks = (for {
      i <- 0 until n by blockSize
      j <- 0 until n by blockSize
      bi = i / blockSize
      bj = j / blockSize
    } yield {
      val br = math.min(blockSize, n - i)
      val bc = math.min(blockSize, n - j)
      val data = Array.tabulate(br * bc) { idx =>
        val r = idx % br
        val cc = idx / br
        if (bi == bj && r == cc) (n + 1).toDouble + seed
        else 0.01 * (1 + bi + bj + r + cc)
      }
      ((bi, bj), new DenseMatrix(br, bc, data))
    }).toSeq
    new BlockMatrix(sc.parallelize(blocks, partitions), blockSize, blockSize)
  }

  private def jobsDuring(body: => Unit): Int = {
    val count = new AtomicInteger(0)
    val listener = new org.apache.spark.scheduler.SparkListener {
      override def onJobStart(s: org.apache.spark.scheduler.SparkListenerJobStart): Unit = {
        count.incrementAndGet(); ()
      }
    }
    sc.addSparkListener(listener)
    body
    sc.removeSparkListener(listener)
    count.get()
  }

  test("benchmark: invertMany (1 job) vs collect-each (k jobs)") {
    assume(sys.env.contains("SPARKINVERSE_RUN_BENCH"),
      "set SPARKINVERSE_RUN_BENCH=1 to run this benchmark")

    sc = new SparkContext(new SparkConf().setMaster("local[*]").setAppName("batched-leaf-bench"))
    sc.setLogLevel("ERROR")
    sc.setCheckpointDir(Files.createTempDirectory("benchCkpt").toFile.toString)

    try {
      val n = 64
      val blockSize = 32
      val partitions = 4

      for (k <- Seq(4, 8, 16)) {
        val matrices = (0 until k).map(s => buildMatrix(n, blockSize, partitions, s.toDouble))

        // Naive baseline: invert + collect each matrix separately -> one driver
        // action (collect) per matrix.
        val t0 = System.nanoTime()
        val separateJobs = jobsDuring {
          matrices.foreach(m => new BlockMatrixOps(m).localInverseOnExecutor().toLocalMatrix())
        }
        val separateSecs = (System.nanoTime() - t0) / 1e9

        // Batched: invert all matrices in one job, materialize the whole batch
        // with a single action over the union of result blocks.
        val t1 = System.nanoTime()
        val inverses = invertMany(matrices)
        val batchedJobs = jobsDuring {
          sc.union(inverses.map(_.blocks)).count()
        }
        val batchedSecs = (System.nanoTime() - t1) / 1e9

        // Correctness: batched inverse matches the per-matrix inverse.
        val ref = new BlockMatrixOps(matrices.head).localInverseOnExecutor().toLocalMatrix()
        val got = invertMany(Seq(matrices.head)).head.toLocalMatrix()
        val maxErr = (0 until n).flatMap(r => (0 until n).map(c =>
          math.abs(ref(r, c) - got(r, c)))).max

        info(f"k=$k  collect-each=$separateSecs%6.3fs/$separateJobs%2d jobs  " +
          f"batched=$batchedSecs%6.3fs/$batchedJobs%2d jobs  maxErr=$maxErr%.1e")
        assert(maxErr < 1e-9, s"batched inverse differs from per-matrix (k=$k)")
        assert(separateJobs == k, s"collect-each should start k=$k jobs, got $separateJobs")
        assert(batchedJobs == 1, s"batched should start 1 job, got $batchedJobs (k=$k)")
      }
    } finally {
      sc.stop()
      sc = null
    }
  }
}
