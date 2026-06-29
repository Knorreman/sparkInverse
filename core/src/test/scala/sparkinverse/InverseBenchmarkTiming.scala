package sparkinverse

import org.apache.spark.mllib.linalg.DenseMatrix
import org.apache.spark.mllib.linalg.distributed.BlockMatrix
import org.apache.spark.{SparkConf, SparkContext}
import org.scalatest.funsuite.AnyFunSuite
import sparkinverse.api.RecursiveInverseConfig
import sparkinverse.syntax.block._

import java.util.concurrent.atomic.AtomicInteger
import java.nio.file.Files

/** Wall-clock + Spark-job benchmark comparing leaf-inversion and multiply
  * strategies for the recursive inverse. NOT part of the regular suite; run
  * explicitly via:
  *   SPARKINVERSE_RUN_BENCH=1 sbt "core/testOnly *InverseBenchmarkTiming"
  *
  * The SparkContext is created lazily inside the test (after the gate) so that
  * this suite does not interfere with the other test suite's SparkContext when
  * it is merely loaded/canceled by `sbt test`.
  */
class InverseBenchmarkTiming extends AnyFunSuite {

  private var sc: SparkContext = _

  private def buildMatrix(n: Int, blockSize: Int, partitions: Int): BlockMatrix = {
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
        if (bi == bj && r == cc) (n + 1).toDouble
        else if (bi == bj) 0.2
        else 0.01 * (1 + bi + bj + r + cc)
      }
      ((bi, bj), new DenseMatrix(br, bc, data))
    }).toSeq
    new BlockMatrix(sc.parallelize(blocks, partitions), blockSize, blockSize)
  }

  private case class Result(label: String, seconds: Double, jobsDuringInverse: Int)

  private def run(label: String, matrix: BlockMatrix, cfg: RecursiveInverseConfig): Result = {
    val jobCount = new AtomicInteger(0)
    val listener = new org.apache.spark.scheduler.SparkListener {
      override def onJobStart(s: org.apache.spark.scheduler.SparkListenerJobStart): Unit = {
        jobCount.incrementAndGet(); ()
      }
    }
    sc.addSparkListener(listener)
    val t0 = System.nanoTime()
    val inv = matrix.inverse(cfg)
    val jobsAfterInverse = jobCount.get()
    val local = inv.toLocalMatrix() // force full materialization
    val t1 = System.nanoTime()
    sc.removeSparkListener(listener)
    val secs = (t1 - t0) / 1e9
    info(f"$label%-44s time=${secs}%7.3fs  jobsDuringInverse=$jobsAfterInverse  out=${local.numRows}x${local.numCols}")
    Result(label, secs, jobsAfterInverse)
  }

  test("benchmark: recursive inverse strategies (seconds + job count)") {
    assume(sys.env.contains("SPARKINVERSE_RUN_BENCH"),
      "set SPARKINVERSE_RUN_BENCH=1 to run this benchmark")

    sc = new SparkContext(new SparkConf().setMaster("local[*]").setAppName("inverse-bench"))
    sc.setLogLevel("ERROR")
    sc.setCheckpointDir(Files.createTempDirectory("benchCkpt").toFile.toString)
    try {
      val cases = Seq((256, 32, 4), (512, 32, 8), (1024, 32, 16))

      val configs = Seq(
        ("OLD (driver leaves + mllib multiply)", RecursiveInverseConfig(
          limit = 32, midSplits = 1, useCheckpoints = false,
          minBlockSizeForPersistence = 100000000, driverLeafInverse = true, useMllibMultiply = true)),
        ("executor leaves + mllib multiply", RecursiveInverseConfig(
          limit = 32, midSplits = 1, useCheckpoints = false,
          minBlockSizeForPersistence = 100000000, driverLeafInverse = false, useMllibMultiply = true)),
        ("driver leaves + collect-free multiply", RecursiveInverseConfig(
          limit = 32, midSplits = 1, useCheckpoints = false,
          minBlockSizeForPersistence = 100000000, driverLeafInverse = true, useMllibMultiply = false)),
        ("NEW (executor leaves + collect-free multiply)", RecursiveInverseConfig(
          limit = 32, midSplits = 1, useCheckpoints = false,
          minBlockSizeForPersistence = 100000000, driverLeafInverse = false, useMllibMultiply = false))
      )

      for ((n, bs, parts) <- cases) {
        info(f"================ n=$n  blockSize=$bs  partitions=$parts ================")
        run("warmup", buildMatrix(n, bs, parts), configs(3)._2)
        val results = configs.map { case (label, cfg) =>
          run(label, buildMatrix(n, bs, parts), cfg)
        }
        val oldR = results(0)
        val newR = results(3)
        info(f"  >> speedup NEW/OLD = ${oldR.seconds / newR.seconds}%.2fx  " +
          f"(OLD ${oldR.seconds}%.3fs / ${oldR.jobsDuringInverse} jobs  vs  NEW ${newR.seconds}%.3fs / ${newR.jobsDuringInverse} jobs)")
        val m = buildMatrix(n, bs, parts)
        val inv = m.inverse(configs(3)._2)
        val prod = m.multiply(inv, 1).toLocalMatrix()
        val maxErr = (0 until n).flatMap(r => (0 until n).map(c => math.abs(prod(r, c) - (if (r == c) 1.0 else 0.0)))).max
        assert(maxErr < 1e-3, s"NEW path inverse inaccurate for n=$n, maxErr=$maxErr")
        info(f"  >> correctness max|A*A^-1 - I| = $maxErr%.2e")
      }
    } finally {
      sc.stop()
      sc = null
    }
  }
}
