package sparkinverse.block

import org.scalatest.funsuite.AnyFunSuite

/** Unit tests for the executor-side dense inversion helpers used by
  * `BlockMatrixOps.localInverseOnExecutor`. These run without Spark and cover
  * the LU path, the SVD pseudo-inverse fallback, and the combined
  * `invertDense` logic, including the singular-matrix edge case that the
  * recursive inverse may hit at a leaf.
  */
class ExecutorInverseHelpersTest extends AnyFunSuite {

  private def colMajor(rows: Seq[Seq[Double]]): Array[Double] = {
    val n = rows.length
    val out = new Array[Double](n * n)
    var c = 0
    while (c < n) {
      var r = 0
      while (r < n) {
        out(r + c * n) = rows(r)(c)
        r += 1
      }
      c += 1
    }
    out
  }

  private def approx(a: Array[Double], b: Array[Double], tol: Double): Boolean = {
    require(a.length == b.length, s"length mismatch ${a.length} vs ${b.length}")
    var i = 0
    while (i < a.length) {
      if (math.abs(a(i) - b(i)) > tol) return false
      i += 1
    }
    true
  }

  test("invertDenseLu inverts a well-conditioned matrix") {
    // [[4, 1], [1, 3]] -> inverse [[3/11, -1/11], [-1/11, 4/11]]
    val m = colMajor(Seq(Seq(4.0, 1.0), Seq(1.0, 3.0)))
    val inv = BlockMatrixOps.invertDenseLu(m, 2)
    val expected = colMajor(Seq(Seq(3.0 / 11.0, -1.0 / 11.0), Seq(-1.0 / 11.0, 4.0 / 11.0)))
    assert(approx(inv, expected, 1e-12))
  }

  test("invertDenseLu throws on singular matrix") {
    // [[1, 0], [1, 0]] rank 1 -> singular
    val m = colMajor(Seq(Seq(1.0, 1.0), Seq(0.0, 0.0)))
    assertThrows[IllegalArgumentException] {
      BlockMatrixOps.invertDenseLu(m, 2)
    }
  }

  test("invertDenseSvd does not throw on singular matrix and returns n*n") {
    val m = colMajor(Seq(Seq(1.0, 1.0), Seq(0.0, 0.0)))
    val inv = BlockMatrixOps.invertDenseSvd(m, 2)
    assert(inv.length == 4)
    // Pseudo-inverse should be finite.
    assert(inv.forall(v => !v.isNaN && !v.isInfinite))
  }

  test("invertDense falls back to SVD and never throws on singular input") {
    val m = colMajor(Seq(Seq(1.0, 1.0), Seq(0.0, 0.0)))
    val inv = BlockMatrixOps.invertDense(m, 2)
    assert(inv.length == 4)
    assert(inv.forall(v => !v.isNaN && !v.isInfinite))
  }

  test("invertDense matches LU on well-conditioned matrix") {
    val m = colMajor(Seq(Seq(4.0, 1.0), Seq(1.0, 3.0)))
    val viaDense = BlockMatrixOps.invertDense(m, 2)
    val viaLu = BlockMatrixOps.invertDenseLu(m, 2)
    assert(approx(viaDense, viaLu, 1e-12))
  }

  test("invertDense on 3x3 well-conditioned matches known inverse") {
    // [[2 0 0],[0 3 0],[0 0 4]] -> diag(1/2,1/3,1/4)
    val m = colMajor(Seq(Seq(2.0, 0.0, 0.0), Seq(0.0, 3.0, 0.0), Seq(0.0, 0.0, 4.0)))
    val inv = BlockMatrixOps.invertDense(m, 3)
    val expected = colMajor(Seq(Seq(0.5, 0.0, 0.0), Seq(0.0, 1.0 / 3.0, 0.0), Seq(0.0, 0.0, 0.25)))
    assert(approx(inv, expected, 1e-12))
  }

  test("sliceColumnMajorToBlocks preserves block structure including partial edge blocks") {
    // n=5, blockSize=2 -> 3 row blocks (2,2,1) x 3 col blocks (2,2,1)
    val n = 5
    val bs = 2
    val inv = new Array[Double](n * n)
    var c = 0
    while (c < n) { var r = 0; while (r < n) { inv(r + c * n) = (r * 10 + c).toDouble; r += 1 }; c += 1 }
    val blocks = BlockMatrixOps.sliceColumnMajorToBlocks(inv, n, bs, bs)
    // 9 blocks total
    assert(blocks.length == 9)
    // Last row block has 1 row, last col block has 1 col.
    val lastLast = blocks.find { case ((bi, bj), _) => bi == 2 && bj == 2 }.get._2
    assert(lastLast.numRows == 1 && lastLast.numCols == 1)
    // Reassemble and compare.
    val reass = new Array[Double](n * n)
    blocks.foreach { case ((bi, bj), mat) =>
      val arr = mat.toArray
      val rStart = bi * bs
      val cStart = bj * bs
      var cc = 0
      while (cc < mat.numCols) {
        var rr = 0
        while (rr < mat.numRows) {
          reass((rStart + rr) + (cStart + cc) * n) = arr(rr + cc * mat.numRows)
          rr += 1
        }
        cc += 1
      }
    }
    assert(approx(reass, inv, 1e-12))
  }
}
