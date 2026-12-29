package sparkinverse.syntax

import org.apache.spark.mllib.linalg.distributed.{BlockMatrix, CoordinateMatrix}
import sparkinverse.algorithms.NystromWoodburyResult
import sparkinverse.api.{CholeskyConfig, FsaiConfig, IterativeInverseConfig, NystromConfig, PseudoInverseSide, RecursiveInverseConfig, SpaiConfig}
import sparkinverse.block.BlockMatrixOps

object block {
  implicit class BlockMatrixSyntax(private val matrix: BlockMatrix) extends AnyVal {
    private def ops: BlockMatrixOps = new BlockMatrixOps(matrix)

    def inverse(): BlockMatrix = ops.inverse()
    def inverse(config: RecursiveInverseConfig): BlockMatrix = ops.inverse(config)
    def iterativeInverse(config: IterativeInverseConfig = IterativeInverseConfig()): BlockMatrix =
      ops.iterativeInverse(config)
    def choleskyInverse(config: CholeskyConfig = CholeskyConfig()): BlockMatrix =
      ops.choleskyInverse(config)
    def spaiInverse(config: SpaiConfig = SpaiConfig()): CoordinateMatrix =
      ops.spaiInverse(config)
    def fsaiInverse(config: FsaiConfig = FsaiConfig()): CoordinateMatrix =
      ops.fsaiInverse(config)
    def nystromWoodburyInverse(config: NystromConfig = NystromConfig()): NystromWoodburyResult =
      ops.nystromWoodburyInverse(config)
    def localInverse(): BlockMatrix = ops.localInverse()
    def svdInverse(): BlockMatrix = ops.svdInverse()
    def luInverse(): BlockMatrix = ops.luInverse()
    def pseudoInverse(side: PseudoInverseSide): BlockMatrix = ops.pseudoInverse(side)
    def pseudoInverse(side: PseudoInverseSide, config: RecursiveInverseConfig): BlockMatrix = ops.pseudoInverse(side, config)
    def normOne(): Double = ops.normOne()
    def normInf(): Double = ops.normInf()
    def frobeniusNormSquared(): Double = ops.frobeniusNormSquared()
    def scalarMultiply(scalar: Double): BlockMatrix = ops.scalarMultiply(scalar)
    def negate(): BlockMatrix = ops.negate()
  }

  /** Invert many independent square BlockMatrices in a single Spark job.
    * Every matrix must be square and share the same block sizing.
    */
  def invertMany(matrices: Seq[BlockMatrix]): Seq[BlockMatrix] =
    BlockMatrixOps.invertMany(matrices)
}
