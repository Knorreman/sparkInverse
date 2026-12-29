package sparkinverse.api

import org.apache.spark.storage.StorageLevel

sealed trait PseudoInverseSide

object PseudoInverseSide {
  case object Left extends PseudoInverseSide
  case object Right extends PseudoInverseSide
}

// ── Alpha scaling strategies for iterative inversion ────────────────────────
//
// The initial approximation is X₀ = α·Aᵀ. The value of α determines the
// spectral radius ρ(I − α·AᵀA) and thus the convergence rate.
//
// The optimal safe choice is α* = 1/σ₁² where σ₁ is the largest singular value
// of A. The strategies below produce conservative estimates of that scale with
// different distributed costs.
//
sealed trait AlphaStrategy

object AlphaStrategy {

  /** α = 1 / (‖A‖₁ · ‖A‖_∞) — the original strategy.
    *
    * Guaranteed upper bound: σ₁² ≤ ‖A‖₁·‖A‖_∞, so α ≤ 1/σ₁².
    * Requires two Spark shuffles/actions (normOne + normInf).
    */
  case object NormProduct extends AlphaStrategy

  /** α = 1 / ‖A‖²_F — Frobenius norm squared.
    *
    * Since ‖A‖²_F = Σ σᵢ² ≥ σ₁², α ≤ 1/σ₁².
    * This is safe, simple, and avoids the row/column norm shuffles used by
    * NormProduct. It is often a good distributed default, but it is not
    * universally tighter than NormProduct.
    */
  case object Frobenius extends AlphaStrategy

  /** α = 1 / σ₁² estimated via power iteration on AᵀA.
    *
    * After `powerIterations` steps of v_{k+1} = (AᵀA)·v_k / ‖(AᵀA)·v_k‖,
    * the Rayleigh quotient vᵀ(AᵀA)v / vᵀv estimates σ₁².
    * Costs 2 distributed multiplies per power iteration.
    */
  case class PowerIteration(powerIterations: Int = 3) extends AlphaStrategy

  /** Experimental conservative refinement from the first residual.
    *
    * Starts from Frobenius and, after the first iteration, may shrink α based
    * on the observed residual. This can improve stability but should not be
    * interpreted as an optimal or accelerating strategy.
    */
  case object Adaptive extends AlphaStrategy
}

// ── Block-multiply strategy for the recursive inverse ───────────────────────
//
// `inverseInternal` performs several block matrix multiplies per recursion
// node. Spark MLlib's `BlockMatrix.multiply` collects block layouts to the
// driver via `simulateMultiply` (2 driver actions per multiply), which is the
// dominant source of "many small tasks". The alternatives below stay inside the
// RDD DAG (no driver action).
//
sealed trait MultiplyStrategy

object MultiplyStrategy {
  /** Spark MLlib `BlockMatrix.multiply`. Collects block layouts to the driver
    * (2 driver actions per multiply). Baseline for benchmarking.
    */
  case object Mllib extends MultiplyStrategy

  /** Collect-free shuffle multiply: flatMap -> partitionBy(mid) ->
    * mapPartitions -> reduceByKey. Two shuffle stages, no driver action.
    */
  case object CollectFree extends MultiplyStrategy

  /** SUMMA-style 2D grid multiply using MLlib's `GridPartitioner`: left blocks
    * are replicated across their output row-band and right blocks across their
    * output col-band, then cogrouped by grid partition so each output block is
    * computed in exactly one partition. One shuffle stage, no driver action,
    * no final reduceByKey. Default.
    */
  case object Grid extends MultiplyStrategy

  /** Pick `Grid` when its per-partition working set is small enough that the
    * block replication it does is cheaper than the two-shuffle `CollectFree`
    * path; otherwise fall back to `CollectFree`. This keeps the SUMMA speedup
    * for small/medium matrices (where job-launch overhead and shuffle volume
    * dominate) while avoiding Grid's replication/memory cost for large,
    * block-heavy matrices. Default strategy.
    */
  case object Auto extends MultiplyStrategy
}

final case class RecursiveInverseConfig(
  limit: Int = 4096,
  midSplits: Int = 1,
  useCheckpoints: Boolean = true,
  targetOutputPartitions: Option[Int] = None,
  unionCoalesceThreshold: Int = 8,
  minBlockSizeForPersistence: Int = 1000000,
  /** Tikhonov regularization parameter for pseudo-inverse.
    * When > 0, adds λI to the Gram matrix before inversion,
    * improving numerical stability for ill-conditioned matrices.
    * Only affects `pseudoInverse`, not `inverse`.
    * Default 0.0 preserves standard Moore-Penrose behavior.
    */
  regularizationLambda: Double = 0.0,

  /** When true, invert the small base-case / leaf matrices on the driver via
    * `localInverse()` (collecting blocks to the driver), which is the original
    * behaviour and triggers one driver action per leaf. When false (default),
    * leaves are inverted on a single executor inside the RDD DAG via
    * `BlockMatrixOps.localInverseOnExecutor`, so no per-leaf driver action is
    * triggered and the whole recursion stays lazy.
    *
    * Kept primarily as an A/B switch for benchmarking and regression checks.
    */
  driverLeafInverse: Boolean = false,

  /** Block-multiply strategy used inside `inverseInternal`. Default `Grid`
    * (one-shuffle, collect-free). `Mllib` is the original collect-based
    * baseline; `CollectFree` is a two-shuffle collect-free variant. Kept as an
    * A/B switch for benchmarking.
    */
  multiplyStrategy: MultiplyStrategy = MultiplyStrategy.Auto
)

sealed trait IterativeMultiplyStrategy

object IterativeMultiplyStrategy {
  /** Two-shuffle collect-free block multiply (historical iterativeInverse path). */
  case object CollectFree extends IterativeMultiplyStrategy

  /** Single-shuffle 2D SUMMA grid multiply preserving `GridPartitioner2`. */
  case object Grid extends IterativeMultiplyStrategy

  /** 2.5D communication-avoiding multiply (`pr x pc x replication` grid),
    * reducing operand replication by `sqrt(replication)` per layer and merging
    * partial sums onto a 2D `GridPartitioner2` for shuffle-free fused correction.
    */
  final case class Grid25D(replication: Int = 2) extends IterativeMultiplyStrategy
}

final case class CholeskyConfig(
  /** Leaf threshold below which a single executor runs LAPACK `dpotrf` + `dpotri`. */
  limit: Int = 2048,
  /** Mid-dimension parallelism multiplier for distributed Grid multiplies. */
  midSplits: Int = 1,
  /** Whether to checkpoint recursion-level outputs for lineage truncation. */
  useCheckpoints: Boolean = true,
  /** Optional fixed partition count for outputs. */
  targetOutputPartitions: Option[Int] = None,
  /** Coalesce threshold for union outputs. */
  unionCoalesceThreshold: Int = 8
)

final case class SpaiConfig(
  /** Maximum number of non-zeros allowed in each column of the approximate inverse M. */
  maxPatternPerCol: Int = 32,
  /** If true, expand the initial column pattern by 1 hop (still capped at maxPatternPerCol). */
  useTwoHopPattern: Boolean = false,
  /** Small Tikhonov ridge added to the local least-squares subproblem if rank-deficient. */
  regularization: Double = 1e-12
)

final case class FsaiConfig(
  /** Maximum number of lower-triangular entries allowed in each row of G (G^T G ≈ A^-1). */
  maxPatternPerRow: Int = 32,
  /** Optional diagonal regularization added when assembling the local SPD subproblem. */
  regularization: Double = 1e-10
)

final case class NystromConfig(
  /** Target approximation rank k (<< n). */
  rank: Int = 64,
  /** Oversampling parameter p; sketch width l = min(n, k + p). */
  oversampling: Int = 16,
  /** Power iterations q >= 0 to sharpen spectral decay before Nyström step. */
  powerIterations: Int = 0,
  /** Ridge parameter μ in (A + μ I)^-1. */
  ridgeLambda: Double = 1e-2,
  /** Deterministic RNG seed for Gaussian test matrix Ω. */
  seed: Long = 42L
)

final case class IterativeInverseConfig(
  order: Int = 2,
  maxIter: Int = 30,
  tolerance: Double = 1e-15,
  useCheckpoints: Boolean = true,
  checkpointEvery: Int = 5,
  midSplits: Int = 1,
  persistLevel: StorageLevel = StorageLevel.MEMORY_AND_DISK_SER,

  /** Strategy for computing the initial scaling α in X₀ = α·Aᵀ.
    * Default is Frobenius (1/‖A‖²_F), a safe zero-shuffle distributed default.
    */
  alphaStrategy: AlphaStrategy = AlphaStrategy.Frobenius,

  /** Check convergence every N iterations. Default 1 preserves the historical
    * behavior of checking ‖I - A·X‖_F / n on every iteration.
    */
  convergenceCheckInterval: Int = 1,

  /** Stop the iteration early when the convergence metric fails to improve for
    * this many consecutive checks. "Improve" means ANY strict decrease — even
    * a 1-ulp one — so a run on an ill-conditioned plateau that keeps strictly
    * decreasing (however slowly) is never stopped; the rule only fires once
    * the metric has truly stopped decreasing, i.e. at the floating-point noise
    * floor (~u·κ) or under divergence (bad initial α), where every remaining
    * iteration only burns distributed multiplies without ever reaching
    * `tolerance`. A run that reaches `tolerance` is never affected. Set to 0
    * to disable and always iterate up to `maxIter`.
    */
  stallPatience: Int = 3,

  /** When true, reduce the hyperpower order as the residual shrinks.
    * Start at the configured order when far from convergence, then drop to
    * order 2 (Newton-Schulz) once ‖R‖_F / √n falls below `adaptiveOrderFallback`.
    * The configured `order` becomes the maximum order; set it to 3 or higher
    * to see the adaptive effect.
    */
  adaptiveOrder: Boolean = false,

  /** Metric threshold below which adaptive order falls back to 2.
    * Only used when `adaptiveOrder` is true. The metric is ‖I - A·X‖_F / √n,
    * which is a better proxy for the spectral radius ρ(R) than ‖R‖_F / n.
    * Default 0.3 is deliberately well below the order-2/order-3 crossover
    * (ρ ≈ 0.67, where third-order's extra multiplies break even): 0.3 means
    * the run switches to the cheap order-2 update only once convergence is
    * clearly underway, giving up at most a little end-stage acceleration.
    */
  adaptiveOrderFallback: Double = 0.3,

  /** Block-multiply strategy used inside `iterativeInverse`. Defaults to
    * `Grid25D(replication = 2)`, which cut shuffle volume by ~60% vs
    * `CollectFree` and ~12% vs 2D `Grid` in benchmarks.
    */
  multiplyStrategy: IterativeMultiplyStrategy = IterativeMultiplyStrategy.Grid25D(2)
)
