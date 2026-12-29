# sparkInverse

Distributed matrix inversion for Apache Spark, packaged as a reusable Scala library.

## Structure

- `core`: publishable library code and tests
- `bench`: benchmark app for local experiments and performance comparisons

The library API now lives under the `sparkinverse` package. Benchmark code is no longer mixed into the main library artifact.

## Installation

As a local multi-project dependency:

```scala
lazy val sparkInverse = RootProject(file("path/to/sparkInverse"))

lazy val yourProject = project
  .in(file("."))
  .dependsOn(sparkInverse / "core")
```

If you want source dependencies directly, the reusable module is the `core` subproject.

## Quick Start

### Syntax API

```scala
import sparkinverse.api.{IterativeInverseConfig, PseudoInverseSide, RecursiveInverseConfig}
import sparkinverse.syntax.block._
import sparkinverse.syntax.coordinate._

val inverse = blockMatrix.inverse()
val cubicInverse = blockMatrix.iterativeInverse(IterativeInverseConfig(order = 3))
val pseudoInverse = coordinateMatrix.pseudoInverse(PseudoInverseSide.Left)
```

### Configured Inversion

```scala
import sparkinverse.api.RecursiveInverseConfig

val inverse = blockMatrix.inverse(
  RecursiveInverseConfig(
    limit = 4096,
    midSplits = 4,
    useCheckpoints = true,
    targetOutputPartitions = Some(64)
  )
)
```

### Iterative Inversion

```scala
import sparkinverse.api.{IterativeInverseConfig, AlphaStrategy}

// Default: Frobenius alpha + order-2 Newton-Schulz
val inverse = blockMatrix.iterativeInverse()

// Third-order Newton-Schulz with conservative adaptive alpha
val cubicInverse = blockMatrix.iterativeInverse(
  IterativeInverseConfig(
    order = 3,
    maxIter = 20,
    tolerance = 1e-10,
    checkpointEvery = 5,
    alphaStrategy = AlphaStrategy.Adaptive
  )
)
```

### Alpha Scaling Strategies

The initial approximation X₀ = α·Aᵀ needs α ≤ 1/σ₁² to converge. The choice affects both convergence rate and Spark cost:

```scala
// Original: α = 1/(‖A‖₁ · ‖A‖_∞)
// Cost: 2 shuffles + 2 actions (normOne + normInf)
AlphaStrategy.NormProduct

// New default: α = 1/‖A‖²_F — safe, simple, no shuffle
AlphaStrategy.Frobenius

// Best for ill-conditioned matrices: α = 1/σ₁² via power iteration
// Cost: 2·N distributed matrix multiplies
AlphaStrategy.PowerIteration(powerIterations = 3)

// Experimental: start with Frobenius, conservatively shrink α from first residual
AlphaStrategy.Adaptive
```

`Frobenius` is the recommended default for distributed execution because it is safe and avoids the row/column norm shuffles used by `NormProduct`. It is not universally tighter than `NormProduct`, but is often competitive at lower Spark cost. On ill-conditioned matrices (κ > 1000), `PowerIteration` can be worth its extra distributed multiplies because it directly estimates σ₁².

### Migration (Before -> After)

```scala
// Before
MatrixInversion.block(blockMatrix).iterativeInverse(3, IterativeInverseConfig(maxIter = 20))

// After
blockMatrix.iterativeInverse(IterativeInverseConfig(order = 3, maxIter = 20))
```

## Supported Operations

For `BlockMatrix` and `CoordinateMatrix`:

- `inverse` — general block-recursive Schur complement (exact)
- `choleskyInverse` — symmetric block-recursive inverse with LAPACK `dpotrf`/`dpotri` leaves (exact, SPD only)
- `spaiInverse` — sparse approximate inverse minimizing `‖AM - I‖_F` column-by-column in parallel
- `fsaiInverse` — factorized sparse approximate inverse returning lower-triangular `G` with `GᵀG ≈ A⁻¹` (SPD)
- `nystromWoodburyInverse` — randomized Nyström + Sherman–Morrison–Woodbury inverse of `(A + μI)⁻¹` (low-rank + ridge PSD)
- `iterativeInverse` (set order and `multiplyStrategy` in `IterativeInverseConfig`, defaults to 2.5D grid)
- `localInverse`
- `svdInverse`
- `pseudoInverse(PseudoInverseSide.Left|Right)`
- `normOne` — ‖A‖₁ via column sums (1 shuffle)
- `normInf` — ‖A‖\_∞ via row sums (1 shuffle)
- `frobeniusNormSquared` — ‖A‖²_F, zero shuffle
- `scalarMultiply`
- `negate`

Additional distributed arithmetic helpers for `CoordinateMatrix`:

> Note: Coordinate inversion paths still route through `BlockMatrix`, but conversion now uses an adaptive block-size heuristic based on coordinate density to reduce dense-block memory blowups on sparse inputs.

- `multiply`
- `add`
- `subtract`
- `partitionBy`
- `transpose`

## Configuration

### RecursiveInverseConfig

- `limit`: local inversion threshold
- `midSplits`: Spark matrix-multiply parallelism hint
- `useCheckpoints`: requires `SparkContext#setCheckpointDir`
- `targetOutputPartitions`: optional output coalesce target
- `unionCoalesceThreshold`: no-shuffle coalesce trigger threshold
- `minBlockSizeForPersistence`: skip persistence for tiny intermediates
- `regularizationLambda`: Tikhonov regularization parameter for pseudo-inverse (default `0.0`)
- `multiplyStrategy`: with `Auto`, recursive subproblems up to 2,048 rows run in
  one executor task and still use `limit` to size the leaves. An explicit
  multiplication strategy, `driverLeafInverse`, or `targetOutputPartitions`
  selects distributed recursion.

### IterativeInverseConfig

| Field                      | Type            | Default               | Description                                       |
| -------------------------- | --------------- | --------------------- | ------------------------------------------------- |
| `order`                    | `Int`           | `2`                   | Newton-Schulz hyperpower order (2–10)             |
| `maxIter`                  | `Int`           | `30`                  | Maximum iterations                                |
| `tolerance`                | `Double`        | `1e-15`               | Convergence threshold on `‖I - AX‖_F / n`         |
| `useCheckpoints`           | `Boolean`       | `true`                | Enable RDD checkpointing                          |
| `checkpointEvery`          | `Int`           | `5`                   | Checkpoint interval                               |
| `midSplits`                | `Int`           | `1`                   | Multiplication parallelism hint                   |
| `persistLevel`             | `StorageLevel`  | `MEMORY_AND_DISK_SER` | Storage level for intermediates                   |
| `alphaStrategy`            | `AlphaStrategy` | `Frobenius`           | Initial scaling α computation                     |
| `convergenceCheckInterval` | `Int`           | `1`                   | Check `‖I - AX‖_F / n` every N iterations         |
| `stallPatience`            | `Int`           | `3`                   | Stop after N consecutive checks with no improvement (0 = never stop) |
| `adaptiveOrder`            | `Boolean`       | `false`               | Reduce hyperpower order as residual shrinks       |
| `adaptiveOrderFallback`    | `Double`        | `0.3`                 | Switch to order 2 when `‖R‖_F/√n` below threshold |
| `multiplyStrategy`         | `IterativeMultiplyStrategy` | `Grid25D(2)` | `CollectFree`, `Grid` (2D), or `Grid25D(c)` (2.5D) |

### Additional Algorithm Configs

- `CholeskyConfig`: `limit` (`2048`), `midSplits` (`1`), `useCheckpoints` (`true`), `targetOutputPartitions`, `unionCoalesceThreshold`
- `SpaiConfig`: `maxPatternPerCol` (`32`), `useTwoHopPattern` (`false`), `regularization` (`1e-12`)
- `FsaiConfig`: `maxPatternPerRow` (`32`), `regularization` (`1e-10`)
- `NystromConfig`: `rank` (`64`), `oversampling` (`16`), `powerIterations` (`0`), `ridgeLambda` (`1e-2`), `seed` (`42L`)

## Choosing An Algorithm

See [docs/algorithm-guide.md](docs/algorithm-guide.md) for the full decision guide, API examples, and benchmark comparison.

- **General dense (exact):** `inverse()` (default Schur-complement recursion).
- **SPD dense (exact):** `choleskyInverse()` (~1.5× faster and ~25% less shuffle than general Schur).
- **Large sparse (approximate):** `spaiInverse()` (general) or `fsaiInverse()` (SPD, preserves symmetry/PD).
- **Large dense low-rank + ridge `(K + μI)⁻¹`:** `nystromWoodburyInverse()` (prefer `.applyTo(rhs)` over `.toBlockMatrix()`).
- **Well-conditioned dense (iterative):** `iterativeInverse()` (defaults to `IterativeMultiplyStrategy.Grid25D(2)`, ~60% less shuffle than legacy `CollectFree`).
- **Alpha scaling for `iterativeInverse`:** `AlphaStrategy.Frobenius` (default, zero-shuffle); `PowerIteration` for ill-conditioned matrices (`κ > 1000`); `Adaptive` for experimental stability refinement.
- **Small matrices fitting on driver (`<= 8192`):** `localInverse()`, `luInverse()`, or `svdInverse()`.

## Benchmarks

Benchmark apps live in the `bench` module so normal `core/test` stays focused on correctness.

General inversion benchmark:

```bash
sbt bench/run
```

Alpha strategy benchmark:

```bash
sbt "bench/runMain sparkinverse.benchmark.AlphaStrategyBenchmark"
sbt "bench/runMain sparkinverse.benchmark.AlphaStrategyBenchmark --sizes 100,500,1000 --orders 2,3"
```

EASE recommender example (synthetic implicit-feedback data):

```bash
sbt "bench/runMain sparkinverse.benchmark.EaseJob"
sbt "bench/runMain sparkinverse.benchmark.EaseJob --users 5000 --items 600 --interactions-per-user 30 --lambda 500"
```

EASE on MovieLens 100k — demonstrates the distributed Gram + inverse pipeline
on a real benchmark dataset. Download the dataset first:

```bash
mkdir -p /tmp/ml-100k && cd /tmp/ml-100k && \
  curl -sL -o ml-100k.zip https://files.grouplens.org/datasets/movielens/ml-100k.zip && \
  unzip -o ml-100k.zip
```

Two modes are available:

**`movielens100k`** — single file (`u.data`), per-user last-N-as-test
split. Self-contained, no extra files.

```bash
sbt "bench/runMain sparkinverse.benchmark.EaseJob \
  --data-mode movielens100k \
  --data-path /tmp/ml-100k/ml-100k/u.data \
  --min-rating 4.0 --topk 100 \
  --lambda-sweep 100,200,500,1000"
```

**`movielens100k-split`** — uses the canonical MovieLens 80/20 split
(`u1.base` / `u1.test`, 80k train + 20k held-out test). This is one of the
five standard folds the EASE paper reports.

```bash
sbt "bench/runMain sparkinverse.benchmark.EaseJob \
  --data-mode movielens100k-split \
  --data-path /tmp/ml-100k/ml-100k/u1.base \
  --data-test-path /tmp/ml-100k/ml-100k/u1.test \
  --min-rating 4.0 --topk 100 \
  --lambda-sweep 100,200,500,1000"
```

**`movielens100k-folds`** — 5-fold cross-validation across all standard
splits (u1..u5), with all ratings treated as positives (`--min-rating 0`).
This is the exact protocol the EASE paper uses for MovieLens 100k.

```bash
sbt "bench/runMain sparkinverse.benchmark.EaseJob \
  --data-mode movielens100k-folds \
  --data-path /tmp/ml-100k/ml-100k/u{fold}.base \
  --data-test-path /tmp/ml-100k/ml-100k/u{fold}.test \
  --min-rating 0 --topk 100 \
  --lambda-sweep 50,100,200,500,1000"
```

Representative 5-fold cross-validated output (all ratings positive):

```
lambda     Recall@20    Recall@50    NDCG@100     fit(s)
200.0      0.3446       0.5319       0.5286       8.08
500.0      0.3455       0.5359       0.5350       7.82
1000.0     0.3382       0.5275       0.5276       7.97
3000.0     0.3159       0.4970       0.4980       7.81
5000.0     0.3032       0.4767       0.4795       7.86

Best lambda by Recall@20: 500.0 (recall@20=0.3455, recall@50=0.5359, ndcg@100=0.5350)
```

The implementation follows Algorithm 1 of Steck (WWW 2019) exactly:
`P = (XᵀX + λI)⁻¹`, `B = P / (-diag(P))` (elementwise per column), `diag(B) = 0`.

The EASE paper reports results on ML-20M, Netflix, MSD, and ML-10M — not
MovieLens 100k. The numbers above are therefore a benchmark for our
distributed implementation on a smaller public dataset, not a direct
comparison to the paper's tables. For reference, the paper's reported
EASE numbers at optimal λ are:

| Dataset | Recall@20 | Recall@50 | NDCG@100 |
|---------|----------|-----------|----------|
| ML-20M  | 0.391    | 0.521     | 0.420    |
| Netflix | 0.362    | 0.445     | 0.393    |
| MSD     | 0.333    | 0.428     | 0.389    |

(ML-10M NDCG@10 = 0.6258 at λ=3000.)

Pipeline comparison — two EASE pipelines (identical weights, different
block-size strategies for the inverse):

```bash
sbt "bench/runMain sparkinverse.benchmark.EaseDistributedComparison \
  --data-mode movielens100k \
  --data-path /tmp/ml-100k/ml-100k/u.data \
  --min-rating 4.0 --lambda 200 --topk 100"
```

On MovieLens 100k both pipelines produce the same EASE weights and
metrics; their difference is purely the block size used for the inverse:

```
approach             fit(s)   collect(s)  score(s)  total(s)   recall@K
baseline             13.41    0.08        0.02      15.31      0.5567
coord-distributed    12.24    0.10        0.04      14.97      0.5567
```

`baseline` uses an explicit `rowsPerBlock × colsPerBlock` (64×64 default);
`coord-distributed` uses `CoordinateMatrixOps.inverse` which picks a block
size from the adaptive density heuristic. With matching block sizes the two
are within Spark run-to-run noise. The `coord-distributed` entry point is
what the rest of the library uses, and its adaptive sizing wins at larger
item counts where a fixed 64×64 partition explodes the recursive block
multiplies.

The benchmark apps force Spark execution before recording timings. Large matrix cases (n ≥ 1000) can take minutes under `local[*]`; use a real Spark cluster for meaningful shuffle/I/O measurements.

## Tests

```bash
sbt core/test
```

### JVM requirements for tests

The test suite shares a JVM with Hadoop, whose security stack uses
`javax.security.auth.Subject.getSubject` — removed from active JDK support
after Java 21 (`UnsupportedOperationException: getSubject` during
`setCheckpointDir` on Java 23+). Run tests on Java 21 or earlier:

```bash
sbt -java-home <path-to-jdk-21> core/test
```

## Requirements

- Scala 2.13+
- Apache Spark 4.1.1+
- Java 17+

## License

MIT
