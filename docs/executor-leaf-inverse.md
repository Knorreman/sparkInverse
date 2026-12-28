# Executor-side leaf inversion & collect-free multiplication

Branch: `executor-leaf-inverse`

This document summarizes a series of changes to the recursive block-matrix
inverse in `core/src/main/scala/sparkinverse/block/BlockMatrixOps.scala`. The
common theme is removing driver-side Spark actions from the recursive inverse
so the whole algorithm builds a single lazy RDD DAG and materializes in one
pass, instead of launching many small driver actions ("many small iterative
tasks").

## Contents

1. [Problem](#problem)
2. [Changes](#changes)
   1. [Executor-side leaf inversion](#1-executor-side-leaf-inversion)
   2. [Collect-free block multiply (two-shuffle)](#2-collect-free-block-multiply-two-shuffle)
   3. [SUMMA grid multiply (one-shuffle)](#3-summa-grid-multiply-one-shuffle)
   4. [Auto strategy](#4-auto-strategy)
3. [Public API](#public-api)
4. [Benchmarks](#benchmarks)
5. [Why "partition once, no shuffle" is not possible](#why-partition-once-no-shuffle-is-not-possible)
6. [Running the benchmark](#running-the-benchmark)
7. [Test status](#test-status)
8. [Commits](#commits)

---

## Problem

`BlockMatrixOps.inverseInternal` recurses by splitting the matrix into
quadrants `E, F, G, H`, inverting `E` and the Schur complement, and recombining.
It bottoms out at:

```
invertPartition -> localInverse() -> luInverse()/svdInverse() -> matrix.toLocalMatrix()
```

`toLocalMatrix()` **collects all blocks to the driver** — a Spark action. With
one such collect per recursion leaf, the algorithm launched many small driver
actions/tasks.

A second, larger source was found during benchmarking: Spark MLlib's
`BlockMatrix.multiply` calls `simulateMultiply`, which **collects block layouts
to the driver** (2 collects ⇒ 2 Spark jobs per multiply). The recursive inverse
does ~6 multiplies per recursion node, so these dominated the job count.

## Changes

### 1. Executor-side leaf inversion

`BlockMatrixOps.localInverseOnExecutor()` inverts a small leaf matrix **on one
executor, inside the RDD DAG**, without a driver action:

1. `repartition(1)` (a shuffle *transformation*, **not** an action) brings all of
   the small matrix's blocks into a single partition. Skipped when already one
   partition.
2. A single `mapPartitions` task assembles the full n×n matrix, inverts it
   locally (LU via commons-math, with a commons-math **SVD pseudo-inverse
   fallback** for singular leaves — never throws), and slices the inverse back
   into blocks with the **same block sizing** (partial edge blocks handled).
3. Returns a **lazy** `BlockMatrix`; no `toLocalMatrix`/`collect` on the driver.

Correctness relies on the fact that `BlockMatrix.blocks` is
`RDD[((Int, Int), Matrix)]` — every block carries its own `(rowBlock, colBlock)`
index, so the assembled matrix is **order-independent** regardless of how the
shuffled blocks arrive in the partition.

`invertPartition` and the top-level base case now route through
`localInverseOnExecutor` by default. The original driver path is kept behind the
`driverLeafInverse` flag for A/B comparison.

### 2. Collect-free block multiply (two-shuffle)

`multiplyCollectFreeShuffle(left, right, midSplits)` — a general (non-square)
block multiply using only RDD transformations:

```
flatMap(left/right blocks -> (midIndex, tagged block))
  -> partitionBy(midPartitioner)   // shuffle 1
  -> mapPartitions (cross-multiply matching left/right by mid)
  -> reduceByKey(outputPartitioner, addBlocks)  // shuffle 2
```

Partition counts are computed analytically from the known block-grid dimensions,
so there is **no `simulateMultiply` collect**. This is the `CollectFree`
strategy.

### 3. SUMMA grid multiply (one-shuffle)

`multiplyGridPartitioned(left, right, midSplits)` — a SUMMA-style 2D-grid
multiply that needs only **one** shuffle stage and no final `reduceByKey`.

Spark MLlib's `GridPartitioner` is `private[distributed]` and therefore not
reusable, so a minimal self-contained `BlockMatrixOps.GridPartitioner2` is
provided. It tiles the **output** block grid (`lRowBlocks × rColBlocks`) into a
2D array of partitions; each left block `(i, j)` is replicated across its output
**row-band**, each right block `(j, k)` across its output **col-band**, then
`groupByKey` by grid partition brings, for each output tile, all `A[i, ·]` and
`B[·, k]` together so **every output block `(i, k)` is computed in exactly one
partition** (sum over `j`).

This moves O(n²·√P) block-records instead of O(n³) partials, and is one shuffle
stage instead of two. This is the `Grid` strategy.

### 4. Auto strategy

`Auto` (the default) picks `Grid` when the estimated per-partition working set
(left row-band + right col-band blocks) is ≤ ~128 MiB, otherwise `CollectFree`.
This keeps the SUMMA win for small/medium matrices (where overhead/shuffle
dominate) while avoiding `Grid`'s replication/memory cost for large,
block-heavy matrices.

## Public API

`RecursiveInverseConfig` gained two A/B fields:

```scala
import sparkinverse.api.{RecursiveInverseConfig, MultiplyStrategy}

// Leaf inversion strategy
matrix.inverse(RecursiveInverseConfig(driverLeafInverse = false)) // default: executor
matrix.inverse(RecursiveInverseConfig(driverLeafInverse = true))  // original driver path

// Block-multiply strategy
matrix.inverse(RecursiveInverseConfig(multiplyStrategy = MultiplyStrategy.Auto))        // default
matrix.inverse(RecursiveInverseConfig(multiplyStrategy = MultiplyStrategy.Grid))       // SUMMA, 1 shuffle
matrix.inverse(RecursiveInverseConfig(multiplyStrategy = MultiplyStrategy.CollectFree))// 2 shuffles
matrix.inverse(RecursiveInverseConfig(multiplyStrategy = MultiplyStrategy.Mllib))       // MLlib (collects)
```

`MultiplyStrategy` is `Mllib | CollectFree | Grid | Auto`. All four are retained
as first-class options; `Auto` only routes between `Grid` and `CollectFree`.

### Batch inversion of many matrices

`invertMany` inverts a batch of independent square matrices in a single Spark
job (one shuffle + one `mapPartitions`), instead of one driver action per
matrix. Every matrix must be square and share the same block sizing; their
dimensions may differ. Results are returned in input order. Leaves are inverted
on a single executor task, so matrices larger than `MaxDriverFactoredSize`
(8192 rows) are rejected; the results are lazy filters over one persisted
batch RDD, which Spark's ContextCleaner unpersists once all result
references are dropped.

```scala
import sparkinverse.syntax.block._

val inverses: Seq[BlockMatrix] = invertMany(matrices) // one job for the whole batch
```

This is a standalone batch API, not part of the recursive `inverse`: the
Schur-complement recursion's leaves are sequentially dependent (each leaf's
input is the Schur complement of the previous leaf's output), so there is no
set of independent leaves to batch inside one `inverse()` call. `invertMany`
serves the genuinely independent case — many separate matrices at once.

## Benchmarks

All on `local[*]`, `limit = 32`, `useCheckpoints = false`,
`minBlockSizeForPersistence` high (no persistence). Time = `inverse()` +
materializing the result. Job count = Spark jobs started during `inverse()`.

### Spark jobs during `inverse()` (32×32, limit=2)

| leaves \ multiply | MLlib (collects) | CollectFree |
|---|---|---|
| driver leaves | 196 | 16 |
| executor leaves | 180 | **0** |

The executor-leaf change removes the per-leaf `toLocalMatrix` collects; the
collect-free multiply removes the per-multiply `simulateMultiply` collects.
Together: **0 driver actions during `inverse()`** — the recursion is fully
lazy.

### Wall-clock (executor leaves fixed; seconds + jobs during `inverse()`)

| n | blockSize | MLlib (collects) | CollectFree (2 shuffles) | Grid (SUMMA, 1 shuffle) | Auto (default) |
|---|---|---|---|---|---|
| 256 | 32 | 1.67 s / 84 | 0.58 s / 0 | 0.57 s / 0 | **0.52 s / 0** |
| 1024 | 32 | 6.43 s / 372 | 3.49 s / 0 | 2.98 s / 0 | **2.95 s / 0** |
| 4096 | 64 | 27.1 s / 759 | 22.4 s / 3 | 20.5 s / 3 | **19.4 s / 3** |
| 8192 | 256 | 34.7 s / 379 | 34.5 s / 7 | 36.8 s / 7 | ~42 s / 7 (noisy) |

### Larger matrices, OLD vs NEW (driver leaves + MLlib  vs  executor leaves + collect-free)

| n | blockSize | OLD (s / jobs) | NEW (s / jobs) | speedup |
|---|---|---|---|---|
| 2048 | 32 | 17.73 / 821 | 13.71 / 1 | 1.29× |
| 4096 | 64 | 27.04 / 823 | 22.92 / 3 | 1.18× |
| 8192 | 256 | 35.79 / 411 | 36.90 / 7 | 0.97× |

### Read of the numbers

- **Small/medium n** (overhead/shuffle dominated): `Grid`/`Auto` are fastest —
  ~2.9× at 256, ~2.2× at 1024, ~1.4× at 4096 vs MLlib. This is exactly the
  "many small tasks" regime the work targeted.
- **Large, compute-heavy n** (8192, big blocks): raw block-multiply arithmetic
  dominates, so all strategies land within `local[*]` noise (~34–42 s, ~even).
  `Grid`'s replication doesn't help there; `Auto` falls back toward
  `CollectFree` for large per-partition working sets.
- Correctness held throughout (`max|A·A⁻¹ − I|` from ~3e-15 up to ~2.7e-14).

These are `local[*]` numbers (tiny data, so time is mostly job-/stage-launch
overhead). On a real cluster, per-job overhead is far higher (network, scheduler,
task serialization), so the small/medium speedups grow and the large-n
crossover moves further out.

## Why "partition once, no shuffle" is not possible

A single static partitioning that makes **every** matmul in the recursion
shuffle-free is not achievable, for two reasons:

1. **Matrix-multiply communication lower bound.** C = A·B on a distributed
   layout forces a choice between two non-zero communications:
   - **2D / SUMMA**: replicate one operand across partitions (one shuffle), no
     final reduce — this is `Grid`.
   - **3D**: split the inner dimension too (no replication), but reduce partial
     products across the mid axis (one shuffle).

   Shuffle-free multiply requires one operand to be **fully replicated**
   (≈ n² memory per executor) — infeasible for large n. The 2D lower bound is
   Ω(n²/√p) words; zero communication is impossible with bounded memory.
   `Grid`/SUMMA is already at the 2D optimum (one shuffle/multiply).

2. **Role conflicts in the recursion.** The same block is reused as both a left
   and a right operand in different multiplies. For example `eInv` is the
   **right** operand in `g·eInv` (co-locate by its **column** band) **and** the
   **left** operand in `eInv·f` (co-locate by its **row** band). One 2D layout
   cannot satisfy both without fully replicating `eInv` to every partition. Also
   off-diagonal blocks (`G`, `F`) live in different sub-grid regions than the
   diagonal blocks (`E`, `eInv`) they must multiply with, so data must move
   between regions.

Pre-partitioning can therefore only **move** a shuffle earlier (pre-replicate +
`persist`) and share it across multiplies that reuse an operand **in the same
role** — it cannot eliminate shuffles, and the recursion reuses operands in
**different** roles, so sharing is limited (mainly at deep levels where shared
operands are small). Going below one shuffle/multiply requires a 3D / 2.5D
algorithm (more memory, more partial-product replication) — a substantially
bigger change that only pays off at large processor counts.

## Running the benchmark

The benchmark is a gated scalatest (`InverseBenchmarkTiming`); it is **canceled**
during normal `sbt test` so it does not slow the suite. Run it explicitly:

```bash
SPARKINVERSE_RUN_BENCH=1 sbt "core/testOnly *InverseBenchmarkTiming"
```

It compares `Mllib`, `CollectFree`, `Grid`, and `Auto` across several matrix
sizes and prints time + job count + a correctness check.

## Test status

- `sbt test`: 75 tests pass, 2 canceled (the gated benchmarks).
- `invertMany` (batch inversion) is covered by unit tests in `TestInverse` (correctness, ordering, `A·A⁻¹ ≈ I`, empty-input rejection) and the gated `BatchedLeafBenchmark`, which shows the batch starts 1 job vs `k` jobs for collecting each inverse separately.
- New unit tests: `ExecutorInverseHelpersTest` covers the executor-side dense
  inversion helpers (LU throw-on-singular, SVD pseudo-inverse fallback,
  block-structure-preserving slicing incl. partial edge blocks).
- A/B job-count test in `TestInverse` verifies executor leaves start strictly
  fewer Spark jobs than driver leaves.
- `core` and `bench` compile cleanly.

## Commits

| sha | summary |
|---|---|
| `ba3b242` | Invert recursion leaves on executors, not the driver |
| `056027a` | Add collect-free block multiply; recursive inverse is now fully lazy |
| `ab04f77` | Add `useMllibMultiply` A/B flag and a gated wall-clock benchmark |
| `ca8fd92` | Add SUMMA grid multiply + `Auto` strategy; faster at small/medium n |

(`ab04f77`'s `useMllibMultiply` boolean was later replaced by the
`multiplyStrategy` enum in `ca8fd92`.)
