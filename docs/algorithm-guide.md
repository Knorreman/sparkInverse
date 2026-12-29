# Choosing a Matrix Inversion Algorithm in `sparkInverse`

This guide summarizes which inversion method to pick based on your matrix's structure, accuracy requirement, and size, backed by benchmarks from `AlgorithmComparisonBenchmark`.

## Quick Decision Table

| Matrix type & goal | Method | Exact / Approx | Why use it |
|---|---|---|---|
| **General dense, exact** | `inverse()` *(Schur recursion)* | Exact (~`1e-15`) | Default general-purpose solver. Fused `Grid` shuffles + bounded local recursion (`<= 2048` rows) avoid partition explosion and redundant checkpoints. |
| **Symmetric positive-definite (SPD) dense, exact** *(covariance, Gram, $X^TX + \lambda I$)* | `choleskyInverse()` | Exact (~`1e-15`) | Exploits symmetry (4 multiplies per level instead of 6) and native LAPACK `dpotrf`/`dpotri` leaves. **~1.5× faster, ~25% less shuffle** than general Schur. |
| **Large sparse, general** *(preconditioning, spatial stats, robust SEs)* | `spaiInverse()` | Approx (`min \|\|AM - I\|\|_F`) | Column-wise least squares run completely independently in `mapPartitions`. No dense fill-in or sequential critical path. **100–300× less shuffle** than dense exact. |
| **Large sparse SPD** *(graph/PDE Laplacians, sparse precision)* | `fsaiInverse()` | Approx ($G^T G \approx A^{-1}$) | Returns sparse lower-triangular factor $G$, guaranteeing symmetry and positive-definiteness. Fastest and smallest shuffle of all methods on sparse SPD. |
| **Huge dense low-rank + ridge** ($(K + \mu I)^{-1}$ for GP / KRR) | `nystromWoodburyInverse()` | Approx (low-rank) | Computes $(U \Lambda U^T + \mu I)^{-1} = \frac{1}{\mu}I - U D U^T$ from a tall-skinny random sketch. **~130–180× less shuffle** than exact dense; apply directly with `applyTo(rhs)` without materializing $n \times n$. |
| **General dense, well-conditioned, iterative** | `iterativeInverse()` | Iterative (tunable `tolerance`) | Pure parallel GEMM with no sequential leaf solves. Uses `IterativeMultiplyStrategy.Grid25D(2)` by default (**~60% less shuffle** than legacy `CollectFree`). |
| **Many small independent matrices** | `invertMany(seq)` | Exact | Inverts all matrices in **one** Spark shuffle + `mapPartitions` job instead of one job per matrix. |
| **Rectangular / rank-deficient** | `pseudoInverse(Left\|Right)` | Exact / Tikhonov | Computes Moore–Penrose pseudo-inverse with optional `regularizationLambda`. |
| **Tiny matrices fitting on one driver** (`<= 8192`) | `localInverse()` / `luInverse()` / `svdInverse()` | Exact | Direct single-node LAPACK LU/SVD (refuses `n > 8192` to prevent driver OOM). |

> **Rule of thumb:** If you only need $A^{-1} b$ (solving a linear system), prefer an iterative solver (CG/GMRES/LSQR) or a sparse approximate preconditioner (`spaiInverse`/`fsaiInverse`) over materializing a dense $A^{-1}$.

---

## When to Use Each New Method

### 1. `choleskyInverse(CholeskyConfig)` — Exact SPD Inverse
**Use when:** Your matrix is **symmetric positive-definite** (sample covariance, kernel Gram, normal equations $X^T X + \lambda I$).

```scala
import sparkinverse.api.CholeskyConfig
import sparkinverse.syntax.block._

val inv = spdMatrix.choleskyInverse(CholeskyConfig(limit = 2048, useCheckpoints = true))
```

- **How it works:** Exploits $F = G^T$ in Schur complement recursion (`W = E⁻¹Gᵀ`, `S = H - GW`, `V = WS⁻¹`, `TL = E⁻¹ + VWᵀ`), cutting per-level multiplies from 6 to 4, and solves leaves with native LAPACK `dpotrf` + `dpotri`.
- **Avoid when:** The matrix is unsymmetric or indefinite (`dpotrf` throws `IllegalArgumentException`). Use `inverse()` instead.
- **Key knobs:** `limit` (single-executor Cholesky leaf cutoff, default `2048`), `midSplits`, `useCheckpoints`, `targetOutputPartitions`.

### 2. `spaiInverse(SpaiConfig)` — Sparse Approximate Inverse (SPAI)
**Use when:** Your matrix is **large and sparse** and exact dense inversion would fill in and blow up memory/shuffle.

```scala
import sparkinverse.api.SpaiConfig
import sparkinverse.syntax.coordinate._

val mApprox = sparseCoord.spaiInverse(SpaiConfig(maxPatternPerCol = 32, useTwoHopPattern = true))
```

- **How it works:** Grote & Huckle (1997) formulation minimizing $\|AM - I\|_F$, which decouples into $n$ independent column least-squares problems solved via LAPACK `dgels` in parallel across executors.
- **Avoid when:** You need machine-precision `~1e-15` accuracy or the matrix is already dense.
- **Key knobs:** `maxPatternPerCol` (controls accuracy vs fill/compute), `useTwoHopPattern` (captures 2-hop inverse entries for better residual at modest extra shuffle), `regularization`.

### 3. `fsaiInverse(FsaiConfig)` — Factorized Sparse Approximate Inverse (FSAI)
**Use when:** Your matrix is **large, sparse, and SPD**, and you need a preconditioner that preserves symmetry and positive-definiteness.

```scala
import sparkinverse.api.FsaiConfig
import sparkinverse.syntax.coordinate._

val g = sparseSpdCoord.fsaiInverse(FsaiConfig(maxPatternPerRow = 32))
// Approximate inverse is G^T * G; apply G^T * (G * v) to precondition CG.
```

- **How it works:** Solves independent lower-triangular SPD subproblems per row via LAPACK `dposv`, returning the sparse factor $G$ with $G^T G \approx A^{-1}$.
- **Avoid when:** The matrix is unsymmetric or indefinite (use `spaiInverse()` instead).
- **Key knobs:** `maxPatternPerRow`, `regularization`.

### 4. `nystromWoodburyInverse(NystromConfig)` — Randomized Nyström + Woodbury
**Use when:** You want $(K + \mu I)^{-1}$ where $K$ is a **large dense PSD matrix with rapid spectral decay** (Gaussian Processes, Kernel Ridge Regression, RBF/Matérn Gram matrices) and a ridge term $\mu > 0$.

```scala
import sparkinverse.api.NystromConfig
import sparkinverse.syntax.block._

// Pass K (without + μI); ridgeLambda supplies μ.
val nw = gramMatrix.nystromWoodburyInverse(
  NystromConfig(rank = 64, oversampling = 16, powerIterations = 1, ridgeLambda = 0.05)
)

// Preferred: apply in O(n·k·cols) without materializing an n×n matrix.
val x = nw.applyTo(rhs) // rhs.rowsPerBlock must match gramMatrix.rowsPerBlock

// Optional: materialize full (1/μ)I - U D U^T if needed.
val fullApproxInv = nw.toBlockMatrix()
```

- **How it works:** Stabilized randomized Nyström (Tropp et al., 2017) forms a tall-skinny sketch $Y = K\Omega$ ($n \times \ell$), factors the tiny $\ell \times \ell$ core, and represents $(U\Lambda U^T + \mu I)^{-1} = \frac{1}{\mu}I - UDU^T$.
- **Avoid when:** The matrix is full-rank with a flat spectrum or you need exact `~1e-15` inverses.
- **Key knobs:** `rank` (target rank $k$), `oversampling` ($p$), `powerIterations` ($q$, improves accuracy on slower-decaying spectra), `ridgeLambda` ($\mu > 0$).

### 5. `iterativeInverse` with `IterativeMultiplyStrategy.Grid25D`
**Use when:** Your matrix is **well-conditioned** and you want pure parallel GEMM without Schur recursion's sequential `E⁻¹ → S → S⁻¹` critical path.

```scala
import sparkinverse.api.{IterativeInverseConfig, IterativeMultiplyStrategy}
import sparkinverse.syntax.block._

val inv = matrix.iterativeInverse(
  IterativeInverseConfig(
    order = 2,
    maxIter = 30,
    tolerance = 1e-12,
    multiplyStrategy = IterativeMultiplyStrategy.Grid25D(replication = 2) // default
  )
)
```

- **Strategies:**
  - `Grid25D(c)` *(default, `c = 2`)*: 3D `pr × pc × c` grid splitting the inner dimension across `c` layers, then merging onto a 2D `GridPartitioner2` for shuffle-free fused `2I - AX`.
  - `Grid`: 2D SUMMA grid (`c = 1`), single shuffle per multiply.
  - `CollectFree`: legacy two-shuffle path (kept for comparison / tight memory).
- **Avoid when:** The matrix is poorly conditioned ($\kappa \gg 100$) — Newton–Schulz iterations grow quickly and direct `inverse()` or `choleskyInverse()` will be much faster.

---

## Why Strassen / SPIN Was Dropped

We benchmarked a distributed Strassen-based recursive inverse (`SPIN`, Misra et al. ICDCN 2018) on Spark before deciding what to keep. At `n = 2048` (`block = 64, limit = 512`), Strassen was **3.7–6.0× slower**, generated **2.1–6.2× more shuffle**, and launched **7.4–22.6× more tasks** than `Schur-Grid` due to extra block additions/subtractions and intermediate RDD stages. It was intentionally excluded from the library.

---

## Benchmark Snapshot (`local[8]`, `OPENBLAS_NUM_THREADS=1`, 16 partitions)

*Measured via `bench/runMain sparkinverse.benchmark.AlgorithmComparisonBenchmark` on a shared host (load ~6.9–16.3). Compare task counts and shuffle bytes as the deterministic metrics alongside wall-clock time.*

| Regime | Size | Algorithm | Time | Tasks | Shuffle W | Error |
|---|---:|---|---:|---:|---:|---:|
| General dense | 2,048 | `Schur-Grid (ckpt=F)` | 3.01 s | 520 | 542 MiB | `3.33e-16` |
| General dense | 2,048 | `NewtonSchulz-2D-CF` *(legacy)* | 48.90 s | 2,280 | 20,199 MiB | `4.44e-16` |
| General dense | 2,048 | `NewtonSchulz-2D-Grid` | 25.02 s | 1,768 | 9,143 MiB | `2.22e-16` |
| General dense | 2,048 | `NewtonSchulz-2.5D (c=2)` | 12.30 s | 1,373 | 8,091 MiB | `4.44e-16` |
| SPD dense | 4,096 | `Cholesky (ckpt=T)` | 2.86 s | 502 | 1,632 MiB | `1.55e-15` |
| SPD dense | 4,096 | `Schur-Grid (ckpt=T)` | 4.33 s | 568 | 2,160 MiB | `1.33e-15` |
| SPD dense | 4,096 | `NewtonSchulz-2.5D (c=2)` | 123.46 s | 1,445 | 34,116 MiB | `4.44e-16` |
| Low-rank + ridge | 2,048 | `Nystrom-Factor+Apply` | 1.91 s | 235 | 3.06 MiB | `3.35e-3` |
| Low-rank + ridge | 2,048 | `Cholesky (ckpt=F)` | 0.88 s | 454 | 407 MiB | `6.16e-13` |
| Sparse SPD | 2,048 | `FSAI (pat=16)` | 0.21 s | 240 | 0.69 MiB | `0.059` |
| Sparse SPD | 2,048 | `SPAI (pat=16, 2hop)` | 0.43 s | 160 | 1.62 MiB | `0.047` |
| Sparse SPD | 2,048 | `Cholesky (ckpt=F)` | 0.61 s | 454 | 140.9 MiB | `4.44e-16` |
| Sparse SPD | 8,192 | `FSAI (pat=16)` | 0.17 s | 80 | 1.43 MiB | `n/a` |
| Sparse SPD | 8,192 | `SPAI (pat=16, 2hop)` | 0.61 s | 160 | 6.07 MiB | `0.048` |
