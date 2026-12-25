# HTensor

[![Haskell](https://img.shields.io/badge/language-Haskell-5e5086?logo=haskell&logoColor=white)](https://www.haskell.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-CPU%20(OpenBLAS)%20%7C%20CUDA%20(cuBLAS)-brightgreen)](#architecture--compiler-pipeline)

**A type-safe, multi-dimensional tensor compiler and reverse-mode automatic differentiation library for Haskell**, with polymorphic JIT compilation to **CPU** (C99 / OpenMP / SIMD / OpenBLAS) and **NVIDIA CUDA** (NVCC / cuBLAS).

[Quick Start](#quick-start) · [Highlights](#highlights) · [Examples](#examples) · [Architecture](#architecture--compiler-pipeline) · [Prerequisites](#system-prerequisites) · [Configuration](#runtime-configuration--floating-point-semantics) · [Benchmarks](#build-test--benchmark)

---

## Highlights

- **Compile-Time Shape Safety** — N-D shapes (`DataKinds`, `GHC.TypeLits`) statically reject dimension mismatches, invalid `reshape` element counts, out-of-bounds `rowAt`/`columnAt`/`sliceAxis`/`slice2D`, non-empty reductions (`maxAll`/`minAll`), and illegal `permute` permutations.
- **Reverse-Mode AD & Multi-Output Plans** — `valAndGrad`, `valAndGrad2`..`valAndGrad4`, `grad`, and `vjp` differentiate directly over the SSA graph and compile forward pass, loss, backward gradients, and parameter updates into a **single fused native plan**.
- **CuTe-Style Layout Algebra & Orthogonal 5-Op IR** — Zero-copy views (`transpose`, `permute`, `sliceAxis`, `slice2D`, `broadcastRow`/`Col`/`Scalar`, `expandAxis`, `diagonal`) compose algebraically and lower directly into BLAS/cuBLAS `offset`/`lda`/strided-batched descriptors or fused elementwise kernels.
- **`MathFlags`-Guarded E-Graph Optimizer** — Pure functional equality saturation + backend-parameterized `CostModel` extraction, multi-op map-reduce fusion, GEMM epilogue absorption, CSE/DCE, and static scratch-slot liveness reuse.
- **Unified Multi-Backend JIT (`CPU` & `CUDA`)** — Write symbolic tensor graphs once and compile/execute polymorphically (`compile` / `compileOn @CUDA`, `run` / `runInto` / `clonePlan`), with optional zero-copy GPU-resident execution (`Tensor D` / `MDTensor`) and zero build-time CUDA link dependency.
- **Explicit Floating-Point Semantics** — Orthogonal IEEE-754 `MathFlags` presets (`strict`, `balanced`, `fast`) are enforced consistently across IR rewrites, E-graph rules, C99/CUDA codegen, and cuBLAS math modes.

---

## Quick Start

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

import Control.Monad (when)
import Data.Tensor.Linear
import Data.Tensor.Source
import Data.Tensor.Source.Storable

sigmoid :: Floating a => a -> a
sigmoid x = 1 / (1 + exp (-x))

main :: IO ()
main = do
  let x = repeatTensor 0.5 :: Matrix S 17 8 Float
      w = repeatTensor 0.2 :: Matrix S 12 8 Float
      b = repeatTensor 0.1 :: Vector S 12 Float

  -- CPU JIT (default backend: C99 + OpenMP/SIMD + OpenBLAS)
  plan <- compile $ \xE wE bE ->
    mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
  out <- run plan x w b
  print out

  -- CUDA JIT (same symbolic graph, same `run` / `runInto` / `clonePlan` API)
  hasGpu <- cudaAvailable
  when hasGpu $ do
    gpuPlan <- compileOn @CUDA $ \xE wE bE ->
      mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
    gpuOut <- run gpuPlan x w b
    print gpuOut
```

> **Storage convention:** Tensors use **column-major** (Fortran / BLAS native) memory layout. Use `fromList` (or `fromListWith ColMajor`) for column-major flat lists, `fromListWith RowMajor` for N-D row-major flat lists, and `fromLists` for nested 2D row lists.

---

## Examples

### 1. Single-Plan Fused Training Step (Reverse-Mode AD + Multi-Output)

`valAndGrad2` differentiates the loss in reverse mode while sharing all forward subexpressions. Compiling the resulting tuple fuses the forward pass, loss, backward pass, and SGD update into **one** native `Plan`:

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

import Data.Tensor.Linear
import Data.Tensor.Source
import Data.Tensor.Source.Storable

main :: IO ()
main = do
  let lr = 0.05 :: Double
      x  = repeatTensor 0.5 :: Matrix S 8 6 Double
      w0 = repeatTensor 0.2 :: Matrix S 4 6 Double
      b0 = repeatTensor 0.1 :: Vector S 4 Double
      y  = repeatTensor 1.0 :: Matrix S 8 4 Double

  stepPlan <- compile $
    \(xE :: Matrix E 8 6 Double)
     (wE :: Matrix E 4 6 Double)
     (bE :: Vector E 4 Double)
     (yE :: Matrix E 8 4 Double) ->
      let loss w' b' =
            letTensor ((xE |*| transpose w') |+| broadcastRow b' |-| yE) $ \err ->
              0.5 .*| sumAll (err |⊙| err)
          (lossVal, (dw, db)) = valAndGrad2 loss wE bE
       in (lossVal, wE |-| (lr .*| dw), bE |-| (lr .*| db))

  (lossVal, w1, b1) <- run stepPlan x w0 b0 y
  print (lossVal, w1, b1)
```

### 2. Zero-Copy Views, `slice2D` into GEMM & Batched MatMul

Layout algebra composes slicing, transposing, and axis permutations directly into BLAS/cuBLAS descriptors with **zero intermediate copies**:

```haskell
-- Compile-time bounds-checked 2D submatrix GEMM (lowers directly to BLAS offset + lda)
planSubGemm <- compile $
  \(a :: Matrix E 28 24 Double) (b :: Matrix E 26 22 Double) ->
    slice2D @3 @18 @2 @16 a |*| slice2D @4 @16 @5 @14 b

-- Strided-batched MatMul with compile-time checked 3D axis permutation
planBmm <- compile $
  \(a :: BatchedMatrix E 16 12 4 Double) (b :: BatchedMatrix E 14 12 4 Double) ->
    batchedMatmul a (permute @'[1, 0, 2] b)
```

### 3. Zero-Copy GPU-Resident Execution (`Tensor D` / `MDTensor`)

Keep tensors resident in VRAM across iterations to avoid host-device round-trips. `Tensor D` implements `TensorRepr` (supporting zero-copy `reshape`) while intentionally omitting host `Source` indexing so accidental per-element CPU reads are rejected at compile time:

```haskell
dx   <- toDevice x
dw   <- toDevice w
db   <- toDevice b
dout <- newDeviceTensor :: IO (MDMatrix 17 12 Float)

runDeviceInto gpuPlan dx dw db dout
res <- fromDevice =<< freezeDevice dout
```

### 4. Inspecting Optimization Reports & Generated Kernels

Import `Data.Tensor.Compiler` to inspect IR rewrites, E-graph steps, buffer slot reuse, and generated C99/CUDA source:

```haskell
import Data.Tensor.Compiler

-- Print raw vs. optimized IR, rewrite counts, and static scratch memory plan
putStrLn (prettyOptReport expr)

-- Emit generated backend source without compiling
putStrLn (emitC expr)
putStrLn (emitCUDA expr)
```

---

## Architecture & Compiler Pipeline

```mermaid
flowchart LR
  A["Typed Haskell eDSL<br/>Tensor E sh e"] --> B["Reverse-Mode AD<br/>vjp / valAndGrad"]
  B --> C["5-Op SSA IR +<br/>CuTe-Style Layout Algebra"]
  C --> D["3-Phase Optimizer<br/>Fixpoint Fusion · MathFlags E-Graph · CostModel"]
  D --> E["Static Memory Planner<br/>Liveness & Scratch Reuse"]
  E --> F["CPU Backend<br/>C99 + OpenMP/SIMD + OpenBLAS"]
  E --> G["CUDA Backend<br/>NVCC + cuBLAS + Fused Kernels"]
```

### Key Design Pillars

1. **Unified Representation (`Tensor r sh e`)**:
   - Manifest host storage (`S` Storable, `U` Unbox, `V` Boxed), GPU-resident storage (`D` / `MDTensor`), and symbolic delayed graphs (`E`) share one `TensorRepr` family (`Matrix`, `BatchedMatrix`, `Vector`, `RVector`, `CVector`, `Scalar`).
2. **CuTe-Style Layout Algebra & Orthogonal 5-Op IR**:
   - Every view operation is represented as a first-class hierarchical affine `IndexLayout` (`offset + Σ coord_k * stride_k`) normalized by algebraic coalescing.
   - All symbolic programs lower to 5 orthogonal IR ops: `OpInput`, `OpConst`, `OpView`, `OpMapReduce` (fused elementwise + reductions), and `OpContract` (GEMM / strided-batched GEMM with `alpha`/`beta`/`C` epilogue).
3. **3-Phase Optimizer & Backend Cost Models**:
   - **Phase 1**: View composition, algebraic simplification, map-reduce fusion, and BLAS view/degenerate lowering.
   - **Phase 2**: `MathFlags`-guarded pure functional E-Graph equality saturation with backend-specific `CostModel` (`cpuCostModel` / `cudaCostModel`) extraction.
   - **Phase 3**: Final fixpoint (including `OpContract` epilogue absorption), hash-consing CSE/DCE, and static buffer liveness analysis for scratch slot reuse.
4. **JIT Backends & Caching**:
   - **CPU (`CPU`)**: C99 + OpenMP/SIMD + OpenBLAS JIT compiler with 128-bit architecture-fingerprinted atomic XDG `.so`/`.dll` caching, thread-safe `Plan CPU`, input/output aliasing protection, and zero-allocation `MTensor` (`newTensor` / `runInto` / `freeze`).
   - **CUDA (`CUDA`)**: On-demand NVCC JIT + cached `-cudart shared` helper runtime (no build-time CUDA dependency), fused `__global__` kernels, 32×33 tiled transpose, 16×16 shared-memory tiled `Int64` GEMM, `cublas{S,D}gemm` / strided-batched GEMM (`CUBLAS_OP_T`, `CUBLAS_PEDANTIC_MATH` in `strictConfig`), strict sequential vs. deterministic multi-block pairwise reductions, and async stream execution (`runDeviceIntoAsync` / `syncPlan`).

### Module Overview

| Module | Responsibility |
| --- | --- |
| `Data.Tensor.Shape` | Type-level shapes (`Z`, `><`, `:.`), `Size`, `Rank`, `PermuteShape`, `ValidPerm`, axis proofs |
| `Data.Tensor.Source` (`Storable`, `Unbox`, `Vector`) | `TensorRepr`, `Source`, `Fillable`, `ColMajor`/`RowMajor` builders, `MTensor` |
| `Data.Tensor.Symbolic` | Symbolic eDSL (`Tensor E sh e`), `Exp`, views, reductions, linear algebra operators |
| `Data.Tensor.AD` | Reverse-mode AD (`diffExp`, `vjp`, `grad`/`valAndGrad`, `grad2..4`/`valAndGrad2..4`) |
| `Data.Tensor.Linear` / `Data.Tensor.Eval` | High-level user re-exports for linear algebra, AD, and multi-backend execution |
| `Data.Tensor.Compiler.Layout` | Hierarchical affine `IndexLayout`, coalescing, composition, BLAS descriptor matching |
| `Data.Tensor.Compiler.IR` | Orthogonal 5-op SSA IR, `MathFlags`, `CompileConfig`, scalar ANF/SSA lowering |
| `Data.Tensor.Compiler.EGraph` | `MathFlags`-guarded equality saturation and `CostModel` (`cpuCostModel`, `cudaCostModel`) |
| `Data.Tensor.Compiler.Optimize` | 3-phase optimization pipeline, fusion, epilogue absorption, static `MemoryPlan` |
| `Data.Tensor.Compiler.Backend` (`CPU`, `CUDA`) | Polymorphic `Backend` class, `Plan b ins out e`, CPU C99/OpenBLAS and CUDA/cuBLAS JITs |
| `Data.Tensor.Compiler.Pretty` | Human-readable IR, layout, memory plan, and `prettyOptReport` diagnostics |

---

## System Prerequisites

### CPU JIT (Required)

The CPU backend compiles generated C99 kernels at runtime and links OpenBLAS + OpenMP:

- **C compiler**: `gcc` by default (override via `HTENSOR_CC` or `CC`)
- **OpenBLAS**: headers & shared library
- **OpenMP runtime**: `libgomp` / `libomp`

```bash
# Debian / Ubuntu
sudo apt install gcc libopenblas-dev

# macOS (Homebrew)
brew install gcc openblas
```

### CUDA JIT (Optional)

The CUDA backend compiles `.cu` kernels on demand via `nvcc` and links the shared CUDA runtime + cuBLAS. **CPU-only builds do not require CUDA to be installed.**

- NVIDIA CUDA Toolkit (`nvcc`, shared `cudart`, `cublas`)
- Compatible NVIDIA GPU driver (query at runtime via `cudaAvailable` / `cudaDeviceCount`)
- **Windows**: Run from a Visual Studio Developer prompt (or pass `-ccbin <path>` via `HTENSOR_NVCC_FLAGS`) so `nvcc` can locate `cl.exe`.

### Adding HTensor to a Cabal Project

Add HTensor to your `cabal.project`:

```cabal
source-repository-package
  type: git
  location: https://github.com/zwx1127/HTensor.git
  tag: master
```

Then add `HTensor` to `build-depends` in your `.cabal` file.

---

## Runtime Configuration & Floating-Point Semantics

### `MathFlags` Presets

Configure programmatically via `compileWith` / `compileOnWith` (`strictConfig`, `balancedConfig`, `fastConfig`, or custom `withMath`) or at runtime via `HTENSOR_MATH_MODE`:

| Mode | NaN / Inf / `-0.0` | FMA Contraction | Reductions | Compiler / cuBLAS Flags |
| --- | --- | --- | --- | --- |
| `strict` | Preserved (IEEE-754) | Disabled | Sequential | `-ffp-contract=off` / `--fmad=false`, `CUBLAS_PEDANTIC_MATH` |
| `balanced` *(default)* | Preserved | Enabled | Deterministic parallel pairwise | Default IEEE-preserving + FMA |
| `fast` | Assumed finite / unsigned zero | Enabled | Parallel + fast-math rewrites | `-ffast-math` / `--use_fast_math` |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `HTENSOR_MATH_MODE` | `balanced` | Floating-point preset: `strict` \| `balanced` \| `fast` |
| `HTENSOR_FAST_MATH` | *(unset)* | Set to `1` as shorthand for `HTENSOR_MATH_MODE=fast` |
| `HTENSOR_CC` / `CC` | `gcc` | C compiler executable for CPU JIT |
| `HTENSOR_CFLAGS` | *(auto)* | Custom CPU compiler flags (overrides generated `MathFlags` GCC flags) |
| `HTENSOR_LDFLAGS` | `-lopenblas -lm` | Custom CPU linker flags |
| `HTENSOR_NVCC` | `nvcc` | CUDA compiler executable for CUDA JIT |
| `HTENSOR_CUDA_ARCH` | *(auto-detected)* | Target CUDA architecture (e.g., `sm_89`, `sm_120`, `native`) |
| `HTENSOR_NVCC_FLAGS` | *(auto)* | Custom `nvcc` flags (overrides generated `MathFlags` NVCC flags) |
| `HTENSOR_CUDA_LDFLAGS` | `-lcudart -lcublas` *(POSIX)* / `-lcublas` *(Windows)* | Custom CUDA linker flags |
| `HTENSOR_CACHE_DIR` | `$XDG_CACHE_HOME/htensor-jit` | Override JIT shared-library cache directory |

> **Concurrency tip:** When executing many `clonePlan` instances concurrently across Haskell threads (`+RTS -N`), set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid thread oversubscription.

---

## Build, Test & Benchmark

```bash
# Build library, tests, and benchmark suite
cabal build all --enable-tests

# Run the Hspec test suite (CPU tests always run; CUDA tests run automatically when a GPU is present)
cabal test

# Run CPU & CUDA benchmarks
cabal run HTensor-bench
```

### Benchmark Results

Measured via `cabal run HTensor-bench` in default `balanced` math mode on:
- **CPU**: Intel Core i5-12490F (6C / 12T) · GCC 16.2.0 (OpenBLAS + OpenMP)
- **GPU**: NVIDIA GeForce RTX 5080 (Driver 610.88) · CUDA 12.8 (`nvcc` + cuBLAS)
- **Runtime**: GHC 9.6.7 · Windows x86_64

> **Methodology & Transparency:**
> - **Timing**: Monotonic nanosecond clock (`GHC.Clock.getMonotonicTimeNSec`), adaptive warmup (≥ 150 ms), 9 independent timed batches (~40 ms each), reporting **median** and **IQR** (`Q3 − Q1`).
> - **CUDA Sync**: `runDeviceInto` calls `cudaStreamSynchronize` on every iteration (measuring per-step latency); `runDeviceIntoAsync + syncPlan` batches launches on the plan stream with `syncPlan` strictly inside the timed window (measuring steady-state GPU throughput).
> - **Correctness**: Fused vs. unfused and E-Graph vs. strict outputs are numerically verified before timing (`maxDiff < 1e-12` for fusion; identical `loss = 4.0910` across CPU & CUDA MLP AD steps).
> - **Attribution**: GEMM contractions lower directly to OpenBLAS (CPU) / cuBLAS (CUDA); HTensor's contribution is compile-time shape safety, zero-copy layout views, kernel fusion, E-Graph rewrites, single-plan AD, and low-overhead FFI dispatch.
> - **Compile vs. Execution Latency**: Tables below measure steady-state execution of pre-compiled `Plan`s. For the 2-layer MLP AD plan (`45 -> 20..22` nodes), cold JIT compilation takes **~321 ms** (CPU GCC) / **~1.83 s** (CUDA NVCC), warm XDG disk cache loading takes **~2.4 ms**, and in-process cache hits take **~1.2 ms**.

#### 1. Compiler Optimizations (Kernel Fusion & E-Graph Rewrites)

| Optimization Benchmark | Backend | Baseline | HTensor Optimized | Speedup |
| --- | --- | ---: | ---: | ---: |
| **Kernel Fusion**: 5-op chain (`1024×1024` `Double`, 32 MB logical I/O) | CPU | 4.1034 ms (8.2 GB/s, 5 plans) | **1.4031 ms** (IQR 0.05 ms · **23.9 GB/s**, 0 scratch) | **2.92×** |
| **Kernel Fusion**: 5-op chain (`4096×2048` `Double`, 256 MB > 64 MB L2) | CUDA | 1.2846 ms (209.0 GB/s, 5 plans) | **0.5278 ms** sync / **0.5181 ms** async (**518.2 GB/s**) | **2.43× / 2.48×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`1024×1024×16` `Float`) | CPU | 4.3254 ms (`strict`, 2.18 GFLOPs) | **0.3930 ms** (`balanced`, 0.07 GFLOPs) | **11.01×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`2048×2048×16` `Float`) | CUDA | 0.4995 ms sync / 0.4812 ms async | **0.0547 ms** sync / **0.0450 ms** async | **9.14× / 10.68×** |

#### 2. End-to-End Single-Plan Reverse-Mode AD (`valAndGrad4`: Forward + Loss + Backward + SGD)

| 2-Layer MLP (`tanh` + MSE + SGD) | Backend | Graph Optimization | Median Step Latency (IQR) | Throughput |
| --- | --- | --- | ---: | ---: |
| `128×64 → 128 → 32` (`Float`) | CPU (`runInto`) | `45 → 22` nodes, `11 → 6` scratch | 0.5872 ms (0.0089 ms) | **218k samples/s** |
| `128×64 → 128 → 32` (`Float`) | CUDA (GPU sync / async) | `45 → 20` nodes, `9 → 6` scratch | 0.1678 ms / **0.1606 ms** (0.0130 ms) | **797k samples/s** |
| `512×256 → 512 → 64` (`Float`) | CUDA (GPU sync / async) | `45 → 20` nodes, `9 → 6` scratch | 0.1484 ms / **0.1481 ms** (0.0044 ms) | **3.46M samples/s** |

#### 3. Zero-Copy Layout Algebra & BLAS / cuBLAS Throughput (`Float`)

| Workload | Backend & Mode | Median Latency (IQR) | Throughput |
| --- | --- | ---: | ---: |
| GEMM + Transpose (`512×512`) | CPU `run` / `runInto` | 0.8246 ms / **0.5363 ms** (0.052 ms) | 325.5 / **500.6 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CPU `run` / `runInto` | 5.9320 ms / **3.7713 ms** (0.693 ms) | 362.0 / **569.4 GFLOPS** |
| `slice2D` GEMM (`512×512` in `640×640`, 0 scratch) | CPU `runInto` | 0.7435 ms (0.214 ms) | **361.0 GFLOPS** |
| `batchedMatmul` + `permute` (`128×128×16`) | CPU `runInto` | 0.2047 ms (0.008 ms) | **327.8 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CUDA `H2D+GPU+D2H` / `GPU sync` / `pipelined` | 1.6940 ms / 0.0792 ms / **0.0687 ms** | 1.27 / 27.1 / **31.3 TFLOPS** |
| GEMM + Transpose (`2048×2048`) | CUDA `GPU sync` / `pipelined` | 0.4525 ms / **0.4491 ms** (0.005 ms) | 38.0 / **38.3 TFLOPS** |
| GEMM + Transpose (`4096×4096`) | CUDA `GPU sync` / `pipelined` | 3.5314 ms / **3.5350 ms** (0.042 ms) | **38.9 TFLOPS** |
| `batchedMatmul` + `permute` (`256×256×16`) | CUDA `GPU sync` / `pipelined` | 0.0411 ms / **0.0310 ms** (0.0003 ms) | 13.1 / **17.3 TFLOPS** |

<details>
<summary>Sample <code>prettyOptReport</code> output (Neural Forward + Error Grad: 12 nodes → 6 nodes, 1 scratch slot)</summary>

```text
=== Optimization Stats (balanced) ===
  nodes: 12 -> 6
  algebraic rewrites:     0
  e-graph rewrites:       0
  transpose->GEMM fused:  1
  elementwise fusions:    6
  scratch buffer slots:   1 -> 1

=== Optimized SSA Graph ===
Graph (dtype=F32, inputs=4, consts=0, output=%5):
  %0 : [128,64] = input[0]
  %1 : [64,64] = input[1]
  %2 : [128,64] = contract(%0 * %1@(64:64, 64:1) [128x64x64])
  %3 : [64] = input[2]
  %4 : [128,64] = input[3]
  %5 : [128,64] = fused_ew([%4, %2, %3@(128:0, 64:1)], let t0 = (1.0f / (1.0f + exp((-(a1 + a2))))) in ((t0 - a0) * (t0 * (1.0f - t0))))

MemoryPlan (scratch_slots=1, slot_sizes=[8192], copy_out=False):
  %0 -> LocInput 0
  %1 -> LocInput 1
  %2 -> LocScratch 0
  %3 -> LocInput 2
  %4 -> LocInput 3
  %5 -> LocOutput 0
```

Notice how `transpose` folds directly into the BLAS `contract` view (`%1@(64:64, 64:1)`), `broadcastRow` folds directly into the fused elementwise kernel (`%3@(128:0, 64:1)`), and local ANF CSE shares `t0 = sigmoid(z)` across both `(sigmoid(z) - y)` and `sigmoid'(z)` so `exp()` is computed only once.

</details>

---

## Contributing

Contributions, bug reports, and feature discussions are welcome! Please open an [issue](https://github.com/zwx1127/HTensor/issues) or submit a pull request, and make sure `cabal test` passes before opening a PR.

## License

HTensor is licensed under the [Apache License 2.0](LICENSE).
