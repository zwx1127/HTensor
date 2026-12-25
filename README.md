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

Measured with `cabal run HTensor-bench` in default `balanced` math mode on:
- **CPU**: Intel Core i5-12490F (6C / 12T) · GCC 16.2.0 (OpenBLAS + OpenMP)
- **GPU**: NVIDIA GeForce RTX 5080 (Driver 610.88) · CUDA 12.8 (`nvcc` + cuBLAS)
- **Runtime**: GHC 9.6.7 · Windows x86_64

#### CPU Backend (C99 + OpenMP/SIMD + OpenBLAS)

| Workload | `run` (fresh output) | `runInto` (`MTensor`, zero-alloc) | Peak Throughput (`runInto`) |
| --- | ---: | ---: | ---: |
| GEMM + Transpose (`128×128`, `Float`) | 0.0925 ms | 0.0806 ms | **52.0 GFLOPS** |
| GEMM + Transpose (`512×512`, `Float`) | 0.7255 ms | 0.5301 ms | **506.4 GFLOPS** |
| GEMM + Transpose (`1024×1024`, `Float`) | 5.0007 ms | 4.6713 ms | **459.7 GFLOPS** |
| Fused 5-op Elementwise (`1024×1024`, `Double`, 32 MB) | 2.2109 ms | 1.4009 ms | **24.0 GB/s** |
| Neural Forward + Error Grad (`128×64 → 64`, `Float`) | 0.1020 ms | 0.0943 ms | — |

#### CUDA Backend (NVCC + cuBLAS + Fused Kernels)

| Workload | `runInto` (H2D + GPU + D2H) | `runDeviceInto` (GPU-resident) | Peak Throughput (GPU-resident) |
| --- | ---: | ---: | ---: |
| GEMM + Transpose (`512×512`, `Float`) | 0.4301 ms (624.2 GFLOPS) | 0.0370 ms | **7,255.7 GFLOPS** |
| GEMM + Transpose (`1024×1024`, `Float`) | 1.4312 ms (1,500.5 GFLOPS) | 0.0777 ms | **27,640.8 GFLOPS (27.6 TFLOPS)** |
| Fused 5-op Elementwise (`1024×1024`, `Double`, 32 MB) | 4.5110 ms (7.4 GB/s) | 0.0730 ms | **459.6 GB/s** |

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
