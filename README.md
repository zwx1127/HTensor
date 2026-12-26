# HTensor

[![Haskell](https://img.shields.io/badge/language-Haskell-5e5086?logo=haskell&logoColor=white)](https://www.haskell.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-CPU%20(OpenBLAS)%20%7C%20CUDA%20(cuBLAS)-brightgreen)](#architecture--compiler-pipeline)

**A type-safe, multi-dimensional tensor compiler and reverse-mode automatic differentiation library for Haskell**, with polymorphic JIT compilation to **CPU** (C99 / OpenMP / SIMD / OpenBLAS) and **NVIDIA CUDA** (NVCC / cuBLAS / CUDA Graphs).

[Quick Start](#quick-start) · [Highlights](#highlights) · [Examples](#examples) · [Architecture](#architecture--compiler-pipeline) · [Prerequisites](#system-prerequisites) · [Configuration](#runtime-configuration--floating-point-semantics) · [Benchmarks](#build-test--benchmark)

---

## Highlights

- **Kind-Safe `[Nat]` Shapes & `#axis` Labels** — Type-level dimension lists (`sh :: [Nat]`, e.g. `Tensor r '[seqQ, dK, heads, batch] Float`) and `OverloadedLabels` named axes (`#seqK` via `Axis`) statically reject dimension mismatches, invalid `reshape` element counts, out-of-bounds `rowAt`/`columnAt`/`sliceAxis`/`slice2D`, non-empty reductions, illegal `permute` permutations, and `padAxis`/`concatAxis`/`conv2d` shape errors.
- **Natural Tensor Math & Applicative Pointwise Fusion** — Fixed-shape `Tensor E sh e` implements `Num`, `Fractional`, and `Floating` (`2.5 * (a - b) * c + 1`, `sigmoid`, `tanh`, `sqrt`), backed by an N-ary `EPointwise` AST and `Applicative` `Pointwise` (`pw`, `runPointwise`) that lowers arbitrary-arity scalar kernels directly into a single fused IR node.
- **Unified Reverse-Mode AD & 5-State HKD PyTrees** — `valAndGrad`, `grad`, and `vjp` are polymorphic over any `DiffTree` (single tensors, 2..6 tuples, right-associative `:&` chains, and `Generic` HKD records across all 5 states `E`, `S`, `Mut S`, `D`, `Mut D`), differentiating through views, scatters, contractions, tie-splitting `max`/`min`, and 2nd-order AD into **one fused native plan**.
- **Backend-Native Storage (`NativeRepr`) & Unified `Mut r` Lifecycle** — `NativeRepr CPU = S` and `NativeRepr CUDA = D`: `run` / `runInto` / `runIntoAsync` execute directly on each backend's native memory (zero implicit PCIe copy on `CUDA`), `runHost` / `runHostInto` make cross-bus transfers explicit, and `Tensor (Mut r)` + `withMut` / `create` / `iterateMut` (double-buffered ping-pong) unify host and GPU buffer lifecycles.
- **CuTe-Style Layout Algebra & Orthogonal 6-Op IR** — Zero-copy gather views (`transpose`, `permute`, `sliceAxis`, `slice2D`, `broadcastRow`/`Col`/`Scalar`, `expandAxis`, `diagonal`) and disjoint affine scatters (`padAxis`, `pad2D`, `concatAxis`, `fromDiagonal`, `im2col`) form a closed algebraic duality (`OpView` ↔ `OpScatter`) alongside `OpMapReduce` and rank-polymorphic `OpContract` (`|*|` / `matmul` across 2D, 3D, and N-D batches).
- **`MathFlags`-Guarded DAG-Aware E-Graph & In-Place Memory Planner** — Pure functional equality saturation (`(A*B)*C`, GEMM factoring, scale hoisting, `trace(A*B) -> O(nk)` dot reduction, broadcast-reduce folding) + DAG-aware `CostModel` extraction, multi-op map-reduce fusion, GEMM epilogue absorption, and in-place scratch-slot liveness reuse.

---

## Quick Start

Import the single top-level facade `Data.Tensor` (and optionally `Data.Tensor.NN` for neural building blocks):

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}

import Control.Monad (when)
import Data.Tensor
import Data.Tensor.NN (sigmoid)

main :: IO ()
main = do
  let x = repeatTensor 0.5 :: Matrix S 17 8 Float
      w = repeatTensor 0.2 :: Matrix S 12 8 Float
      b = repeatTensor 0.1 :: Vector S 12 Float

  -- CPU JIT (NativeRepr CPU ~ S: C99 + OpenMP/SIMD + OpenBLAS)
  plan <- compile $ \xE wE bE ->
    sigmoid ((xE |*| transpose wE) + broadcastRow bE)
  out <- run plan x w b
  print out

  -- CUDA JIT (NativeRepr CUDA ~ D: NVCC + cuBLAS + CUDA Graphs)
  hasGpu <- cudaAvailable
  when hasGpu $ do
    gpuPlan <- compileOn @CUDA $ \xE wE bE ->
      sigmoid ((xE |*| transpose wE) + broadcastRow bE)

    -- 1) Explicit cross-bus convenience execution on host Tensor S:
    hostOut <- runHost gpuPlan x w b
    print hostOut

    -- 2) Zero-copy VRAM-resident native execution on Tensor D:
    (dx, dw, db) <- toDevice (x, w, b)
    dOut <- run gpuPlan dx dw db
    print =<< fromDevice dOut
    freeTree (dx, dw, db)
    freeImm dOut
```

> **Storage convention:** Tensors use **column-major** (Fortran / BLAS native) memory layout. Use `fromList` (or `fromListWith ColMajor`) for column-major flat lists, `fromListWith RowMajor` for N-D row-major flat lists, and `fromLists` for nested 2D row lists.

---

## Examples

### 1. Single-Plan Fused Training Step & `iterateMut` Ping-Pong Loop

`valAndGrad` differentiates any `DiffTree` (single tensor, tuple, `:&` chain, or `Generic` HKD record) in reverse mode while sharing all forward subexpressions. Pairing a compiled update `Plan` with `iterateMut` runs an allocation-free double-buffered loop on either `CPU` (`@S`) or `CUDA` (`@D`, automatically capturing and replaying CUDA Graphs):

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor

main :: IO ()
main = do
  let lr = 0.05 :: Double
      x  = repeatTensor 0.5 :: Matrix S 8 6 Double
      w0 = repeatTensor 0.2 :: Matrix S 4 6 Double
      b0 = repeatTensor 0.1 :: Vector S 4 Double
      y  = repeatTensor 1.0 :: Matrix S 8 4 Double

  stepPlan <- compile $
    \(xE :: Matrix E 8 6 Double)
     (yE :: Matrix E 8 4 Double)
     (wE :: Matrix E 4 6 Double, bE :: Vector E 4 Double) ->
      let loss (w', b') =
            let err = (xE |*| transpose w') + broadcastRow b' - yE
             in 0.5 .*| sumAll (err * err)
          (_lossVal, (dw, db)) = valAndGrad loss (wE, bE)
       in (wE - (lr .*| dw), bE - (lr .*| db))

  -- Zero per-step allocations via double-buffered ping-pong state!
  (wFinal, bFinal) <- iterateMut 100 (w0, b0) $ \_ params dstMut ->
    runInto stepPlan x y params dstMut
  print (wFinal, bFinal)
```

### 2. Named Axes (`#axis`), Zero-Copy `slice2D` GEMM & Rank-Polymorphic `|*|`

`OverloadedLabels` resolves `#axis` names at compile time with zero runtime overhead, and `|*|` (`matmul`) contracts over 2D matrices, 3D batched matrices, and N-D multi-head tensors uniformly:

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor
import Data.Tensor.NN (softmaxNamed)

-- Named-axis softmax + 4D multi-head attention contraction via unified `|*|`
attnScores ::
  Tensor E '[16, 8, 4, 2] Float ->
  Tensor E '[32, 8, 4, 2] Float ->
  Tensor E '[32, 8, 4, 2] Float ->
  Tensor E '[16, 8, 4, 2] Float
attnScores q k v =
  let scores = 0.35355338 .*| (q |*| permute @'[1, 0, 2, 3] k)
      probs  = softmaxNamed @'["seqQ", "seqK", "heads", "batch"] #seqK scores
   in probs |*| v

-- Zero-copy 2D submatrix GEMM (lowers directly to BLAS pointer offset + lda)
subGemm :: Matrix E 28 24 Double -> Matrix E 26 22 Double -> Matrix E 18 14 Double
subGemm a b = slice2D @3 @18 @2 @16 a |*| slice2D @4 @16 @5 @14 b
```

### 3. Scoped GPU-Resident Execution (`Tensor D` & `Tensor (Mut D)`)

`withMut` guarantees deterministic VRAM cleanup on exit or exception, and `runInto` / `runIntoAsync` execute directly on `Tensor (Mut D)` buffers:

```haskell
(dx, dw, db) <- toDevice (x, w, b)
res <- withMut $ \dOut -> do
  runInto gpuPlan dx dw db dOut
  fromDevice =<< unsafeFreeze dOut
freeTree (dx, dw, db)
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
  A["Typed Haskell eDSL<br/>Tensor E (sh :: [Nat]) e"] --> B["Unified Reverse-Mode AD<br/>vjp / valAndGrad / grad"]
  B --> C["6-Op SSA IR +<br/>CuTe-Style Layout Algebra"]
  C --> D["3-Phase Optimizer<br/>Fixpoint Fusion · MathFlags E-Graph · CostModel"]
  D --> E["Static Memory Planner<br/>Liveness & Scratch Reuse"]
  E --> F["CPU Backend (NativeRepr = S)<br/>C99 + OpenMP/SIMD + OpenBLAS"]
  E --> G["CUDA Backend (NativeRepr = D)<br/>NVCC + cuBLAS + CUDA Graphs"]
```

### Key Design Pillars

1. **Unified Representation (`Tensor r (sh :: [Nat]) e` & `Mut r`)**:
   - Manifest host storage (`S` Storable, `U` Unbox, `V` Boxed), GPU-resident storage (`D`), mutable buffers (`Mut S`, `Mut D` via `MutableRepr`), and symbolic delayed graphs (`E`) share one `TensorRepr` family (`Matrix`, `BatchedMatrix`, `Vector`, `RVector`, `CVector`, `Scalar`) and 5-state `Generic` HKD `TensorTree`.
2. **CuTe-Style Layout Algebra & Orthogonal 6-Op IR**:
   - Every view operation is represented as a first-class hierarchical affine `IndexLayout` (`offset + Σ coord_k * stride_k`) normalized by algebraic coalescing and bounded `LayoutMorphism` composition.
   - All symbolic programs lower to 6 orthogonal IR ops: `OpInput`, `OpConst`, `OpView` (gather views), `OpScatter` (disjoint affine scatters & slice-adjoints), `OpMapReduce` (fused N-ary elementwise + reductions), and `OpContract` (GEMM / strided-batched GEMM with `alpha`/`beta`/`C` epilogue).
3. **3-Phase Optimizer & Backend Cost Models**:
   - **Phase 1**: View composition, algebraic simplification, map-reduce fusion, and BLAS view/degenerate lowering.
   - **Phase 2**: `MathFlags`-guarded pure functional E-Graph equality saturation with backend-specific `CostModel` (`cpuCostModel` / `cudaCostModel`) extraction.
   - **Phase 3**: Final fixpoint (including `OpContract` epilogue absorption), hash-consing CSE/DCE, and static buffer liveness analysis for scratch slot reuse.
4. **JIT Backends & Caching**:
   - **CPU (`NativeRepr CPU = S`)**: C99 + OpenMP/SIMD + OpenBLAS JIT compiler with 128-bit architecture-fingerprinted atomic XDG `.so`/`.dll` caching, thread-safe `Plan CPU`, input/output aliasing protection, and zero-allocation `Tensor (Mut S)` (`withMut` / `create` / `iterateMut` / `runInto`).
   - **CUDA (`NativeRepr CUDA = D`)**: On-demand NVCC JIT + cached `-cudart shared` helper runtime (no build-time CUDA dependency), fused `float4`/`double2` `__global__` kernels, warp-shuffle reductions, 32×33 tiled transpose, 16×16 shared-memory tiled `Int64` GEMM, `cublas{S,D}gemm` / strided-batched GEMM, atomic C-frame CUDA Graph capture & replay, and async stream execution (`runIntoAsync` / `syncPlan`).

### Module Overview

| Module | Responsibility |
| --- | --- |
| `Data.Tensor` | Primary top-level facade re-exporting shapes, `#axis` labels, `S`/`D`/`Mut`, symbolic eDSL, AD, and JIT execution |
| `Data.Tensor.Shape` | Type-level shapes (`sh :: [Nat]`, `Sh`, `Axis` / `IsLabel`), `Size`, `Rank`, `LookupAxis`, `PermuteShape`, axis proofs |
| `Data.Tensor.Source` (`Storable`, `Unbox`, `Vector`) | `TensorRepr`, `Mut`, `MutableRepr`, `Source`, `Fillable`, `ColMajor`/`RowMajor` builders |
| `Data.Tensor.Symbolic` | Symbolic eDSL (`Tensor E`, `Num`/`Fractional`/`Floating`, `Pointwise`/`pw`/`runPointwise`), views, scatters, named reductions, unified `\|*\|` |
| `Data.Tensor.AD` | Unified `DiffTree`-polymorphic reverse-mode AD (`diffExp`, `DiffTree`, `shareTree`, `letTree`, `vjp`, `valAndGrad`, `grad`) |
| `Data.Tensor.NN` | Numerically stable layers, activations, losses, named normalizations (`softmaxNamed`), 4D `scaledDotProductAttention`, `conv2d`, `adamStep` |
| `Data.Tensor.Eval` | Polymorphic compilation & execution (`Backend`, `NativeRepr`, `ShapeTree`, `withMut`, `create`, `iterateMut`, `run`, `runHost`) |
| `Data.Tensor.Compiler` (`Layout`, `IR`, `EGraph`, `Optimize`, `Pretty`, `Backend`, `CPU`, `CUDA`) | Compiler internals, `IndexLayout` algebra, 6-op SSA IR, E-Graph saturation, C99/CUDA codegen, `prettyOptReport` |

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
- **Windows**: `HTensor` automatically discovers Visual Studio / MSVC (`vswhere.exe` + `vcvars64.bat`) when `cl.exe` is not on `PATH` (or override via `HTENSOR_NVCC_FLAGS`).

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

Configure programmatically via `compileWith` / `compileOnWith` (`strictConfig`, `balancedConfig`, `tf32Config`, `fastConfig`, or custom `setMath` / `setTF32`) or at runtime via `HTENSOR_MATH_MODE`:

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
| `HTENSOR_TF32` | `0` (`1` in `fast`) | Set to `1` to enable cuBLAS TF32 Tensor Cores (`CUBLAS_TF32_TENSOR_OP_MATH`) |
| `HTENSOR_CC` / `CC` | `gcc` | C compiler executable for CPU JIT |
| `HTENSOR_CFLAGS` | *(auto)* | Custom CPU compiler flags (`strict` still enforces `-ffp-contract=off`) |
| `HTENSOR_EXTRA_CFLAGS` | *(unset)* | Extra CPU compiler flags (e.g. `-I/path/to/openblas/include`) appended without overriding `MathFlags` |
| `HTENSOR_LDFLAGS` | `-lopenblas -lm` | Custom CPU linker flags |
| `HTENSOR_EXTRA_LDFLAGS` | *(unset)* | Extra CPU linker flags (e.g. `-L/path/to/openblas/lib`) appended to `HTENSOR_LDFLAGS` |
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
cabal build all --enable-tests --enable-benchmarks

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
> - **CUDA Sync**: `runInto` on `Plan CUDA` calls `cudaStreamSynchronize` on every iteration (measuring per-step latency); `runIntoAsync + syncPlan` batches launches on the plan stream with `syncPlan` strictly inside the timed window (measuring steady-state GPU throughput).
> - **Correctness**: Fused vs. unfused and E-Graph vs. strict outputs are numerically verified before timing (`maxDiff < 1e-12` for fusion; identical `loss = 4.0910` across CPU & CUDA MLP AD steps).
> - **Attribution**: GEMM contractions lower directly to OpenBLAS (CPU) / cuBLAS (CUDA); HTensor's contribution is compile-time shape safety, zero-copy layout views, kernel fusion, E-Graph rewrites, single-plan AD, and low-overhead FFI dispatch.
> - **Compile vs. Execution Latency**: Tables below measure steady-state execution of pre-compiled `Plan`s. For the 2-layer MLP AD plan (`45 -> 20..22` nodes), cold JIT compilation takes **~321 ms** (CPU GCC) / **~1.83 s** (CUDA NVCC), warm XDG disk cache loading takes **~2.4 ms**, and in-process cache hits take **~1.2 ms**.

#### 1. Compiler Optimizations (Kernel Fusion & E-Graph Rewrites)

| Optimization Benchmark | Backend | Baseline | HTensor Optimized | Speedup |
| --- | --- | ---: | ---: | ---: |
| **Kernel Fusion**: 5-op chain (`1024×1024` `Double`, 32 MB logical I/O) | CPU | 4.1207 ms (8.1 GB/s, 5 plans) | **1.1832 ms** (IQR 0.20 ms · **28.4 GB/s**, 0 scratch) | **3.48×** |
| **Kernel Fusion**: 5-op chain (`4096×2048` `Double`, 256 MB > 64 MB L2) | CUDA | 1.2949 ms (207.3 GB/s, 5 plans) | **0.5139 ms** sync / **0.4958 ms** async (**541.4 GB/s**, `double2`) | **2.52× / 2.61×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`1024×1024×16` `Float`) | CPU | 3.8090 ms (`strict`, 2.18 GFLOPs) | **0.3941 ms** (`balanced`, 0.07 GFLOPs) | **9.67×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`2048×2048×16` `Float`) | CUDA | 0.5277 ms sync / 0.4919 ms async | **0.0549 ms** sync / **0.0444 ms** async | **9.60× / 11.08×** |

#### 2. End-to-End Single-Plan Reverse-Mode AD (`valAndGrad`: Forward + Loss + Backward + SGD)

| 2-Layer MLP (`tanh` + MSE + SGD) | Backend | Graph Optimization | Median Step Latency (IQR) | Throughput |
| --- | --- | --- | ---: | ---: |
| `128×64 → 128 → 32` (`Float`) | CPU (`runInto`) | `45 → 22` nodes, `11 → 6` scratch | 0.5904 ms (0.0285 ms) | **217k samples/s** |
| `128×64 → 128 → 32` (`Float`) | CUDA (GPU Graph sync / async) | `45 → 20` nodes, `9 → 5` scratch | **0.0432 ms** / **0.0335 ms** (0.0003 ms) | **3.82M samples/s** |
| `512×256 → 512 → 64` (`Float`) | CUDA (GPU Graph sync / async) | `45 → 20` nodes, `9 → 5` scratch | **0.0628 ms** / **0.0545 ms** (0.0004 ms) | **9.39M samples/s** |

#### 3. Zero-Copy Layout Algebra & BLAS / cuBLAS Throughput (`Float`)

| Workload | Backend & Mode | Median Latency (IQR) | Throughput |
| --- | --- | ---: | ---: |
| GEMM + Transpose (`512×512`) | CPU `run` / `runInto` | 0.8246 ms / **0.5363 ms** (0.052 ms) | 325.5 / **500.6 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CPU `run` / `runInto` | 5.9320 ms / **3.7713 ms** (0.693 ms) | 362.0 / **569.4 GFLOPS** |
| `slice2D` GEMM (`512×512` in `640×640`, 0 scratch) | CPU `runInto` | 0.7435 ms (0.214 ms) | **361.0 GFLOPS** |
| Batched `\|*\|` + `permute` (`128×128×16`) | CPU `runInto` | 0.2047 ms (0.008 ms) | **327.8 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CUDA `runHostInto` / `runInto` / `runIntoAsync` | 1.6940 ms / 0.0792 ms / **0.0687 ms** | 1.27 / 27.1 / **31.3 TFLOPS** |
| GEMM + Transpose (`2048×2048`) | CUDA `runInto` / `runIntoAsync` | 0.4525 ms / **0.4491 ms** (0.005 ms) | 38.0 / **38.3 TFLOPS** |
| GEMM + Transpose (`4096×4096`) | CUDA `runInto` / `runIntoAsync` | 3.5314 ms / **3.5350 ms** (0.042 ms) | **38.9 TFLOPS** |
| Batched `\|*\|` + `permute` (`256×256×16`) | CUDA `runInto` / `runIntoAsync` | 0.0411 ms / **0.0310 ms** (0.0003 ms) | 13.1 / **17.3 TFLOPS** |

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
