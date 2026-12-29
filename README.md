# HTensor

[![Haskell](https://img.shields.io/badge/language-Haskell-5e5086?logo=haskell&logoColor=white)](https://www.haskell.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-CPU%20(OpenBLAS)%20%7C%20CUDA%20(cuBLAS%20%2B%20Tensor%20Cores)-brightgreen)](#architecture--compiler-pipeline)

**English** · [简体中文](README.zh-CN.md)

**A type-safe, multi-dimensional tensor compiler and reverse-mode automatic differentiation library for Haskell**, with polymorphic JIT compilation to **CPU** (C99 / OpenMP / SIMD / OpenBLAS) and **NVIDIA CUDA** (NVCC / cuBLAS / Tensor Cores / CUDA Graphs).

[Quick Start](#quick-start) · [Highlights](#highlights) · [Examples](#examples) · [Architecture](#architecture--compiler-pipeline) · [Prerequisites](#system-prerequisites) · [Configuration](#runtime-configuration--floating-point-semantics) · [Benchmarks](#build-test--benchmark)

---

## Highlights

- **Poly-Kinded `[Nat]` & Algebraic `[Dim]` Shapes + `#axis` Labels** — Supports both pure static literals (`sh :: [Nat]`) and mixed symbolic dimensions (`sh :: [Dim]` with `Fix`, `Sym`, `Sym0`, `DimAdd`, `DimMul`) for **compile-once, run-any-shape** execution with `OverloadedLabels` named axes (`#seqK`, `#vocab`) and static dimension/permutation/slice verification.
- **Multi-Precision & Half-Precision Tensor Cores (`Float16` / `BFloat16`)** — Zero-dependency IEEE-754 `Float16` and `BFloat16` types, multi-DType SSA graphs (`castTensor`, `letTensorTyped`), `FP32`-accumulated reductions, 128-bit vectorized `F16`/`BF16`/`F32`/`F64` CUDA kernels, `cublasGemmEx` Tensor Core contractions, and parallel `argmaxAxis`/`argminAxis`.
- **Natural Tensor Math, Zero-Memory Coordinates & Stateless Philox PRNG** — `Tensor E sh e` implements `Num`, `Fractional`, and `Floating`, backed by N-ary `Applicative` `Pointwise` fusion (`pw`, `runPointwise`), register-computed `SIota` coordinates (`iotaAxis`, zero-mask `causalScaledDotProductAttention`), and stateless `Philox-2x32-7` random ops (`randUniform`, `randNormal`, zero-mask `dropout`).
- **Unified Reverse-Mode AD, `stopGrad` & Sparse `ZeroOut` Duality** — `valAndGrad`, `grad`, `vjp`, and `stopGrad` work over arbitrary `DiffTree`s (`:&`, tuples, and 5-state `Generic` HKD records across `E`, `S`, `Mut S`, `D`, `Mut D`), closed under dense views (`OpView` ↔ `OpScatter`) and sparse index projections (`OpGather` ↔ `OpScatterAdd` under self-adjoint `ZeroOut` `-1`-padding semantics for `embedding` and zero-scratch `sparseCrossEntropyWithLogits`).
- **Compile-Once Activation Checkpointing & Open FFI / KV-Cache Boundary** — `CheckpointBlock[Ctx]` and zero-allocation `withCheckpointWorkspace` compile `L`-layer stacks in `O(1)` time with stream-pipelined CUDA Graph replay; `sliceMut` / `sliceContig` enable zero-allocation incremental KV-cache decoding, and `CustomVjp` (`>>>:`) + zero-copy `ForeignPtr` / raw `cudaStream_t` hooks integrate external Safetensors, C/Rust, or FlashAttention kernels cleanly.
- **`MathFlags`-Guarded DAG-Aware E-Graph & In-Place Memory Planner** — Pure functional equality saturation (`(A*B)*C`, GEMM factoring, scale hoisting, `trace(A*B) -> O(nk)` dot reduction, broadcast-reduce folding) + backend-parameterized `CostModel` extraction, multi-op map-reduce fusion, GEMM epilogue absorption, and byte-aware liveness scratch reuse.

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

### 5. Compile-Once Dynamic Shapes (`[Dim]`), Mixed-Precision `BFloat16` AD, Checkpointing & KV-Cache

Compile once over symbolic `Sym "seq"` and `Sym "batch"` dimensions (mixing `BFloat16` weights, `Int` token IDs, and a `Float` master loss with `-1` padding ignored automatically), then run the same `Plan` across arbitrary runtime sequence lengths and batch sizes:

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor
import Data.Tensor.NN (embedding, rmsNormNamed, sparseCrossEntropyWithLogitsNamed)

main :: IO ()
main = do
  lossAndGrad <- compile $
    \(embW  :: Tensor E '[Fix 16, Fix 64] BFloat16)
     (headW :: Tensor E '[Fix 64, Fix 16] BFloat16)
     (toks  :: Tensor E '[Sym "seq", Sym "batch"] Int)
     (tgts  :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
      let (lossF32, gradsBF16) =
            valAndGrad
              (\(ew, hw) ->
                let x      = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 (embedding ew toks)
                    logits = castTensor @Float (expandAxis @2 @(Sym "batch") hw |*| x)
                 in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logits tgts)
              (embW, headW)
       in (castTensor @BFloat16 lossF32, gradsBF16)

  let emb0  = generate (\(d :. v :. Z) -> floatToBFloat16 (sin (fromIntegral (d + v)) * 0.1))
      head0 = generate (\(v :. d :. Z) -> floatToBFloat16 (cos (fromIntegral (v + d)) * 0.1))
      toks4 = fromListDyn [Sym "seq", Sym "batch"] [4, 2] [1, 5, 9, 2,  3, 7, 4, 0]
      tgts4 = fromListDyn [Sym "seq", Sym "batch"] [4, 2] [5, 9, 2, 8,  7, 4, -1, -1]
      toks6 = fromListDyn [Sym "seq", Sym "batch"] [6, 1] [2, 4, 6, 8, 10, 12]
      tgts6 = fromListDyn [Sym "seq", Sym "batch"] [6, 1] [4, 6, 8, 10, 12, 14]

  -- Run the exact same compiled Plan across (seq=4, batch=2) and (seq=6, batch=1):
  (loss1, (_dEmb1, _dHead1)) <- run lossAndGrad emb0 head0 toks4 tgts4
  (loss2, (_dEmb2, _dHead2)) <- run lossAndGrad emb0 head0 toks6 tgts6
  print (loss1 ! Z, loss2 ! Z)
```

For deep `L`-layer stacks and autoregressive inference, `compileCheckpointBlockCtxOn` + `withCheckpointWorkspace` runs `O(1)`-compiled zero-allocation CUDA Graph training steps, and `sliceMut` / `sliceContig` update pre-allocated KV caches in-place:

```haskell
-- 1) O(1)-compiled L-layer activation-checkpointed VJP with reusable workspace
ckpt <- compileCheckpointBlockCtxOn @CUDA transformerBlock
withCheckpointWorkspace $ \ws -> do
  ((loss, dHead), dLayers, dX0) <-
    runStackedVjpCheckpointedCtxWith ws ckpt layerSeedsAndParams dX0 $ \dXL ->
      run headLossAndVjpPlan dHeadW dXL dTargets
  ...

-- 2) Zero-copy mutable KV-cache slot write + prefix view read (0 VRAM allocations)
kSlot   <- sliceMut @2 pos 1 kCacheMut
runInto kvProjPlan dEmbW dWq dWk dWv dOneTok (mX1, mQ1, kSlot, vSlot)
kPrefix <- sliceContig @2 0 (pos + 1) kCacheImm
runInto kvDecodePlan dWo dHeadW vX1 vQ1 kPrefix vPrefix mNextTok
```

---

## Architecture & Compiler Pipeline

```mermaid
flowchart LR
  A["Poly-Kinded eDSL<br/>Tensor E ([Nat] / [Dim]) e"] --> B["Unified Reverse-Mode AD<br/>vjp / valAndGrad / stopGrad"]
  B --> C["Multi-DType SSA IR +<br/>CuTe-Style Layout Algebra"]
  C --> D["3-Phase Optimizer<br/>Fixpoint Fusion · MathFlags E-Graph · CostModel"]
  D --> E["Byte-Aware Memory Planner<br/>Liveness & Scratch Reuse"]
  E --> F["CPU Backend (NativeRepr = S)<br/>C99 + OpenMP/SIMD + OpenBLAS"]
  E --> G["CUDA Backend (NativeRepr = D)<br/>NVCC + cuBLAS/TensorCores + CUDA Graphs"]
```

### Key Design Pillars

1. **Unified Poly-Kinded Representation (`Tensor r sh e`, `Mut r` & Multi-DType)**:
   - Manifest host storage (`S` Storable, `U` Unbox, `V` Boxed), GPU-resident storage (`D`), contiguous zero-copy buffer slices (`sliceMut`, `sliceContig`), mutable buffers (`Mut S`, `Mut D` via `MutableRepr`), and symbolic graphs (`E`) share one `TensorRepr` family over static `[Nat]` and dynamic `[Dim]` shapes and 5-state `Generic` HKD `TensorTree`s across `Float16`, `BFloat16`, `Float`, `Double`, and `Int`.
2. **CuTe-Style Layout Algebra & Closed Dense/Sparse SSA IR**:
   - Every view operation is represented as a hierarchical affine `IndexLayout` (`offset + Σ coord_k * stride_k`) normalized by algebraic coalescing and bounded `LayoutMorphism` composition.
   - Programs lower to a compact multi-DType SSA IR closed under differentiation: `OpInput`, `OpConst`, `OpView` ↔ `OpScatter` (dense gather/scatter duality), `OpGather` ↔ `OpScatterAdd` (sparse `ZeroOut` index duality), `OpMapReduce` (fused N-ary elementwise, `SIota` coordinates, stateless `Philox-2x32-7` PRNG, and reductions), `OpArgExtremum` (`argmax`/`argmin`), and `OpContract` (GEMM / strided-batched GEMM).
3. **3-Phase Optimizer, Backend Cost Models & Modular Plan Composition**:
   - **Phase 1**: View absorption (into `OpMapReduce`, `OpContract`, `OpGather`, `OpScatterAdd`), algebraic simplification, and map-reduce fusion.
   - **Phase 2**: `MathFlags`-guarded pure functional E-Graph equality saturation with backend-specific `CostModel` (`cpuCostModel` / `cudaCostModel`) extraction.
   - **Phase 3**: Epilogue absorption, hash-consing CSE/DCE, byte-aware scratch liveness reuse, and function-level `CheckpointBlock` / `CheckpointWorkspace` / `CustomVjp` (`>>>:`) composition.
4. **JIT Backends & Caching**:
   - **CPU (`NativeRepr CPU = S`)**: C99 + cooperative OpenMP/OpenBLAS JIT compiler with 128-bit architecture-fingerprinted atomic XDG `.so`/`.dll` caching, `FP32`-accumulated half-precision kernels, thread-safe `Plan CPU`, and zero-copy `ForeignPtr` host interop.
   - **CUDA (`NativeRepr CUDA = D`)**: On-demand NVCC JIT + cached `-cudart shared` helper runtime (no build-time CUDA dependency), 128-bit vectorized `htensor_f16x8`/`htensor_bf16x8`/`float4`/`double2` `__global__` kernels, warp-shuffle reductions, `cublasGemmEx` (`FP16`/`BF16`/`TF32` Tensor Cores + `FP32` compute), hardware `atomicAdd` `OpScatterAdd`, CUDA Graph capture & replay, and raw device pointer/stream FFI hooks.

### Module Overview

| Module | Responsibility |
| --- | --- |
| `Data.Tensor` | Primary top-level facade re-exporting shapes, `DType`s, `#axis` labels, `S`/`D`/`Mut`, symbolic eDSL, AD, `Compose`, and JIT execution |
| `Data.Tensor.DType` | Zero-dependency IEEE-754 `Float16` & `BFloat16` (RNE), `DType`, `TensorScalar` |
| `Data.Tensor.Shape` | Poly-kinded static (`sh :: [Nat]`) & algebraic dynamic (`sh :: [Dim]`: `Fix`, `Sym`, `Sym0`, `DimAdd`, `DimMul`) shapes, `Axis` / `#label` proofs |
| `Data.Tensor.Source` (`Storable`, `Unbox`, `Vector`) | `TensorRepr`, `Mut`, `MutableRepr`, zero-copy `sliceMut`/`sliceContig`, `ForeignPtr` host FFI interop |
| `Data.Tensor.Linear` (`Base`) | Type-safe linear algebra aliases (`Matrix`, `BatchedMatrix`, `Vector`, `RVector`, `CVector`, `Scalar`) and operations |
| `Data.Tensor.Symbolic` | Symbolic eDSL (`Tensor E`, `Pointwise`), `iotaAxis`, stateless `randUniform`/`randNormal`, `castTensor`, `gatherAxis`/`scatterAddAxis`, `argmaxAxis`, `\|*\|` |
| `Data.Tensor.AD` | Unified `DiffTree`-polymorphic reverse-mode AD (`vjp`, `valAndGrad`, `grad`, `stopGrad`, `shareTree`, `letTree`), mixed-precision AD |
| `Data.Tensor.NN` | `embedding`, `rmsNormNamed`, `layerNormNamed`, `causalScaledDotProductAttention`, `dropout`, `sparseCrossEntropyWithLogitsNamed`, `conv2d`, `adamStep` |
| `Data.Tensor.Compose` | `O(1)`-compiled `CheckpointBlock[Ctx]`, zero-alloc `CheckpointWorkspace` (`withCheckpointWorkspace`), composable `CustomVjp` (`>>>:`, `mkCustomVjp`) |
| `Data.Tensor.Eval` | Polymorphic compilation & execution (`Backend`, `NativeRepr`, `ShapeTree`, `withMut`, `create`, `iterateMut`, `run`, `runInto`, `runHost`) |
| `Data.Tensor.Compiler` (`SymDim`, `Layout`, `IR`, `EGraph`, `Optimize`, `Pretty`, `Backend`, `CPU`, `CUDA`) | Compiler internals, `SymDim` polynomials, `IndexLayout` algebra, multi-DType SSA IR, E-Graph saturation, C99/CUDA codegen, `prettyOptReport` |

---

## System Prerequisites

### Haskell Toolchain

- **GHC >= 9.14** (`base >= 4.22`, `GHC2024`, `RequiredTypeArguments`, `MultilineStrings`, `OrPatterns`)
- **cabal-install >= 3.12**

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

# Windows (MSYS2 UCRT64)
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-openblas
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
| `OMP_WAIT_POLICY` | `PASSIVE` *(auto-set if unset)* | OpenMP worker wait policy; automatically defaulted to `PASSIVE` before loading the first CPU JIT library to prevent spin-wait contention with OpenBLAS |

> **Concurrency tip:** The CPU backend automatically sets `OMP_WAIT_POLICY=PASSIVE` (unless explicitly configured) and prevents nested OpenMP × OpenBLAS thread multiplication in batched GEMMs. When executing many `clonePlan` instances concurrently across Haskell threads (`+RTS -N`), set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid cross-instance thread oversubscription.

---

## Build, Test & Benchmark

```bash
# Build library, test suite, and benchmark suite
cabal build all --enable-tests --enable-benchmarks

# Run the Hspec test suite (CPU tests always run; CUDA tests run automatically when a GPU is present)
cabal test

# Run the full CPU & CUDA benchmark suite
cabal bench

# Filter sections, run quick CI smoke mode, or export CSV metrics
cabal run HTensor-bench -- --help
cabal run HTensor-bench -- --quick --cpu-only
cabal run HTensor-bench -- --filter CUDA-7 --csv bench.csv
```

### Benchmark Results

Measured via `cabal run HTensor-bench` in default `balanced` math mode on:
- **CPU**: Intel Core i5-12490F (6C / 12T) · GCC 16.2.0 (OpenBLAS + OpenMP)
- **GPU**: NVIDIA GeForce RTX 5080 (16 GB GDDR7 · Driver 610.88) · CUDA 12.8 (`nvcc` + cuBLAS)
- **Runtime**: GHC 9.14.2 · Windows x86_64

> **Methodology & Transparency:**
> - **Timing**: Monotonic nanosecond clock (`GHC.Clock.getMonotonicTimeNSec`), adaptive warmup (≥ 150 ms), 9 independent timed batches (~40 ms each), reporting **median** and **IQR** (`Q3 − Q1`).
> - **CUDA Sync**: `runInto` on `Plan CUDA` calls `cudaStreamSynchronize` on every iteration (measuring per-step latency); `runIntoAsync + syncPlan` batches launches on the plan stream with `syncPlan` strictly inside the timed window (measuring steady-state GPU throughput).
> - **Correctness**: Every benchmark section numerically verifies its outputs before timing — including fused vs. unfused (`maxDiff < 1e-12`), E-Graph vs. `strict`, dynamic `[Dim]` vs. static `[Nat]`, TF32/BF16/FP16 vs. FP32 GEMM, sparse vs. dense cross-entropy (`maxDiff < 1e-5`), `OpScatterAdd` vs. `vjp (embedding ...)`, AMP-BF16 `FP32` Adam second-moment accumulation (`v' > 0`), and 4-layer incremental KV-cache vs. last-token full-prefix argmax decoding.
> - **Attribution**: GEMM contractions lower directly to OpenBLAS (CPU) / cuBLAS (CUDA); HTensor's contribution is compile-time shape safety, compile-once dynamic `[Dim]` execution, zero-copy layout views, kernel fusion, E-Graph rewrites, single-plan AD, activation-checkpointed workspace reuse, and shape-bucketed CUDA Graph dispatch.
> - **Compile vs. Execution Latency**: Tables below measure steady-state execution of pre-compiled `Plan`s (`HTensor-bench` automatically labels `[cold JIT]`, `[disk cache]`, and `[mem cache]`): warm XDG disk-cache loading takes **~3.9–5.6 ms** (in-process cache hit **~3.8–4.7 ms**) for the 2-layer MLP AD plan, and **20.3 ms (`FP32`) / 23.2 ms (`BF16`)** for a full Causal Transformer `CheckpointBlockCtx` (serving any depth `L` in `O(1)` compile time, **4.25×** faster than loading even a 3-layer unrolled graph at `86.4 ms`; cold first-run NVCC compilation takes **~4.8–5.2 s**).

#### 1. Compiler Optimizations (Kernel Fusion & E-Graph Rewrites)

| Optimization Benchmark | Backend | Baseline | HTensor Optimized | Speedup |
| --- | --- | ---: | ---: | ---: |
| **Kernel Fusion**: 5-op chain (`1024×1024` `Double`, 32 MiB logical I/O) | CPU | 3.8213 ms (8.8 GB/s, 5 plans, 96 MiB DRAM) | **1.0243 ms** (IQR 0.058 ms · **32.8 GB/s**, 0 scratch) | **3.73×** |
| **Kernel Fusion**: 5-op chain (`4096×2048` `Double`, 256 MiB > 64 MB L2) | CUDA | 1.2955 ms (207.2 GB/s, 5 plans, per-op sync) | **0.5078 ms** sync / **0.4967 ms** async (**540.5 GB/s**, `double2`) | **2.55× / 2.61×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`1024×1024×16` `Float`) | CPU | 4.1286 ms (`strict`, 2.18 GFLOPs) | **0.4405 ms** (`balanced`, 0.07 GFLOPs) | **9.37×** |
| **E-Graph Complexity**: `trace(A*B) → sum(A ⊙ B^T)` (`1024×1024` `Float`) | CPU | 3.6875 ms (`strict`, `O(N^3)` 2.15 GFLOPs) | **0.4516 ms** (`balanced`, `O(N^2)` 2.10 MFLOPs, 0 scratch) | **8.16×** |
| **E-Graph Assoc**: `(A*B)*C → A*(B*C)` (`2048×2048×16` `Float`) | CUDA | 0.5064 ms sync / 0.4874 ms async | **0.0564 ms** sync / **0.0459 ms** async | **8.98× / 10.62×** |

#### 2. End-to-End Single-Plan Reverse-Mode AD & Compile-Once Dynamic `[Dim]` Shapes

| 2-Layer MLP (`tanh` + MSE + `valAndGrad` + SGD) | Backend & Dispatch Mode | Graph / Shape Mode | Median Step Latency (IQR) | Throughput |
| --- | --- | --- | ---: | ---: |
| `128×64 → 128 → 32` (`Float`) | CPU (`runInto`) | Static `[Nat]`, `45 → 22` nodes, `11 → 6` scratch | 0.5696 ms (0.0103 ms) | **225k samples/s** |
| `b×64 → 128 → 32` (`Float`, `b=256`) | CPU (`runInto`) | Static `[Nat]` vs. Dynamic `[Sym "b"]` (`1.09×` ratio) | 0.5860 ms vs. **0.6413 ms** (0.0193 ms) | 437k vs. **399k samples/s** |
| `b×64 → 128 → 32` (`Float`, `b ∈ {64,128,256,512}`) | CPU (`runInto`, 1 compiled `Plan`) | Dynamic 4-bucket sweep (960 samples, 0 recompiles) | **3.4920 ms** (0.0621 ms) | **275k samples/s** |
| `128×64 → 128 → 32` (`Float`) | CUDA direct launch (no CUDA Graph) | Static `[Nat]`, `45 → 20` nodes, `9 → 5` scratch | 0.1554 ms (0.0160 ms) | 824k samples/s |
| `128×64 → 128 → 32` (`Float`) | CUDA Graph replay (sync / async) | Static `[Nat]`, `45 → 20` nodes, `9 → 5` scratch | **0.0487 ms** / **0.0335 ms** (0.0004 ms) | **3.82M samples/s (4.64× Graph speedup)** |
| `512×256 → 512 → 64` (`Float`) | CUDA Graph replay (sync / async) | Static `[Nat]`, `45 → 20` nodes, `9 → 5` scratch | **0.0677 ms** / **0.0542 ms** (0.0002 ms) | **9.44M samples/s** |
| `b×256 → 512 → 64` (`Float`, `b=512`) | CUDA Graph replay (async) | Static `[Nat]` vs. Dynamic `[Sym "b"]` (`1.08×` ratio) | 0.0545 ms vs. **0.0587 ms** (0.0006 ms) | 9.39M vs. **8.72M samples/s** |
| `b×256 → 512 → 64` (`Float`, `b ∈ {128,256,384,512}`) | CUDA 32-slot shape-keyed Graph cache | Dynamic 4-bucket sweep: direct `0.6437 ms` → cached Graph | **0.2013 ms** (0.0008 ms) | **6.36M samples/s (3.20× Graph speedup)** |

#### 3. Zero-Copy Layout Algebra & BLAS / cuBLAS Throughput (`Float`)

| Workload | Backend & Mode | Median Latency (IQR) | Throughput |
| --- | --- | ---: | ---: |
| GEMM + Transpose (`512×512`) | CPU `run` / `runInto` | 0.6058 ms / **0.5191 ms** (0.066 ms) | 443.1 / **517.1 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CPU `run` / `runInto` | 3.9464 ms / **3.7181 ms** (0.235 ms) | 544.2 / **577.6 GFLOPS** |
| `slice2D` GEMM (`512×512` in `640×640`, 0 scratch) | CPU `runInto` | **0.5064 ms** (0.066 ms) | **530.1 GFLOPS** |
| Batched `\|*\|` + `permute` (`128×128×16`) | CPU `runInto` | **0.1957 ms** (0.006 ms) | **342.8 GFLOPS** |
| GEMM + Transpose (`1024×1024`) | CUDA `runHostInto` / `runInto` / `runIntoAsync` | 1.3136 ms / 0.0816 ms / **0.0686 ms** | 1.63 / 26.3 / **31.3 TFLOPS** |
| GEMM + Transpose (`2048×2048`) | CUDA `runInto` / `runIntoAsync` | 0.4591 ms / **0.4504 ms** (0.006 ms) | 37.4 / **38.1 TFLOPS** |
| GEMM + Transpose (`4096×4096`) | CUDA `runInto` / `runIntoAsync` | **3.5176 ms** / **3.5176 ms** (0.039 ms) | **39.1 TFLOPS** |
| Batched `\|*\|` + `permute` (`256×256×16`) | CUDA `runInto` / `runIntoAsync` | 0.0415 ms / **0.0312 ms** (0.0003 ms) | 12.9 / **17.2 TFLOPS** |

#### 4. Multi-Precision & Tensor Core GEMM Throughput (`4096×4096`, `137.44 GFLOPs/op`, CUDA)

| Precision & Scalar Type | cuBLAS Compute Mode | Median Latency (IQR) | Throughput | Speedup vs. FP32 |
| --- | --- | ---: | ---: | ---: |
| **FP32** (`Float`) | IEEE-754 `cublasSgemm` | 3.5006 ms (0.0364 ms) | **39.26 TFLOPS** | 1.00× |
| **TF32** (`Float`, `tf32Config`) | Tensor Core (`CUBLAS_TF32_TENSOR_OP_MATH`) | 2.6220 ms (0.0102 ms) | **52.42 TFLOPS** | **1.34×** |
| **BF16** (`BFloat16`) | Tensor Core (`CUDA_R_16BF` + FP32 accum) | 1.3252 ms (0.0130 ms) | **103.71 TFLOPS** | **2.64×** (+ 2× VRAM savings) |
| **FP16** (`Float16`) | Tensor Core (`CUDA_R_16F` + FP32 accum) | **1.1594 ms** (0.0100 ms) | **118.55 TFLOPS** | **3.02×** (+ 2× VRAM savings) |

#### 5. Sparse `OpGather` / `OpScatterAdd` Cross-Entropy & Embedding (`ZeroOut` `-1` Padding Semantics)

| Sparse Workload | Backend | Dense One-Hot Baseline | Sparse HTensor (`Int` Indices) | Speedup & Memory Savings |
| --- | --- | ---: | ---: | ---: |
| **Cross-Entropy Fwd + Bwd** (`Vocab=16384, Tokens=512`) | CPU | 16.8755 ms (`32 MiB` target) | **13.1691 ms** (`4 KiB` target) | **1.28× faster · 8,192× smaller target** |
| **LLM Vocab Cross-Entropy Fwd + Bwd** (`Vocab=32000, Tokens=2048`, `250 MiB` logits) | CUDA | 2.4255 ms (`250 MiB` target) | **1.8616 ms** (IQR 0.009 ms · `16 KiB` target) | **1.30× faster · 16,000× smaller target VRAM** |
| **Embedding Lookup Fwd (`OpGather`)** (`d=512, Vocab=32000, 4096 tokens`) | CUDA | — | **0.0143 ms** (IQR 0.0007 ms) | **287.3M tokens/s** |
| **Embedding Adjoint Bwd (`OpScatterAdd`)** (`d=512, Vocab=32000, 4096 tokens`) | CUDA | — | **0.0865 ms** (IQR 0.0012 ms) | **47.4M tokens/s** (hardware `atomicAdd`) |

#### 6. Checkpointed Causal Transformer Training (`AMP-BF16` + VRAM Savings) & 4-Layer KV-Cache Decoding (CUDA)

- **Compile-Once Checkpointed Causal Transformer Training** (`d=256, heads=8, dFF=1024, Vocab=8192, seq=256, batch=8` = `2,048 tokens/step`; `embedding` + `L`-layer `CheckpointBlockCtx` with `RMSNorm`, zero-mask `SIota` Causal Attention, stateless Philox `Dropout`, `SiLU` FFN + `-1` padded `FP32`-master `sparseCrossEntropyWithLogitsNamed` + full-parameter **`FP32` Master-Weight & Moment `Adam`** (`beta1=0.9, beta2=0.999, eps=1e-6`) via zero-allocation `withCheckpointWorkspace`):
  - **12-Layer Activation + Scratch VRAM**: **`208.2 MiB` (`FP32`, `6.89×` smaller)** and **`108.1 MiB` (`AMP-BF16`, `13.26×` smaller)** vs. **~`1,433.6 MiB`** unrolled (`358.4 MiB` already required for just 3 layers unrolled).

| Stack Depth & Precision | Transient Act + Scratch VRAM | Median Step Latency (IQR) | Training Throughput | AMP-BF16 Speedup vs. FP32 |
| --- | ---: | ---: | ---: | ---: |
| **4-Layer** Fwd + Checkpointed Bwd + Adam (`FP32`) | 192.2 MiB | 9.65 ms (0.11 ms) | **212.2k tokens/s** | 1.00× |
| **4-Layer** Fwd + Checkpointed Bwd + Master Adam (`AMP-BF16`) | **100.1 MiB** | **6.60 ms** (0.06 ms) | **310.1k tokens/s** | **1.46×** |
| **12-Layer** Fwd + Checkpointed Bwd + Adam (`FP32`) | 208.2 MiB | 24.45 ms (0.19 ms) | **83.8k tokens/s** | 1.00× |
| **12-Layer** Fwd + Checkpointed Bwd + Master Adam (`AMP-BF16`) | **108.1 MiB** | **16.26 ms** (0.13 ms) | **126.0k tokens/s** | **1.50×** |

- **4-Layer Autoregressive Incremental KV-Cache Decoding** (`L=4, d=512, heads=8, dFF=2048, Vocab=16384, batch=1`; zero-allocation `sliceMut` write + `sliceContig` prefix read + `argmaxAxis` vs. pipelined 4-layer full-prefix recomputation gathering **only the last token** before the `16384 × 512` LM Head):

| Context Length (`ctx`) | 4-Layer Full Recompute (Last-Token LM Head) | 4-Layer Incremental KV-Cache (`sliceMut` / `sliceContig`) | Decode Speedup |
| --- | ---: | ---: | ---: |
| `ctx = 64` | 0.3901 ms/tok (2,563 tok/s) | 0.3995 ms/tok (2,503 tok/s) | 0.98× *(short-ctx GEMM crossover)* |
| `ctx = 256` | 0.7623 ms/tok (1,312 tok/s) | **0.3840 ms/tok (2,604 tok/s)** | **1.98×** |
| `ctx = 1024` | 3.1929 ms/tok (313 tok/s) | **0.4675 ms/tok (2,139 tok/s)** | **6.83×** |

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
  %0 : F32[128,64] = input[0]
  %1 : F32[64,64] = input[1]
  %2 : F32[128,64] = contract(%0 * %1@(64:64, 64:1) [128x64x64])
  %3 : F32[64] = input[2]
  %4 : F32[128,64] = input[3]
  %5 : F32[128,64] = fused_ew([%4, %2, %3@(128:0, 64:1)], let t0 = (1.0f / (1.0f + exp((-(a1 + a2))))) in ((t0 - a0) * (t0 * (1.0f - t0))))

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
