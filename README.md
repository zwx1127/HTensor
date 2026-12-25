# HTensor

Haskell type-level multi-dimensional tensor library powered by a symbolic delayed eDSL and multi-backend compilation lowering.

## Architecture

1. **Shape (`Data.Tensor.Shape`)**: Compile-time shape checking via `DataKinds`, `GHC.TypeLits`, and `Size sh` element-count verification on `reshape`. Tensors use **column-major** (Fortran / BLAS native) storage; use `fromList` (or `fromListWith ColMajor`) for column-major flat lists, `fromListWith RowMajor` for N-D row-major flat lists, and `fromLists` for nested 2D row lists.
2. **Unified Representation (`Data.Tensor.Source`, `Data.Tensor.Source.{Storable,Unbox,Vector}`, `Data.Tensor.Symbolic`)**:
   - `TensorRepr` unifies manifest storage (`S`, `U`, `V`) and symbolic delayed graphs (`E`) under one `Tensor r sh e` family (`Matrix`, `Vector`, `RVector`, `CVector`, `Scalar`, `reshape`, `rv`, `cv`, `rv2v`, `cv2v`, `fromListWith`, `fromLists`, `repeatTensor`, `zeroTensor`, `oneTensor`).
   - `Tensor E sh e` is a deeply-embedded GADT supporting `letTensor`, `broadcastRow`/`broadcastCol`/`broadcastScalar`, `scaleTensor`, `rowAt`/`columnAt` (`CmpNat` bounds-checked), and linear algebra combinators.
3. **Graph IR & Optimizer (`Data.Tensor.Compiler.{IR,Optimize,Pretty}`)**:
   - Hash-consing CSE & DCE (including dead constant pruning and `constTensor` deduplication)
   - Algebraic simplification, scalar constant folding, and local ANF/SSA CSE inside fused kernels
   - Transpose-into-GEMM fusion (`CblasTrans` / `CUBLAS_OP_T`)
   - Multi-operator elementwise + zero-copy broadcast view fusion (eliminating intermediate broadcast buffers)
   - Static buffer liveness analysis & scratch slot reuse
4. **Unified Multi-Backend Compilation (`Data.Tensor.Compiler.{Backend,CPU,CUDA}`)**:
   - **Backend Abstraction (`Backend`, `Plan b ins sh e`)**: One polymorphic `compileOn @b` / `compileOnWith @b` / `computeOn @b` / `run` / `runInto` / `clonePlan` API across backends (with `compile` / `compute` defaulting to `CPU` for zero-boilerplate ergonomics).
   - **CPU (`CPU`)**: C99 + OpenMP/SIMD + OpenBLAS JIT compiler with 128-bit architecture-fingerprinted atomic XDG `.so`/`.dll` caching, thread-safe `Plan CPU`, input/output aliasing protection, and zero-allocation `MTensor` (`newTensor`/`runInto`/`freeze`) execution.
   - **CUDA (`CUDA`)**: Full NVCC JIT compiler + runtime execution backend (no build-time CUDA link dependency required) with cached `-cudart shared` helper runtime, fused CUDA `__global__` kernels, 32x33 tiled transpose, 16x16 shared-memory tiled exact `Int64` GEMM, `cublas{S,D}gemm` with `CUBLAS_OP_T` & `CUBLAS_PEDANTIC_MATH` (in `strictConfig`), strict sequential vs deterministic multi-block pairwise `sumAll`, full CUDA/cuBLAS error checking, and GPU-resident `Tensor D` (`TensorRepr D`, supporting zero-copy `reshape`) + mutable `MDTensor` (`newDeviceTensor`/`freezeDevice`/`unsafeFreezeDevice`/`toDevice`/`fromDevice`/`runDevice`/`runDeviceInto`/`runDeviceIntoAsync`/`syncPlan`).

## System Prerequisites

### CPU JIT
The CPU backend compiles generated C99 kernels at runtime and links OpenBLAS + OpenMP:
- C compiler (`gcc` by default, or override via `HTENSOR_CC` / `CC`)
- OpenBLAS headers & library (`libopenblas-dev` on Debian/Ubuntu)
- OpenMP runtime (`libgomp` / `libomp`)

### CUDA JIT (Optional)
The CUDA backend compiles generated `.cu` kernels on demand at runtime via `nvcc` and links the shared CUDA runtime + cuBLAS (CPU-only builds do not need CUDA installed):
- NVIDIA CUDA Toolkit (`nvcc`, shared `cudart`, `cublas`)
- Compatible NVIDIA GPU driver (check at runtime with `cudaAvailable` / `cudaDeviceCount`)
- On Windows, run from a Visual Studio Developer prompt (or pass `-ccbin <path>` via `HTENSOR_NVCC_FLAGS`) so `nvcc` can locate `cl.exe`.

Optional runtime environment variables:
- `HTENSOR_CC` / `CC`: C compiler executable (default: `gcc`)
- `HTENSOR_MATH_MODE`: floating-point semantics preset (`strict` | `balanced` | `fast`, default: `balanced`).
  - `strict`: full IEEE-754 (preserves `NaN`/`Inf`/`-0.0`, disables FMA contraction via `-ffp-contract=off` / `--fmad=false` & `CUBLAS_PEDANTIC_MATH`, sequential `sumAll`)
  - `balanced` (default): preserves `NaN`/`Inf`/`-0.0`, enables FMA contraction and deterministic parallel pairwise `sumAll`
  - `fast`: enables all fast-math IR rewrites and `-ffast-math` / `--use_fast_math`
- `HTENSOR_FAST_MATH=1`: shorthand for `HTENSOR_MATH_MODE=fast`
- `HTENSOR_CFLAGS`: custom CPU compiler flags (overrides generated `MathFlags` GCC flags)
- `HTENSOR_LDFLAGS`: custom CPU linker flags (default: `-lopenblas -lm`)
- `HTENSOR_NVCC`: CUDA compiler executable (default: `nvcc`)
- `HTENSOR_CUDA_ARCH`: target CUDA architecture (e.g., `sm_89`, `sm_120`, `native`; default: auto-detected)
- `HTENSOR_NVCC_FLAGS`: custom `nvcc` compiler flags (overrides generated `MathFlags` NVCC flags)
- `HTENSOR_CUDA_LDFLAGS`: custom CUDA linker flags (default: `-lcudart -lcublas` on POSIX, `-lcublas` on Windows)
- `HTENSOR_CACHE_DIR`: override JIT shared-library cache directory (default: `$XDG_CACHE_HOME/htensor-jit`)
- When running many `clonePlan` instances concurrently across Haskell threads (`+RTS -N`), set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid thread oversubscription.

## Usage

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
  let x = repeatTensor 0.5  :: Matrix S 17 8 Float
      w = repeatTensor 0.2  :: Matrix S 12 8 Float
      b = repeatTensor 0.1  :: Vector S 12 Float

  -- CPU JIT (default backend)
  plan <- compile $ \xE wE bE ->
    mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
  out <- run plan x w b
  print out

  -- CUDA JIT (same `run` / `runInto` / `clonePlan`, or zero-copy `Tensor D` / `MDTensor`)
  hasGpu <- cudaAvailable
  when hasGpu $ do
    gpuPlan <- compileOn @CUDA $ \xE wE bE ->
      mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
    gpuOut <- run gpuPlan x w b
    print gpuOut

    -- Zero-copy GPU-resident execution (Tensor D / MDTensor)
    dx <- toDevice x
    dw <- toDevice w
    db <- toDevice b
    dout <- newDeviceTensor :: IO (MDMatrix 17 12 Float)
    runDeviceInto gpuPlan dx dw db dout
    res <- fromDevice =<< freezeDevice dout
    print res
```

## Build, Test & Benchmark

```bash
cabal build all --enable-tests
cabal test
cabal run HTensor-bench
```
