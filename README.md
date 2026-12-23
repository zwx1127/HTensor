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
4. **Compilation Backends (`Data.Tensor.Compiler.{CPU,CUDA}`)**:
   - **CPU**: C99 + OpenMP/SIMD + OpenBLAS JIT compiler with 128-bit architecture-fingerprinted atomic XDG `.so` caching, polymorphic `compile`/`compileWith` & `run`/`runInto`, thread-safe `CompiledPlan`, input/output aliasing protection, and zero-allocation `MTensor` (`newTensor`/`runInto`/`freeze`) execution.
   - **CUDA**: Fused CUDA `__global__` kernels + tiled transpose + `cublas{S,D}gemm` code generation.

## System Prerequisites (CPU JIT)

The CPU backend compiles generated C99 kernels at runtime and links OpenBLAS + OpenMP:
- C compiler (`gcc` by default, or override via `HTENSOR_CC` / `CC`)
- OpenBLAS headers & library (`libopenblas-dev` on Debian/Ubuntu)
- OpenMP runtime (`libgomp` / `libomp`)

Optional runtime environment variables:
- `HTENSOR_CC` / `CC`: C compiler executable (default: `gcc`)
- `HTENSOR_MATH_MODE`: floating-point semantics preset (`strict` | `balanced` | `fast`, default: `balanced`).
  - `strict`: full IEEE-754 (preserves `NaN`/`Inf`/`-0.0`, disables FMA contraction via `-ffp-contract=off`, sequential `sumAll`)
  - `balanced` (default): preserves `NaN`/`Inf`/`-0.0`, enables FMA contraction and deterministic fixed-block pairwise parallel `sumAll`
  - `fast`: enables all fast-math IR rewrites and `-ffast-math`
- `HTENSOR_FAST_MATH=1`: shorthand for `HTENSOR_MATH_MODE=fast`
- `HTENSOR_CFLAGS`: custom compiler flags (overrides generated `MathFlags` GCC flags)
- `HTENSOR_LDFLAGS`: custom linker flags (default: `-lopenblas -lm`)
- `HTENSOR_CACHE_DIR`: override JIT `.so` cache directory (default: `$XDG_CACHE_HOME/htensor-jit`)
- When running many `clonePlan` instances concurrently across Haskell threads (`+RTS -N`), set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid thread oversubscription.

## Usage

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeOperators #-}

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

  plan <- compile $ \xE wE bE ->
    mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)

  out <- run plan x w b
  print out
```

## Build, Test & Benchmark

```bash
cabal build all --enable-tests
cabal test
cabal run HTensor-bench
```
