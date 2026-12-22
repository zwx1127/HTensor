# HTensor

Haskell type-level multi-dimensional tensor library powered by a symbolic delayed eDSL and multi-backend compilation lowering.

## Architecture

1. **Shape (`Data.Tensor.Shape`)**: Compile-time shape checking via `DataKinds`, `GHC.TypeLits`, and `Size sh` element-count verification on `reshape`.
2. **Unified Representation (`Data.Tensor.Source`, `Data.Tensor.Source.{Storable,Unbox,Vector}`, `Data.Tensor.Symbolic`)**:
   - `TensorRepr` unifies manifest storage (`S`, `U`, `V`) and symbolic delayed graphs (`E`) under one `Tensor r sh e` family (`Matrix`, `Vector`, `RVector`, `CVector`, `Scalar`, `reshape`, `rv`, `cv`, `rv2v`, `cv2v`, `repeatTensor`, `zeroTensor`, `oneTensor`).
   - `Tensor E sh e` is a deeply-embedded GADT supporting `letTensor`, `broadcastRow`/`broadcastCol`, `rowAt`/`columnAt` (`CmpNat` bounds-checked), and linear algebra combinators.
3. **Graph IR & Optimizer (`Data.Tensor.Compiler.{IR,Optimize,Pretty}`)**:
   - Hash-consing CSE & DCE (including dead constant pruning)
   - Algebraic simplification & scalar constant folding
   - Transpose-into-GEMM fusion (`CblasTrans` / `CUBLAS_OP_T`)
   - Multi-operator elementwise kernel fusion
   - Static buffer liveness analysis & scratch slot reuse
4. **Compilation Backends (`Data.Tensor.Compiler.{CPU,CUDA}`)**:
   - **CPU**: C99 + OpenMP/SIMD + OpenBLAS JIT compiler with atomic XDG `.so` caching, thread-safe `CompiledPlan`, and zero-allocation `MTensor` (`newTensor`/`run*Into`/`freeze`) execution.
   - **CUDA**: Fused CUDA `__global__` kernels + tiled transpose + `cublas{S,D}gemm` code generation.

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

  plan <- compile3 $ \xE wE bE ->
    mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)

  out <- run3 plan x w b
  print out
```

## Build, Test & Benchmark

```bash
cabal build all --enable-tests
cabal test
cabal run HTensor-bench
```
