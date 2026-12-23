{-# LANGUAGE FlexibleContexts #-}

module Data.Tensor.Eval
  ( TensorScalar,
    MathFlags (..),
    strictMath,
    balancedMath,
    fastMath,
    CompileConfig (..),
    strictConfig,
    balancedConfig,
    fastConfig,
    defaultConfig,
    withMath,
    envConfig,
    CompiledPlan (..),
    SomeTensorS (..),
    Compilable (..),
    Runnable (..),
    RunFn,
    RunIntoFn,
    MTensor (..),
    MMatrix,
    MVector,
    newTensor,
    freeze,
    unsafeFreeze,
    compile,
    compileWith,
    run,
    runInto,
    compute,
    computeWith,
    clonePlan,
    compileRaw,
    compileRawWith,
    runN,
    runNInto,
    runNIntoPtr,
    copy,
  )
where

import Data.Tensor.Compiler.CPU
import Data.Tensor.Compiler.IR
  ( CompileConfig (..),
    MathFlags (..),
    TensorScalar,
    balancedConfig,
    balancedMath,
    defaultConfig,
    fastConfig,
    fastMath,
    strictConfig,
    strictMath,
    withMath,
  )
import Data.Tensor.Shape (Shape)
import Data.Tensor.Source
import Data.Tensor.Source.Storable

{-# INLINE copy #-}
copy :: (Source r1 e, Source r2 e, Shape sh) => Tensor r1 sh e -> Tensor r2 sh e
copy arr = generate (unsafeIndex arr)
