{-# LANGUAGE FlexibleContexts #-}

module Data.Tensor.Eval
  ( TensorScalar,
    CompiledPlan (..),
    SomeTensorS (..),
    MTensor (..),
    MMatrix,
    MVector,
    newTensor,
    freeze,
    unsafeFreeze,
    compile0,
    compile1,
    compile2,
    compile3,
    compile4,
    clonePlan,
    compute,
    run0,
    run1,
    run2,
    run3,
    run4,
    run0Into,
    run1Into,
    run2Into,
    run3Into,
    run4Into,
    compileRaw,
    runN,
    runNInto,
    runNIntoPtr,
    copy,
  )
where

import Data.Tensor.Compiler.CPU
import Data.Tensor.Compiler.IR (TensorScalar)
import Data.Tensor.Shape (Shape)
import Data.Tensor.Source
import Data.Tensor.Source.Storable

{-# INLINE copy #-}
copy :: (Source r1 e, Source r2 e, Shape sh) => Tensor r1 sh e -> Tensor r2 sh e
copy arr = generate (unsafeIndex arr)
