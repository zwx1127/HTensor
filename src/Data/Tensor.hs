-- | Primary top-level facade for HTensor: re-exports poly-kinded static (@sh :: [Nat]@)
-- and algebraic dynamic (@sh :: [Dim]@) shapes, named axis labels (@#axis@),
-- unified storage & mutable representations ('S', 'D', 'Mut'), symbolic tensor expressions
-- ('E', 'Num'/'Fractional'/'Floating', 'Pointwise'), reverse-mode automatic differentiation
-- ('valAndGrad', 'grad', 'vjp', 'DiffTree'), and polymorphic multi-backend JIT compilation
-- and execution ('CPU', 'CUDA', 'compile', 'run', 'iterateMut').
module Data.Tensor
  ( module Data.Tensor.Shape,
    module Data.Tensor.Source,
    S,
    fromStorableVector,
    fromStorableVectorDyn,
    fromStorableVectorDynEither,
    fromByteForeignPtrDyn,
    fromByteForeignPtrDynEither,
    fromForeignPtrDyn,
    fromForeignPtrDynEither,
    toStorableVector,
    toMStorableVector,
    toForeignPtr,
    unsafeWithTensor,
    unsafeWithMutTensor,
    fromSource,
    fromUnbox,
    toUnbox,
    module Data.Tensor.Linear.Base,
    module Data.Tensor.Symbolic,
    module Data.Tensor.AD,
    module Data.Tensor.Eval,
    module Data.Tensor.Compose,
  )
where

import Data.Tensor.AD
import Data.Tensor.Compose
import Data.Tensor.Eval
import Data.Tensor.Linear.Base
import Data.Tensor.Shape hiding (staticDimsU)
import Data.Tensor.Source
import Data.Tensor.Source.Storable
  ( S,
    fromSource,
    fromStorableVector,
    fromStorableVectorDyn,
    fromStorableVectorDynEither,
    fromByteForeignPtrDyn,
    fromByteForeignPtrDynEither,
    fromForeignPtrDyn,
    fromForeignPtrDynEither,
    fromUnbox,
    toForeignPtr,
    toMStorableVector,
    toStorableVector,
    toUnbox,
    unsafeWithMutTensor,
    unsafeWithTensor,
  )
import Data.Tensor.Symbolic
