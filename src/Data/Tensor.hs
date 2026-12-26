-- | Primary top-level facade for HTensor: re-exports type-level shapes (@sh :: [Nat]@),
-- named axis labels (@#axis@), unified storage & mutable representations ('S', 'D', 'Mut'),
-- symbolic tensor expressions ('E', 'Num'/'Fractional'/'Floating', 'Pointwise'),
-- reverse-mode automatic differentiation ('valAndGrad', 'grad', 'vjp', 'DiffTree'),
-- and polymorphic multi-backend JIT compilation and execution ('CPU', 'CUDA', 'compile', 'run', 'iterateMut').
module Data.Tensor
  ( module Data.Tensor.Shape,
    module Data.Tensor.Source,
    S,
    fromStorableVector,
    toStorableVector,
    toMStorableVector,
    unsafeWithTensor,
    unsafeWithMutTensor,
    fromSource,
    fromUnbox,
    toUnbox,
    zeroSTensor,
    oneSTensor,
    module Data.Tensor.Linear.Base,
    module Data.Tensor.Symbolic,
    module Data.Tensor.AD,
    module Data.Tensor.Eval,
  )
where

import Data.Tensor.AD
import Data.Tensor.Eval
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
  ( S,
    fromSource,
    fromStorableVector,
    fromUnbox,
    oneSTensor,
    toMStorableVector,
    toStorableVector,
    toUnbox,
    unsafeWithMutTensor,
    unsafeWithTensor,
    zeroSTensor,
  )
import Data.Tensor.Symbolic
