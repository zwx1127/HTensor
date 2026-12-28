{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

-- | Unified tensor representation family ('TensorRepr'), higher-order mutable
-- representation modifier ('Mut' / 'MutableRepr'), manifest storage interface
-- ('Source'), and layout-aware N-D tensor builders ('fromListWith').
module Data.Tensor.Source
  ( Layout (..),
    Mut,
    TensorRepr (..),
    MutableRepr (..),
    Fillable (..),
    Source (..),
    fromListWith,
    zeroTensor,
    oneTensor,
    exactList,
  )
where

import Data.Kind (Constraint, Type)
import Data.Tensor.Shape
import qualified Data.Vector as V
import GHC.TypeLits (Nat)

-- | Linearization order for flat list tensor construction.
data Layout
  = ColMajor
  | RowMajor
  deriving (Eq, Ord, Show)

-- | Higher-order representation modifier mapping an immutable storage tag @r@
-- (such as host 'Data.Tensor.Source.Storable.S' or GPU 'Data.Tensor.Compiler.CUDA.D')
-- to its mutable buffer counterpart @Mut r@.
-- Because @Mut r@ is itself a 'TensorRepr', @Tensor (Mut S) sh e@, @Matrix (Mut D) m n e@,
-- zero-copy 'reshape', and user-defined HKD records @Model (Mut D) Float@ work uniformly.
type Mut :: Type -> Type
data Mut r

type TensorRepr :: Type -> Constraint
class TensorRepr r where
  data Tensor r (sh :: [Nat]) e

  {-# INLINE tensorDims #-}
  tensorDims :: forall sh e. (Shape sh) => Tensor r sh e -> [Int]
  tensorDims _ = shapeDims @sh

  reshape :: (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor r sh1 e -> Tensor r sh2 e

  unsafeReshape :: (Shape sh1, Shape sh2) => Tensor r sh1 e -> Tensor r sh2 e

-- | Lifecycle operations connecting an immutable storage representation @r@
-- and its mutable counterpart @Mut r@ (unifying host and GPU buffer management).
type MutableRepr :: Type -> Type -> Constraint
class (TensorRepr r, TensorRepr (Mut r)) => MutableRepr r e where
  -- | Allocate an uninitialized mutable tensor of compile-time shape @sh@.
  newMut :: (Shape sh) => IO (Tensor (Mut r) sh e)

  -- | Copy a mutable tensor into an independent immutable tensor.
  freeze :: (Shape sh) => Tensor (Mut r) sh e -> IO (Tensor r sh e)

  -- | O(1) zero-copy conversion of a mutable tensor into an immutable tensor.
  -- The caller must not mutate the source buffer afterwards.
  unsafeFreeze :: (Shape sh) => Tensor (Mut r) sh e -> IO (Tensor r sh e)

  -- | Copy an immutable tensor into a fresh mutable tensor.
  thaw :: (Shape sh) => Tensor r sh e -> IO (Tensor (Mut r) sh e)

  -- | Deterministically release backing resources of a mutable tensor (idempotent; no-op on GC-managed host memory).
  freeMut :: Tensor (Mut r) sh e -> IO ()
  freeMut _ = return ()

  -- | Deterministically release backing resources of an immutable tensor (idempotent; no-op on GC-managed host memory).
  freeImm :: Tensor r sh e -> IO ()
  freeImm _ = return ()

type Fillable :: Type -> Type -> Constraint
class (TensorRepr r) => Fillable r e where
  repeatTensor :: (Shape sh) => e -> Tensor r sh e

type Source :: Type -> Type -> Constraint
class (TensorRepr r, Fillable r e) => Source r e where
  (!), (!?), index, unsafeIndex :: forall sh. (Shape sh) => Tensor r sh e -> Index sh -> e
  {-# INLINE (!) #-}
  (!) = index
  {-# INLINE (!?) #-}
  (!?) = unsafeIndex
  {-# INLINE index #-}
  index ts ix = ts `linearIndex` indexTo sh ix
  {-# INLINE unsafeIndex #-}
  unsafeIndex ts ix = ts `unsafeLinearIndex` indexTo sh ix

  linearIndex, unsafeLinearIndex :: (Shape sh) => Tensor r sh e -> Int -> e
  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex = linearIndex

  fromList :: (Shape sh) => [e] -> Tensor r sh e

  generate :: (Shape sh) => (Index sh -> e) -> Tensor r sh e

  seqTensor :: (Shape sh) => Tensor r sh e -> b -> b

  tensorToString :: (Shape sh, Show e) => Tensor r sh e -> String

instance (Source r e, Shape sh, Show e) => Show (Tensor r sh e) where
  show = tensorToString

-- | Construct a tensor from a flat list in the specified 'Layout' ('ColMajor' or 'RowMajor').
-- Works for arbitrary N-dimensional shapes.
{-# INLINE fromListWith #-}
fromListWith ::
  forall r sh e.
  (Source r e, Shape sh) =>
  Layout ->
  [e] ->
  Tensor r sh e
fromListWith ColMajor xs = fromList xs
fromListWith RowMajor xs =
  let n = shapeSize sh
      elems = exactList "Data.Tensor.Source.fromListWith" n (shapeStr sh) xs
      vec = V.fromListN n elems
   in generate $ \ix -> vec `V.unsafeIndex` rowMajorIndexTo sh ix

{-# INLINE zeroTensor #-}
zeroTensor :: (Fillable r e, Num e, Shape sh) => Tensor r sh e
zeroTensor = repeatTensor 0

{-# INLINE oneTensor #-}
oneTensor :: (Fillable r e, Num e, Shape sh) => Tensor r sh e
oneTensor = repeatTensor 1

exactList :: String -> Int -> String -> [e] -> [e]
exactList fn n shStr xs =
  let (prefix, rest) = splitAt n xs
   in if length prefix == n && null rest
        then prefix
        else
          error $
            fn
              ++ ": expected exactly "
              ++ show n
              ++ " elements for shape "
              ++ shStr
