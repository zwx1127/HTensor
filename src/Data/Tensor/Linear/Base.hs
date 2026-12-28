{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeAbstractions #-}

-- | Poly-kinded type synonyms ('Scalar', 'Vector', 'Matrix', 'BatchedMatrix',
-- 'RowVector', 'ColVector') over @sh :: [Nat]@ and @sh :: [Dim]@, zero-copy
-- vector-orientation views ('asRow', 'asCol', 'fromRow', 'fromCol'), and 2D row-list builders.
module Data.Tensor.Linear.Base
  ( Scalar,
    Matrix,
    BatchedMatrix,
    Vector,
    RowVector,
    ColVector,
    KnownVecDim,
    asRow,
    asCol,
    fromRow,
    fromCol,
    fromLists,
  )
where

import Data.Kind (Constraint)
import Data.Tensor.Shape
import Data.Tensor.Source
import GHC.TypeLits (KnownNat, Nat)

-- | Zero-dimensional scalar tensor (pinned to concrete kind @[Nat]@ to avoid kind ambiguity).
type Scalar r e = Tensor r ('[] :: [Nat]) e

type Vector r (m :: k) e = Tensor r '[m] e

type Matrix r (m :: k) (n :: k) e = Tensor r '[m, n] e

type BatchedMatrix r (m :: k) (n :: k) (b :: k) e = Tensor r '[m, n, b] e

-- | 1-by-@m@ row-matrix view of a length-@m@ vector.
type RowVector r (m :: k) e = Matrix r (DimFromNat @k 1) m e

-- | @m@-by-1 column-matrix view of a length-@m@ vector.
type ColVector r (m :: k) e = Matrix r m (DimFromNat @k 1) e

-- | Poly-kinded constraint witnessing a valid vector extent (@m :: Nat@ or @m :: Dim@)
-- along with its unit row/column companion @DimFromNat 1@.
type KnownVecDim :: forall {k}. k -> Constraint
type KnownVecDim (m :: k) = (KnownDim m, KnownDim (DimFromNat @k 1))

-- | View a 1D 'Vector' as a @1 x m@ 'RowVector' (zero-copy).
{-# INLINE asRow #-}
asRow :: (TensorRepr r, KnownVecDim m) => Vector r m e -> RowVector r m e
asRow = unsafeReshape

-- | View a 1D 'Vector' as an @m x 1@ 'ColVector' (zero-copy).
{-# INLINE asCol #-}
asCol :: (TensorRepr r, KnownVecDim m) => Vector r m e -> ColVector r m e
asCol = unsafeReshape

-- | Unwrap a @1 x m@ 'RowVector' back to a 1D 'Vector' (zero-copy).
{-# INLINE fromRow #-}
fromRow :: (TensorRepr r, KnownVecDim m) => RowVector r m e -> Vector r m e
fromRow = unsafeReshape

-- | Unwrap an @m x 1@ 'ColVector' back to a 1D 'Vector' (zero-copy).
{-# INLINE fromCol #-}
fromCol :: (TensorRepr r, KnownVecDim m) => ColVector r m e -> Vector r m e
fromCol = unsafeReshape

-- | Construct a column-major 'Matrix' from a list of @m@ row lists, each of length @n@.
{-# INLINE fromLists #-}
fromLists ::
  forall r m n e.
  (Source r e, KnownNat m, KnownNat n) =>
  [[e]] ->
  Matrix r m n e
fromLists rows =
  let mVal = natInt m
      nVal = natInt n
      shStr = shapeStr [m, n]
      exactRows = exactList "Data.Tensor.Linear.Base.fromLists (rows)" mVal shStr rows
      checkedRows = map (exactList "Data.Tensor.Linear.Base.fromLists (cols)" nVal shStr) exactRows
   in fromListWith RowMajor (concat checkedRows)
