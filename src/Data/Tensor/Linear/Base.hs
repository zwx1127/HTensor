{-# LANGUAGE RequiredTypeArguments #-}

-- | Type synonyms ('Scalar', 'Vector', 'Matrix', 'BatchedMatrix', 'RVector',
-- 'CVector') over @sh :: [Nat]@, zero-copy vector-orientation views, and 2D row-list builders.
module Data.Tensor.Linear.Base
  ( Scalar,
    Matrix,
    BatchedMatrix,
    Vector,
    RVector,
    CVector,
    rv,
    cv,
    rv2cv,
    cv2rv,
    rv2v,
    cv2v,
    fromLists,
  )
where

import Data.Tensor.Shape
import Data.Tensor.Source
import GHC.TypeLits (KnownNat)

type Scalar r e = Tensor r '[] e

type Vector r m e = Tensor r '[m] e

type Matrix r m n e = Tensor r '[m, n] e

type BatchedMatrix r m n b e = Tensor r '[m, n, b] e

type RVector r m e = Matrix r 1 m e

type CVector r m e = Matrix r m 1 e

{-# INLINE rv #-}
rv :: (TensorRepr r, KnownNat m) => Vector r m e -> RVector r m e
rv = unsafeReshape

{-# INLINE cv #-}
cv :: (TensorRepr r, KnownNat m) => Vector r m e -> CVector r m e
cv = unsafeReshape

{-# INLINE rv2cv #-}
rv2cv :: (TensorRepr r, KnownNat m) => RVector r m e -> CVector r m e
rv2cv = unsafeReshape

{-# INLINE cv2rv #-}
cv2rv :: (TensorRepr r, KnownNat m) => CVector r m e -> RVector r m e
cv2rv = unsafeReshape

{-# INLINE rv2v #-}
rv2v :: (TensorRepr r, KnownNat m) => RVector r m e -> Vector r m e
rv2v = unsafeReshape

{-# INLINE cv2v #-}
cv2v :: (TensorRepr r, KnownNat m) => CVector r m e -> Vector r m e
cv2v = unsafeReshape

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
