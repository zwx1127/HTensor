{-# LANGUAGE DataKinds #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Linear.Base
  ( Scalar,
    Matrix,
    Vector,
    RVector,
    CVector,
    rv,
    cv,
    rv2cv,
    cv2rv,
    rv2v,
    cv2v,
  )
where

import Data.Tensor.Shape
import Data.Tensor.Source
import GHC.TypeLits (KnownNat)

type Scalar r e = Tensor r Z e

type Matrix r m n e = Tensor r (m >< n >< Z) e

type Vector r m e = Tensor r (m >< Z) e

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
