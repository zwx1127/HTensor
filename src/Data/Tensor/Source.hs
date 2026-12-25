{-# LANGUAGE ConstraintKinds #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE EmptyDataDecls #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Source
  ( Layout (..),
    TensorRepr (..),
    Fillable (..),
    Source (..),
    fromListWith,
    zeroTensor,
    oneTensor,
    exactList,
  )
where

import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import qualified Data.Vector as V

-- | Linearization order for flat list tensor construction.
data Layout
  = ColMajor
  | RowMajor
  deriving (Eq, Ord, Show)

class TensorRepr (r :: Type) where
  data Tensor r sh e

  {-# INLINE extent #-}
  extent :: forall sh e. (Shape sh) => Tensor r sh e -> Proxy sh
  extent _ = Proxy @sh

  reshape :: (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor r sh1 e -> Tensor r sh2 e

  unsafeReshape :: (Shape sh1, Shape sh2) => Tensor r sh1 e -> Tensor r sh2 e

class TensorRepr r => Fillable (r :: Type) e where
  repeatTensor :: (Shape sh) => e -> Tensor r sh e

class (TensorRepr r, Fillable r e) => Source (r :: Type) e where
  (!), (!?), index, unsafeIndex :: forall sh. (Shape sh) => Tensor r sh e -> Index sh -> e
  {-# INLINE (!) #-}
  (!) = index
  {-# INLINE (!?) #-}
  (!?) = unsafeIndex
  {-# INLINE index #-}
  index ts ix = ts `linearIndex` toIndex (Proxy @sh) ix
  {-# INLINE unsafeIndex #-}
  unsafeIndex ts ix = ts `unsafeLinearIndex` toIndex (Proxy @sh) ix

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
  let n = size (Proxy @sh)
      elems = exactList "Data.Tensor.Source.fromListWith" n (shapeToString (Proxy @sh)) xs
      vec = V.fromListN n elems
   in generate $ \ix -> vec `V.unsafeIndex` toRowMajorIndex (Proxy @sh) ix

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
