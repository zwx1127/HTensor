{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Source.Vector
  ( V,
    Tensor (..),
    zeroVTensor,
    oneVTensor,
  )
where

import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Vector as V

data V

instance TensorRepr V where
  data Tensor V sh e where
    TVector :: (Shape sh) => !(V.Vector e) -> Tensor V sh e

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor V sh1 e -> Tensor V sh2 e
  reshape (TVector vec) = TVector @sh2 vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2) => Tensor V sh1 e -> Tensor V sh2 e
  unsafeReshape (TVector vec) = TVector @sh2 vec

instance Fillable V e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor V sh e
  repeatTensor x = TVector @sh (V.replicate (size (Proxy @sh)) x)

instance Source V e where
  {-# INLINE linearIndex #-}
  linearIndex (TVector vec) ix = vec V.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TVector vec) ix = vec `V.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor V sh e
  fromList xs =
    let n = size (Proxy @sh)
        elems = exactList "Data.Tensor.Source.Vector.fromList" n (shapeToString (Proxy @sh)) xs
     in TVector @sh (V.fromListN n elems)

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor V sh e
  generate f =
    let f' = f . fromIndex (Proxy @sh)
     in TVector @sh (V.generate (size (Proxy @sh)) f')

  {-# INLINE seqTensor #-}
  seqTensor (TVector vec) x = vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (Shape sh, Show e) => Tensor V sh e -> String
  tensorToString (TVector vec) = "(" ++ shapeToString (Proxy @sh) ++ ") " ++ show vec

{-# INLINE zeroVTensor #-}
zeroVTensor :: (Num e, Shape sh) => Tensor V sh e
zeroVTensor = repeatTensor 0

{-# INLINE oneVTensor #-}
oneVTensor :: (Num e, Shape sh) => Tensor V sh e
oneVTensor = repeatTensor 1
