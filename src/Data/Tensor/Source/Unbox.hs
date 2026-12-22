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

module Data.Tensor.Source.Unbox
  ( U,
    Tensor (..),
    zeroUTensor,
    oneUTensor,
  )
where

import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Vector.Unboxed as U

data U

instance TensorRepr U where
  data Tensor U sh e where
    TUnbox :: (Shape sh) => !(U.Vector e) -> Tensor U sh e

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor U sh1 e -> Tensor U sh2 e
  reshape (TUnbox vec) = TUnbox @sh2 vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2) => Tensor U sh1 e -> Tensor U sh2 e
  unsafeReshape (TUnbox vec) = TUnbox @sh2 vec

instance U.Unbox e => Fillable U e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor U sh e
  repeatTensor x = TUnbox @sh (U.replicate (size (Proxy @sh)) x)

instance U.Unbox e => Source U e where
  {-# INLINE linearIndex #-}
  linearIndex (TUnbox vec) ix = vec U.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TUnbox vec) ix = vec `U.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor U sh e
  fromList xs =
    let n = size (Proxy @sh)
        elems = exactList "Data.Tensor.Source.Unbox.fromList" n (shapeToString (Proxy @sh)) xs
     in TUnbox @sh (U.fromListN n elems)

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor U sh e
  generate f =
    let f' = f . fromIndex (Proxy @sh)
     in TUnbox @sh (U.generate (size (Proxy @sh)) f')

  {-# INLINE seqTensor #-}
  seqTensor (TUnbox vec) x = vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (Shape sh, Show e) => Tensor U sh e -> String
  tensorToString (TUnbox vec) = "(" ++ shapeToString (Proxy @sh) ++ ") " ++ show vec

{-# INLINE zeroUTensor #-}
zeroUTensor :: (U.Unbox e, Num e, Shape sh) => Tensor U sh e
zeroUTensor = repeatTensor 0

{-# INLINE oneUTensor #-}
oneUTensor :: (U.Unbox e, Num e, Shape sh) => Tensor U sh e
oneUTensor = repeatTensor 1
