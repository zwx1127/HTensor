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

module Data.Tensor.Source.Storable
  ( S,
    Tensor (..),
    MTensor (..),
    MMatrix,
    MVector,
    newTensor,
    freeze,
    unsafeFreeze,
    fromStorableVector,
    toStorableVector,
    unsafeWithTensor,
    fromSource,
    fromUnbox,
    toUnbox,
    zeroSTensor,
    oneSTensor,
  )
where

import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import qualified Data.Vector.Unboxed as U
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

data S

instance TensorRepr S where
  data Tensor S sh e where
    TStorable :: (Shape sh) => !(VS.Vector e) -> Tensor S sh e

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor S sh1 e -> Tensor S sh2 e
  reshape (TStorable vec) = TStorable @sh2 vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2) => Tensor S sh1 e -> Tensor S sh2 e
  unsafeReshape (TStorable vec) = TStorable @sh2 vec

instance Storable e => Fillable S e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor S sh e
  repeatTensor x = TStorable @sh (VS.replicate (size (Proxy @sh)) x)

instance Storable e => Source S e where
  {-# INLINE linearIndex #-}
  linearIndex (TStorable vec) ix = vec VS.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TStorable vec) ix = vec `VS.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor S sh e
  fromList xs =
    let n = size (Proxy @sh)
        v = VS.fromListN n xs
     in if VS.length v == n
          then TStorable @sh v
          else
            error $
              "Data.Tensor.Source.Storable.fromList: expected "
                ++ show n
                ++ " elements for shape "
                ++ shapeToString (Proxy @sh)
                ++ ", got "
                ++ show (VS.length v)

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor S sh e
  generate f =
    let f' = f . fromIndex (Proxy @sh)
     in TStorable @sh (VS.generate (size (Proxy @sh)) f')

  {-# INLINE seqTensor #-}
  seqTensor (TStorable vec) x = vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (Shape sh, Show e) => Tensor S sh e -> String
  tensorToString (TStorable vec) = "(" ++ shapeToString (Proxy @sh) ++ ") " ++ show vec

newtype MTensor sh e = MTensor {unMTensor :: VSM.IOVector e}

type MMatrix m n e = MTensor (m >< n >< Z) e

type MVector m e = MTensor (m >< Z) e

{-# INLINE newTensor #-}
newTensor :: forall sh e. (Shape sh, Storable e) => IO (MTensor sh e)
newTensor = MTensor <$> VSM.new (size (Proxy @sh))

{-# INLINE freeze #-}
freeze :: forall sh e. (Shape sh, Storable e) => MTensor sh e -> IO (Tensor S sh e)
freeze (MTensor mv) = TStorable @sh <$> VS.freeze mv

{-# INLINE unsafeFreeze #-}
unsafeFreeze :: forall sh e. (Shape sh, Storable e) => MTensor sh e -> IO (Tensor S sh e)
unsafeFreeze (MTensor mv) = TStorable @sh <$> VS.unsafeFreeze mv

{-# INLINE fromStorableVector #-}
fromStorableVector :: forall sh e. (Shape sh, Storable e) => VS.Vector e -> Tensor S sh e
fromStorableVector vec
  | VS.length vec == n = TStorable @sh vec
  | otherwise =
      error $
        "fromStorableVector: expected length "
          ++ show n
          ++ " for shape "
          ++ shapeToString (Proxy @sh)
          ++ ", got "
          ++ show (VS.length vec)
  where
    n = size (Proxy @sh)

{-# INLINE toStorableVector #-}
toStorableVector :: Tensor S sh e -> VS.Vector e
toStorableVector (TStorable vec) = vec

{-# INLINE unsafeWithTensor #-}
unsafeWithTensor :: (Storable e) => Tensor S sh e -> (Ptr e -> IO a) -> IO a
unsafeWithTensor (TStorable vec) = VS.unsafeWith vec

{-# INLINE fromSource #-}
fromSource :: forall r sh e. (Source r e, Shape sh, Storable e) => Tensor r sh e -> Tensor S sh e
fromSource t = TStorable @sh (VS.generate (size (Proxy @sh)) (unsafeLinearIndex t))

{-# INLINE fromUnbox #-}
fromUnbox :: forall sh e. (Shape sh, U.Unbox e, Storable e) => Tensor UT.U sh e -> Tensor S sh e
fromUnbox (UT.TUnbox uvec) = TStorable @sh (VS.convert uvec)

{-# INLINE toUnbox #-}
toUnbox :: forall sh e. (Shape sh, U.Unbox e, Storable e) => Tensor S sh e -> Tensor UT.U sh e
toUnbox (TStorable svec) = UT.TUnbox @sh (VS.convert svec)

{-# INLINE zeroSTensor #-}
zeroSTensor :: (Storable e, Num e, Shape sh) => Tensor S sh e
zeroSTensor = repeatTensor 0

{-# INLINE oneSTensor #-}
oneSTensor :: (Storable e, Num e, Shape sh) => Tensor S sh e
oneSTensor = repeatTensor 1
