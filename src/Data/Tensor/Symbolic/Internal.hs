{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Symbolic.Internal
  ( E,
    Tensor (..),
    InputId (..),
    Exp (..),
  )
where

import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Foreign.Storable (Storable)
import GHC.TypeLits (KnownNat)

data Exp e
  = ELit !e
  | EVar !Int
  | ENeg !(Exp e)
  | EAbs !(Exp e)
  | ESignum !(Exp e)
  | EAdd !(Exp e) !(Exp e)
  | ESub !(Exp e) !(Exp e)
  | EMul !(Exp e) !(Exp e)
  | EDiv !(Exp e) !(Exp e)
  | EExp !(Exp e)
  | ELog !(Exp e)
  | ESqrt !(Exp e)
  | ESin !(Exp e)
  | ECos !(Exp e)
  | ETanh !(Exp e)
  | EPow !(Exp e) !(Exp e)
  | EMax !(Exp e) !(Exp e)
  | EMin !(Exp e) !(Exp e)
  deriving (Eq, Ord, Show)

instance Num e => Num (Exp e) where
  (+) = EAdd
  (-) = ESub
  (*) = EMul
  negate = ENeg
  abs = EAbs
  signum = ESignum
  fromInteger = ELit . fromInteger

instance Fractional e => Fractional (Exp e) where
  (/) = EDiv
  fromRational = ELit . fromRational

instance Floating e => Floating (Exp e) where
  pi = ELit pi
  exp = EExp
  log = ELog
  sqrt = ESqrt
  (**) = EPow
  sin = ESin
  cos = ECos
  tanh = ETanh
  asin _ = error "Exp.asin is not supported"
  acos _ = error "Exp.acos is not supported"
  atan _ = error "Exp.atan is not supported"
  sinh x = (exp x - exp (negate x)) / 2
  cosh x = (exp x + exp (negate x)) / 2
  asinh x = log (x + sqrt (x * x + 1))
  acosh x = log (x + sqrt (x * x - 1))
  atanh x = 0.5 * log ((1 + x) / (1 - x))

data E

newtype InputId = InputId {unInputId :: Int}
  deriving (Eq, Ord, Show)

instance TensorRepr E where
  data Tensor E sh e where
    EInput :: (Shape sh) => !InputId -> Tensor E sh e
    EConst :: (Shape sh, Storable e) => !(Tensor S sh e) -> Tensor E sh e
    EFill :: (Shape sh) => !(Exp e) -> Tensor E sh e
    EMap :: (Shape sh) => !(Exp e -> Exp e) -> !(Tensor E sh e) -> Tensor E sh e
    EZipWith :: (Shape sh) => !(Exp e -> Exp e -> Exp e) -> !(Tensor E sh e) -> !(Tensor E sh e) -> Tensor E sh e
    ETranspose :: (KnownNat m, KnownNat n) => !(Matrix E m n e) -> Matrix E n m e
    EBroadcastRow :: (KnownNat m, KnownNat n) => !(Vector E n e) -> Matrix E m n e
    EBroadcastCol :: (KnownNat m, KnownNat n) => !(Vector E m e) -> Matrix E m n e
    EBroadcastScalar :: (Shape sh) => !(Scalar E e) -> Tensor E sh e
    EReshape :: (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => !(Tensor E sh1 e) -> Tensor E sh2 e
    EView :: (Shape sh1, Shape sh2) => !(Tensor E sh1 e) -> Tensor E sh2 e
    EMatMul :: (KnownNat m, KnownNat p, KnownNat n) => !(Matrix E m p e) -> !(Matrix E p n e) -> Matrix E m n e
    ERow :: (KnownNat m, KnownNat n) => !Int -> !(Matrix E m n e) -> Vector E n e
    ECol :: (KnownNat m, KnownNat n) => !Int -> !(Matrix E m n e) -> Vector E m e
    EDiag :: (KnownNat n) => !(Matrix E n n e) -> Vector E n e
    ESumAll :: (Shape sh) => !(Tensor E sh e) -> Scalar E e
    ELet :: (Shape sh1, Shape sh2) => !(Tensor E sh1 e) -> (Tensor E sh1 e -> Tensor E sh2 e) -> Tensor E sh2 e
    ERef :: (Shape sh) => !Int -> Tensor E sh e

  {-# INLINE reshape #-}
  reshape = EReshape

  {-# INLINE unsafeReshape #-}
  unsafeReshape = EView

instance Fillable E e where
  {-# INLINE repeatTensor #-}
  repeatTensor = EFill . ELit
