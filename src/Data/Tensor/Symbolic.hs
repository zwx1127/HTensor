{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Symbolic
  ( E,
    Tensor,
    InputId (..),
    Exp (..),
    lit,
    maxScalar,
    minScalar,
    input,
    input0,
    input1,
    input2,
    input3,
    constTensor,
    letTensor,
    zeroETensor,
    oneETensor,
    mapTensor,
    zipWithTensor,
    transpose,
    broadcastRow,
    broadcastCol,
    broadcastScalar,
    scaleTensor,
    row,
    column,
    rowAt,
    columnAt,
    diagonal,
    sumAll,
    (|+|),
    (|-|),
    (|⊙|),
    (|/|),
    (|*|),
    (.*|),
    (|*.),
    (|⋅|),
    scalarMul,
    mulScalar,
    matplus,
    matminus,
    hadamard,
    matdiv,
    matmul,
    dot,
    trace,
    normSq,
    norm,
  )
where

import Data.Proxy (Proxy (..))
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable (S)
import Data.Tensor.Symbolic.Internal
import Foreign.Storable (Storable)
import GHC.TypeLits (CmpNat, KnownNat, natVal)

{-# INLINE lit #-}
lit :: e -> Exp e
lit = ELit

{-# INLINE maxScalar #-}
maxScalar :: Exp e -> Exp e -> Exp e
maxScalar = EMax

{-# INLINE minScalar #-}
minScalar :: Exp e -> Exp e -> Exp e
minScalar = EMin

{-# INLINE input #-}
input :: (Shape sh) => Int -> Tensor E sh e
input = EInput . InputId

{-# INLINE input0 #-}
input0 :: (Shape sh) => Tensor E sh e
input0 = input 0

{-# INLINE input1 #-}
input1 :: (Shape sh) => Tensor E sh e
input1 = input 1

{-# INLINE input2 #-}
input2 :: (Shape sh) => Tensor E sh e
input2 = input 2

{-# INLINE input3 #-}
input3 :: (Shape sh) => Tensor E sh e
input3 = input 3

{-# INLINE constTensor #-}
constTensor :: (Shape sh, Storable e) => Tensor S sh e -> Tensor E sh e
constTensor = EConst

{-# INLINE letTensor #-}
letTensor :: (Shape sh1, Shape sh2) => Tensor E sh1 e -> (Tensor E sh1 e -> Tensor E sh2 e) -> Tensor E sh2 e
letTensor = ELet

{-# INLINE zeroETensor #-}
zeroETensor :: (Num e, Shape sh) => Tensor E sh e
zeroETensor = repeatTensor 0

{-# INLINE oneETensor #-}
oneETensor :: (Num e, Shape sh) => Tensor E sh e
oneETensor = repeatTensor 1

{-# INLINE mapTensor #-}
mapTensor :: (Shape sh) => (Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e
mapTensor = EMap

{-# INLINE zipWithTensor #-}
zipWithTensor :: (Shape sh) => (Exp e -> Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e -> Tensor E sh e
zipWithTensor = EZipWith

{-# INLINE transpose #-}
transpose :: (KnownNat m, KnownNat n) => Matrix E m n e -> Matrix E n m e
transpose = ETranspose

{-# INLINE broadcastRow #-}
broadcastRow :: (KnownNat m, KnownNat n) => Vector E n e -> Matrix E m n e
broadcastRow = EBroadcastRow

{-# INLINE broadcastCol #-}
broadcastCol :: (KnownNat m, KnownNat n) => Vector E m e -> Matrix E m n e
broadcastCol = EBroadcastCol

{-# INLINE broadcastScalar #-}
broadcastScalar :: (Shape sh) => Scalar E e -> Tensor E sh e
broadcastScalar = EBroadcastScalar

{-# INLINE scaleTensor #-}
scaleTensor :: (Shape sh, Num e) => Scalar E e -> Tensor E sh e -> Tensor E sh e
scaleTensor s arr = broadcastScalar s |⊙| arr

{-# INLINE row #-}
row :: (KnownNat m, KnownNat n) => Matrix E m n e -> Int -> Vector E n e
row arr i = ERow i arr

{-# INLINE column #-}
column :: (KnownNat m, KnownNat n) => Matrix E m n e -> Int -> Vector E m e
column arr j = ECol j arr

{-# INLINE rowAt #-}
rowAt ::
  forall i m n e.
  (KnownNat i, KnownNat m, KnownNat n, CmpNat i m ~ 'LT) =>
  Matrix E m n e ->
  Vector E n e
rowAt arr = ERow (fromIntegral (natVal (Proxy @i))) arr

{-# INLINE columnAt #-}
columnAt ::
  forall j m n e.
  (KnownNat j, KnownNat m, KnownNat n, CmpNat j n ~ 'LT) =>
  Matrix E m n e ->
  Vector E m e
columnAt arr = ECol (fromIntegral (natVal (Proxy @j))) arr

{-# INLINE diagonal #-}
diagonal :: (KnownNat n) => Matrix E n n e -> Vector E n e
diagonal = EDiag

{-# INLINE sumAll #-}
sumAll :: (Shape sh) => Tensor E sh e -> Scalar E e
sumAll = ESumAll

infixl 6 |+|, |-|

infixl 7 |*|, |⊙|, |/|, .*|, |*., |⋅|

{-# INLINE (|+|) #-}
(|+|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|+|) = matplus

{-# INLINE matplus #-}
matplus :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
matplus = EZipWith (+)

{-# INLINE (|-|) #-}
(|-|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|-|) = matminus

{-# INLINE matminus #-}
matminus :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
matminus = EZipWith (-)

{-# INLINE (|⊙|) #-}
(|⊙|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|⊙|) = hadamard

{-# INLINE hadamard #-}
hadamard :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
hadamard = EZipWith (*)

{-# INLINE (|/|) #-}
(|/|) :: (Shape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|/|) = matdiv

{-# INLINE matdiv #-}
matdiv :: (Shape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
matdiv = EZipWith (/)

{-# INLINE (.*|) #-}
(.*|) :: (Shape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
(.*|) = scalarMul

{-# INLINE scalarMul #-}
scalarMul :: (Shape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
scalarMul c = EMap (ELit c *)

{-# INLINE (|*.) #-}
(|*.) :: (Shape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
(|*.) = mulScalar

{-# INLINE mulScalar #-}
mulScalar :: (Shape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
mulScalar arr c = EMap (* ELit c) arr

{-# INLINE (|*|) #-}
(|*|) :: (KnownNat m, KnownNat p, KnownNat n) => Matrix E m p e -> Matrix E p n e -> Matrix E m n e
(|*|) = matmul

{-# INLINE matmul #-}
matmul :: (KnownNat m, KnownNat p, KnownNat n) => Matrix E m p e -> Matrix E p n e -> Matrix E m n e
matmul = EMatMul

{-# INLINE (|⋅|) #-}
(|⋅|) :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
(|⋅|) = dot

{-# INLINE dot #-}
dot :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
dot r c = unsafeReshape (r |*| c)

{-# INLINE trace #-}
trace :: (KnownNat n) => Matrix E n n e -> Scalar E e
trace = ESumAll . EDiag

{-# INLINE normSq #-}
normSq :: (KnownNat n, Num e) => Vector E n e -> Scalar E e
normSq v = letTensor v $ \v' -> ESumAll (v' |⊙| v')

{-# INLINE norm #-}
norm :: (KnownNat n, Floating e) => Vector E n e -> Scalar E e
norm v = mapTensor sqrt (normSq v)
