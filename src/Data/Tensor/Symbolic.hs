{-# LANGUAGE AllowAmbiguousTypes #-}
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

module Data.Tensor.Symbolic
  ( E,
    Tensor (..),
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
import Data.Tensor.Source.Storable
import Foreign.Storable (Storable)
import GHC.TypeLits (CmpNat, KnownNat, natVal)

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

{-# INLINE lit #-}
lit :: e -> Exp e
lit = ELit

{-# INLINE maxScalar #-}
maxScalar :: Exp e -> Exp e -> Exp e
maxScalar = EMax

{-# INLINE minScalar #-}
minScalar :: Exp e -> Exp e -> Exp e
minScalar = EMin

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
