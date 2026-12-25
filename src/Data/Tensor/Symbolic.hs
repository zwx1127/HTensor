{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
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
    selectPosScalar,
    relu,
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
    permute,
    sliceAxis,
    slice2D,
    broadcastRow,
    broadcastCol,
    broadcastScalar,
    expandAxis,
    scaleTensor,
    row,
    column,
    rowAt,
    columnAt,
    diagonal,
    sumAll,
    maxAll,
    minAll,
    sumAxis,
    maxAxis,
    minAxis,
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
    batchedMatmul,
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
import GHC.TypeLits (CmpNat, KnownNat, natVal, type (+), type (<=))

{-# INLINE lit #-}
lit :: e -> Exp e
lit = ELit

{-# INLINE maxScalar #-}
maxScalar :: Exp e -> Exp e -> Exp e
maxScalar = EMax

{-# INLINE minScalar #-}
minScalar :: Exp e -> Exp e -> Exp e
minScalar = EMin

-- | Branchless positive selector: @selectPosScalar c a b@ evaluates to @a@ when @c > 0@, else @b@.
{-# INLINE selectPosScalar #-}
selectPosScalar :: Exp e -> Exp e -> Exp e -> Exp e
selectPosScalar = ESelectPos

-- | Rectified linear unit: @relu x = maxScalar x 0@.
{-# INLINE relu #-}
relu :: (Num e) => Exp e -> Exp e
relu x = EMax x (ELit 0)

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

-- | Zero-copy N-dimensional axis permutation checked at compile time via 'ValidPerm'.
{-# INLINE permute #-}
permute ::
  forall perm sh e.
  (Shape sh, Shape (PermuteShape perm sh), ValidPerm perm sh) =>
  Tensor E sh e ->
  Tensor E (PermuteShape perm sh) e
permute = EPermute (natVals (Proxy @perm))

-- | Zero-copy N-dimensional slice along axis @ax@ of @[start .. start + len - 1]@.
{-# INLINE sliceAxis #-}
sliceAxis ::
  forall ax start len sh e.
  ( Shape sh,
    Shape (ReplaceAxis ax len sh),
    KnownNat ax,
    KnownNat start,
    KnownNat len,
    CmpNat ax (Rank sh) ~ 'LT,
    (start + len) <= AxisDim ax sh
  ) =>
  Tensor E sh e ->
  Tensor E (ReplaceAxis ax len sh) e
sliceAxis =
  ESliceAxis
    (fromIntegral (natVal (Proxy @ax)))
    (fromIntegral (natVal (Proxy @start)))
    (fromIntegral (natVal (Proxy @len)))

-- | Zero-copy 2D submatrix slice @[r0 .. r0 + rLen - 1, c0 .. c0 + cLen - 1]@.
-- Composes directly into BLAS/cuBLAS @offset + lda@ with zero copy.
{-# INLINE slice2D #-}
slice2D ::
  forall r0 rLen c0 cLen m n e.
  ( KnownNat r0,
    KnownNat rLen,
    KnownNat c0,
    KnownNat cLen,
    KnownNat m,
    KnownNat n,
    (r0 + rLen) <= m,
    (c0 + cLen) <= n
  ) =>
  Matrix E m n e ->
  Matrix E rLen cLen e
slice2D = sliceAxis @1 @c0 @cLen . sliceAxis @0 @r0 @rLen

{-# INLINE broadcastRow #-}
broadcastRow :: (KnownNat m, KnownNat n) => Vector E n e -> Matrix E m n e
broadcastRow = EBroadcastRow

{-# INLINE broadcastCol #-}
broadcastCol :: (KnownNat m, KnownNat n) => Vector E m e -> Matrix E m n e
broadcastCol = EBroadcastCol

{-# INLINE broadcastScalar #-}
broadcastScalar :: (Shape sh) => Scalar E e -> Tensor E sh e
broadcastScalar = EBroadcastScalar

-- | Zero-copy N-dimensional broadcast inserting an axis of extent @newD@ at position @ax@
-- (exact algebraic adjoint of 'sumAxis').
{-# INLINE expandAxis #-}
expandAxis ::
  forall ax newD sh e.
  ( Shape sh,
    Shape (InsertAxis ax newD sh),
    KnownNat ax,
    KnownNat newD,
    ax <= Rank sh
  ) =>
  Tensor E sh e ->
  Tensor E (InsertAxis ax newD sh) e
expandAxis =
  EExpandAxis
    (fromIntegral (natVal (Proxy @ax)))
    (fromIntegral (natVal (Proxy @newD)))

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

-- | Full maximum reduction (compile-time proof that tensor is non-empty).
{-# INLINE maxAll #-}
maxAll :: (Shape sh, CmpNat 0 (Size sh) ~ 'LT) => Tensor E sh e -> Scalar E e
maxAll = EReduceAll SymMax

-- | Full minimum reduction (compile-time proof that tensor is non-empty).
{-# INLINE minAll #-}
minAll :: (Shape sh, CmpNat 0 (Size sh) ~ 'LT) => Tensor E sh e -> Scalar E e
minAll = EReduceAll SymMin

-- | Sum reduction along compile-time verified axis @ax@.
{-# INLINE sumAxis #-}
sumAxis ::
  forall ax sh e.
  (Shape sh, Shape (RemoveAxis ax sh), KnownNat ax, CmpNat ax (Rank sh) ~ 'LT) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
sumAxis = EReduceAxis SymSum (fromIntegral (natVal (Proxy @ax)))

-- | Maximum reduction along compile-time verified non-empty axis @ax@.
{-# INLINE maxAxis #-}
maxAxis ::
  forall ax sh e.
  ( Shape sh,
    Shape (RemoveAxis ax sh),
    KnownNat ax,
    CmpNat ax (Rank sh) ~ 'LT,
    CmpNat 0 (AxisDim ax sh) ~ 'LT
  ) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
maxAxis = EReduceAxis SymMax (fromIntegral (natVal (Proxy @ax)))

-- | Minimum reduction along compile-time verified non-empty axis @ax@.
{-# INLINE minAxis #-}
minAxis ::
  forall ax sh e.
  ( Shape sh,
    Shape (RemoveAxis ax sh),
    KnownNat ax,
    CmpNat ax (Rank sh) ~ 'LT,
    CmpNat 0 (AxisDim ax sh) ~ 'LT
  ) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
minAxis = EReduceAxis SymMin (fromIntegral (natVal (Proxy @ax)))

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

-- | Column-major strided-batched matrix multiplication: @(m x p x b) * (p x n x b) -> (m x n x b)@.
{-# INLINE batchedMatmul #-}
batchedMatmul :: (KnownNat m, KnownNat p, KnownNat n, KnownNat b) => BatchedMatrix E m p b e -> BatchedMatrix E p n b e -> BatchedMatrix E m n b e
batchedMatmul = EBatchedMatMul

{-# INLINE (|⋅|) #-}
(|⋅|) :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
(|⋅|) = dot

{-# INLINE dot #-}
dot :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
dot r c = sumAll (rv2v r |⊙| cv2v c)

{-# INLINE trace #-}
trace :: (KnownNat n) => Matrix E n n e -> Scalar E e
trace = ESumAll . EDiag

{-# INLINE normSq #-}
normSq :: (KnownNat n, Num e) => Vector E n e -> Scalar E e
normSq v = letTensor v $ \v' -> ESumAll (v' |⊙| v')

{-# INLINE norm #-}
norm :: (KnownNat n, Floating e) => Vector E n e -> Scalar E e
norm v = mapTensor sqrt (normSq v)
