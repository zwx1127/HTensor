{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# OPTIONS_GHC -Wno-orphans #-}

module Data.Tensor.Symbolic
  ( -- * Symbolic Tensor & Scalar AST
    E,
    Tensor,
    Exp,
    lit,
    maxScalar,
    minScalar,
    selectGt,
    selectPos,
    relu,

    -- * Constants, Let-Sharing & N-ary Applicative Pointwise Fusion
    constTensor,
    letTensor,
    zeroETensor,
    oneETensor,
    Pointwise,
    pw,
    runPointwise,
    fillTensor,
    mapTensor,
    zipWithTensor,
    zipWith3Tensor,
    zipWith4Tensor,
    whereGt,
    wherePos,

    -- * Compile-Time Shape-Checked Views & Scatters
    transpose,
    permute,
    sliceAxis,
    slice2D,
    padAxis,
    pad2D,
    concatAxis,
    im2col,
    broadcastRow,
    broadcastCol,
    broadcastScalar,
    expandAxis,
    scaleTensor,
    rowAt,
    columnAt,
    diagonal,
    fromDiagonal,

    -- * Reductions (Numeric & Named @#axis@ Labels)
    sumAll,
    maxAll,
    minAll,
    sumAxis,
    maxAxis,
    minAxis,
    sumNamed,
    maxNamed,
    minNamed,

    -- * Tensor Arithmetic & Unified N-D Contractions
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
    addTensor,
    subTensor,
    hadamard,
    divTensor,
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
import GHC.TypeLits (CmpNat, KnownNat, Nat, natVal, type (*), type (+), type (<=))

-- ============================================================================
-- Standard Num / Fractional / Floating Instances on Fixed-Shape Tensor E
-- ============================================================================

instance (Shape sh, Num e) => Num (Tensor E sh e) where
  {-# INLINE (+) #-}
  (+) = zipWithTensor (+)
  {-# INLINE (-) #-}
  (-) = zipWithTensor (-)
  {-# INLINE (*) #-}
  (*) = zipWithTensor (*)
  {-# INLINE negate #-}
  negate = mapTensor negate
  {-# INLINE abs #-}
  abs = mapTensor abs
  {-# INLINE signum #-}
  signum = mapTensor signum
  {-# INLINE fromInteger #-}
  fromInteger n = EPointwise (ELit (fromInteger n)) []

instance (Shape sh, Fractional e) => Fractional (Tensor E sh e) where
  {-# INLINE (/) #-}
  (/) = zipWithTensor (/)
  {-# INLINE fromRational #-}
  fromRational r = EPointwise (ELit (fromRational r)) []

instance (Shape sh, Floating e) => Floating (Tensor E sh e) where
  {-# INLINE pi #-}
  pi = EPointwise (ELit pi) []
  {-# INLINE exp #-}
  exp = mapTensor exp
  {-# INLINE log #-}
  log = mapTensor log
  {-# INLINE sqrt #-}
  sqrt = mapTensor sqrt
  {-# INLINE (**) #-}
  (**) = zipWithTensor (**)
  {-# INLINE sin #-}
  sin = mapTensor sin
  {-# INLINE cos #-}
  cos = mapTensor cos
  {-# INLINE tanh #-}
  tanh = mapTensor tanh
  {-# INLINE asin #-}
  asin = mapTensor asin
  {-# INLINE acos #-}
  acos = mapTensor acos
  {-# INLINE atan #-}
  atan = mapTensor atan
  {-# INLINE sinh #-}
  sinh = mapTensor sinh
  {-# INLINE cosh #-}
  cosh = mapTensor cosh
  {-# INLINE asinh #-}
  asinh = mapTensor asinh
  {-# INLINE acosh #-}
  acosh = mapTensor acosh
  {-# INLINE atanh #-}
  atanh = mapTensor atanh

-- ============================================================================
-- Scalar & Applicative N-ary Pointwise Combinators
-- ============================================================================

{-# INLINE lit #-}
lit :: e -> Exp e
lit = ELit

{-# INLINE maxScalar #-}
maxScalar :: Exp e -> Exp e -> Exp e
maxScalar = EMax

{-# INLINE minScalar #-}
minScalar :: Exp e -> Exp e -> Exp e
minScalar = EMin

-- | Branchless order selector: @selectGt a b t f@ evaluates to @t@ when @a > b@, else @f@.
{-# INLINE selectGt #-}
selectGt :: Exp e -> Exp e -> Exp e -> Exp e -> Exp e
selectGt = ESelectGt

-- | Branchless positive selector: @selectPos c t f@ evaluates to @t@ when @c > 0@, else @f@.
{-# INLINE selectPos #-}
selectPos :: (Num e) => Exp e -> Exp e -> Exp e -> Exp e
selectPos c = ESelectGt c (ELit 0)

-- | Rectified linear unit: @relu x = maxScalar x 0@.
{-# INLINE relu #-}
relu :: (Num e) => Exp e -> Exp e
relu x = EMax x (ELit 0)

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

-- | Applicative functor for arbitrary-arity fused pointwise kernels over 'Tensor E sh e':
--
-- @
-- runPointwise ((\a b c d g -> a * b + c - d / g) \<$\> pw t1 \<*\> pw t2 \<*\> pw t3 \<*\> pw t4 \<*\> pw t5)
-- @
--
-- lowers directly into a single 5-input 'EPointwise' IR node with zero intermediate tensors.
newtype Pointwise (sh :: [Nat]) e a
  = Pointwise (Int -> ([Tensor E sh e] -> [Tensor E sh e], a, Int))

instance Functor (Pointwise sh e) where
  {-# INLINE fmap #-}
  fmap f (Pointwise g) = Pointwise $ \k ->
    let (dl, x, k') = g k
     in (dl, f x, k')

instance Applicative (Pointwise sh e) where
  {-# INLINE pure #-}
  pure x = Pointwise $ \k -> (id, x, k)
  {-# INLINE (<*>) #-}
  Pointwise gf <*> Pointwise gx = Pointwise $ \k0 ->
    let (dl1, f, k1) = gf k0
        (dl2, x, k2) = gx k1
     in (dl1 . dl2, f x, k2)

-- | Lift a symbolic tensor into an 'Applicative' 'Pointwise' kernel argument.
{-# INLINE pw #-}
pw :: Tensor E sh e -> Pointwise sh e (Exp e)
pw t = Pointwise $ \k -> ((t :), EVar k, k + 1)

-- | Materialize an arbitrary-arity 'Pointwise' expression into a single fused 'Tensor E'.
{-# INLINE runPointwise #-}
runPointwise :: (Shape sh) => Pointwise sh e (Exp e) -> Tensor E sh e
runPointwise (Pointwise g) =
  let (dl, expr, _) = g 0
   in EPointwise expr (dl [])

{-# INLINE fillTensor #-}
fillTensor :: (Shape sh) => Exp e -> Tensor E sh e
fillTensor s = EPointwise s []

{-# INLINE mapTensor #-}
mapTensor :: (Shape sh) => (Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e
mapTensor f a = EPointwise (f (EVar 0)) [a]

{-# INLINE zipWithTensor #-}
zipWithTensor :: (Shape sh) => (Exp e -> Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e -> Tensor E sh e
zipWithTensor f a b = EPointwise (f (EVar 0) (EVar 1)) [a, b]

{-# INLINE zipWith3Tensor #-}
zipWith3Tensor ::
  (Shape sh) =>
  (Exp e -> Exp e -> Exp e -> Exp e) ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e
zipWith3Tensor f a b c = EPointwise (f (EVar 0) (EVar 1) (EVar 2)) [a, b, c]

{-# INLINE zipWith4Tensor #-}
zipWith4Tensor ::
  (Shape sh) =>
  (Exp e -> Exp e -> Exp e -> Exp e -> Exp e) ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e
zipWith4Tensor f a b c d = EPointwise (f (EVar 0) (EVar 1) (EVar 2) (EVar 3)) [a, b, c, d]

-- | Elementwise branchless order selector: @whereGt a b t f@ picks @t@ where @a > b@, else @f@.
{-# INLINE whereGt #-}
whereGt ::
  (Shape sh) =>
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e
whereGt = zipWith4Tensor ESelectGt

-- | Elementwise branchless positive selector: @wherePos cond t f@ picks @t@ where @cond > 0@, else @f@.
{-# INLINE wherePos #-}
wherePos :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e -> Tensor E sh e
wherePos = zipWith3Tensor selectPos

-- ============================================================================
-- Views & Scatters
-- ============================================================================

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

-- | Constant-value padding along axis @ax@ with @before@ elements before and @after@ elements after.
{-# INLINE padAxis #-}
padAxis ::
  forall ax before after sh e.
  ( Shape sh,
    Shape (PadAxisShape ax before after sh),
    KnownNat ax,
    KnownNat before,
    KnownNat after,
    CmpNat ax (Rank sh) ~ 'LT
  ) =>
  e ->
  Tensor E sh e ->
  Tensor E (PadAxisShape ax before after sh) e
padAxis =
  EPadAxis
    (fromIntegral (natVal (Proxy @ax)))
    (fromIntegral (natVal (Proxy @before)))
    (fromIntegral (natVal (Proxy @after)))

-- | Constant-value 2D matrix padding along rows and columns.
{-# INLINE pad2D #-}
pad2D ::
  forall rBefore rAfter cBefore cAfter m n e.
  ( KnownNat rBefore,
    KnownNat rAfter,
    KnownNat cBefore,
    KnownNat cAfter,
    KnownNat m,
    KnownNat n,
    KnownNat (rBefore + m + rAfter),
    KnownNat (cBefore + n + cAfter)
  ) =>
  e ->
  Matrix E m n e ->
  Matrix E (rBefore + m + rAfter) (cBefore + n + cAfter) e
pad2D fillVal = padAxis @1 @cBefore @cAfter fillVal . padAxis @0 @rBefore @rAfter fillVal

-- | Concatenate two N-dimensional tensors along axis @ax@ (all other axes statically checked equal).
{-# INLINE concatAxis #-}
concatAxis ::
  forall ax sh1 sh2 e.
  ( Shape sh1,
    Shape sh2,
    Shape (ConcatAxisShape ax sh1 sh2),
    KnownNat ax,
    Rank sh1 ~ Rank sh2,
    CmpNat ax (Rank sh1) ~ 'LT,
    RemoveAxis ax sh1 ~ RemoveAxis ax sh2
  ) =>
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E (ConcatAxisShape ax sh1 sh2) e
concatAxis = EConcatAxis (fromIntegral (natVal (Proxy @ax)))

-- | Type-safe 2D sliding-window patch extraction (@im2col@) lowered to a single
-- disjoint 'OpScatter' with exact 'col2im' reverse-mode AD adjoint.
{-# INLINE im2col #-}
im2col ::
  forall kH kW sH sW outH outW h w cIn batch e.
  (ValidIm2Col sH sW h w cIn batch kH kW outH outW) =>
  Tensor E '[h, w, cIn, batch] e ->
  BatchedMatrix E (outH * outW) (kH * kW * cIn) batch e
im2col =
  EIm2Col
    (fromIntegral (natVal (Proxy @kH)))
    (fromIntegral (natVal (Proxy @kW)))
    (fromIntegral (natVal (Proxy @sH)))
    (fromIntegral (natVal (Proxy @sW)))
    (fromIntegral (natVal (Proxy @outH)))
    (fromIntegral (natVal (Proxy @outW)))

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
scaleTensor s arr = broadcastScalar s * arr

-- | Compile-time bounds-checked row extraction (@0 <= i < m@).
{-# INLINE rowAt #-}
rowAt ::
  forall i m n e.
  (KnownNat i, KnownNat m, KnownNat n, CmpNat i m ~ 'LT) =>
  Matrix E m n e ->
  Vector E n e
rowAt = ERow (fromIntegral (natVal (Proxy @i)))

-- | Compile-time bounds-checked column extraction (@0 <= j < n@).
{-# INLINE columnAt #-}
columnAt ::
  forall j m n e.
  (KnownNat j, KnownNat m, KnownNat n, CmpNat j n ~ 'LT) =>
  Matrix E m n e ->
  Vector E m e
columnAt = ECol (fromIntegral (natVal (Proxy @j)))

{-# INLINE diagonal #-}
diagonal :: (KnownNat n) => Matrix E n n e -> Vector E n e
diagonal = EDiag

-- | Embed a length-@n@ vector onto the main diagonal of a zero-initialized @n x n@ matrix.
{-# INLINE fromDiagonal #-}
fromDiagonal :: (KnownNat n) => Vector E n e -> Matrix E n n e
fromDiagonal = EDiagMat

-- ============================================================================
-- Reductions (Numeric Axes & Named #axis Labels)
-- ============================================================================

{-# INLINE sumAll #-}
sumAll :: (Shape sh) => Tensor E sh e -> Scalar E e
sumAll = ESumAll

{-# INLINE maxAll #-}
maxAll :: (Shape sh, CmpNat 0 (Size sh) ~ 'LT) => Tensor E sh e -> Scalar E e
maxAll = EReduceAll SymMax

{-# INLINE minAll #-}
minAll :: (Shape sh, CmpNat 0 (Size sh) ~ 'LT) => Tensor E sh e -> Scalar E e
minAll = EReduceAll SymMin

{-# INLINE sumAxis #-}
sumAxis ::
  forall ax sh e.
  (ValidAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
sumAxis = EReduceAxis SymSum (fromIntegral (natVal (Proxy @ax)))

{-# INLINE maxAxis #-}
maxAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
maxAxis = EReduceAxis SymMax (fromIntegral (natVal (Proxy @ax)))

{-# INLINE minAxis #-}
minAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
minAxis = EReduceAxis SymMin (fromIntegral (natVal (Proxy @ax)))

-- | Sum reduction along a compile-time named axis label (e.g. @sumNamed \@'[\"row\", \"col\"] #col m@).
{-# INLINE sumNamed #-}
sumNamed ::
  forall names name sh e.
  (ValidNamedAxis names name sh) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
sumNamed _ = sumAxis @(LookupAxis name names)

-- | Maximum reduction along a compile-time named non-empty axis label.
{-# INLINE maxNamed #-}
maxNamed ::
  forall names name sh e.
  (ValidNamedNonEmptyAxis names name sh) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
maxNamed _ = maxAxis @(LookupAxis name names)

-- | Minimum reduction along a compile-time named non-empty axis label.
{-# INLINE minNamed #-}
minNamed ::
  forall names name sh e.
  (ValidNamedNonEmptyAxis names name sh) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
minNamed _ = minAxis @(LookupAxis name names)

-- ============================================================================
-- Operators & Unified 2D / 3D / N-D Matrix Contractions
-- ============================================================================

infixl 6 |+|, |-|

infixl 7 |*|, |⊙|, |/|, .*|, |*., |⋅|

{-# INLINE (|+|) #-}
(|+|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|+|) = addTensor

{-# INLINE addTensor #-}
addTensor :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
addTensor = zipWithTensor (+)

{-# INLINE (|-|) #-}
(|-|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|-|) = subTensor

{-# INLINE subTensor #-}
subTensor :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
subTensor = zipWithTensor (-)

{-# INLINE (|⊙|) #-}
(|⊙|) :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|⊙|) = hadamard

{-# INLINE hadamard #-}
hadamard :: (Shape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
hadamard = zipWithTensor (*)

{-# INLINE (|/|) #-}
(|/|) :: (Shape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|/|) = divTensor

{-# INLINE divTensor #-}
divTensor :: (Shape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
divTensor = zipWithTensor (/)

{-# INLINE (.*|) #-}
(.*|) :: (Shape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
(.*|) = scalarMul

{-# INLINE scalarMul #-}
scalarMul :: (Shape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
scalarMul c = mapTensor (ELit c *)

{-# INLINE (|*.) #-}
(|*.) :: (Shape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
(|*.) = mulScalar

{-# INLINE mulScalar #-}
mulScalar :: (Shape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
mulScalar arr c = mapTensor (* ELit c) arr

-- | Unified rank-polymorphic matrix multiplication over any trailing batch shape @batchSh :: [Nat]@:
--
--   * @batchSh ~ '[]@: standard 2D matrix multiply @Matrix E m p e -> Matrix E p n e -> Matrix E m n e@
--   * @batchSh ~ '[b]@: 3D strided-batched matrix multiply @BatchedMatrix E m p b e -> BatchedMatrix E p n b e -> BatchedMatrix E m n b e@
--   * @batchSh ~ '[heads, batch]@: 4D multi-head attention contraction @'[m, p, heads, batch]@
{-# INLINE (|*|) #-}
(|*|) ::
  (KnownNat m, KnownNat p, KnownNat n, Shape batchSh) =>
  Tensor E (m ': p ': batchSh) e ->
  Tensor E (p ': n ': batchSh) e ->
  Tensor E (m ': n ': batchSh) e
(|*|) = matmul

{-# INLINE matmul #-}
matmul ::
  (KnownNat m, KnownNat p, KnownNat n, Shape batchSh) =>
  Tensor E (m ': p ': batchSh) e ->
  Tensor E (p ': n ': batchSh) e ->
  Tensor E (m ': n ': batchSh) e
matmul = EMatMul

{-# INLINE (|⋅|) #-}
(|⋅|) :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
(|⋅|) = dot

{-# INLINE dot #-}
dot :: (KnownNat m, Num e) => RVector E m e -> CVector E m e -> Scalar E e
dot x y = sumAll (rv2v x * cv2v y)

{-# INLINE trace #-}
trace :: (KnownNat n, Num e) => Matrix E n n e -> Scalar E e
trace = sumAll . diagonal

{-# INLINE normSq #-}
normSq :: (Shape sh, Num e) => Tensor E sh e -> Scalar E e
normSq x = sumAll (x * x)

{-# INLINE norm #-}
norm :: (Shape sh, Floating e) => Tensor E sh e -> Scalar E e
norm = sqrt . normSq
