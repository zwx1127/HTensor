{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}
{-# OPTIONS_GHC -Wno-orphans #-}

module Data.Tensor.Symbolic
  ( -- * Symbolic Tensor & Scalar AST
    E,
    Tensor,
    Exp,
    lit,
    dimExp,
    sizeExp,
    maxScalar,
    minScalar,
    selectGt,
    selectPos,
    relu,

    -- * Constants, Let-Sharing & N-ary Applicative Pointwise Fusion
    constTensor,
    letTensor,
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
    colAt,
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
    matVec,
    vecMat,
    outer,
    dot,
    trace,
    normSq,
    norm,
  )
where

import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable (S)
import Data.Tensor.Symbolic.Internal
import Foreign.Storable (Storable)
import GHC.TypeLits (KnownNat, type (*), type (+), type (<=))

-- ============================================================================
-- Standard Num / Fractional / Floating Instances on Static & Algebraic Tensor E
-- ============================================================================

instance (TensorShape sh, Num e) => Num (Tensor E sh e) where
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

instance (TensorShape sh, Fractional e) => Fractional (Tensor E sh e) where
  {-# INLINE (/) #-}
  (/) = zipWithTensor (/)
  {-# INLINE fromRational #-}
  fromRational r = EPointwise (ELit (fromRational r)) []

instance (TensorShape sh, Floating e) => Floating (Tensor E sh e) where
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

specToExp :: (Num e) => DimSpec -> Exp e
specToExp = \case
  SpecFix n -> ELit (fromIntegral n)
  SpecSym nm minV -> EDimVar nm minV
  SpecAdd a b -> specToExp a + specToExp b
  SpecMul a b -> specToExp a * specToExp b
  SpecDiv a b ->
    case (specAsStatic a, specAsStatic b) of
      (Just na, Just nb) | nb /= 0 -> ELit (fromIntegral (na `div` nb))
      _ -> error "Data.Tensor.Symbolic.dimExp: symbolic floor-division in scalar Exp"

-- | Lift a static or symbolic dimension (@Nat@ or 'Dim') into a scalar 'Exp'.
{-# INLINE dimExp #-}
dimExp :: forall d e. (KnownDim d, Num e) => Exp e
dimExp = specToExp (dimSpec @d)

-- | Lift the total element count of a static or symbolic shape @sh@ into a scalar 'Exp'.
{-# INLINE sizeExp #-}
sizeExp :: forall sh e. (TensorShape sh, Num e) => Exp e
sizeExp =
  case traverse specAsStatic (shapeSpecs @sh) of
    Just ds -> ELit (fromIntegral (product ds))
    Nothing -> foldl' (*) (ELit 1) (map specToExp (shapeSpecs @sh))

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
letTensor :: (TensorShape sh1, TensorShape sh2) => Tensor E sh1 e -> (Tensor E sh1 e -> Tensor E sh2 e) -> Tensor E sh2 e
letTensor = ELet

-- | Applicative functor for arbitrary-arity fused pointwise kernels over 'Tensor E sh e'.
newtype Pointwise (sh :: [k]) e a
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
runPointwise :: (TensorShape sh) => Pointwise sh e (Exp e) -> Tensor E sh e
runPointwise (Pointwise g) =
  let (dl, expr, _) = g 0
   in EPointwise expr (dl [])

{-# INLINE fillTensor #-}
fillTensor :: (TensorShape sh) => Exp e -> Tensor E sh e
fillTensor s = EPointwise s []

{-# INLINE mapTensor #-}
mapTensor :: (TensorShape sh) => (Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e
mapTensor f a = EPointwise (f (EVar 0)) [a]

{-# INLINE zipWithTensor #-}
zipWithTensor :: (TensorShape sh) => (Exp e -> Exp e -> Exp e) -> Tensor E sh e -> Tensor E sh e -> Tensor E sh e
zipWithTensor f a b = EPointwise (f (EVar 0) (EVar 1)) [a, b]

{-# INLINE zipWith3Tensor #-}
zipWith3Tensor ::
  (TensorShape sh) =>
  (Exp e -> Exp e -> Exp e -> Exp e) ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e
zipWith3Tensor f a b c = EPointwise (f (EVar 0) (EVar 1) (EVar 2)) [a, b, c]

{-# INLINE zipWith4Tensor #-}
zipWith4Tensor ::
  (TensorShape sh) =>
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
  (TensorShape sh) =>
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e ->
  Tensor E sh e
whereGt = zipWith4Tensor ESelectGt

-- | Elementwise branchless positive selector: @wherePos cond t f@ picks @t@ where @cond > 0@, else @f@.
{-# INLINE wherePos #-}
wherePos :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e -> Tensor E sh e
wherePos = zipWith3Tensor selectPos

-- ============================================================================
-- Views & Scatters
-- ============================================================================

{-# INLINE transpose #-}
transpose :: (KnownDim m, KnownDim n) => Matrix E m n e -> Matrix E n m e
transpose = ETranspose

-- | Zero-copy N-dimensional axis permutation checked at compile time via 'ValidPerm'.
{-# INLINE permute #-}
permute ::
  forall perm sh e.
  (TensorShape sh, TensorShape (PermuteShape perm sh), ValidPerm perm sh) =>
  Tensor E sh e ->
  Tensor E (PermuteShape perm sh) e
permute = EPermute (natValsOf perm)

-- | Zero-copy N-dimensional slice along axis @ax@ of @[start .. start + len - 1]@.
{-# INLINE sliceAxis #-}
sliceAxis ::
  forall ax start len {k} (sh :: [k]) e.
  ( TensorShape sh,
    TensorShape (ReplaceAxis ax (DimFromNat @k len) sh),
    KnownNat ax,
    KnownNat start,
    KnownNat len,
    CheckAxisInBounds ax sh,
    CheckSliceBounds ax start len sh
  ) =>
  Tensor E sh e ->
  Tensor E (ReplaceAxis ax (DimFromNat @k len) sh) e
sliceAxis = ESliceAxis (natInt ax) (natInt start) (natInt len)

-- | Zero-copy 2D submatrix slice @[r0 .. r0 + rLen - 1, c0 .. c0 + cLen - 1]@.
{-# INLINE slice2D #-}
slice2D ::
  forall r0 rLen c0 cLen {k} (m :: k) (n :: k) e.
  ( KnownNat r0,
    KnownNat rLen,
    KnownNat c0,
    KnownNat cLen,
    KnownDim m,
    KnownDim n,
    KnownDim (DimFromNat @k rLen),
    KnownDim (DimFromNat @k cLen),
    CheckSliceBounds 0 r0 rLen '[m, n],
    CheckSliceBounds 1 c0 cLen '[DimFromNat @k rLen, n]
  ) =>
  Matrix E m n e ->
  Matrix E (DimFromNat @k rLen) (DimFromNat @k cLen) e
slice2D = sliceAxis @1 @c0 @cLen . sliceAxis @0 @r0 @rLen

-- | Constant-value padding along axis @ax@ with @before@ elements before and @after@ elements after.
{-# INLINE padAxis #-}
padAxis ::
  forall ax before after sh e.
  ( TensorShape sh,
    TensorShape (PadAxisShape ax before after sh),
    KnownNat ax,
    KnownNat before,
    KnownNat after,
    CheckAxisInBounds ax sh
  ) =>
  e ->
  Tensor E sh e ->
  Tensor E (PadAxisShape ax before after sh) e
padAxis = EPadAxis (natInt ax) (natInt before) (natInt after)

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
  ( TensorShape sh1,
    TensorShape sh2,
    TensorShape (ConcatAxisShape ax sh1 sh2),
    KnownNat ax,
    Rank sh1 ~ Rank sh2,
    CheckAxisInBounds ax sh1,
    RemoveAxis ax sh1 ~ RemoveAxis ax sh2
  ) =>
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E (ConcatAxisShape ax sh1 sh2) e
concatAxis = EConcatAxis (natInt ax)

-- | Type-safe 2D sliding-window patch extraction (@im2col@) lowered to a single
-- disjoint 'OpScatter' with exact 'col2im' reverse-mode AD adjoint.
{-# INLINE im2col #-}
im2col ::
  forall kH kW sH sW outH outW h w cIn batch e.
  (ValidIm2Col sH sW h w cIn batch kH kW outH outW) =>
  Tensor E '[h, w, cIn, batch] e ->
  BatchedMatrix E (outH * outW) (kH * kW * cIn) batch e
im2col = EIm2Col (natInt kH) (natInt kW) (natInt sH) (natInt sW) (natInt outH) (natInt outW)

{-# INLINE broadcastRow #-}
broadcastRow :: (KnownDim m, KnownDim n) => Vector E n e -> Matrix E m n e
broadcastRow = EBroadcastRow

{-# INLINE broadcastCol #-}
broadcastCol :: (KnownDim m, KnownDim n) => Vector E m e -> Matrix E m n e
broadcastCol = EBroadcastCol

{-# INLINE broadcastScalar #-}
broadcastScalar :: (TensorShape sh) => Scalar E e -> Tensor E sh e
broadcastScalar = EBroadcastScalar

-- | Zero-copy N-dimensional broadcast inserting an axis of extent @newD@ at position @ax@
-- (exact algebraic adjoint of 'sumAxis'; supports both static @Nat@ and symbolic @Sym "seq"@!).
{-# INLINE expandAxis #-}
expandAxis ::
  forall ax newD sh e.
  ( TensorShape sh,
    TensorShape (InsertAxis ax newD sh),
    KnownNat ax,
    KnownDim newD,
    ax <= Rank sh
  ) =>
  Tensor E sh e ->
  Tensor E (InsertAxis ax newD sh) e
expandAxis = EExpandAxis (natInt ax) (dimSpec @newD)

{-# INLINE scaleTensor #-}
scaleTensor :: (TensorShape sh, Num e) => Scalar E e -> Tensor E sh e -> Tensor E sh e
scaleTensor s arr = broadcastScalar s * arr

-- | Compile-time (or runtime for symbolic extents) bounds-checked row extraction (@0 <= i < m@).
{-# INLINE rowAt #-}
rowAt ::
  forall i m n e.
  (KnownNat i, KnownDim m, KnownDim n, CheckIndexBounds "Row" i m) =>
  Matrix E m n e ->
  Vector E n e
rowAt = ERow (natInt i)

-- | Compile-time (or runtime for symbolic extents) bounds-checked column extraction (@0 <= j < n@).
{-# INLINE colAt #-}
colAt ::
  forall j m n e.
  (KnownNat j, KnownDim m, KnownDim n, CheckIndexBounds "Column" j n) =>
  Matrix E m n e ->
  Vector E m e
colAt = ECol (natInt j)

{-# INLINE diagonal #-}
diagonal :: (KnownDim n) => Matrix E n n e -> Vector E n e
diagonal = EDiag

-- | Embed a length-@n@ vector onto the main diagonal of a zero-initialized @n x n@ matrix.
{-# INLINE fromDiagonal #-}
fromDiagonal :: (KnownDim n) => Vector E n e -> Matrix E n n e
fromDiagonal = EDiagMat

-- ============================================================================
-- Reductions (Numeric Axes & Named #axis Labels)
-- ============================================================================

{-# INLINE sumAll #-}
sumAll :: (TensorShape sh) => Tensor E sh e -> Scalar E e
sumAll = ESumAll

{-# INLINE maxAll #-}
maxAll :: (TensorShape sh, CheckNonEmptyShape sh) => Tensor E sh e -> Scalar E e
maxAll = EReduceAll SymMax

{-# INLINE minAll #-}
minAll :: (TensorShape sh, CheckNonEmptyShape sh) => Tensor E sh e -> Scalar E e
minAll = EReduceAll SymMin

{-# INLINE sumAxis #-}
sumAxis ::
  forall ax sh e.
  (ValidAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
sumAxis = EReduceAxis SymSum (natInt ax)

{-# INLINE maxAxis #-}
maxAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
maxAxis = EReduceAxis SymMax (natInt ax)

{-# INLINE minAxis #-}
minAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
minAxis = EReduceAxis SymMin (natInt ax)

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
(|+|) :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|+|) = addTensor

{-# INLINE addTensor #-}
addTensor :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
addTensor = zipWithTensor (+)

{-# INLINE (|-|) #-}
(|-|) :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|-|) = subTensor

{-# INLINE subTensor #-}
subTensor :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
subTensor = zipWithTensor (-)

{-# INLINE (|⊙|) #-}
(|⊙|) :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|⊙|) = hadamard

{-# INLINE hadamard #-}
hadamard :: (TensorShape sh, Num e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
hadamard = zipWithTensor (*)

{-# INLINE (|/|) #-}
(|/|) :: (TensorShape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
(|/|) = divTensor

{-# INLINE divTensor #-}
divTensor :: (TensorShape sh, Fractional e) => Tensor E sh e -> Tensor E sh e -> Tensor E sh e
divTensor = zipWithTensor (/)

{-# INLINE (.*|) #-}
(.*|) :: (TensorShape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
(.*|) = scalarMul

{-# INLINE scalarMul #-}
scalarMul :: (TensorShape sh, Num e) => e -> Tensor E sh e -> Tensor E sh e
scalarMul c = mapTensor (ELit c *)

{-# INLINE (|*.) #-}
(|*.) :: (TensorShape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
(|*.) = mulScalar

{-# INLINE mulScalar #-}
mulScalar :: (TensorShape sh, Num e) => Tensor E sh e -> e -> Tensor E sh e
mulScalar arr c = mapTensor (* ELit c) arr

-- | Unified rank-polymorphic matrix multiplication over any static or symbolic @m, p, n@ and @batchSh@.
{-# INLINE (|*|) #-}
(|*|) ::
  (KnownDim m, KnownDim p, KnownDim n, TensorShape batchSh) =>
  Tensor E (m ': p ': batchSh) e ->
  Tensor E (p ': n ': batchSh) e ->
  Tensor E (m ': n ': batchSh) e
(|*|) = matmul

{-# INLINE matmul #-}
matmul ::
  (KnownDim m, KnownDim p, KnownDim n, TensorShape batchSh) =>
  Tensor E (m ': p ': batchSh) e ->
  Tensor E (p ': n ': batchSh) e ->
  Tensor E (m ': n ': batchSh) e
matmul = EMatMul

-- | Matrix-vector product @M * v@ over static or symbolic dimensions.
{-# INLINE matVec #-}
matVec :: (KnownVecDim m, KnownVecDim n) => Matrix E m n e -> Vector E n e -> Vector E m e
matVec m v = fromCol (m |*| asCol v)

-- | Vector-matrix product @v^T * M@ over static or symbolic dimensions.
{-# INLINE vecMat #-}
vecMat :: (KnownVecDim m, KnownVecDim n) => Vector E m e -> Matrix E m n e -> Vector E n e
vecMat v m = fromRow (asRow v |*| m)

-- | Vector outer product @u * v^T@ (lowered to a zero-scratch fused 'Data.Tensor.Compiler.IR.OpMapReduce').
{-# INLINE outer #-}
outer :: (KnownVecDim m, KnownVecDim n) => Vector E m e -> Vector E n e -> Matrix E m n e
outer u v = asCol u |*| asRow v

-- | Inner (dot) product of two 1D 'Vector's over static or symbolic dimension @m@.
{-# INLINE (|⋅|) #-}
(|⋅|) :: (KnownDim m, Num e) => Vector E m e -> Vector E m e -> Scalar E e
(|⋅|) = dot

-- | Inner (dot) product of two 1D 'Vector's over static or symbolic dimension @m@.
{-# INLINE dot #-}
dot :: (KnownDim m, Num e) => Vector E m e -> Vector E m e -> Scalar E e
dot u v = sumAll (u * v)

{-# INLINE trace #-}
trace :: (KnownDim n, Num e) => Matrix E n n e -> Scalar E e
trace = sumAll . diagonal

{-# INLINE normSq #-}
normSq :: (TensorShape sh, Num e) => Tensor E sh e -> Scalar E e
normSq x = sumAll (x * x)

{-# INLINE norm #-}
norm :: (TensorShape sh, Floating e) => Tensor E sh e -> Scalar E e
norm = sqrt . normSq
