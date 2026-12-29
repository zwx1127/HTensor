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
    linearIdx,
    coordIdx,
    randU01,
    maxScalar,
    minScalar,
    selectGt,
    selectPos,
    relu,

    -- * Zero-Memory Coordinate & Stateless Pure Random Tensors
    linearIota,
    iotaAxis,
    iotaNamed,
    randUniform,
    randUniformWith,
    randNormal,
    randNormalWith,

    -- * Constants, Type Casting, Let-Sharing & N-ary Applicative Pointwise Fusion
    constTensor,
    castTensor,
    letTensor,
    letTensorTyped,
    stopGradTensor,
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

    -- * Sparse Gather & Scatter-Add Projections ('ZeroOut' Self-Adjoint Semantics)
    gatherAxis,
    gatherNamed,
    takeAlongAxis,
    takeAlongNamed,
    selectAlongAxis,
    selectAlongNamed,
    scatterAddAxis,
    scatterAddNamed,
    scatterAddAlongAxis,
    scatterAddAlongNamed,

    -- * Reductions & ArgExtrema (Numeric & Named @#axis@ Labels)
    sumAll,
    maxAll,
    minAll,
    sumAxis,
    maxAxis,
    minAxis,
    argmaxAxis,
    argminAxis,
    sumNamed,
    maxNamed,
    minNamed,
    argmaxNamed,
    argminNamed,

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

import Data.Tensor.DType (TensorScalar)
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable (S)
import Data.Tensor.Symbolic.Internal
import Data.Word (Word64)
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

-- | Zero-memory scalar expression evaluating to the current element's 0-based column-major linear index.
{-# INLINE linearIdx #-}
linearIdx :: Exp e
linearIdx = ELinearIdx

-- | Zero-memory scalar expression evaluating to the current element's 0-based coordinate along axis @ax@.
{-# INLINE coordIdx #-}
coordIdx :: Int -> Exp e
coordIdx = ECoordAxis

-- | Stateless counter-based pure scalar PRNG returning a deterministic uniform sample in @(0, 1)@
-- at the current element's exact 64-bit linear coordinate for @(salt, seed)@.
{-# INLINE randU01 #-}
randU01 :: (Floating e) => Word64 -> Exp e -> Exp e
randU01 = ERandU01

-- | Zero-memory tensor whose elements equal their 0-based column-major linear index @[0 .. Size sh - 1]@.
{-# INLINE linearIota #-}
linearIota :: (TensorShape sh) => Tensor E sh e
linearIota = fillTensor ELinearIdx

-- | Zero-memory coordinate tensor whose element at @(c_0, ..., c_{r-1})@ equals @c_ax@
-- (fuses through @transpose@, @permute@, @sliceAxis@, @expandAxis@, and reductions with zero scratch memory).
{-# INLINE iotaAxis #-}
iotaAxis ::
  forall ax sh e.
  (TensorShape sh, KnownNat ax, CheckAxisInBounds ax sh) =>
  Tensor E sh e
iotaAxis = fillTensor (ECoordAxis (natInt ax))

-- | Named-axis variant of 'iotaAxis' (e.g. @iotaNamed \@'[\"seqQ\", \"seqK\"] #seqK@).
{-# INLINE iotaNamed #-}
iotaNamed ::
  forall names name sh e.
  ( TensorShape sh,
    ValidNamedAxis names name sh
  ) =>
  Axis name ->
  Tensor E sh e
iotaNamed _ = iotaAxis @(LookupAxis name names)

-- | Stateless pure functional uniform @(0, 1)@ random tensor parameterized by a symbolic 'Scalar E' seed
-- (fuses directly into downstream ops, bit-identical across CPU & CUDA, and 100% CUDA Graph compatible).
{-# INLINE randUniform #-}
randUniform :: (TensorShape sh, Floating e) => Scalar E e -> Tensor E sh e
randUniform = randUniformWith 0

-- | Stream-salted variant of 'randUniform' generating independent parallel streams from the same seed.
{-# INLINE randUniformWith #-}
randUniformWith :: (TensorShape sh, Floating e) => Word64 -> Scalar E e -> Tensor E sh e
randUniformWith salt seed = mapTensor (ERandU01 salt) (broadcastScalar seed)

-- | Stateless pure functional standard normal @N(0, 1)@ random tensor via fused Box-Muller transform.
{-# INLINE randNormal #-}
randNormal :: (TensorShape sh, Floating e) => Scalar E e -> Tensor E sh e
randNormal = randNormalWith 0

-- | Stream-salted variant of 'randNormal' generating independent @N(0, 1)@ streams from the same seed.
{-# INLINE randNormalWith #-}
randNormalWith :: (TensorShape sh, Floating e) => Word64 -> Scalar E e -> Tensor E sh e
randNormalWith salt seed =
  mapTensor
    ( \s ->
        let u1 = ERandU01 (2 * salt) s
            u2 = ERandU01 (2 * salt + 1) s
         in sqrt ((-2) * log u1) * cos (2 * pi * u2)
    )
    (broadcastScalar seed)

{-# INLINE constTensor #-}
constTensor :: (Shape sh, Storable e) => Tensor S sh e -> Tensor E sh e
constTensor = EConst

-- | Elementwise scalar type conversion (e.g. @BFloat16 <-> Float@, @Int <-> Float@, @Float16 <-> Float@).
-- Fuses into neighboring 'Data.Tensor.Compiler.IR.OpMapReduce' kernels and differentiates cleanly across floating types.
{-# INLINE castTensor #-}
castTensor :: forall b a {k} (sh :: [k]). (TensorShape sh, TensorScalar a, TensorScalar b) => Tensor E sh a -> Tensor E sh b
castTensor = ECast

{-# INLINE letTensor #-}
letTensor :: (TensorShape sh1, TensorShape sh2) => Tensor E sh1 e -> (Tensor E sh1 e -> Tensor E sh2 e) -> Tensor E sh2 e
letTensor = ELet

-- | Cross-DType scoped let-sharing binding a symbolic tensor of type @a@ inside an expression of type @b@.
{-# INLINE letTensorTyped #-}
letTensorTyped ::
  (TensorShape sh1, TensorShape sh2, TensorScalar a) =>
  Tensor E sh1 a ->
  (Tensor E sh1 a -> Tensor E sh2 b) ->
  Tensor E sh2 b
letTensorTyped = ELetTyped

-- | Zero-overhead primal identity that blocks reverse-mode gradient propagation through its argument
-- (analogous to @jax.lax.stop_gradient@ / @detach@). For arbitrary 'Data.Tensor.AD.DiffTree' structures,
-- use 'Data.Tensor.AD.stopGrad'.
{-# INLINE stopGradTensor #-}
stopGradTensor :: (TensorShape sh) => Tensor E sh e -> Tensor E sh e
stopGradTensor = EStopGrad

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
-- Sparse Gather & Scatter-Add Projections ('ZeroOut' Self-Adjoint Duality)
-- ============================================================================

-- | Sparse index gather along axis @ax@, replacing axis @ax@ with @idxSh@.
-- Uses pure @ZeroOut@ indicator projection semantics: indices in @[0, axisLen)@ read normally;
-- out-of-range indices (such as @-1@ padding tokens) evaluate to @0@ and receive @0@ gradient.
{-# INLINE gatherAxis #-}
gatherAxis ::
  forall ax sh idxSh e.
  ( ValidAxis ax sh,
    TensorShape idxSh,
    TensorShape (GatherAxisShape ax idxSh sh)
  ) =>
  Tensor E sh e ->
  Tensor E idxSh Int ->
  Tensor E (GatherAxisShape ax idxSh sh) e
gatherAxis = EGather (natInt ax)

-- | Named-axis variant of 'gatherAxis' (e.g. @gatherNamed \@'[\"d\", \"vocab\"] #vocab table tokens@).
{-# INLINE gatherNamed #-}
gatherNamed ::
  forall names name sh idxSh e.
  ( ValidNamedAxis names name sh,
    TensorShape idxSh,
    TensorShape (GatherAxisShape (LookupAxis name names) idxSh sh)
  ) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E idxSh Int ->
  Tensor E (GatherAxisShape (LookupAxis name names) idxSh sh) e
gatherNamed _ = gatherAxis @(LookupAxis name names)

-- | Per-coordinate index gather along axis @ax@ (@out[..., m, ...] = data[..., idx[..., m, ...], ...]@)
-- with @ZeroOut@ out-of-range semantics.
{-# INLINE takeAlongAxis #-}
takeAlongAxis ::
  forall ax sh shOut e.
  ( ValidAxis ax sh,
    TensorShape shOut,
    Rank shOut ~ Rank sh,
    RemoveAxis ax shOut ~ RemoveAxis ax sh
  ) =>
  Tensor E sh e ->
  Tensor E shOut Int ->
  Tensor E shOut e
takeAlongAxis = EGatherAlong (natInt ax)

-- | Named-axis variant of 'takeAlongAxis'.
{-# INLINE takeAlongNamed #-}
takeAlongNamed ::
  forall names name sh shOut e.
  ( ValidNamedAxis names name sh,
    TensorShape shOut,
    Rank shOut ~ Rank sh,
    RemoveAxis (LookupAxis name names) shOut ~ RemoveAxis (LookupAxis name names) sh
  ) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E shOut Int ->
  Tensor E shOut e
takeAlongNamed _ = takeAlongAxis @(LookupAxis name names)

-- | Select one element per non-@ax@ coordinate along axis @ax@ (squeezing axis @ax@),
-- returning @0@ for out-of-range indices (such as @-1@ ignore masks).
{-# INLINE selectAlongAxis #-}
selectAlongAxis ::
  forall ax sh e.
  (ValidAxis ax sh) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) Int ->
  Tensor E (RemoveAxis ax sh) e
selectAlongAxis = EGatherAlong (natInt ax)

-- | Named-axis variant of 'selectAlongAxis'.
{-# INLINE selectAlongNamed #-}
selectAlongNamed ::
  forall names name sh e.
  (ValidNamedAxis names name sh) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) Int ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
selectAlongNamed _ = selectAlongAxis @(LookupAxis name names)

-- | Sparse scatter-add along axis @ax@ into a zero-initialized tensor of extent @outDim@ at @ax@
-- (exact algebraic adjoint of 'gatherAxis' under @ZeroOut@ semantics: out-of-range indices are ignored).
{-# INLINE scatterAddAxis #-}
scatterAddAxis ::
  forall ax outDim srcSh idxSh outSh e.
  ( KnownNat ax,
    KnownDim outDim,
    TensorShape srcSh,
    TensorShape idxSh,
    outSh ~ ScatterAxisShape ax outDim idxSh srcSh,
    TensorShape outSh,
    CheckAxisInBounds ax outSh,
    GatherAxisShape ax idxSh outSh ~ srcSh
  ) =>
  Tensor E srcSh e ->
  Tensor E idxSh Int ->
  Tensor E outSh e
scatterAddAxis = EScatterAdd (natInt ax)

-- | Named-axis variant of 'scatterAddAxis' (e.g. @scatterAddNamed \@'[\"d\", \"vocab\"] \@1000 #vocab grads tokens@).
{-# INLINE scatterAddNamed #-}
scatterAddNamed ::
  forall names outDim name srcSh idxSh outSh e.
  ( KnownDim outDim,
    TensorShape srcSh,
    TensorShape idxSh,
    outSh ~ ScatterAxisShape (LookupAxis name names) outDim idxSh srcSh,
    ValidNamedAxis names name outSh,
    GatherAxisShape (LookupAxis name names) idxSh outSh ~ srcSh
  ) =>
  Axis name ->
  Tensor E srcSh e ->
  Tensor E idxSh Int ->
  Tensor E outSh e
scatterAddNamed _ = scatterAddAxis @(LookupAxis name names) @outDim

-- | Per-coordinate sparse scatter-add along axis @ax@ into extent @outDim@
-- (exact algebraic adjoint of 'takeAlongAxis' under @ZeroOut@ semantics).
{-# INLINE scatterAddAlongAxis #-}
scatterAddAlongAxis ::
  forall ax outDim sh e.
  ( ValidAxis ax sh,
    KnownDim outDim,
    TensorShape (ReplaceAxis ax outDim sh)
  ) =>
  Tensor E sh e ->
  Tensor E sh Int ->
  Tensor E (ReplaceAxis ax outDim sh) e
scatterAddAlongAxis = EScatterAddAlong (natInt ax)

-- | Named-axis variant of 'scatterAddAlongAxis'.
{-# INLINE scatterAddAlongNamed #-}
scatterAddAlongNamed ::
  forall names outDim name sh e.
  ( ValidNamedAxis names name sh,
    KnownDim outDim,
    TensorShape (ReplaceAxis (LookupAxis name names) outDim sh)
  ) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E sh Int ->
  Tensor E (ReplaceAxis (LookupAxis name names) outDim sh) e
scatterAddAlongNamed _ = scatterAddAlongAxis @(LookupAxis name names) @outDim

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

-- | 0-based index of the maximum element along non-empty axis @ax@ (ties broken by smallest index).
{-# INLINE argmaxAxis #-}
argmaxAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh, TensorScalar e) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) Int
argmaxAxis = EArgExtremum True (natInt ax)

-- | 0-based index of the minimum element along non-empty axis @ax@ (ties broken by smallest index).
{-# INLINE argminAxis #-}
argminAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh, TensorScalar e) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) Int
argminAxis = EArgExtremum False (natInt ax)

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

-- | 0-based index of the maximum element along a compile-time named non-empty axis label.
{-# INLINE argmaxNamed #-}
argmaxNamed ::
  forall names name sh e.
  (ValidNamedNonEmptyAxis names name sh, TensorScalar e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) Int
argmaxNamed _ = argmaxAxis @(LookupAxis name names)

-- | 0-based index of the minimum element along a compile-time named non-empty axis label.
{-# INLINE argminNamed #-}
argminNamed ::
  forall names name sh e.
  (ValidNamedNonEmptyAxis names name sh, TensorScalar e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) Int
argminNamed _ = argminAxis @(LookupAxis name names)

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
