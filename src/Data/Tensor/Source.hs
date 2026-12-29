{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

-- | Unified poly-kinded tensor representation family ('TensorRepr', supporting both
-- static @sh :: [Nat]@ and algebraic @sh :: [Dim]@), higher-order mutable
-- representation modifier ('Mut' / 'MutableRepr'), manifest storage interface
-- ('Source'), zero-copy shape lifting ('liftStatic', 'generalizeShape'), and
-- symmetric static / dynamic builders ('fromList' / 'fromListDyn', 'generate' / 'generateDyn').
module Data.Tensor.Source
  ( Layout (..),
    Mut,
    TensorRepr (..),
    liftStatic,
    generalizeShape,
    MutableRepr (..),
    newMutDyn,
    sliceMut,
    sliceMutNamed,
    sliceContig,
    sliceContigNamed,
    Fillable (..),
    repeatTensorDyn,
    zeroTensor,
    zeroTensorDyn,
    oneTensor,
    oneTensorDyn,
    Source (..),
    fromListWith,
    fromListDyn,
    fromListDynEither,
    fromListWithDyn,
    generateDyn,
    exactList,
    exactDynamicList,
  )
where

import Data.Kind (Constraint, Type)
import Data.Tensor.Shape
import qualified Data.Vector as V
import GHC.TypeLits (Nat)

-- | Linearization order for flat list tensor construction.
data Layout
  = ColMajor
  | RowMajor
  deriving (Eq, Ord, Show)

-- | Higher-order representation modifier mapping an immutable storage tag @r@
-- (such as host 'Data.Tensor.Source.Storable.S' or GPU 'Data.Tensor.Compiler.CUDA.D')
-- to its mutable buffer counterpart @Mut r@.
type Mut :: Type -> Type
data Mut r

type TensorRepr :: Type -> Constraint
class TensorRepr r where
  data Tensor r (sh :: [k]) e

  tensorDims :: (TensorShape sh) => Tensor r sh e -> [Int]

  reshape :: (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor r sh1 e -> Tensor r sh2 e

  unsafeReshape :: (TensorShape sh1, TensorShape sh2) => Tensor r sh1 e -> Tensor r sh2 e

  unsafeCoerceShape :: (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor r sh1 e -> Tensor r sh2 e

-- | Zero-annotation, zero-copy lifting of a static @sh :: [Nat]@ tensor into its
-- exact algebraic @[Dim]@ counterpart @LiftStatic sh@
-- (e.g. @Matrix r 6 8 e -> Tensor r '[Fix 6, Fix 8] e@).
{-# INLINE liftStatic #-}
liftStatic ::
  forall r (sh :: [Nat]) e.
  (TensorRepr r, Shape sh, TensorShape (LiftStatic sh)) =>
  Tensor r sh e ->
  Tensor r (LiftStatic sh) e
liftStatic = unsafeCoerceShape (shapeDims @sh)

-- | Zero-copy compile-time checked conversion from a static shape (@[Nat]@ or all-@Fix@ @[Dim]@)
-- into an algebraic symbolic shape (@[Dim]@), verifying rank, static extents, positivity of 'Sym',
-- and equality of repeated symbolic names at compile time via 'CheckGeneralize'.
{-# INLINE generalizeShape #-}
generalizeShape ::
  forall sh2 r sh1 e.
  (TensorRepr r, TensorShape sh1, TensorShape sh2, CheckGeneralize sh1 sh2) =>
  Tensor r sh1 e ->
  Tensor r sh2 e
generalizeShape t = unsafeCoerceShape (tensorDims t) t

-- | Lifecycle operations connecting an immutable storage representation @r@
-- and its mutable counterpart @Mut r@ (unifying host and GPU buffer management
-- across both static 'Shape' and symbolic 'TensorShape').
type MutableRepr :: Type -> Type -> Constraint
class (TensorRepr r, TensorRepr (Mut r)) => MutableRepr r e where
  -- | Allocate an uninitialized mutable tensor of static compile-time shape @sh@.
  {-# INLINE newMut #-}
  newMut :: forall sh. (Shape sh) => IO (Tensor (Mut r) sh e)
  newMut = newMutWithDims (shapeDims @sh)

  -- | Allocate an uninitialized mutable tensor of algebraic shape @sh@ validated against runtime @dims@.
  newMutWithDims :: (TensorShape sh) => [Int] -> IO (Tensor (Mut r) sh e)

  -- | Copy a mutable tensor into an independent immutable tensor.
  freeze :: (TensorShape sh) => Tensor (Mut r) sh e -> IO (Tensor r sh e)

  -- | O(1) zero-copy conversion of a mutable tensor into an immutable tensor.
  -- The caller must not mutate the source buffer afterwards.
  unsafeFreeze :: (TensorShape sh) => Tensor (Mut r) sh e -> IO (Tensor r sh e)

  -- | Copy an immutable tensor into a fresh mutable tensor.
  thaw :: (TensorShape sh) => Tensor r sh e -> IO (Tensor (Mut r) sh e)

  -- | Deterministically release backing resources of a mutable tensor (idempotent; no-op on GC-managed host memory).
  freeMut :: Tensor (Mut r) sh e -> IO ()
  freeMut _ = return ()

  -- | Deterministically release backing resources of an immutable tensor (idempotent; no-op on GC-managed host memory).
  freeImm :: Tensor r sh e -> IO ()
  freeImm _ = return ()

  -- | Low-level O(1) zero-copy linear sub-buffer view on a mutable tensor.
  unsafeSliceMutLinear ::
    (TensorShape sh, TensorShape shOut) =>
    [Int] ->
    Int ->
    Int ->
    Tensor (Mut r) sh e ->
    IO (Tensor (Mut r) shOut e)

  -- | Low-level O(1) zero-copy linear sub-buffer view on an immutable tensor.
  unsafeSliceImmLinear ::
    (TensorShape sh, TensorShape shOut) =>
    [Int] ->
    Int ->
    Int ->
    Tensor r sh e ->
    IO (Tensor r shOut e)

  -- | Same-domain in-place copy from an immutable tensor into a pre-allocated mutable buffer (@S -> Mut S@ or @D -> Mut D@).
  copyToMut :: (TensorShape sh) => Tensor r sh e -> Tensor (Mut r) sh e -> IO ()

resolveContigSlice ::
  forall ax shOut sh.
  (ValidContigSlice ax sh shOut) =>
  String ->
  [Int] ->
  Int ->
  Int ->
  ([Int], Int, Int)
resolveContigSlice caller srcDims start len =
  let axVal = natInt ax
      (pre, rest) = splitAt axVal srcDims
   in case rest of
        (dAx : post)
          | start < 0 || len < 0 || start + len > dAx ->
              error $
                caller
                  ++ ": slice ["
                  ++ show start
                  ++ " .. "
                  ++ show (start + len - 1)
                  ++ "] out of bounds for axis "
                  ++ show axVal
                  ++ " extent "
                  ++ show dAx
                  ++ " (shape "
                  ++ formatDims srcDims
                  ++ ")"
          | not (all (== 1) post) ->
              error $
                caller
                  ++ ": non-unit trailing runtime dimensions "
                  ++ show post
                  ++ " after axis "
                  ++ show axVal
          | otherwise ->
              let candDims = pre ++ [len] ++ post
                  innerStride = product pre
               in case validateRuntimeDims (shapeSpecs @shOut) candDims of
                    Right validOutDims ->
                      (validOutDims, start * innerStride, len * innerStride)
                    Left err ->
                      error $
                        caller
                          ++ ": invalid sliced target shape "
                          ++ formatDims candDims
                          ++ " for "
                          ++ formatSpecs (shapeSpecs @shOut)
                          ++ " ("
                          ++ show err
                          ++ ")"
        [] -> error (caller ++ ": axis " ++ show axVal ++ " out of bounds")

-- | O(1) zero-copy contiguous sub-buffer view of a mutable tensor (@Mut S@ or @Mut D@)
-- along axis @ax@ covering @[start .. start + len - 1]@.
-- Can be passed directly as an output destination to @runInto@ / @runIntoAsync@
-- (enabling zero-allocation incremental caches, ring buffers, and streaming writes).
{-# INLINE sliceMut #-}
sliceMut ::
  forall ax shOut r sh e.
  (MutableRepr r e, ValidContigSlice ax sh shOut) =>
  Int ->
  Int ->
  Tensor (Mut r) sh e ->
  IO (Tensor (Mut r) shOut e)
sliceMut start len srcMut =
  let (outDims, elemOff, elemLen) =
        resolveContigSlice @ax @shOut @sh "Data.Tensor.Source.sliceMut" (tensorDims srcMut) start len
   in unsafeSliceMutLinear outDims elemOff elemLen srcMut

-- | Named-axis variant of 'sliceMut' (e.g. @sliceMutNamed \@'[\"d\", \"seq\"] #seq pos 1 kvBuf@).
{-# INLINE sliceMutNamed #-}
sliceMutNamed ::
  forall names name shOut r sh e.
  (MutableRepr r e, ValidNamedContigSlice names name sh shOut) =>
  Axis name ->
  Int ->
  Int ->
  Tensor (Mut r) sh e ->
  IO (Tensor (Mut r) shOut e)
sliceMutNamed _ = sliceMut @(LookupAxis name names) @shOut

-- | O(1) zero-copy contiguous sub-buffer view of an immutable tensor (@S@ or @D@)
-- along axis @ax@ covering @[start .. start + len - 1]@.
{-# INLINE sliceContig #-}
sliceContig ::
  forall ax shOut r sh e.
  (MutableRepr r e, ValidContigSlice ax sh shOut) =>
  Int ->
  Int ->
  Tensor r sh e ->
  IO (Tensor r shOut e)
sliceContig start len srcImm =
  let (outDims, elemOff, elemLen) =
        resolveContigSlice @ax @shOut @sh "Data.Tensor.Source.sliceContig" (tensorDims srcImm) start len
   in unsafeSliceImmLinear outDims elemOff elemLen srcImm

-- | Named-axis variant of 'sliceContig' (e.g. @sliceContigNamed \@'[\"d\", \"seq\"] #seq 0 curLen kvImm@).
{-# INLINE sliceContigNamed #-}
sliceContigNamed ::
  forall names name shOut r sh e.
  (MutableRepr r e, ValidNamedContigSlice names name sh shOut) =>
  Axis name ->
  Int ->
  Int ->
  Tensor r sh e ->
  IO (Tensor r shOut e)
sliceContigNamed _ = sliceContig @(LookupAxis name names) @shOut

-- | Visible @RequiredTypeArguments@ dynamic mutable allocator
-- (e.g. @newMutDyn [Fix 64, Sym "seq"] [64, 128] :: IO (Tensor (Mut S) '[Fix 64, Sym "seq"] Float)@).
{-# INLINE newMutDyn #-}
newMutDyn :: forall sh -> (MutableRepr r e, TensorShape sh) => [Int] -> IO (Tensor (Mut r) sh e)
newMutDyn _ = newMutWithDims

type Fillable :: Type -> Type -> Constraint
class (TensorRepr r) => Fillable r e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor r sh e
  repeatTensor = repeatTensorWithDims (shapeDims @sh)

  repeatTensorWithDims :: (TensorShape sh) => [Int] -> e -> Tensor r sh e

  {-# INLINE repeatTensorAuto #-}
  repeatTensorAuto :: forall sh. (TensorShape sh) => e -> Tensor r sh e
  repeatTensorAuto x =
    case traverse specAsStatic (shapeSpecs @sh) of
      Just ds -> repeatTensorWithDims ds x
      Nothing ->
        error $
          "Data.Tensor.Source.repeatTensorAuto: symbolic shape "
            ++ formatSpecs (shapeSpecs @sh)
            ++ " requires runtime dimensions (use repeatTensorDyn / zeroTensorDyn)"

-- | Constant-filled dynamic tensor constructor over any 'Fillable' representation (@S@, @U@, @V@, @E@).
{-# INLINE repeatTensorDyn #-}
repeatTensorDyn :: forall sh -> (Fillable r e, TensorShape sh) => [Int] -> e -> Tensor r sh e
repeatTensorDyn _ = repeatTensorWithDims

{-# INLINE zeroTensor #-}
zeroTensor :: (Fillable r e, Num e, Shape sh) => Tensor r sh e
zeroTensor = repeatTensor 0

-- | Zero-filled dynamic tensor constructor over any 'Fillable' representation.
{-# INLINE zeroTensorDyn #-}
zeroTensorDyn :: forall sh -> (Fillable r e, Num e, TensorShape sh) => [Int] -> Tensor r sh e
zeroTensorDyn sh dims = repeatTensorDyn sh dims 0

{-# INLINE oneTensor #-}
oneTensor :: (Fillable r e, Num e, Shape sh) => Tensor r sh e
oneTensor = repeatTensor 1

-- | One-filled dynamic tensor constructor over any 'Fillable' representation.
{-# INLINE oneTensorDyn #-}
oneTensorDyn :: forall sh -> (Fillable r e, Num e, TensorShape sh) => [Int] -> Tensor r sh e
oneTensorDyn sh dims = repeatTensorDyn sh dims 1

type Source :: Type -> Type -> Constraint
class (TensorRepr r, Fillable r e) => Source r e where
  (!), (!?), index, unsafeIndex :: forall sh. (TensorShape sh) => Tensor r sh e -> Index sh -> e
  {-# INLINE (!) #-}
  (!) = index
  {-# INLINE (!?) #-}
  (!?) = unsafeIndex
  {-# INLINE index #-}
  index ts ix = ts `linearIndex` toIndexWithDims @sh (tensorDims ts) ix
  {-# INLINE unsafeIndex #-}
  unsafeIndex ts ix = ts `unsafeLinearIndex` toIndexWithDims @sh (tensorDims ts) ix

  linearIndex, unsafeLinearIndex :: (TensorShape sh) => Tensor r sh e -> Int -> e
  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex = linearIndex

  fromList :: (Shape sh) => [e] -> Tensor r sh e

  fromListWithDims :: (TensorShape sh) => [Int] -> [e] -> Either ShapeError (Tensor r sh e)

  generate :: (Shape sh) => (Index sh -> e) -> Tensor r sh e

  generateWithDims :: (TensorShape sh) => [Int] -> (Index sh -> e) -> Tensor r sh e

  seqTensor :: (TensorShape sh) => Tensor r sh e -> b -> b

  tensorToString :: (TensorShape sh, Show e) => Tensor r sh e -> String

instance (Source r e, TensorShape sh, Show e) => Show (Tensor r sh e) where
  show = tensorToString

-- | Construct a tensor from a flat list in the specified 'Layout' ('ColMajor' or 'RowMajor').
-- Works for arbitrary N-dimensional static shapes across any 'Source' (@S@, @U@, @V@).
{-# INLINE fromListWith #-}
fromListWith ::
  forall r sh e.
  (Source r e, Shape sh) =>
  Layout ->
  [e] ->
  Tensor r sh e
fromListWith ColMajor xs = fromList xs
fromListWith RowMajor xs =
  let n = shapeSize sh
      elems = exactList "Data.Tensor.Source.fromListWith" n (shapeStr sh) xs
      vec = V.fromListN n elems
   in generate $ \ix -> vec `V.unsafeIndex` rowMajorIndexTo sh ix

-- | Safe IO-boundary constructor for algebraic/dynamic shapes @sh@ from a column-major flat list
-- over any 'Source' representation (@S@, @U@, @V@).
{-# INLINE fromListDynEither #-}
fromListDynEither ::
  forall sh ->
  (Source r e, TensorShape sh) =>
  [Int] ->
  [e] ->
  Either ShapeError (Tensor r sh e)
fromListDynEither _ = fromListWithDims

-- | Construct an algebraic/dynamic tensor from a column-major flat list (throwing on invalid dims or length).
{-# INLINE fromListDyn #-}
fromListDyn ::
  forall sh ->
  (Source r e, TensorShape sh) =>
  [Int] ->
  [e] ->
  Tensor r sh e
fromListDyn sh dims xs =
  case fromListDynEither sh dims xs of
    Right t -> t
    Left err ->
      error $
        "Data.Tensor.Source.fromListDyn: invalid runtime shape/elements for "
          ++ formatSpecs (shapeSpecs @sh)
          ++ " with dims="
          ++ show dims
          ++ " ("
          ++ show err
          ++ ")"

-- | Construct an algebraic/dynamic tensor from a flat list in the specified 'Layout' ('ColMajor' or 'RowMajor').
{-# INLINE fromListWithDyn #-}
fromListWithDyn ::
  forall sh ->
  (Source r e, TensorShape sh) =>
  Layout ->
  [Int] ->
  [e] ->
  Tensor r sh e
fromListWithDyn sh ColMajor dims xs = fromListDyn sh dims xs
fromListWithDyn sh RowMajor dims xs =
  case exactDynamicList (shapeSpecs @sh) dims xs of
    Right (validDims, n, elems) ->
      let vec = V.fromListN n elems
       in generateDyn sh validDims (\ix -> vec `V.unsafeIndex` toRowMajorIndexWithDims @sh validDims ix)
    Left err ->
      error $
        "Data.Tensor.Source.fromListWithDyn: invalid runtime shape/elements for "
          ++ formatSpecs (shapeSpecs @sh)
          ++ " with dims="
          ++ show dims
          ++ " ("
          ++ show err
          ++ ")"

-- | Coordinate generator for algebraic/dynamic shapes @sh@ with runtime @dims@ over any 'Source' (@S@, @U@, @V@).
{-# INLINE generateDyn #-}
generateDyn ::
  forall sh ->
  (Source r e, TensorShape sh) =>
  [Int] ->
  (Index sh -> e) ->
  Tensor r sh e
generateDyn _ = generateWithDims

exactList :: String -> Int -> String -> [e] -> [e]
exactList fn n shStr xs =
  let (prefix, rest) = splitAt n xs
   in if length prefix == n && null rest
        then prefix
        else
          error $
            fn
              ++ ": expected exactly "
              ++ show n
              ++ " elements for shape "
              ++ shStr

-- | Validate runtime @dims@ against @specs@ and check exact list length safely (even on infinite lists).
exactDynamicList :: [DimSpec] -> [Int] -> [e] -> Either ShapeError ([Int], Int, [e])
exactDynamicList specs dims xs = do
  validDims <- validateRuntimeDims specs dims
  let n = product validDims
      (prefix, rest) = splitAt n xs
  if length prefix == n && null rest
    then Right (validDims, n, prefix)
    else Left (ElementCountMismatch n (length prefix + length (take 1024 rest)))
