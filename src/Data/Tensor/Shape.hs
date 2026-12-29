{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE MagicHash #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeAbstractions #-}
{-# LANGUAGE TypeData #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE UndecidableInstances #-}

-- | Algebraic Dimension System: poly-kinded N-dimensional tensor shapes
-- (@sh :: [Nat]@ for pure static literals and @sh :: [Dim]@ for mixed static +
-- named symbolic dimensions), named axis labels (@#axis@ via 'IsLabel'),
-- 'Unsatisfiable' compile-time shape proofs, visible @RequiredTypeArguments@
-- reifiers, and column-major coordinate indexing (100% @Proxy@-free).
module Data.Tensor.Shape
  ( -- * Algebraic Dimension Kind (@type data Dim@) & Canonical Arithmetic
    Dim (..),
    LiftStatic,
    AsDim,
    ToDimList,
    DimFromNat,
    DimAdd,
    DimMul,

    -- * Explicit Runtime Dimension Arguments ('DimArg' & @#label@ Constructor)
    DimArg (..),
    DimTag,
    dim,
    dimArg,

    -- * Runtime Dimension Specs & Boundary Validation
    DimSpec (..),
    ShapeError (..),
    specAsStatic,
    validateRuntimeDims,
    resolveReshapeDims,
    formatDims,
    formatSpecs,

    -- * Poly-Kinded Dimension & Nat Reification
    KnownDim (..),
    dimSpecOf,
    KnownNats (..),
    natInt,
    natValsOf,

    -- * Coordinates, Shape-Tree Tag & Named @#axis@ Labels
    Sh,
    TypedSh,
    Z (..),
    (:.) (..),
    Axis (..),

    -- * Type-Level Shape Algebra
    Size,
    Rank,
    AxisDim,
    RemoveAxis,
    InsertAxis,
    ReplaceAxis,
    DropAxes,
    AppendAxes,
    GatherAxisShape,
    ScatterAxisShape,
    PadAxisShape,
    ConcatAxisShape,
    PermuteShape,
    LookupAxis,
    IsPosDim,
    IsNonEmptyShape,

    -- * Compile-Time Shape & Axis Proofs ('Unsatisfiable'-Powered)
    CheckAxisInBounds,
    CheckAxisNonEmpty,
    CheckDimPositive,
    CheckNonEmptyShape,
    CheckSliceBounds,
    CheckIndexBounds,
    CheckContigAxis,
    CheckGeneralize,
    ValidPerm,
    ValidAxis,
    ValidNonEmptyAxis,
    ValidNormAxis,
    ValidNamedAxis,
    ValidNamedNonEmptyAxis,
    ValidNamedNormAxis,
    ValidContigSlice,
    ValidNamedContigSlice,
    ValidIm2Col,
    ValidConv2D,

    -- * Two-Tier Shape Classes & Visible Reifiers
    TensorShape (..),
    Shape (..),
    shapeRank,
    shapeSpecsOf,
    shapeSize,
    dimsOf,
    indexTo,
    rowMajorIndexTo,
    indexFrom,
    inShapeOf,
    shapeStr,
  )
where

import Data.Kind (Constraint, Type)
import Data.List (intercalate)
import qualified Data.Map.Strict as Map
import Data.Type.Bool (If)
import Data.Type.Equality (type (==))
import qualified Data.Vector.Unboxed as U
import GHC.Base (quotInt, remInt)
import GHC.Exts (proxy#)
import GHC.OverloadedLabels (IsLabel (..))
import GHC.TypeError (ErrorMessage (..), TypeError, Unsatisfiable)
import GHC.TypeLits
  ( CmpNat,
    Div,
    KnownNat,
    KnownSymbol,
    Nat,
    Symbol,
    symbolVal',
    type (*),
    type (+),
    type (-),
    type (<=),
  )
import GHC.TypeNats (fromSNat, natSing)

-- ============================================================================
-- Algebraic Dimension Kind (`type data Dim`) & Runtime Dimension Specs
-- ============================================================================

-- | Pure type-level algebraic dimension terms (GHC 9.6+ @TypeData@, zero runtime constructors).
type data Dim
  = -- | Compile-time constant extent (e.g. @Fix 768@).
    Fix Nat
  | -- | Positive named symbolic dimension (enforced @>= 1@ at runtime boundary, e.g. @Sym "batch"@, @Sym "seq"@).
    Sym Symbol
  | -- | Non-negative named symbolic dimension (enforced @>= 0@ at runtime boundary, e.g. @Sym0 "k"@).
    Sym0 Symbol
  | -- | Symbolic sum (produced by 'PadAxisShape' / 'ConcatAxisShape').
    DAdd Dim Dim
  | -- | Symbolic product (produced by 'Size' / flattening).
    DMul Dim Dim
  | -- | Symbolic floor quotient.
    DDiv Dim Dim

-- | Lift a static @[Nat]@ shape list into @[Dim]@.
type LiftStatic :: [Nat] -> [Dim]
type family LiftStatic sh where
  LiftStatic '[] = '[]
  LiftStatic (n ': ns) = Fix n ': LiftStatic ns

-- | Normalize any dimension (@Nat@ or 'Dim') into 'Dim'.
type AsDim :: forall k. k -> Dim
type family AsDim @k d where
  AsDim @Nat n = Fix n
  AsDim @Dim d = d

-- | Poly-kinded lifting of any shape list (@[Nat]@ or @[Dim]@) into @[Dim]@.
type ToDimList :: [k] -> [Dim]
type family ToDimList sh where
  ToDimList '[] = '[]
  ToDimList (d ': ds) = AsDim d ': ToDimList ds

-- | Runtime dimension argument binding an explicit symbolic dimension @name@
-- when it is not already determined by input tensors (e.g. @dimArg "seq" 256@).
type DimArg :: Symbol -> Type
newtype DimArg name = DimArg {unDimArg :: Int}
  deriving (Eq, Ord, Show)

-- | Type-level input-list tag corresponding to a 'DimArg' parameter in 'Data.Tensor.Compiler.Backend.Plan'.
type DimTag :: Symbol -> Type
data DimTag name

-- | Idiomatic @OverloadedLabels@ constructor for 'DimArg' (matching @#axis@ labels):
--
-- @
-- run plan (dim #seq 256)
-- @
{-# INLINE dim #-}
dim :: (KnownSymbol name) => Axis name -> Int -> DimArg name
dim _ !n = DimArg n

-- | Visible @RequiredTypeArguments@ constructor for 'DimArg':
--
-- @
-- run plan (dimArg "seq" 256)
-- @
{-# INLINE dimArg #-}
dimArg :: forall (name :: Symbol) -> (KnownSymbol name) => Int -> DimArg name
dimArg _ !n = DimArg n

-- | Reified term-level descriptor of a type-level dimension (@Nat@ or 'Dim').
data DimSpec
  = SpecFix !Int
  | SpecSym !String !Int
  | SpecAdd !DimSpec !DimSpec
  | SpecMul !DimSpec !DimSpec
  | SpecDiv !DimSpec !DimSpec
  deriving (Eq, Ord, Show)

-- | Structured runtime validation failure when constructing dynamic tensors at IO boundaries.
data ShapeError
  = RankMismatch !Int ![Int]
  | StaticDimMismatch !Int !Int !Int
  | DimBelowMin !String !Int !Int
  | SymDimConflict !String !Int !Int
  | DerivedDimMismatch !Int !Int !Int
  | ElementCountMismatch !Int !Int
  deriving (Eq, Show)

-- | Evaluate a 'DimSpec' if it contains only compile-time constants.
specAsStatic :: DimSpec -> Maybe Int
specAsStatic = \case
  SpecFix n -> Just n
  SpecSym _ _ -> Nothing
  SpecAdd a b -> (+) <$> specAsStatic a <*> specAsStatic b
  SpecMul a b -> (*) <$> specAsStatic a <*> specAsStatic b
  SpecDiv a b -> do
    na <- specAsStatic a
    nb <- specAsStatic b
    if nb == 0 then Nothing else Just (na `div` nb)

-- | Validate a runtime @[Int]@ dimension vector against a compile-time @[DimSpec]@ template,
-- unifying repeated symbolic names and checking positivity (@>= 1@ for 'Sym', @>= 0@ for 'Sym0').
validateRuntimeDims :: [DimSpec] -> [Int] -> Either ShapeError [Int]
validateRuntimeDims specs dims
  | length specs /= length dims = Left (RankMismatch (length specs) dims)
  | otherwise = do
      env <- foldl' bindStep (Right Map.empty) (zip3 [0 :: Int ..] specs dims)
      mapM (verifyStep env) (zip3 [0 :: Int ..] specs dims)
  where
    bindStep eEnv (ax, spec, act) = do
      env <- eEnv
      case spec of
        SpecFix c
          | act == c -> Right env
          | otherwise -> Left (StaticDimMismatch ax c act)
        SpecSym nm minV
          | act < minV -> Left (DimBelowMin nm minV act)
          | Just prev <- Map.lookup nm env,
            prev /= act ->
              Left (SymDimConflict nm prev act)
          | otherwise -> Right (Map.insert nm act env)
        _ -> Right env

    evalSpec env = \case
      SpecFix c -> Just c
      SpecSym nm _ -> Map.lookup nm env
      SpecAdd a b -> (+) <$> evalSpec env a <*> evalSpec env b
      SpecMul a b -> (*) <$> evalSpec env a <*> evalSpec env b
      SpecDiv a b -> do
        va <- evalSpec env a
        vb <- evalSpec env b
        if vb == 0 then Nothing else Just (va `div` vb)

    verifyStep env (ax, spec, act) =
      case evalSpec env spec of
        Just expected
          | expected == act -> Right act
          | otherwise -> Left (DerivedDimMismatch ax expected act)
        Nothing ->
          if act >= 0
            then Right act
            else Left (DerivedDimMismatch ax 0 act)

-- | Compute runtime target dimensions for 'Data.Tensor.Source.reshape' / 'Data.Tensor.Source.unsafeReshape'
-- by solving symbolic bindings from @(srcSpecs, srcDims)@ (including affine @c + sym@ and
-- scaled @c * sym@ / multi-axis products) and evaluating @tgtSpecs@.
resolveReshapeDims :: String -> [DimSpec] -> [Int] -> [DimSpec] -> [Int]
resolveReshapeDims caller srcSpecs srcDims tgtSpecs
  | Just staticTgt <- traverse specAsStatic tgtSpecs = staticTgt
  | otherwise =
      let pairs = zip srcSpecs srcDims
          evalKnown env = \case
            SpecFix c -> Just c
            SpecSym nm _ -> Map.lookup nm env
            SpecAdd a b -> (+) <$> evalKnown env a <*> evalKnown env b
            SpecMul a b -> (*) <$> evalKnown env a <*> evalKnown env b
            SpecDiv a b -> do
              va <- evalKnown env a
              vb <- evalKnown env b
              if vb == 0 then Nothing else Just (va `div` vb)
          solveOne env (spec, val) = case spec of
            SpecSym nm _ -> Map.insert nm val env
            SpecAdd a b
              | Just va <- evalKnown env a -> solveOne env (b, val - va)
              | Just vb <- evalKnown env b -> solveOne env (a, val - vb)
            SpecMul a b
              | Just va <- evalKnown env a, va /= 0, val `rem` va == 0 -> solveOne env (b, val `quot` va)
              | Just vb <- evalKnown env b, vb /= 0, val `rem` vb == 0 -> solveOne env (a, val `quot` vb)
            _ -> env
          solveFixpoint env =
            let env' = foldl' solveOne env pairs
             in if Map.size env' == Map.size env then env' else solveFixpoint env'
          env0 = solveFixpoint Map.empty
       in case traverse (evalKnown env0) tgtSpecs of
            Just outDims -> outDims
            Nothing ->
              error $
                caller
                  ++ ": cannot infer symbolic target shape "
                  ++ formatSpecs tgtSpecs
                  ++ " from source shape "
                  ++ formatDims srcDims
                  ++ " ("
                  ++ formatSpecs srcSpecs
                  ++ ")"

formatDims :: [Int] -> String
formatDims ds = "[" ++ intercalate "×" (map show ds) ++ "]"

formatSpecs :: [DimSpec] -> String
formatSpecs specs = "[" ++ intercalate "×" (map go specs) ++ "]"
  where
    go (SpecFix n) = show n
    go (SpecSym nm _) = nm
    go (SpecAdd a b) = "(" ++ go a ++ "+" ++ go b ++ ")"
    go (SpecMul a b) = go a ++ "*" ++ go b
    go (SpecDiv a b) = "(" ++ go a ++ "/" ++ go b ++ ")"

-- ============================================================================
-- Poly-Kinded Dimension Reification (`KnownDim` for both `Nat` and `Dim`)
-- ============================================================================

-- | Reify a single type-level dimension (@d :: Nat@ or @d :: Dim@) into a 'DimSpec'.
type KnownDim :: forall {k}. k -> Constraint
class KnownDim d where
  dimSpec :: DimSpec

instance (KnownNat n) => KnownDim (n :: Nat) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecFix (natInt n)

instance (KnownNat n) => KnownDim (Fix n) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecFix (natInt n)

instance (KnownSymbol s) => KnownDim (Sym s) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecSym (symbolVal' (proxy# @s)) 1

instance (KnownSymbol s) => KnownDim (Sym0 s) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecSym (symbolVal' (proxy# @s)) 0

instance (KnownDim a, KnownDim b) => KnownDim (DAdd a b) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecAdd (dimSpec @a) (dimSpec @b)

instance (KnownDim a, KnownDim b) => KnownDim (DMul a b) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecMul (dimSpec @a) (dimSpec @b)

instance (KnownDim a, KnownDim b) => KnownDim (DDiv a b) where
  {-# INLINE dimSpec #-}
  dimSpec = SpecDiv (dimSpec @a) (dimSpec @b)

-- | Visible @RequiredTypeArguments@ reifier for any @Nat@ or 'Dim'.
{-# INLINE dimSpecOf #-}
dimSpecOf :: forall d -> (KnownDim d) => DimSpec
dimSpecOf d = dimSpec @d

-- ============================================================================
-- Coordinate Types, Axis Labels & Poly-Kinded Algebraic Shape Type Families
-- ============================================================================

-- | Kind-bridging wrapper lifting a poly-kinded shape list @sh :: [k]@ (@[Nat]@ or @[Dim]@)
-- into 'Type' for heterogeneous tensor trees (@(:&)@ and tuples).
type Sh :: forall {k}. [k] -> Type
data Sh sh

-- | Element-typed shape tag pairing a poly-kinded shape @sh :: [k]@ with an explicit
-- scalar type @e :: Type@ in multi-'Data.Tensor.DType.DType' compiled 'Data.Tensor.Compiler.Backend.Plan's.
type TypedSh :: forall {k}. [k] -> Type -> Type
data TypedSh sh e

-- | Zero-dimensional coordinate terminator for value-level 'Index'.
data Z = Z
  deriving (Show, Read, Eq, Ord)

infixr 3 :.

-- | Value-level N-dimensional coordinate cons (@i :. j :. Z@).
data m :. n = !m :. !n
  deriving (Show, Read, Eq, Ord)

-- | First-class compile-time axis label token constructed via @OverloadedLabels@ (e.g. @#seqK@).
type Axis :: Symbol -> Type
data Axis name = Axis
  deriving (Show, Eq, Ord)

instance (name ~ name') => IsLabel name (Axis name') where
  fromLabel = Axis

-- | Semiring addition normalizer on 'Dim' (folds constants, @0@ identity, and canonicalizes constant addends to the right).
type NormAddDim :: Dim -> Dim -> Dim
type family NormAddDim a b where
  NormAddDim (Fix 0) b = b
  NormAddDim a (Fix 0) = a
  NormAddDim (Fix a) (Fix b) = Fix (a + b)
  NormAddDim (DAdd a (Fix b)) (Fix c) = NormAddDim a (Fix (b + c))
  NormAddDim (DAdd (Fix a) b) (Fix c) = NormAddDim b (Fix (a + c))
  NormAddDim (Fix a) (DAdd (Fix b) c) = NormAddDim (Fix (a + b)) c
  NormAddDim (Fix a) (DAdd b (Fix c)) = NormAddDim b (Fix (a + c))
  NormAddDim (Fix a) b = DAdd b (Fix a)
  NormAddDim a b = DAdd a b

-- | Semiring multiplication normalizer on 'Dim' (right-associates products, pulls constant factors
-- to the front, and folds constants, @0@ annihilator, and @1@ identity).
type NormMulDim :: Dim -> Dim -> Dim
type family NormMulDim a b where
  NormMulDim (Fix 0) _ = Fix 0
  NormMulDim _ (Fix 0) = Fix 0
  NormMulDim (Fix 1) b = b
  NormMulDim a (Fix 1) = a
  NormMulDim (Fix a) (Fix b) = Fix (a * b)
  NormMulDim (DMul x y) z = NormMulDim x (NormMulDim y z)
  NormMulDim (Fix a) (DMul (Fix b) c) = NormMulDim (Fix (a * b)) c
  NormMulDim a (Fix b) = NormMulDim (Fix b) a
  NormMulDim a (DMul (Fix b) c) = NormMulDim (Fix b) (DMul a c)
  NormMulDim a b = DMul a b

-- | Lift a type-level 'Nat' into dimension kind @k@ (@Nat@ or 'Dim').
type DimFromNat :: forall k. Nat -> k
type family DimFromNat @k n where
  DimFromNat @Nat n = n
  DimFromNat @Dim n = Fix n

-- | Poly-kinded dimension addition (@+@ on 'Nat', 'NormAddDim' on 'Dim').
type DimAdd :: forall k. k -> k -> k
type family DimAdd @k a b where
  DimAdd @Nat a b = a + b
  DimAdd @Dim a b = NormAddDim a b

-- | Poly-kinded dimension multiplication (@*@ on 'Nat', 'NormMulDim' on 'Dim').
type DimMul :: forall k. k -> k -> k
type family DimMul @k a b where
  DimMul @Nat a b = a * b
  DimMul @Dim a b = NormMulDim a b

-- | Total number of scalar elements in shape @sh :: [k]@ (@Nat@ for @[Nat]@, normalized 'Dim' for @[Dim]@).
type Size :: forall k. [k] -> k
type family Size @k sh where
  Size @Nat '[] = 1
  Size @Nat (d ': sh) = d * Size sh
  Size @Dim '[] = Fix 1
  Size @Dim (d ': sh) = NormMulDim d (Size sh)

-- | Compile-time tensor rank (number of axes; always a static 'Nat' for both @[Nat]@ and @[Dim]@).
type Rank :: [k] -> Nat
type family Rank sh where
  Rank '[] = 0
  Rank (_ ': sh) = 1 + Rank sh

-- | Compile-time extent of axis @ax@ (0-indexed).
type AxisDim :: Nat -> [k] -> k
type family AxisDim ax sh where
  AxisDim 0 (d ': _) = d
  AxisDim n (_ ': sh) = AxisDim (n - 1) sh

-- | Remove axis @ax@ from shape @sh@ (used for axis reductions).
type RemoveAxis :: Nat -> [k] -> [k]
type family RemoveAxis ax sh where
  RemoveAxis 0 (_ ': sh) = sh
  RemoveAxis n (d ': sh) = d ': RemoveAxis (n - 1) sh

-- | Insert a new axis of extent @newD@ at position @ax@ (adjoint of 'RemoveAxis').
type InsertAxis :: Nat -> k -> [k] -> [k]
type family InsertAxis ax newD sh where
  InsertAxis 0 newD sh = newD ': sh
  InsertAxis n newD (d ': sh) = d ': InsertAxis (n - 1) newD sh

-- | Replace extent of axis @ax@ with @newD@ (used for zero-copy axis slicing).
type ReplaceAxis :: Nat -> k -> [k] -> [k]
type family ReplaceAxis ax newD sh where
  ReplaceAxis 0 newD (_ ': sh) = newD ': sh
  ReplaceAxis n newD (d ': sh) = d ': ReplaceAxis (n - 1) newD sh

-- | Drop the first @n@ leading axes from shape @sh@.
type DropAxes :: Nat -> [k] -> [k]
type family DropAxes n sh where
  DropAxes 0 sh = sh
  DropAxes _ '[] = '[]
  DropAxes n (_ ': sh) = DropAxes (n - 1) sh

type IsUnitDim :: forall k. k -> Bool
type family IsUnitDim @k d where
  IsUnitDim @Nat 1 = 'True
  IsUnitDim @Nat _ = 'False
  IsUnitDim @Dim (Fix 1) = 'True
  IsUnitDim @Dim _ = 'False

type AllUnitAxes :: [k] -> Bool
type family AllUnitAxes sh where
  AllUnitAxes '[] = 'True
  AllUnitAxes (d ': ds) = If (IsUnitDim d) (AllUnitAxes ds) 'False

-- | Concatenate two axis lists at the type level.
type AppendAxes :: [k] -> [k] -> [k]
type family AppendAxes xs ys where
  AppendAxes xs '[] = xs
  AppendAxes '[] ys = ys
  AppendAxes (x ': xs) ys = x ': AppendAxes xs ys

-- | Shape produced by replacing axis @ax@ of @sh@ with all axes of index tensor shape @idxSh@
-- (e.g. @GatherAxisShape 1 '[seq, batch] '[dModel, vocab] ~ '[dModel, seq, batch]@).
type GatherAxisShape :: Nat -> [k] -> [k] -> [k]
type family GatherAxisShape ax idxSh sh where
  GatherAxisShape 0 idxSh (_ ': rest) = AppendAxes idxSh rest
  GatherAxisShape n idxSh (d ': rest) = d ': GatherAxisShape (n - 1) idxSh rest

-- | Dual of 'GatherAxisShape': recovers destination shape @outSh@ (with extent @outDim@ at axis @ax@)
-- from source shape @srcSh@ and index shape @idxSh@.
type ScatterAxisShape :: Nat -> k -> [k] -> [k] -> [k]
type family ScatterAxisShape ax outDim idxSh srcSh where
  ScatterAxisShape 0 outDim '[] srcSh = outDim ': srcSh
  ScatterAxisShape 0 outDim (_ ': idxRest) (_ ': srcRest) = ScatterAxisShape 0 outDim idxRest srcRest
  ScatterAxisShape n outDim idxSh (d ': srcRest) = d ': ScatterAxisShape (n - 1) outDim idxSh srcRest

-- | Shape produced by padding axis @ax@ by @before@ elements before and @after@ elements after.
type PadAxisShape :: forall k. Nat -> Nat -> Nat -> [k] -> [k]
type PadAxisShape @k ax before after sh =
  ReplaceAxis ax (DimAdd (DimAdd (DimFromNat @k before) (AxisDim ax sh)) (DimFromNat @k after)) sh

-- | Shape produced by concatenating @sh1@ and @sh2@ along axis @ax@.
type ConcatAxisShape :: Nat -> [k] -> [k] -> [k]
type ConcatAxisShape ax sh1 sh2 =
  ReplaceAxis ax (DimAdd (AxisDim ax sh1) (AxisDim ax sh2)) sh1

-- | Permute shape @sh@ according to a type-level axis permutation @perm@.
type PermuteShape :: [Nat] -> [k] -> [k]
type family PermuteShape perm sh where
  PermuteShape '[] _ = '[]
  PermuteShape (p ': ps) sh = AxisDim p sh ': PermuteShape ps sh

-- | Resolve a named axis @name@ against an axis-name list @names :: [Symbol]@ at compile time.
type LookupAxis :: Symbol -> [Symbol] -> Nat
type family LookupAxis name names where
  LookupAxis name (name ': _) = 0
  LookupAxis name (_ ': rest) = 1 + LookupAxis name rest
  LookupAxis name '[] =
    TypeError
      ( 'Text "Named axis #"
          ':<>: 'Text name
          ':<>: 'Text " was not found in the declared axis list"
      )

-- | Compile-time positivity predicate (@> 0@) across both @Nat@ and 'Dim'.
-- Positive symbolic dimensions ('Sym') satisfy @IsPosDim (Sym s) ~ 'True@ by boundary invariant.
type IsPosDim :: forall k. k -> Bool
type family IsPosDim @k d where
  IsPosDim @Nat n = CmpNat 0 n == 'LT
  IsPosDim @Dim (Fix n) = CmpNat 0 n == 'LT
  IsPosDim @Dim (Sym _) = 'True
  IsPosDim @Dim (Sym0 _) = 'False
  IsPosDim @Dim (DAdd a b) = If (IsPosDim a) 'True (IsPosDim b)
  IsPosDim @Dim (DMul a b) = If (IsPosDim a) (IsPosDim b) 'False
  IsPosDim @Dim (DDiv _ _) = 'False

-- | True when every axis of @sh@ is provably strictly positive (@Size sh > 0@).
type IsNonEmptyShape :: [k] -> Bool
type family IsNonEmptyShape sh where
  IsNonEmptyShape '[] = 'True
  IsNonEmptyShape (d ': ds) = If (IsPosDim d) (IsNonEmptyShape ds) 'False

-- | Compile-time slice bounds check (@start + len <= d@ when @d@ is static; runtime-checked when symbolic).
type SliceInBounds :: forall k. Nat -> Nat -> k -> Bool
type family SliceInBounds @k start len d where
  SliceInBounds @Nat start len n = CmpNat (start + len) (n + 1) == 'LT
  SliceInBounds @Dim start len (Fix n) = CmpNat (start + len) (n + 1) == 'LT
  SliceInBounds @Dim _ _ _ = 'True

-- | Compile-time index bounds check (@idx < d@ when @d@ is static; runtime-checked when symbolic).
type IndexInBounds :: forall k. Nat -> k -> Bool
type family IndexInBounds @k idx d where
  IndexInBounds @Nat idx n = CmpNat idx n == 'LT
  IndexInBounds @Dim idx (Fix n) = CmpNat idx n == 'LT
  IndexInBounds @Dim _ _ = 'True

type LengthSymbols :: [Symbol] -> Nat
type family LengthSymbols xs where
  LengthSymbols '[] = 0
  LengthSymbols (_ ': xs) = 1 + LengthSymbols xs

type ElemSymbol :: Symbol -> [Symbol] -> Bool
type family ElemSymbol x xs where
  ElemSymbol _ '[] = 'False
  ElemSymbol x (x ': _) = 'True
  ElemSymbol x (_ ': xs) = ElemSymbol x xs

type AllUniqueSymbols :: [Symbol] -> Bool
type family AllUniqueSymbols xs where
  AllUniqueSymbols '[] = 'True
  AllUniqueSymbols (x ': xs) = If (ElemSymbol x xs) 'False (AllUniqueSymbols xs)

type ElemNat :: Nat -> [Nat] -> Bool
type family ElemNat x xs where
  ElemNat _ '[] = 'False
  ElemNat x (x ': _) = 'True
  ElemNat x (_ ': xs) = ElemNat x xs

type AllUniqueNats :: [Nat] -> Bool
type family AllUniqueNats xs where
  AllUniqueNats '[] = 'True
  AllUniqueNats (x ': xs) = If (ElemNat x xs) 'False (AllUniqueNats xs)

type AllLessThan :: Nat -> [Nat] -> Bool
type family AllLessThan n xs where
  AllLessThan _ '[] = 'True
  AllLessThan n (x ': xs) = If (CmpNat x n == 'LT) (AllLessThan n xs) 'False

type LengthNats :: [Nat] -> Nat
type family LengthNats xs where
  LengthNats '[] = 0
  LengthNats (_ ': xs) = 1 + LengthNats xs

-- | Reify a type-level 'Nat' to an 'Int' via GHC 9.10+ @RequiredTypeArguments@ and 'SNat'.
{-# INLINE natInt #-}
natInt :: forall n -> (KnownNat n) => Int
natInt n = fromIntegral (fromSNat (natSing @n))

-- | Reify a type-level list of 'Nat's to a value-level @[Int]@.
type KnownNats :: [Nat] -> Constraint
class KnownNats ns where
  natVals :: [Int]

instance KnownNats '[] where
  {-# INLINE natVals #-}
  natVals = []

instance (KnownNat n, KnownNats ns) => KnownNats (n ': ns) where
  {-# INLINE natVals #-}
  natVals = natInt n : natVals @ns

-- | Reify a type-level @[Nat]@ list via @RequiredTypeArguments@.
{-# INLINE natValsOf #-}
natValsOf :: forall ns -> (KnownNats ns) => [Int]
natValsOf ns = natVals @ns

-- ============================================================================
-- Unsatisfiable-Powered Compile-Time Proofs (Static & Algebraic Shapes)
-- ============================================================================

-- | Constraint-level type assertion powered by GHC 9.8+ 'Unsatisfiable'.
type Assert :: Bool -> ErrorMessage -> Constraint
type family Assert cond msg where
  Assert 'True _ = ()
  Assert 'False msg = Unsatisfiable msg

type CheckPermLength :: [Nat] -> [k] -> Constraint
type CheckPermLength perm sh =
  Assert
    (LengthNats perm == Rank sh)
    ( 'Text "Invalid axis permutation "
        ':<>: 'ShowType perm
        ':<>: 'Text " for shape "
        ':<>: 'ShowType sh
        ':<>: 'Text ": expected length "
        ':<>: 'ShowType (Rank sh)
        ':<>: 'Text ", got "
        ':<>: 'ShowType (LengthNats perm)
    )

type CheckPermUnique :: [Nat] -> Constraint
type CheckPermUnique perm =
  Assert
    (AllUniqueNats perm)
    ( 'Text "Invalid axis permutation "
        ':<>: 'ShowType perm
        ':<>: 'Text ": contains duplicate axis indices"
    )

type CheckPermInBounds :: [Nat] -> [k] -> Constraint
type CheckPermInBounds perm sh =
  Assert
    (AllLessThan (Rank sh) perm)
    ( 'Text "Invalid axis permutation "
        ':<>: 'ShowType perm
        ':<>: 'Text " for shape "
        ':<>: 'ShowType sh
        ':<>: 'Text ": axis index out of bounds for rank "
        ':<>: 'ShowType (Rank sh)
    )

type CheckAxisInBounds :: Nat -> [k] -> Constraint
type CheckAxisInBounds ax sh =
  Assert
    (CmpNat ax (Rank sh) == 'LT)
    ( 'Text "Axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " is out of bounds for shape "
        ':<>: 'ShowType sh
        ':<>: 'Text " (rank "
        ':<>: 'ShowType (Rank sh)
        ':<>: 'Text ")"
    )

type CheckAxisNonEmpty :: Nat -> [k] -> Constraint
type CheckAxisNonEmpty ax sh =
  Assert
    (IsPosDim (AxisDim ax sh))
    ( 'Text "Axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " ("
        ':<>: 'ShowType (AxisDim ax sh)
        ':<>: 'Text ") of shape "
        ':<>: 'ShowType sh
        ':<>: 'Text " must be provably non-empty (extent >= 1; use Sym instead of Sym0)"
    )

type CheckDimPositive :: Symbol -> k -> Constraint
type CheckDimPositive label d =
  Assert
    (IsPosDim d)
    ( 'Text label
        ':<>: 'Text " ("
        ':<>: 'ShowType d
        ':<>: 'Text ") must be provably positive (>= 1)"
    )

type CheckNonEmptyShape :: [k] -> Constraint
type CheckNonEmptyShape sh =
  Assert
    (IsNonEmptyShape sh)
    ( 'Text "Shape "
        ':<>: 'ShowType sh
        ':<>: 'Text " must be provably non-empty (all axes >= 1)"
    )

type CheckSliceBounds :: Nat -> Nat -> Nat -> [k] -> Constraint
type CheckSliceBounds ax start len sh =
  Assert
    (SliceInBounds start len (AxisDim ax sh))
    ( 'Text "Slice ["
        ':<>: 'ShowType start
        ':<>: 'Text " .. "
        ':<>: 'ShowType (start + len - 1)
        ':<>: 'Text "] exceeds axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " extent "
        ':<>: 'ShowType (AxisDim ax sh)
    )

type CheckIndexBounds :: Symbol -> Nat -> k -> Constraint
type CheckIndexBounds label idx d =
  Assert
    (IndexInBounds idx d)
    ( 'Text label
        ':<>: 'Text " index "
        ':<>: 'ShowType idx
        ':<>: 'Text " out of bounds for extent "
        ':<>: 'ShowType d
    )

-- | Compile-time proof that slicing along axis @ax@ yields a single physically
-- contiguous memory block in column-major layout (all trailing axes after @ax@ have extent @1@).
type CheckContigAxis :: Nat -> [k] -> Constraint
type CheckContigAxis ax sh =
  Assert
    (AllUnitAxes (DropAxes (ax + 1) sh))
    ( 'Text "Zero-copy contiguous buffer slice along axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " of shape "
        ':<>: 'ShowType sh
        ':<>: 'Text " requires all trailing axes after axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " to have extent 1 (place the sliced axis last in column-major layout)"
    )

type CheckNamedAxes :: [Symbol] -> [k] -> Constraint
type CheckNamedAxes names sh =
  ( Assert
      (LengthSymbols names == Rank sh)
      ( 'Text "Named axes "
          ':<>: 'ShowType names
          ':<>: 'Text " do not match rank "
          ':<>: 'ShowType (Rank sh)
          ':<>: 'Text " of shape "
          ':<>: 'ShowType sh
      ),
    Assert
      (AllUniqueSymbols names)
      ( 'Text "Named axes "
          ':<>: 'ShowType names
          ':<>: 'Text " contain duplicate axis labels"
      )
  )

type CheckPositive :: Symbol -> Nat -> Constraint
type CheckPositive label n =
  Assert
    (CmpNat 0 n == 'LT)
    ( 'Text label
        ':<>: 'Text " must be positive (> 0), got "
        ':<>: 'ShowType n
    )

-- | Compile-time proof for zero-copy generalization of a static shape @sh1@ into an algebraic shape @sh2@
-- (verifying rank, static extents, positivity of 'Sym' bindings, and consistency of repeated symbols).
type LookupSymBinding :: Symbol -> [(Symbol, Nat)] -> Maybe Nat
type family LookupSymBinding s env where
  LookupSymBinding _ '[] = 'Nothing
  LookupSymBinding s ('(s, n) ': _) = 'Just n
  LookupSymBinding s (_ ': rest) = LookupSymBinding s rest

type AsStaticNat :: forall k. k -> Nat
type family AsStaticNat @k d where
  AsStaticNat @Nat n = n
  AsStaticNat @Dim (Fix n) = n
  AsStaticNat @Dim d =
    TypeError ('Text "generalizeShape requires a static source shape, got dynamic axis " ':<>: 'ShowType d)

type GeneralizeStep :: [Nat] -> [Dim] -> [(Symbol, Nat)] -> Constraint
type family GeneralizeStep src tgt env where
  GeneralizeStep '[] '[] _ = ()
  GeneralizeStep (n ': ns) (Fix m ': ds) env =
    ( Assert
        (n == m)
        ('Text "Static dimension mismatch in generalizeShape: " ':<>: 'ShowType n ':<>: 'Text " vs Fix " ':<>: 'ShowType m),
      GeneralizeStep ns ds env
    )
  GeneralizeStep (n ': ns) (Sym s ': ds) env =
    ( Assert
        (CmpNat 0 n == 'LT)
        ('Text "Cannot bind 0-sized axis to positive Sym " ':<>: 'ShowType s ':<>: 'Text " (use Sym0)"),
      GeneralizeBindSym s n ns ds env
    )
  GeneralizeStep (n ': ns) (Sym0 s ': ds) env =
    GeneralizeBindSym s n ns ds env
  GeneralizeStep (_ ': _) '[] _ =
    Unsatisfiable ('Text "Rank mismatch in generalizeShape (source has more axes than target)")
  GeneralizeStep '[] (_ ': _) _ =
    Unsatisfiable ('Text "Rank mismatch in generalizeShape (target has more axes than source)")
  GeneralizeStep _ (d ': _) _ =
    Unsatisfiable ('Text "Unsupported compound target dimension in generalizeShape: " ':<>: 'ShowType d)

type GeneralizeBindSym :: Symbol -> Nat -> [Nat] -> [Dim] -> [(Symbol, Nat)] -> Constraint
type family GeneralizeBindSym s n ns ds env where
  GeneralizeBindSym s n ns ds env =
    GeneralizeCheckPrev (LookupSymBinding s env) s n ns ds env

type GeneralizeCheckPrev :: Maybe Nat -> Symbol -> Nat -> [Nat] -> [Dim] -> [(Symbol, Nat)] -> Constraint
type family GeneralizeCheckPrev prev s n ns ds env where
  GeneralizeCheckPrev 'Nothing s n ns ds env = GeneralizeStep ns ds ('(s, n) ': env)
  GeneralizeCheckPrev ('Just prev) s n ns ds env =
    ( Assert
        (prev == n)
        ( 'Text "Conflicting static extents bound to repeated symbol Sym "
            ':<>: 'ShowType s
            ':<>: 'Text ": "
            ':<>: 'ShowType prev
            ':<>: 'Text " vs "
            ':<>: 'ShowType n
        ),
      GeneralizeStep ns ds env
    )

type ToNatList :: [k] -> [Nat]
type family ToNatList sh where
  ToNatList '[] = '[]
  ToNatList (d ': ds) = AsStaticNat d ': ToNatList ds

type CheckGeneralize :: [k1] -> [Dim] -> Constraint
type CheckGeneralize sh1 sh2 = GeneralizeStep (ToNatList sh1) sh2 '[]

-- | Compile-time proof that @perm@ is a valid bijection on @[0 .. Rank sh - 1]@.
type ValidPerm :: [Nat] -> [k] -> Constraint
type ValidPerm perm sh =
  ( CheckPermLength perm sh,
    CheckPermUnique perm,
    CheckPermInBounds perm sh,
    KnownNats perm
  )

-- | Compile-time proof that @ax@ is a valid axis index in @sh@ with a valid reduced shape.
type ValidAxis :: Nat -> [k] -> Constraint
type ValidAxis ax sh =
  ( TensorShape sh,
    TensorShape (RemoveAxis ax sh),
    KnownNat ax,
    CheckAxisInBounds ax sh
  )

-- | Compile-time proof that @ax@ is a valid non-empty axis in @sh@.
type ValidNonEmptyAxis :: Nat -> [k] -> Constraint
type ValidNonEmptyAxis ax sh =
  ( ValidAxis ax sh,
    KnownDim (AxisDim ax sh),
    CheckAxisNonEmpty ax sh
  )

-- | Compile-time proof that axis @ax@ can be reduced and expanded back to @sh@
-- (used by @varAxis@, @softmaxAxis@, @logSoftmaxAxis@, @layerNormAxis@, @rmsNormAxis@).
type ValidNormAxis :: Nat -> [k] -> Constraint
type ValidNormAxis ax sh =
  ( ValidNonEmptyAxis ax sh,
    ax <= Rank (RemoveAxis ax sh),
    InsertAxis ax (AxisDim ax sh) (RemoveAxis ax sh) ~ sh
  )

-- | Compile-time proof that @names@ uniquely labels every axis of @sh@ and @name@ is a valid axis.
type ValidNamedAxis :: [Symbol] -> Symbol -> [k] -> Constraint
type ValidNamedAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for non-empty named axis reductions.
type ValidNamedNonEmptyAxis :: [Symbol] -> Symbol -> [k] -> Constraint
type ValidNamedNonEmptyAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidNonEmptyAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for named axis normalization / softmax.
type ValidNamedNormAxis :: [Symbol] -> Symbol -> [k] -> Constraint
type ValidNamedNormAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidNormAxis (LookupAxis name names) sh
  )

-- | Poly-kinded compile-time proof that @shOut@ is a valid physically-contiguous
-- column-major slice of @sh@ along axis @ax@ (works seamlessly across @[Nat]@ and @[Dim]@).
type ValidContigSlice :: Nat -> [k1] -> [k2] -> Constraint
type ValidContigSlice ax sh shOut =
  ( TensorShape sh,
    TensorShape shOut,
    KnownNat ax,
    Rank sh ~ Rank shOut,
    CheckAxisInBounds ax sh,
    CheckContigAxis ax sh,
    RemoveAxis ax (ToDimList sh) ~ RemoveAxis ax (ToDimList shOut)
  )

-- | Named-axis variant of 'ValidContigSlice' (e.g. @sliceMutNamed \@'[\"d\", \"seq\"] #seq start len buf@).
type ValidNamedContigSlice :: [Symbol] -> Symbol -> [k1] -> [k2] -> Constraint
type ValidNamedContigSlice names name sh shOut =
  ( CheckNamedAxes names sh,
    ValidContigSlice (LookupAxis name names) sh shOut
  )

-- | Compile-time proof of a valid 2D sliding-window @im2col@ geometry with strides @(sH, sW)@.
type ValidIm2Col :: Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Constraint
type ValidIm2Col sH sW h w cIn batch kH kW outH outW =
  ( KnownNat sH,
    KnownNat sW,
    KnownNat h,
    KnownNat w,
    KnownNat cIn,
    KnownNat batch,
    KnownNat kH,
    KnownNat kW,
    KnownNat outH,
    KnownNat outW,
    KnownNat (outH * outW),
    KnownNat (kH * kW * cIn),
    CheckPositive "strideH" sH,
    CheckPositive "strideW" sW,
    CheckPositive "kernelH" kH,
    CheckPositive "kernelW" kW,
    kH <= h,
    kW <= w,
    outH ~ (Div (h - kH) sH + 1),
    outW ~ (Div (w - kW) sW + 1)
  )

-- | Compile-time proof of a valid 2D convolution geometry with strides @(sH, sW)@.
type ValidConv2D :: Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Nat -> Constraint
type ValidConv2D sH sW h w cIn cOut batch kH kW outH outW =
  ( ValidIm2Col sH sW h w cIn batch kH kW outH outW,
    KnownNat cOut
  )

-- ============================================================================
-- Two-Tier Shape Hierarchy: `TensorShape` (Static + Symbolic) & `Shape` (Static)
-- ============================================================================

-- | Any compile-time known-rank shape (@sh :: [Nat]@ or @sh :: [Dim]@).
-- Supports symbolic operators, reverse-mode AD, JIT compilation/execution,
-- and runtime-dims-parameterized N-D coordinate indexing.
type TensorShape :: forall {k}. [k] -> Constraint
class TensorShape sh where
  type Index sh :: Type

  rank :: Int
  shapeSpecs :: [DimSpec]

  toIndexWithDims :: [Int] -> Index sh -> Int
  toRowMajorIndexWithDims :: [Int] -> Index sh -> Int
  fromIndexWithDims :: [Int] -> Int -> Index sh
  inShapeWithDims :: [Int] -> Index sh -> Bool

instance TensorShape ('[] :: [k]) where
  type Index ('[] :: [k]) = Z

  {-# INLINE [1] rank #-}
  rank = 0

  {-# INLINE [1] shapeSpecs #-}
  shapeSpecs = []

  {-# INLINE [1] toIndexWithDims #-}
  toIndexWithDims _ Z = 0

  {-# INLINE [1] toRowMajorIndexWithDims #-}
  toRowMajorIndexWithDims _ Z = 0

  {-# INLINE [1] fromIndexWithDims #-}
  fromIndexWithDims _ _ = Z

  {-# INLINE [1] inShapeWithDims #-}
  inShapeWithDims _ Z = True

instance (TensorShape sh, KnownDim d) => TensorShape ((d ': sh) :: [k]) where
  type Index ((d ': sh) :: [k]) = Int :. Index sh

  {-# INLINE [1] rank #-}
  rank = rank @sh + 1

  {-# INLINE [1] shapeSpecs #-}
  shapeSpecs = dimSpec @d : shapeSpecs @sh

  {-# INLINE [1] toIndexWithDims #-}
  toIndexWithDims (d0 : ds) (x :. xs) = x + d0 * toIndexWithDims @sh ds xs
  toIndexWithDims [] _ = error "Data.Tensor.Shape.toIndexWithDims: empty runtime dims"

  {-# INLINE [1] toRowMajorIndexWithDims #-}
  toRowMajorIndexWithDims (_ : ds) (x :. xs) = x * product ds + toRowMajorIndexWithDims @sh ds xs
  toRowMajorIndexWithDims [] _ = error "Data.Tensor.Shape.toRowMajorIndexWithDims: empty runtime dims"

  {-# INLINE [1] fromIndexWithDims #-}
  fromIndexWithDims (d0 : ds) x = r :. fromIndexWithDims @sh ds (x `quotInt` d0)
    where
      r
        | rank @sh == 0 = x
        | otherwise = x `remInt` d0
  fromIndexWithDims [] _ = error "Data.Tensor.Shape.fromIndexWithDims: empty runtime dims"

  {-# INLINE [1] inShapeWithDims #-}
  inShapeWithDims (d0 : ds) (x :. xs) = x >= 0 && x < d0 && inShapeWithDims @sh ds xs
  inShapeWithDims [] _ = False

-- | Subclass of 'TensorShape' where every axis extent is statically known at compile time
-- (all @sh :: [Nat]@ and all-@Fix@ @sh :: [Dim]@).
type Shape :: forall {k}. [k] -> Constraint
class (TensorShape sh) => Shape sh where
  size :: Int
  shapeDims :: [Int]
  staticDimsU :: U.Vector Int

  toIndex :: Index sh -> Int
  toRowMajorIndex :: Index sh -> Int
  fromIndex :: Int -> Index sh

  inShape :: Index sh -> Bool
  shapeToString :: String

-- | Visible @RequiredTypeArguments@ shape reifiers (zero-@Proxy@, zero-@\@@ ergonomics).
{-# INLINE shapeRank #-}
shapeRank :: forall sh -> (TensorShape sh) => Int
shapeRank sh = rank @sh

{-# INLINE shapeSpecsOf #-}
shapeSpecsOf :: forall sh -> (TensorShape sh) => [DimSpec]
shapeSpecsOf sh = shapeSpecs @sh

{-# INLINE shapeSize #-}
shapeSize :: forall sh -> (Shape sh) => Int
shapeSize sh = size @sh

{-# INLINE dimsOf #-}
dimsOf :: forall sh -> (Shape sh) => [Int]
dimsOf sh = shapeDims @sh

{-# INLINE indexTo #-}
indexTo :: forall sh -> (Shape sh) => Index sh -> Int
indexTo sh = toIndex @sh

{-# INLINE rowMajorIndexTo #-}
rowMajorIndexTo :: forall sh -> (Shape sh) => Index sh -> Int
rowMajorIndexTo sh = toRowMajorIndex @sh

{-# INLINE indexFrom #-}
indexFrom :: forall sh -> (Shape sh) => Int -> Index sh
indexFrom sh = fromIndex @sh

{-# INLINE inShapeOf #-}
inShapeOf :: forall sh -> (Shape sh) => Index sh -> Bool
inShapeOf sh = inShape @sh

{-# INLINE shapeStr #-}
shapeStr :: forall sh -> (Shape sh) => String
shapeStr sh = shapeToString @sh

instance Shape ('[] :: [Nat]) where
  {-# INLINE [1] size #-}
  size = 1
  {-# INLINE [1] shapeDims #-}
  shapeDims = []
  staticDimsU = U.empty
  {-# INLINE [1] toIndex #-}
  toIndex Z = 0
  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex Z = 0
  {-# INLINE [1] fromIndex #-}
  fromIndex _ = Z
  {-# INLINE [1] inShape #-}
  inShape Z = True
  {-# INLINE [1] shapeToString #-}
  shapeToString = "[]"

instance (Shape sh, KnownNat d) => Shape ((d ': sh) :: [Nat]) where
  {-# INLINE [1] size #-}
  size = natInt d * size @sh
  {-# INLINE [1] shapeDims #-}
  shapeDims = natInt d : shapeDims @sh
  staticDimsU = U.fromList (natInt d : shapeDims @sh)
  {-# INLINE [1] toIndex #-}
  toIndex (x :. xs) = x + natInt d * toIndex @sh xs
  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex (x :. xs) = x * size @sh + toRowMajorIndex @sh xs
  {-# INLINE [1] fromIndex #-}
  fromIndex x = r :. fromIndex @sh (x `quotInt` dd)
    where
      dd = natInt d
      r
        | rank @sh == 0 = x
        | otherwise = x `remInt` dd
  {-# INLINE [1] inShape #-}
  inShape (x :. xs) = x >= 0 && x < natInt d && inShape @sh xs
  {-# INLINE [1] shapeToString #-}
  shapeToString = formatDims (natInt d : shapeDims @sh)

instance Shape ('[] :: [Dim]) where
  {-# INLINE [1] size #-}
  size = 1
  {-# INLINE [1] shapeDims #-}
  shapeDims = []
  staticDimsU = U.empty
  {-# INLINE [1] toIndex #-}
  toIndex Z = 0
  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex Z = 0
  {-# INLINE [1] fromIndex #-}
  fromIndex _ = Z
  {-# INLINE [1] inShape #-}
  inShape Z = True
  {-# INLINE [1] shapeToString #-}
  shapeToString = "[]"

instance (Shape sh, KnownNat d) => Shape ((Fix d ': sh) :: [Dim]) where
  {-# INLINE [1] size #-}
  size = natInt d * size @sh
  {-# INLINE [1] shapeDims #-}
  shapeDims = natInt d : shapeDims @sh
  staticDimsU = U.fromList (natInt d : shapeDims @sh)
  {-# INLINE [1] toIndex #-}
  toIndex (x :. xs) = x + natInt d * toIndex @sh xs
  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex (x :. xs) = x * size @sh + toRowMajorIndex @sh xs
  {-# INLINE [1] fromIndex #-}
  fromIndex x = r :. fromIndex @sh (x `quotInt` dd)
    where
      dd = natInt d
      r
        | rank @sh == 0 = x
        | otherwise = x `remInt` dd
  {-# INLINE [1] inShape #-}
  inShape (x :. xs) = x >= 0 && x < natInt d && inShape @sh xs
  {-# INLINE [1] shapeToString #-}
  shapeToString = formatDims (natInt d : shapeDims @sh)
