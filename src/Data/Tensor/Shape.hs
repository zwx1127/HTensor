{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeAbstractions #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE UndecidableInstances #-}

-- | Type-level N-dimensional tensor shapes (@sh :: [Nat]@), named axis labels
-- (@#axis@ via 'IsLabel'), axis proofs, visible @RequiredTypeArguments@ shape
-- reifiers, and column-major coordinate indexing (100% @Proxy@-free).
module Data.Tensor.Shape where

import Data.Kind (Constraint, Type)
import Data.Type.Bool (If)
import Data.Type.Equality (type (==))
import GHC.Base (quotInt, remInt)
import GHC.OverloadedLabels (IsLabel (..))
import GHC.TypeError (ErrorMessage (..), TypeError, Unsatisfiable)
import GHC.TypeLits
  ( CmpNat,
    Div,
    KnownNat,
    Nat,
    Symbol,
    type (*),
    type (+),
    type (-),
    type (<=),
  )
import GHC.TypeNats (fromSNat, natSing)

-- | Kind-bridging wrapper lifting a type-level shape list @sh :: [Nat]@ into 'Type'
-- for heterogeneous tensor trees (@(:&)@ and tuples).
type Sh :: [Nat] -> Type
data Sh sh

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

-- | Total number of scalar elements in shape @sh :: [Nat]@.
type Size :: [Nat] -> Nat
type family Size sh where
  Size '[] = 1
  Size (d ': sh) = d * Size sh

-- | Compile-time tensor rank (number of axes).
type Rank :: [Nat] -> Nat
type family Rank sh where
  Rank '[] = 0
  Rank (_ ': sh) = 1 + Rank sh

-- | Compile-time extent of axis @ax@ (0-indexed).
type AxisDim :: Nat -> [Nat] -> Nat
type family AxisDim ax sh where
  AxisDim 0 (d ': _) = d
  AxisDim n (_ ': sh) = AxisDim (n - 1) sh

-- | Remove axis @ax@ from shape @sh@ (used for axis reductions).
type RemoveAxis :: Nat -> [Nat] -> [Nat]
type family RemoveAxis ax sh where
  RemoveAxis 0 (_ ': sh) = sh
  RemoveAxis n (d ': sh) = d ': RemoveAxis (n - 1) sh

-- | Insert a new axis of extent @newD@ at position @ax@ (adjoint of 'RemoveAxis').
type InsertAxis :: Nat -> Nat -> [Nat] -> [Nat]
type family InsertAxis ax newD sh where
  InsertAxis 0 newD sh = newD ': sh
  InsertAxis n newD (d ': sh) = d ': InsertAxis (n - 1) newD sh

-- | Replace extent of axis @ax@ with @newD@ (used for zero-copy axis slicing).
type ReplaceAxis :: Nat -> Nat -> [Nat] -> [Nat]
type family ReplaceAxis ax newD sh where
  ReplaceAxis 0 newD (_ ': sh) = newD ': sh
  ReplaceAxis n newD (d ': sh) = d ': ReplaceAxis (n - 1) newD sh

-- | Shape produced by padding axis @ax@ by @before@ elements before and @after@ elements after.
type PadAxisShape :: Nat -> Nat -> Nat -> [Nat] -> [Nat]
type PadAxisShape ax before after sh =
  ReplaceAxis ax (before + AxisDim ax sh + after) sh

-- | Shape produced by concatenating @sh1@ and @sh2@ along axis @ax@.
type ConcatAxisShape :: Nat -> [Nat] -> [Nat] -> [Nat]
type ConcatAxisShape ax sh1 sh2 =
  ReplaceAxis ax (AxisDim ax sh1 + AxisDim ax sh2) sh1

-- | Permute shape @sh@ according to a type-level axis permutation @perm@.
type PermuteShape :: [Nat] -> [Nat] -> [Nat]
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

-- | Constraint-level type assertion powered by GHC 9.8+ 'Unsatisfiable'.
-- Reduces to @()@ when @cond ~ 'True@ and emits a custom compile-time error
-- when @cond ~ 'False@ without polluting polymorphic type-family reduction.
type Assert :: Bool -> ErrorMessage -> Constraint
type family Assert cond msg where
  Assert 'True _ = ()
  Assert 'False msg = Unsatisfiable msg

-- | Custom compile-time check that permutation @perm@ has the same length as @Rank sh@.
type CheckPermLength :: [Nat] -> [Nat] -> Constraint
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

-- | Custom compile-time check that permutation @perm@ contains no duplicate axis indices.
type CheckPermUnique :: [Nat] -> Constraint
type CheckPermUnique perm =
  Assert
    (AllUniqueNats perm)
    ( 'Text "Invalid axis permutation "
        ':<>: 'ShowType perm
        ':<>: 'Text ": contains duplicate axis indices"
    )

-- | Custom compile-time check that every index in @perm@ is strictly less than @Rank sh@.
type CheckPermInBounds :: [Nat] -> [Nat] -> Constraint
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

-- | Custom compile-time check that axis @ax@ is strictly less than @Rank sh@.
type CheckAxisInBounds :: Nat -> [Nat] -> Constraint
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

-- | Custom compile-time check that axis @ax@ of shape @sh@ has non-zero extent.
type CheckAxisNonEmpty :: Nat -> [Nat] -> Constraint
type CheckAxisNonEmpty ax sh =
  Assert
    (CmpNat 0 (AxisDim ax sh) == 'LT)
    ( 'Text "Axis "
        ':<>: 'ShowType ax
        ':<>: 'Text " of shape "
        ':<>: 'ShowType sh
        ':<>: 'Text " must be non-empty (extent > 0)"
    )

-- | Custom compile-time check that named axis labels @names@ are unique and match @Rank sh@.
type CheckNamedAxes :: [Symbol] -> [Nat] -> Constraint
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

-- | Custom compile-time check that a positive dimension/stride parameter @n@ is strictly greater than 0.
type CheckPositive :: Symbol -> Nat -> Constraint
type CheckPositive label n =
  Assert
    (CmpNat 0 n == 'LT)
    ( 'Text label
        ':<>: 'Text " must be positive (> 0), got "
        ':<>: 'ShowType n
    )

-- | Compile-time proof that @perm@ is a valid bijection on @[0 .. Rank sh - 1]@.
type ValidPerm :: [Nat] -> [Nat] -> Constraint
type ValidPerm perm sh =
  ( CheckPermLength perm sh,
    CheckPermUnique perm,
    CheckPermInBounds perm sh,
    KnownNats perm
  )

-- | Compile-time proof that @ax@ is a valid axis index in @sh@ with a valid reduced shape.
type ValidAxis :: Nat -> [Nat] -> Constraint
type ValidAxis ax sh =
  ( Shape sh,
    Shape (RemoveAxis ax sh),
    KnownNat ax,
    CheckAxisInBounds ax sh
  )

-- | Compile-time proof that @ax@ is a valid non-empty axis in @sh@.
type ValidNonEmptyAxis :: Nat -> [Nat] -> Constraint
type ValidNonEmptyAxis ax sh =
  ( ValidAxis ax sh,
    KnownNat (AxisDim ax sh),
    CheckAxisNonEmpty ax sh
  )

-- | Compile-time proof that axis @ax@ can be reduced and expanded back to @sh@
-- (used by @varAxis@, @softmaxAxis@, @logSoftmaxAxis@, @layerNormAxis@, @rmsNormAxis@).
type ValidNormAxis :: Nat -> [Nat] -> Constraint
type ValidNormAxis ax sh =
  ( ValidNonEmptyAxis ax sh,
    ax <= Rank (RemoveAxis ax sh),
    InsertAxis ax (AxisDim ax sh) (RemoveAxis ax sh) ~ sh
  )

-- | Compile-time proof that @names@ uniquely labels every axis of @sh@ and @name@ is a valid axis.
type ValidNamedAxis :: [Symbol] -> Symbol -> [Nat] -> Constraint
type ValidNamedAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for non-empty named axis reductions.
type ValidNamedNonEmptyAxis :: [Symbol] -> Symbol -> [Nat] -> Constraint
type ValidNamedNonEmptyAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidNonEmptyAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for named axis normalization / softmax.
type ValidNamedNormAxis :: [Symbol] -> Symbol -> [Nat] -> Constraint
type ValidNamedNormAxis names name sh =
  ( CheckNamedAxes names sh,
    ValidNormAxis (LookupAxis name names) sh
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

type Shape :: [Nat] -> Constraint
class Shape sh where
  type Index sh :: Type

  rank :: Int
  size :: Int
  shapeDims :: [Int]

  toIndex :: Index sh -> Int
  toRowMajorIndex :: Index sh -> Int
  fromIndex :: Int -> Index sh

  inShape :: Index sh -> Bool
  shapeToString :: String

-- | Visible @RequiredTypeArguments@ shape reifiers (zero-@Proxy@, zero-@\@@ ergonomics).
{-# INLINE shapeRank #-}
shapeRank :: forall sh -> (Shape sh) => Int
shapeRank sh = rank @sh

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

instance Shape '[] where
  type Index '[] = Z

  {-# INLINE [1] rank #-}
  rank = 0

  {-# INLINE [1] size #-}
  size = 1

  {-# INLINE [1] shapeDims #-}
  shapeDims = []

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

instance (Shape sh, KnownNat d) => Shape (d ': sh) where
  type Index (d ': sh) = Int :. Index sh

  {-# INLINE [1] rank #-}
  rank = rank @sh + 1

  {-# INLINE [1] size #-}
  size = natInt d * size @sh

  {-# INLINE [1] shapeDims #-}
  shapeDims = natInt d : shapeDims @sh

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
  shapeToString = "[" ++ go (natInt d : shapeDims @sh) ++ "]"
    where
      go [] = ""
      go [k] = show k
      go (k : ks) = show k ++ "×" ++ go ks
