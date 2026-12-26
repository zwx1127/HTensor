{-# LANGUAGE ConstraintKinds #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE EmptyDataDecls #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

-- | Type-level N-dimensional tensor shapes (@sh :: [Nat]@), named axis labels
-- (@#axis@ via 'IsLabel'), axis proofs, and column-major coordinate indexing.
module Data.Tensor.Shape where

import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Type.Bool (If)
import Data.Type.Equality (type (==))
import GHC.Base
  ( quotInt,
    remInt,
  )
import GHC.OverloadedLabels (IsLabel (..))
import GHC.TypeLits
  ( CmpNat,
    Div,
    ErrorMessage (..),
    KnownNat,
    Nat,
    Symbol,
    TypeError,
    natVal,
    type (*),
    type (+),
    type (-),
    type (<=),
  )

-- | Kind-bridging wrapper lifting a type-level shape list @sh :: [Nat]@ into 'Type'
-- for heterogeneous tensor trees (@(:&)@ and tuples).
data Sh (sh :: [Nat])

-- | Zero-dimensional coordinate terminator for value-level 'Index'.
data Z = Z
  deriving (Show, Read, Eq, Ord)

infixr 3 :.

-- | Value-level N-dimensional coordinate cons (@i :. j :. Z@).
data m :. n = !m :. !n
  deriving (Show, Read, Eq, Ord)

-- | First-class compile-time axis label token constructed via @OverloadedLabels@ (e.g. @#seqK@).
data Axis (name :: Symbol) = Axis
  deriving (Show, Eq, Ord)

instance (name ~ name') => IsLabel name (Axis name') where
  fromLabel = Axis

-- | Total number of scalar elements in shape @sh :: [Nat]@.
type family Size (sh :: [Nat]) :: Nat where
  Size '[] = 1
  Size (d ': sh) = d * Size sh

-- | Compile-time tensor rank (number of axes).
type family Rank (sh :: [Nat]) :: Nat where
  Rank '[] = 0
  Rank (_ ': sh) = 1 + Rank sh

-- | Compile-time extent of axis @ax@ (0-indexed).
type family AxisDim (ax :: Nat) (sh :: [Nat]) :: Nat where
  AxisDim 0 (d ': _) = d
  AxisDim n (_ ': sh) = AxisDim (n - 1) sh

-- | Remove axis @ax@ from shape @sh@ (used for axis reductions).
type family RemoveAxis (ax :: Nat) (sh :: [Nat]) :: [Nat] where
  RemoveAxis 0 (_ ': sh) = sh
  RemoveAxis n (d ': sh) = d ': RemoveAxis (n - 1) sh

-- | Insert a new axis of extent @newD@ at position @ax@ (adjoint of 'RemoveAxis').
type family InsertAxis (ax :: Nat) (newD :: Nat) (sh :: [Nat]) :: [Nat] where
  InsertAxis 0 newD sh = newD ': sh
  InsertAxis n newD (d ': sh) = d ': InsertAxis (n - 1) newD sh

-- | Replace extent of axis @ax@ with @newD@ (used for zero-copy axis slicing).
type family ReplaceAxis (ax :: Nat) (newD :: Nat) (sh :: [Nat]) :: [Nat] where
  ReplaceAxis 0 newD (_ ': sh) = newD ': sh
  ReplaceAxis n newD (d ': sh) = d ': ReplaceAxis (n - 1) newD sh

-- | Shape produced by padding axis @ax@ by @before@ elements before and @after@ elements after.
type PadAxisShape (ax :: Nat) (before :: Nat) (after :: Nat) (sh :: [Nat]) =
  ReplaceAxis ax (before + AxisDim ax sh + after) sh

-- | Shape produced by concatenating @sh1@ and @sh2@ along axis @ax@.
type ConcatAxisShape (ax :: Nat) (sh1 :: [Nat]) (sh2 :: [Nat]) =
  ReplaceAxis ax (AxisDim ax sh1 + AxisDim ax sh2) sh1

-- | Permute shape @sh@ according to a type-level axis permutation @perm@.
type family PermuteShape (perm :: [Nat]) (sh :: [Nat]) :: [Nat] where
  PermuteShape '[] _ = '[]
  PermuteShape (p ': ps) sh = AxisDim p sh ': PermuteShape ps sh

-- | Resolve a named axis @name@ against an axis-name list @names :: [Symbol]@ at compile time.
type family LookupAxis (name :: Symbol) (names :: [Symbol]) :: Nat where
  LookupAxis name (name ': _) = 0
  LookupAxis name (_ ': rest) = 1 + LookupAxis name rest
  LookupAxis name '[] =
    TypeError
      ( 'Text "Named axis #"
          ':<>: 'Text name
          ':<>: 'Text " was not found in the declared axis list"
      )

type family LengthSymbols (xs :: [Symbol]) :: Nat where
  LengthSymbols '[] = 0
  LengthSymbols (_ ': xs) = 1 + LengthSymbols xs

type family ElemSymbol (x :: Symbol) (xs :: [Symbol]) :: Bool where
  ElemSymbol _ '[] = 'False
  ElemSymbol x (x ': _) = 'True
  ElemSymbol x (_ ': xs) = ElemSymbol x xs

type family AllUniqueSymbols (xs :: [Symbol]) :: Bool where
  AllUniqueSymbols '[] = 'True
  AllUniqueSymbols (x ': xs) = If (ElemSymbol x xs) 'False (AllUniqueSymbols xs)

type family ElemNat (x :: Nat) (xs :: [Nat]) :: Bool where
  ElemNat _ '[] = 'False
  ElemNat x (x ': _) = 'True
  ElemNat x (_ ': xs) = ElemNat x xs

type family AllUniqueNats (xs :: [Nat]) :: Bool where
  AllUniqueNats '[] = 'True
  AllUniqueNats (x ': xs) = If (ElemNat x xs) 'False (AllUniqueNats xs)

type family AllLessThan (n :: Nat) (xs :: [Nat]) :: Bool where
  AllLessThan _ '[] = 'True
  AllLessThan n (x ': xs) = If (CmpNat x n == 'LT) (AllLessThan n xs) 'False

type family LengthNats (xs :: [Nat]) :: Nat where
  LengthNats '[] = 0
  LengthNats (_ ': xs) = 1 + LengthNats xs

-- | Reify a type-level list of 'Nat's to a value-level @[Int]@.
class KnownNats (ns :: [Nat]) where
  natVals :: Proxy ns -> [Int]

instance KnownNats '[] where
  {-# INLINE natVals #-}
  natVals _ = []

instance (KnownNat n, KnownNats ns) => KnownNats (n ': ns) where
  {-# INLINE natVals #-}
  natVals _ = fromIntegral (natVal (Proxy @n)) : natVals (Proxy @ns)

-- | Compile-time proof that @perm@ is a valid bijection on @[0 .. Rank sh - 1]@.
type ValidPerm (perm :: [Nat]) (sh :: [Nat]) =
  ( LengthNats perm ~ Rank sh,
    AllUniqueNats perm ~ 'True,
    AllLessThan (Rank sh) perm ~ 'True,
    KnownNats perm
  )

-- | Compile-time proof that @ax@ is a valid axis index in @sh@ with a valid reduced shape.
type ValidAxis (ax :: Nat) (sh :: [Nat]) =
  ( Shape sh,
    Shape (RemoveAxis ax sh),
    KnownNat ax,
    CmpNat ax (Rank sh) ~ 'LT
  )

-- | Compile-time proof that @ax@ is a valid non-empty axis in @sh@.
type ValidNonEmptyAxis (ax :: Nat) (sh :: [Nat]) =
  ( ValidAxis ax sh,
    KnownNat (AxisDim ax sh),
    CmpNat 0 (AxisDim ax sh) ~ 'LT
  )

-- | Compile-time proof that axis @ax@ can be reduced and expanded back to @sh@
-- (used by @varAxis@, @softmaxAxis@, @logSoftmaxAxis@, @layerNormAxis@, @rmsNormAxis@).
type ValidNormAxis (ax :: Nat) (sh :: [Nat]) =
  ( ValidNonEmptyAxis ax sh,
    ax <= Rank (RemoveAxis ax sh),
    InsertAxis ax (AxisDim ax sh) (RemoveAxis ax sh) ~ sh
  )

-- | Compile-time proof that @names@ uniquely labels every axis of @sh@ and @name@ is a valid axis.
type ValidNamedAxis (names :: [Symbol]) (name :: Symbol) (sh :: [Nat]) =
  ( LengthSymbols names ~ Rank sh,
    AllUniqueSymbols names ~ 'True,
    ValidAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for non-empty named axis reductions.
type ValidNamedNonEmptyAxis (names :: [Symbol]) (name :: Symbol) (sh :: [Nat]) =
  ( LengthSymbols names ~ Rank sh,
    AllUniqueSymbols names ~ 'True,
    ValidNonEmptyAxis (LookupAxis name names) sh
  )

-- | Compile-time proof for named axis normalization / softmax.
type ValidNamedNormAxis (names :: [Symbol]) (name :: Symbol) (sh :: [Nat]) =
  ( LengthSymbols names ~ Rank sh,
    AllUniqueSymbols names ~ 'True,
    ValidNormAxis (LookupAxis name names) sh
  )

-- | Compile-time proof of a valid 2D sliding-window @im2col@ geometry with strides @(sH, sW)@.
type ValidIm2Col
  (sH :: Nat)
  (sW :: Nat)
  (h :: Nat)
  (w :: Nat)
  (cIn :: Nat)
  (batch :: Nat)
  (kH :: Nat)
  (kW :: Nat)
  (outH :: Nat)
  (outW :: Nat) =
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
    CmpNat 0 sH ~ 'LT,
    CmpNat 0 sW ~ 'LT,
    CmpNat 0 kH ~ 'LT,
    CmpNat 0 kW ~ 'LT,
    kH <= h,
    kW <= w,
    outH ~ (Div (h - kH) sH + 1),
    outW ~ (Div (w - kW) sW + 1)
  )

-- | Compile-time proof of a valid 2D convolution geometry with strides @(sH, sW)@.
type ValidConv2D
  (sH :: Nat)
  (sW :: Nat)
  (h :: Nat)
  (w :: Nat)
  (cIn :: Nat)
  (cOut :: Nat)
  (batch :: Nat)
  (kH :: Nat)
  (kW :: Nat)
  (outH :: Nat)
  (outW :: Nat) =
  ( ValidIm2Col sH sW h w cIn batch kH kW outH outW,
    KnownNat cOut
  )

class Shape (sh :: [Nat]) where
  type Index sh :: Type

  rank :: Proxy sh -> Int
  size :: Proxy sh -> Int
  shapeDims :: Proxy sh -> [Int]

  toIndex :: Proxy sh -> Index sh -> Int
  toRowMajorIndex :: Proxy sh -> Index sh -> Int
  fromIndex :: Proxy sh -> Int -> Index sh

  inShape :: Proxy sh -> Index sh -> Bool
  shapeToString :: Proxy sh -> String

instance Shape '[] where
  type Index '[] = Z

  {-# INLINE [1] rank #-}
  rank _ = 0

  {-# INLINE [1] size #-}
  size _ = 1

  {-# INLINE [1] shapeDims #-}
  shapeDims _ = []

  {-# INLINE [1] toIndex #-}
  toIndex _ Z = 0

  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex _ Z = 0

  {-# INLINE [1] fromIndex #-}
  fromIndex _ _ = Z

  {-# INLINE [1] inShape #-}
  inShape _ Z = True

  {-# INLINE [1] shapeToString #-}
  shapeToString _ = "[]"

instance (Shape sh, KnownNat d) => Shape (d ': sh) where
  type Index (d ': sh) = Int :. Index sh

  {-# INLINE [1] rank #-}
  rank _ = rank (Proxy @sh) + 1

  {-# INLINE [1] size #-}
  size _ = dd * size (Proxy @sh)
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] shapeDims #-}
  shapeDims _ = dd : shapeDims (Proxy @sh)
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] toIndex #-}
  toIndex _ (x :. xs) = x + dd * toIndex (Proxy @sh) xs
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex _ (x :. xs) = x * size (Proxy @sh) + toRowMajorIndex (Proxy @sh) xs

  {-# INLINE [1] fromIndex #-}
  fromIndex _ x = r :. fromIndex (Proxy @sh) (x `quotInt` dd)
    where
      dd = fromIntegral (natVal (Proxy @d))
      r
        | rank (Proxy @sh) == 0 = x
        | otherwise = x `remInt` dd

  {-# INLINE [1] inShape #-}
  inShape _ (x :. xs)
    | x >= 0 && x < dd = inShape (Proxy @sh) xs
    | otherwise = False
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] shapeToString #-}
  shapeToString _ =
    case shapeDims (Proxy @(d ': sh)) of
      ds -> "[" ++ go ds ++ "]"
    where
      go [] = ""
      go [k] = show k
      go (k : ks) = show k ++ "×" ++ go ks
