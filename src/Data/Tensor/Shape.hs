{-# LANGUAGE ConstraintKinds #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE EmptyDataDecls #-}
{-# LANGUAGE ExplicitNamespaces #-}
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

module Data.Tensor.Shape where

import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Type.Bool (If)
import Data.Type.Equality (type (==))
import GHC.Base
  ( quotInt,
    remInt,
  )
import GHC.TypeLits
  ( CmpNat,
    KnownNat,
    Nat,
    natVal,
    type (*),
    type (+),
    type (-),
  )

infixr 5 ><

data m >< n

data Z = Z
  deriving (Show, Read, Eq, Ord)

infixr 3 :.

data m :. n = !m :. !n
  deriving (Show, Read, Eq, Ord)

type family Size sh :: Nat where
  Size Z = 1
  Size (d >< sh) = d * Size sh

-- | Compile-time tensor rank (number of axes).
type family Rank sh :: Nat where
  Rank Z = 0
  Rank (_ >< sh) = 1 + Rank sh

-- | Compile-time extent of axis @ax@ (0-indexed).
type family AxisDim (ax :: Nat) sh :: Nat where
  AxisDim 0 (d >< _) = d
  AxisDim n (_ >< sh) = AxisDim (n - 1) sh

-- | Remove axis @ax@ from shape @sh@ (used for axis reductions).
type family RemoveAxis (ax :: Nat) sh :: Type where
  RemoveAxis 0 (_ >< sh) = sh
  RemoveAxis n (d >< sh) = d >< RemoveAxis (n - 1) sh

-- | Insert a new axis of extent @newD@ at position @ax@ (adjoint of 'RemoveAxis').
type family InsertAxis (ax :: Nat) (newD :: Nat) sh :: Type where
  InsertAxis 0 newD sh = newD >< sh
  InsertAxis n newD (d >< sh) = d >< InsertAxis (n - 1) newD sh

-- | Replace extent of axis @ax@ with @newD@ (used for zero-copy axis slicing).
type family ReplaceAxis (ax :: Nat) (newD :: Nat) sh :: Type where
  ReplaceAxis 0 newD (_ >< sh) = newD >< sh
  ReplaceAxis n newD (d >< sh) = d >< ReplaceAxis (n - 1) newD sh

-- | Permute shape @sh@ according to a type-level axis permutation @perm@.
type family PermuteShape (perm :: [Nat]) sh :: Type where
  PermuteShape '[] _ = Z
  PermuteShape (p ': ps) sh = AxisDim p sh >< PermuteShape ps sh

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
type ValidPerm (perm :: [Nat]) sh =
  ( LengthNats perm ~ Rank sh,
    AllUniqueNats perm ~ 'True,
    AllLessThan (Rank sh) perm ~ 'True,
    KnownNats perm
  )

class Shape sh where
  --   type Sh sh :: Type
  type Index sh :: Type

  rank :: Proxy sh -> Int
  size :: Proxy sh -> Int
  shapeDims :: Proxy sh -> [Int]


  toIndex :: Proxy sh -> Index sh -> Int
  toRowMajorIndex :: Proxy sh -> Index sh -> Int
  fromIndex :: Proxy sh -> Int -> Index sh

  inShape :: Proxy sh -> Index sh -> Bool
  shapeToString :: Proxy sh -> String

instance Shape Z where
  --   type Sh Z = [Int]
  type Index Z = Z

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
  shapeToString _ = "Z"

instance (Shape sh, KnownNat d) => Shape ((d :: Nat) >< sh) where
  --   type Sh (d >< sh) = Sh sh
  type Index (d >< sh) = Int :. Index sh

  {-# INLINE [1] rank #-}
  rank _ = (rank (Proxy @sh)) + 1

  {-# INLINE [1] size #-}
  size _ = dd * (size (Proxy @sh))
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] shapeDims #-}
  shapeDims _ = dd : shapeDims (Proxy @sh)
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] toIndex #-}
  toIndex _ (x :. xs) = x + dd * (toIndex (Proxy @sh) xs)
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] toRowMajorIndex #-}
  toRowMajorIndex _ (x :. xs) = x * size (Proxy @sh) + toRowMajorIndex (Proxy @sh) xs

  {-# INLINE [1] fromIndex #-}
  fromIndex _ x = r :. (fromIndex (Proxy @sh) (x `quotInt` dd))
    where
      dd = fromIntegral (natVal (Proxy @d))
      r
        | rank (Proxy @sh) == 0 = x
        | otherwise = x `remInt` dd

  {-# INLINE [1] inShape #-}
  inShape _ (x :. xs)
    | x >= 0 && x < dd = (inShape (Proxy @sh) xs)
    | otherwise = False
    where
      dd = fromIntegral (natVal (Proxy @d))

  {-# INLINE [1] shapeToString #-}
  shapeToString _ = dd ++ "×" ++ (shapeToString (Proxy @sh))
    where
      dd = show (natVal (Proxy @d))
