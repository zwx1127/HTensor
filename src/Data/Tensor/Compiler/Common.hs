{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE CPP #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DefaultSignatures #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeFamilyDependencies #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

module Data.Tensor.Compiler.Common
  ( (:&) (..),
    SomeTensor (..),
    SomeMutTensor (..),
    SomeTensorS,
    someTensorDeclaredSize,
    someTensorActualSize,
    SymbolicInputs (..),
    SymbolicOutputs (..),
    Compilable (..),
    ShapeTree (..),
    newMutTree,
    freezeTree,
    unsafeFreezeTree,
    thawTree,
    freeMutTree,
    freeTree,
    zeroTree,
    withMut,
    create,
    iterateMut,
    withMutHostPtrs,
    TensorTree (..),
    zeroRecord,
    DynLib,
    sharedLibExt,
    dynOpen,
    dynSym,
    currentProcessIdStr,
    hash128,
    padHex16,
    sanitizeTag,
    removeIfExists,
    isTruthy,
    nonEmptyEnv,
    orElseMaybe,
    hasFastMathFlag,
    isFullFastMath,
    envConfig,
    envConfigWithExtraFlags,
    defaultCacheDir,
    probeCommand,
    rangesOverlap,
    validateHostInputs,
    withConstPtrs,
    withInputPtrs,
    withPtrArrayOrNull,
  )
where

import Control.Exception (SomeException, bracket, catch, onException)
import Control.Monad (forM_, unless, when)
import Data.Char (isAlphaNum, toLower)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic
import Data.Tensor.Symbolic.Internal (SomeTensorE (..), input)
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word64)
import Foreign.Marshal.Array (withArray)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr, ptrToWordPtr)
import Foreign.Storable (Storable)
import GHC.Generics (Generic (..), K1 (..), M1 (..), (:*:) (..))
import Numeric (showHex)
import System.Directory
  ( XdgDirectory (..),
    doesFileExist,
    getXdgDirectory,
    removeFile,
  )
import System.Environment (lookupEnv)
import System.Exit (ExitCode (..))
import System.Process (readProcessWithExitCode)

#ifdef mingw32_HOST_OS
import Foreign.Ptr (castPtrToFunPtr)
import System.Win32.DLL (getProcAddress, loadLibrary)
import System.Win32.Process (getCurrentProcessId)
import System.Win32.Types (HMODULE)

type DynLib = HMODULE

sharedLibExt :: String
sharedLibExt = ".dll"

dynOpen :: FilePath -> IO DynLib
dynOpen = loadLibrary

dynSym :: DynLib -> String -> IO (FunPtr a)
dynSym dl sym = castPtrToFunPtr <$> getProcAddress dl sym

currentProcessIdStr :: IO String
currentProcessIdStr = show <$> getCurrentProcessId
#else
import System.Posix.DynamicLinker (RTLDFlags (..), dlopen, dlsym)
import System.Posix.Process (getProcessID)

type DynLib = System.Posix.DynamicLinker.DL

#ifdef darwin_HOST_OS
sharedLibExt :: String
sharedLibExt = ".dylib"
#else
sharedLibExt :: String
sharedLibExt = ".so"
#endif

dynOpen :: FilePath -> IO DynLib
dynOpen p = dlopen p [RTLD_NOW, RTLD_LOCAL]

dynSym :: DynLib -> String -> IO (FunPtr a)
dynSym = dlsym

currentProcessIdStr :: IO String
currentProcessIdStr = show <$> getProcessID
#endif

-- | Right-associative heterogeneous tensor-tree combinator for arbitrary-arity
-- multi-output compilation and reverse-mode AD (e.g. @w1 :& b1 :& w2 :& b2 :& w3 :& b3@).
infixr 2 :&

data a :& b = !a :& !b
  deriving (Eq, Ord, Show)

-- | Representation-polymorphic existential tensor wrapper.
data SomeTensor (r :: Type) e where
  SomeTensor :: (Shape sh) => !(Tensor r sh e) -> SomeTensor r e

-- | Representation-polymorphic existential mutable tensor wrapper.
data SomeMutTensor (r :: Type) e where
  SomeMutTensor :: (Shape sh) => !(Tensor (Mut r) sh e) -> SomeMutTensor r e

type SomeTensorS e = SomeTensor S e

someTensorDeclaredSize :: SomeTensor r e -> Int
someTensorDeclaredSize (SomeTensor (_ :: Tensor r sh e)) = size (Proxy @sh)

someTensorActualSize :: (Storable e) => SomeTensor S e -> Int
someTensorActualSize (SomeTensor t) = VS.length (toStorableVector t)

-- ============================================================================
-- Symbolic Input & Output Tree Lowering
-- ============================================================================

class GSymbolicInputs f where
  type GSymInTree f :: Type
  type GSymInElem f :: Type
  gMkSymbolicInputs :: Int -> (f p, Int)

instance (GSymbolicInputs f) => GSymbolicInputs (M1 i c f) where
  type GSymInTree (M1 i c f) = GSymInTree f
  type GSymInElem (M1 i c f) = GSymInElem f
  gMkSymbolicInputs k = let (x, k') = gMkSymbolicInputs k in (M1 x, k')

instance (SymbolicInputs a) => GSymbolicInputs (K1 i a) where
  type GSymInTree (K1 i a) = SymInTree a
  type GSymInElem (K1 i a) = SymInElem a
  gMkSymbolicInputs k = let (x, k') = mkSymbolicInputs k in (K1 x, k')

instance
  (GSymbolicInputs a, GSymbolicInputs b, GSymInElem a ~ GSymInElem b) =>
  GSymbolicInputs (a :*: b)
  where
  type GSymInTree (a :*: b) = GSymInTree a :& GSymInTree b
  type GSymInElem (a :*: b) = GSymInElem a
  gMkSymbolicInputs k0 =
    let (a, k1) = gMkSymbolicInputs k0
        (b, k2) = gMkSymbolicInputs k1
     in (a :*: b, k2)

class SymbolicInputs a where
  type SymInTree a :: Type
  type SymInTree a = GSymInTree (Rep a)
  type SymInElem a :: Type
  type SymInElem a = GSymInElem (Rep a)
  mkSymbolicInputs :: Int -> (a, Int)
  default mkSymbolicInputs :: (Generic a, GSymbolicInputs (Rep a)) => Int -> (a, Int)
  mkSymbolicInputs k = let (r, k') = gMkSymbolicInputs k in (to r, k')

instance (Shape sh) => SymbolicInputs (Tensor E sh e) where
  type SymInTree (Tensor E sh e) = Sh sh
  type SymInElem (Tensor E sh e) = e
  mkSymbolicInputs k = (input k, k + 1)

instance
  (SymbolicInputs a, SymbolicInputs b, SymInElem a ~ SymInElem b) =>
  SymbolicInputs (a :& b)
  where
  type SymInTree (a :& b) = SymInTree a :& SymInTree b
  type SymInElem (a :& b) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
     in (a :& b, k2)

instance
  (SymbolicInputs a, SymbolicInputs b, SymInElem a ~ SymInElem b) =>
  SymbolicInputs (a, b)
  where
  type SymInTree (a, b) = (SymInTree a, SymInTree b)
  type SymInElem (a, b) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
     in ((a, b), k2)

instance
  ( SymbolicInputs a,
    SymbolicInputs b,
    SymbolicInputs c,
    SymInElem a ~ SymInElem b,
    SymInElem a ~ SymInElem c
  ) =>
  SymbolicInputs (a, b, c)
  where
  type SymInTree (a, b, c) = (SymInTree a, SymInTree b, SymInTree c)
  type SymInElem (a, b, c) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
        (c, k3) = mkSymbolicInputs k2
     in ((a, b, c), k3)

instance
  ( SymbolicInputs a,
    SymbolicInputs b,
    SymbolicInputs c,
    SymbolicInputs d,
    SymInElem a ~ SymInElem b,
    SymInElem a ~ SymInElem c,
    SymInElem a ~ SymInElem d
  ) =>
  SymbolicInputs (a, b, c, d)
  where
  type SymInTree (a, b, c, d) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d)
  type SymInElem (a, b, c, d) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
        (c, k3) = mkSymbolicInputs k2
        (d, k4) = mkSymbolicInputs k3
     in ((a, b, c, d), k4)

instance
  ( SymbolicInputs a,
    SymbolicInputs b,
    SymbolicInputs c,
    SymbolicInputs d,
    SymbolicInputs g,
    SymInElem a ~ SymInElem b,
    SymInElem a ~ SymInElem c,
    SymInElem a ~ SymInElem d,
    SymInElem a ~ SymInElem g
  ) =>
  SymbolicInputs (a, b, c, d, g)
  where
  type SymInTree (a, b, c, d, g) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d, SymInTree g)
  type SymInElem (a, b, c, d, g) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
        (c, k3) = mkSymbolicInputs k2
        (d, k4) = mkSymbolicInputs k3
        (g, k5) = mkSymbolicInputs k4
     in ((a, b, c, d, g), k5)

instance
  ( SymbolicInputs a,
    SymbolicInputs b,
    SymbolicInputs c,
    SymbolicInputs d,
    SymbolicInputs g,
    SymbolicInputs h,
    SymInElem a ~ SymInElem b,
    SymInElem a ~ SymInElem c,
    SymInElem a ~ SymInElem d,
    SymInElem a ~ SymInElem g,
    SymInElem a ~ SymInElem h
  ) =>
  SymbolicInputs (a, b, c, d, g, h)
  where
  type SymInTree (a, b, c, d, g, h) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d, SymInTree g, SymInTree h)
  type SymInElem (a, b, c, d, g, h) = SymInElem a
  mkSymbolicInputs k0 =
    let (a, k1) = mkSymbolicInputs k0
        (b, k2) = mkSymbolicInputs k1
        (c, k3) = mkSymbolicInputs k2
        (d, k4) = mkSymbolicInputs k3
        (g, k5) = mkSymbolicInputs k4
        (h, k6) = mkSymbolicInputs k5
     in ((a, b, c, d, g, h), k6)

class GSymbolicOutputs f where
  type GSymOutTree f :: Type
  type GSymOutElem f :: Type
  gToSymbolicOutputs :: f p -> [SomeTensorE (GSymOutElem f)]

instance (GSymbolicOutputs f) => GSymbolicOutputs (M1 i c f) where
  type GSymOutTree (M1 i c f) = GSymOutTree f
  type GSymOutElem (M1 i c f) = GSymOutElem f
  gToSymbolicOutputs (M1 x) = gToSymbolicOutputs x

instance (SymbolicOutputs a) => GSymbolicOutputs (K1 i a) where
  type GSymOutTree (K1 i a) = SymOutTree a
  type GSymOutElem (K1 i a) = SymOutElem a
  gToSymbolicOutputs (K1 x) = toSymbolicOutputs x

instance
  (GSymbolicOutputs a, GSymbolicOutputs b, GSymOutElem a ~ GSymOutElem b) =>
  GSymbolicOutputs (a :*: b)
  where
  type GSymOutTree (a :*: b) = GSymOutTree a :& GSymOutTree b
  type GSymOutElem (a :*: b) = GSymOutElem a
  gToSymbolicOutputs (a :*: b) = gToSymbolicOutputs a ++ gToSymbolicOutputs b

class SymbolicOutputs t where
  type SymOutTree t :: Type
  type SymOutTree t = GSymOutTree (Rep t)
  type SymOutElem t :: Type
  type SymOutElem t = GSymOutElem (Rep t)
  toSymbolicOutputs :: t -> [SomeTensorE (SymOutElem t)]
  default toSymbolicOutputs ::
    (Generic t, GSymbolicOutputs (Rep t), SymOutElem t ~ GSymOutElem (Rep t)) =>
    t ->
    [SomeTensorE (SymOutElem t)]
  toSymbolicOutputs = gToSymbolicOutputs . from

instance (TensorScalar e, Shape sh) => SymbolicOutputs (Tensor E sh e) where
  type SymOutTree (Tensor E sh e) = Sh sh
  type SymOutElem (Tensor E sh e) = e
  toSymbolicOutputs t = [SomeTensorE t]

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b) =>
  SymbolicOutputs (a :& b)
  where
  type SymOutTree (a :& b) = SymOutTree a :& SymOutTree b
  type SymOutElem (a :& b) = SymOutElem a
  toSymbolicOutputs (a :& b) = toSymbolicOutputs a ++ toSymbolicOutputs b

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b) =>
  SymbolicOutputs (a, b)
  where
  type SymOutTree (a, b) = (SymOutTree a, SymOutTree b)
  type SymOutElem (a, b) = SymOutElem a
  toSymbolicOutputs (a, b) = toSymbolicOutputs a ++ toSymbolicOutputs b

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c
  ) =>
  SymbolicOutputs (a, b, c)
  where
  type SymOutTree (a, b, c) = (SymOutTree a, SymOutTree b, SymOutTree c)
  type SymOutElem (a, b, c) = SymOutElem a
  toSymbolicOutputs (a, b, c) = toSymbolicOutputs a ++ toSymbolicOutputs b ++ toSymbolicOutputs c

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d
  ) =>
  SymbolicOutputs (a, b, c, d)
  where
  type SymOutTree (a, b, c, d) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d)
  type SymOutElem (a, b, c, d) = SymOutElem a
  toSymbolicOutputs (a, b, c, d) =
    toSymbolicOutputs a ++ toSymbolicOutputs b ++ toSymbolicOutputs c ++ toSymbolicOutputs d

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymbolicOutputs g,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g
  ) =>
  SymbolicOutputs (a, b, c, d, g)
  where
  type SymOutTree (a, b, c, d, g) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d, SymOutTree g)
  type SymOutElem (a, b, c, d, g) = SymOutElem a
  toSymbolicOutputs (a, b, c, d, g) =
    toSymbolicOutputs a
      ++ toSymbolicOutputs b
      ++ toSymbolicOutputs c
      ++ toSymbolicOutputs d
      ++ toSymbolicOutputs g

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymbolicOutputs g,
    SymbolicOutputs h,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g,
    SymOutElem a ~ SymOutElem h
  ) =>
  SymbolicOutputs (a, b, c, d, g, h)
  where
  type SymOutTree (a, b, c, d, g, h) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d, SymOutTree g, SymOutTree h)
  type SymOutElem (a, b, c, d, g, h) = SymOutElem a
  toSymbolicOutputs (a, b, c, d, g, h) =
    toSymbolicOutputs a
      ++ toSymbolicOutputs b
      ++ toSymbolicOutputs c
      ++ toSymbolicOutputs d
      ++ toSymbolicOutputs g
      ++ toSymbolicOutputs h

class Compilable f where
  type CompiledInputs f :: [Type]
  type CompiledInputs f = '[]
  type CompiledShape f :: Type
  type CompiledShape f = SymOutTree f
  type CompiledElem f :: Type
  type CompiledElem f = SymOutElem f
  toSymbolicOutputsFn :: Int -> f -> [SomeTensorE (CompiledElem f)]
  default toSymbolicOutputsFn ::
    (SymbolicOutputs f, CompiledElem f ~ SymOutElem f) =>
    Int ->
    f ->
    [SomeTensorE (CompiledElem f)]
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance (TensorScalar e, Shape sh) => Compilable (Tensor E sh e) where
  type CompiledInputs (Tensor E sh e) = '[]
  type CompiledShape (Tensor E sh e) = Sh sh
  type CompiledElem (Tensor E sh e) = e
  toSymbolicOutputsFn _ expr = [SomeTensorE expr]

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b, TensorScalar (SymOutElem a)) =>
  Compilable (a :& b)
  where
  type CompiledInputs (a :& b) = '[]
  type CompiledShape (a :& b) = SymOutTree a :& SymOutTree b
  type CompiledElem (a :& b) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b, TensorScalar (SymOutElem a)) =>
  Compilable (a, b)
  where
  type CompiledInputs (a, b) = '[]
  type CompiledShape (a, b) = (SymOutTree a, SymOutTree b)
  type CompiledElem (a, b) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    TensorScalar (SymOutElem a)
  ) =>
  Compilable (a, b, c)
  where
  type CompiledInputs (a, b, c) = '[]
  type CompiledShape (a, b, c) = (SymOutTree a, SymOutTree b, SymOutTree c)
  type CompiledElem (a, b, c) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    TensorScalar (SymOutElem a)
  ) =>
  Compilable (a, b, c, d)
  where
  type CompiledInputs (a, b, c, d) = '[]
  type CompiledShape (a, b, c, d) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d)
  type CompiledElem (a, b, c, d) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymbolicOutputs g,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g,
    TensorScalar (SymOutElem a)
  ) =>
  Compilable (a, b, c, d, g)
  where
  type CompiledInputs (a, b, c, d, g) = '[]
  type CompiledShape (a, b, c, d, g) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d, SymOutTree g)
  type CompiledElem (a, b, c, d, g) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymbolicOutputs d,
    SymbolicOutputs g,
    SymbolicOutputs h,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g,
    SymOutElem a ~ SymOutElem h,
    TensorScalar (SymOutElem a)
  ) =>
  Compilable (a, b, c, d, g, h)
  where
  type CompiledInputs (a, b, c, d, g, h) = '[]
  type CompiledShape (a, b, c, d, g, h) = (SymOutTree a, SymOutTree b, SymOutTree c, SymOutTree d, SymOutTree g, SymOutTree h)
  type CompiledElem (a, b, c, d, g, h) = SymOutElem a
  toSymbolicOutputsFn _ = toSymbolicOutputs

instance
  (SymbolicInputs a, Compilable r, SymInElem a ~ CompiledElem r) =>
  Compilable (a -> r)
  where
  type CompiledInputs (a -> r) = SymInTree a ': CompiledInputs r
  type CompiledShape (a -> r) = CompiledShape r
  type CompiledElem (a -> r) = CompiledElem r
  toSymbolicOutputsFn k f =
    let (arg, k') = mkSymbolicInputs k
     in toSymbolicOutputsFn k' (f arg)

-- ============================================================================
-- Representation-Polymorphic Storage Trees (Unifying Host S, GPU D & Mut r)
-- ============================================================================

-- | Unified shape-tree algebra over any storage representation @r@ (host 'S',
-- GPU 'Data.Tensor.Compiler.CUDA.D', or mutable @Mut r@).
-- The injective associated type family 'TreeVal' enables zero-annotation type inference
-- across 'newMutTree', 'freezeTree', 'toDevice', 'fromDevice', 'withMut', 'create', and 'iterateMut'.
class ShapeTree (tree :: Type) where
  type TreeVal (r :: Type) tree (e :: Type) = (res :: Type) | res -> r tree e
  toTreeInputs :: Proxy r -> Proxy tree -> TreeVal r tree e -> [SomeTensor r e]
  toMutTreeOutputs :: Proxy r -> Proxy tree -> TreeVal (Mut r) tree e -> [SomeMutTensor r e]
  allocShapeMutTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> IO (TreeVal (Mut r) tree e)
  freezeShapeTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal (Mut r) tree e -> IO (TreeVal r tree e)
  unsafeFreezeShapeTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal (Mut r) tree e -> IO (TreeVal r tree e)
  thawShapeTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal r tree e -> IO (TreeVal (Mut r) tree e)
  freeShapeMutTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal (Mut r) tree e -> IO ()
  freeShapeImmTree :: (MutableRepr r e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal r tree e -> IO ()
  zeroShapeTree :: (Fillable r e, Num e) => Proxy r -> Proxy tree -> Proxy e -> TreeVal r tree e
  mapShapeTreeIO ::
    (forall sh. (Shape sh) => Tensor r1 sh e -> IO (Tensor r2 sh e)) ->
    Proxy tree ->
    TreeVal r1 tree e ->
    IO (TreeVal r2 tree e)

instance (Shape sh) => ShapeTree (Sh sh) where
  type TreeVal r (Sh sh) e = Tensor r sh e
  toTreeInputs _ _ t = [SomeTensor t]
  toMutTreeOutputs _ _ mt = [SomeMutTensor mt]
  allocShapeMutTree (_ :: Proxy r) _ (_ :: Proxy e) = newMut @r @e @sh
  freezeShapeTree _ _ _ = freeze
  unsafeFreezeShapeTree _ _ _ = unsafeFreeze
  thawShapeTree _ _ _ = thaw
  freeShapeMutTree (_ :: Proxy r) _ (_ :: Proxy e) = freeMut @r @e
  freeShapeImmTree (_ :: Proxy r) _ (_ :: Proxy e) = freeImm @r @e
  zeroShapeTree _ _ _ = zeroTensor
  mapShapeTreeIO f _ = f

instance (ShapeTree a, ShapeTree b) => ShapeTree (a :& b) where
  type TreeVal r (a :& b) e = TreeVal r a e :& TreeVal r b e
  toTreeInputs pr _ (a :& b) = toTreeInputs pr (Proxy @a) a ++ toTreeInputs pr (Proxy @b) b
  toMutTreeOutputs pr _ (ma :& mb) =
    toMutTreeOutputs pr (Proxy @a) ma ++ toMutTreeOutputs pr (Proxy @b) mb
  allocShapeMutTree pr _ pe = (:&) <$> allocShapeMutTree pr (Proxy @a) pe <*> allocShapeMutTree pr (Proxy @b) pe
  freezeShapeTree pr _ pe (ma :& mb) =
    (:&) <$> freezeShapeTree pr (Proxy @a) pe ma <*> freezeShapeTree pr (Proxy @b) pe mb
  unsafeFreezeShapeTree pr _ pe (ma :& mb) =
    (:&) <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
  thawShapeTree pr _ pe (a :& b) =
    (:&) <$> thawShapeTree pr (Proxy @a) pe a <*> thawShapeTree pr (Proxy @b) pe b
  freeShapeMutTree pr _ pe (ma :& mb) =
    freeShapeMutTree pr (Proxy @a) pe ma >> freeShapeMutTree pr (Proxy @b) pe mb
  freeShapeImmTree pr _ pe (a :& b) =
    freeShapeImmTree pr (Proxy @a) pe a >> freeShapeImmTree pr (Proxy @b) pe b
  zeroShapeTree pr _ pe = zeroShapeTree pr (Proxy @a) pe :& zeroShapeTree pr (Proxy @b) pe
  mapShapeTreeIO f _ (a :& b) =
    (:&) <$> mapShapeTreeIO f (Proxy @a) a <*> mapShapeTreeIO f (Proxy @b) b

instance (ShapeTree a, ShapeTree b) => ShapeTree (a, b) where
  type TreeVal r (a, b) e = (TreeVal r a e, TreeVal r b e)
  toTreeInputs pr _ (a, b) = toTreeInputs pr (Proxy @a) a ++ toTreeInputs pr (Proxy @b) b
  toMutTreeOutputs pr _ (ma, mb) =
    toMutTreeOutputs pr (Proxy @a) ma ++ toMutTreeOutputs pr (Proxy @b) mb
  allocShapeMutTree pr _ pe = (,) <$> allocShapeMutTree pr (Proxy @a) pe <*> allocShapeMutTree pr (Proxy @b) pe
  freezeShapeTree pr _ pe (ma, mb) =
    (,) <$> freezeShapeTree pr (Proxy @a) pe ma <*> freezeShapeTree pr (Proxy @b) pe mb
  unsafeFreezeShapeTree pr _ pe (ma, mb) =
    (,) <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
  thawShapeTree pr _ pe (a, b) =
    (,) <$> thawShapeTree pr (Proxy @a) pe a <*> thawShapeTree pr (Proxy @b) pe b
  freeShapeMutTree pr _ pe (ma, mb) =
    freeShapeMutTree pr (Proxy @a) pe ma >> freeShapeMutTree pr (Proxy @b) pe mb
  freeShapeImmTree pr _ pe (a, b) =
    freeShapeImmTree pr (Proxy @a) pe a >> freeShapeImmTree pr (Proxy @b) pe b
  zeroShapeTree pr _ pe = (zeroShapeTree pr (Proxy @a) pe, zeroShapeTree pr (Proxy @b) pe)
  mapShapeTreeIO f _ (a, b) =
    (,) <$> mapShapeTreeIO f (Proxy @a) a <*> mapShapeTreeIO f (Proxy @b) b

instance (ShapeTree a, ShapeTree b, ShapeTree c) => ShapeTree (a, b, c) where
  type TreeVal r (a, b, c) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e)
  toTreeInputs pr _ (a, b, c) =
    toTreeInputs pr (Proxy @a) a ++ toTreeInputs pr (Proxy @b) b ++ toTreeInputs pr (Proxy @c) c
  toMutTreeOutputs pr _ (ma, mb, mc) =
    toMutTreeOutputs pr (Proxy @a) ma ++ toMutTreeOutputs pr (Proxy @b) mb ++ toMutTreeOutputs pr (Proxy @c) mc
  allocShapeMutTree pr _ pe =
    (,,) <$> allocShapeMutTree pr (Proxy @a) pe <*> allocShapeMutTree pr (Proxy @b) pe <*> allocShapeMutTree pr (Proxy @c) pe
  freezeShapeTree pr _ pe (ma, mb, mc) =
    (,,) <$> freezeShapeTree pr (Proxy @a) pe ma <*> freezeShapeTree pr (Proxy @b) pe mb <*> freezeShapeTree pr (Proxy @c) pe mc
  unsafeFreezeShapeTree pr _ pe (ma, mb, mc) =
    (,,)
      <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma
      <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
      <*> unsafeFreezeShapeTree pr (Proxy @c) pe mc
  thawShapeTree pr _ pe (a, b, c) =
    (,,) <$> thawShapeTree pr (Proxy @a) pe a <*> thawShapeTree pr (Proxy @b) pe b <*> thawShapeTree pr (Proxy @c) pe c
  freeShapeMutTree pr _ pe (ma, mb, mc) =
    freeShapeMutTree pr (Proxy @a) pe ma >> freeShapeMutTree pr (Proxy @b) pe mb >> freeShapeMutTree pr (Proxy @c) pe mc
  freeShapeImmTree pr _ pe (a, b, c) =
    freeShapeImmTree pr (Proxy @a) pe a >> freeShapeImmTree pr (Proxy @b) pe b >> freeShapeImmTree pr (Proxy @c) pe c
  zeroShapeTree pr _ pe = (zeroShapeTree pr (Proxy @a) pe, zeroShapeTree pr (Proxy @b) pe, zeroShapeTree pr (Proxy @c) pe)
  mapShapeTreeIO f _ (a, b, c) =
    (,,) <$> mapShapeTreeIO f (Proxy @a) a <*> mapShapeTreeIO f (Proxy @b) b <*> mapShapeTreeIO f (Proxy @c) c

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d) => ShapeTree (a, b, c, d) where
  type TreeVal r (a, b, c, d) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e)
  toTreeInputs pr _ (a, b, c, d) =
    toTreeInputs pr (Proxy @a) a
      ++ toTreeInputs pr (Proxy @b) b
      ++ toTreeInputs pr (Proxy @c) c
      ++ toTreeInputs pr (Proxy @d) d
  toMutTreeOutputs pr _ (ma, mb, mc, md) =
    toMutTreeOutputs pr (Proxy @a) ma
      ++ toMutTreeOutputs pr (Proxy @b) mb
      ++ toMutTreeOutputs pr (Proxy @c) mc
      ++ toMutTreeOutputs pr (Proxy @d) md
  allocShapeMutTree pr _ pe =
    (,,,)
      <$> allocShapeMutTree pr (Proxy @a) pe
      <*> allocShapeMutTree pr (Proxy @b) pe
      <*> allocShapeMutTree pr (Proxy @c) pe
      <*> allocShapeMutTree pr (Proxy @d) pe
  freezeShapeTree pr _ pe (ma, mb, mc, md) =
    (,,,)
      <$> freezeShapeTree pr (Proxy @a) pe ma
      <*> freezeShapeTree pr (Proxy @b) pe mb
      <*> freezeShapeTree pr (Proxy @c) pe mc
      <*> freezeShapeTree pr (Proxy @d) pe md
  unsafeFreezeShapeTree pr _ pe (ma, mb, mc, md) =
    (,,,)
      <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma
      <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
      <*> unsafeFreezeShapeTree pr (Proxy @c) pe mc
      <*> unsafeFreezeShapeTree pr (Proxy @d) pe md
  thawShapeTree pr _ pe (a, b, c, d) =
    (,,,)
      <$> thawShapeTree pr (Proxy @a) pe a
      <*> thawShapeTree pr (Proxy @b) pe b
      <*> thawShapeTree pr (Proxy @c) pe c
      <*> thawShapeTree pr (Proxy @d) pe d
  freeShapeMutTree pr _ pe (ma, mb, mc, md) =
    freeShapeMutTree pr (Proxy @a) pe ma
      >> freeShapeMutTree pr (Proxy @b) pe mb
      >> freeShapeMutTree pr (Proxy @c) pe mc
      >> freeShapeMutTree pr (Proxy @d) pe md
  freeShapeImmTree pr _ pe (a, b, c, d) =
    freeShapeImmTree pr (Proxy @a) pe a
      >> freeShapeImmTree pr (Proxy @b) pe b
      >> freeShapeImmTree pr (Proxy @c) pe c
      >> freeShapeImmTree pr (Proxy @d) pe d
  zeroShapeTree pr _ pe =
    (zeroShapeTree pr (Proxy @a) pe, zeroShapeTree pr (Proxy @b) pe, zeroShapeTree pr (Proxy @c) pe, zeroShapeTree pr (Proxy @d) pe)
  mapShapeTreeIO f _ (a, b, c, d) =
    (,,,)
      <$> mapShapeTreeIO f (Proxy @a) a
      <*> mapShapeTreeIO f (Proxy @b) b
      <*> mapShapeTreeIO f (Proxy @c) c
      <*> mapShapeTreeIO f (Proxy @d) d

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d, ShapeTree g) => ShapeTree (a, b, c, d, g) where
  type TreeVal r (a, b, c, d, g) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e, TreeVal r g e)
  toTreeInputs pr _ (a, b, c, d, g) =
    toTreeInputs pr (Proxy @a) a
      ++ toTreeInputs pr (Proxy @b) b
      ++ toTreeInputs pr (Proxy @c) c
      ++ toTreeInputs pr (Proxy @d) d
      ++ toTreeInputs pr (Proxy @g) g
  toMutTreeOutputs pr _ (ma, mb, mc, md, mg) =
    toMutTreeOutputs pr (Proxy @a) ma
      ++ toMutTreeOutputs pr (Proxy @b) mb
      ++ toMutTreeOutputs pr (Proxy @c) mc
      ++ toMutTreeOutputs pr (Proxy @d) md
      ++ toMutTreeOutputs pr (Proxy @g) mg
  allocShapeMutTree pr _ pe =
    (,,,,)
      <$> allocShapeMutTree pr (Proxy @a) pe
      <*> allocShapeMutTree pr (Proxy @b) pe
      <*> allocShapeMutTree pr (Proxy @c) pe
      <*> allocShapeMutTree pr (Proxy @d) pe
      <*> allocShapeMutTree pr (Proxy @g) pe
  freezeShapeTree pr _ pe (ma, mb, mc, md, mg) =
    (,,,,)
      <$> freezeShapeTree pr (Proxy @a) pe ma
      <*> freezeShapeTree pr (Proxy @b) pe mb
      <*> freezeShapeTree pr (Proxy @c) pe mc
      <*> freezeShapeTree pr (Proxy @d) pe md
      <*> freezeShapeTree pr (Proxy @g) pe mg
  unsafeFreezeShapeTree pr _ pe (ma, mb, mc, md, mg) =
    (,,,,)
      <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma
      <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
      <*> unsafeFreezeShapeTree pr (Proxy @c) pe mc
      <*> unsafeFreezeShapeTree pr (Proxy @d) pe md
      <*> unsafeFreezeShapeTree pr (Proxy @g) pe mg
  thawShapeTree pr _ pe (a, b, c, d, g) =
    (,,,,)
      <$> thawShapeTree pr (Proxy @a) pe a
      <*> thawShapeTree pr (Proxy @b) pe b
      <*> thawShapeTree pr (Proxy @c) pe c
      <*> thawShapeTree pr (Proxy @d) pe d
      <*> thawShapeTree pr (Proxy @g) pe g
  freeShapeMutTree pr _ pe (ma, mb, mc, md, mg) =
    freeShapeMutTree pr (Proxy @a) pe ma
      >> freeShapeMutTree pr (Proxy @b) pe mb
      >> freeShapeMutTree pr (Proxy @c) pe mc
      >> freeShapeMutTree pr (Proxy @d) pe md
      >> freeShapeMutTree pr (Proxy @g) pe mg
  freeShapeImmTree pr _ pe (a, b, c, d, g) =
    freeShapeImmTree pr (Proxy @a) pe a
      >> freeShapeImmTree pr (Proxy @b) pe b
      >> freeShapeImmTree pr (Proxy @c) pe c
      >> freeShapeImmTree pr (Proxy @d) pe d
      >> freeShapeImmTree pr (Proxy @g) pe g
  zeroShapeTree pr _ pe =
    ( zeroShapeTree pr (Proxy @a) pe,
      zeroShapeTree pr (Proxy @b) pe,
      zeroShapeTree pr (Proxy @c) pe,
      zeroShapeTree pr (Proxy @d) pe,
      zeroShapeTree pr (Proxy @g) pe
    )
  mapShapeTreeIO f _ (a, b, c, d, g) =
    (,,,,)
      <$> mapShapeTreeIO f (Proxy @a) a
      <*> mapShapeTreeIO f (Proxy @b) b
      <*> mapShapeTreeIO f (Proxy @c) c
      <*> mapShapeTreeIO f (Proxy @d) d
      <*> mapShapeTreeIO f (Proxy @g) g

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d, ShapeTree g, ShapeTree h) => ShapeTree (a, b, c, d, g, h) where
  type TreeVal r (a, b, c, d, g, h) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e, TreeVal r g e, TreeVal r h e)
  toTreeInputs pr _ (a, b, c, d, g, h) =
    toTreeInputs pr (Proxy @a) a
      ++ toTreeInputs pr (Proxy @b) b
      ++ toTreeInputs pr (Proxy @c) c
      ++ toTreeInputs pr (Proxy @d) d
      ++ toTreeInputs pr (Proxy @g) g
      ++ toTreeInputs pr (Proxy @h) h
  toMutTreeOutputs pr _ (ma, mb, mc, md, mg, mh) =
    toMutTreeOutputs pr (Proxy @a) ma
      ++ toMutTreeOutputs pr (Proxy @b) mb
      ++ toMutTreeOutputs pr (Proxy @c) mc
      ++ toMutTreeOutputs pr (Proxy @d) md
      ++ toMutTreeOutputs pr (Proxy @g) mg
      ++ toMutTreeOutputs pr (Proxy @h) mh
  allocShapeMutTree pr _ pe =
    (,,,,,)
      <$> allocShapeMutTree pr (Proxy @a) pe
      <*> allocShapeMutTree pr (Proxy @b) pe
      <*> allocShapeMutTree pr (Proxy @c) pe
      <*> allocShapeMutTree pr (Proxy @d) pe
      <*> allocShapeMutTree pr (Proxy @g) pe
      <*> allocShapeMutTree pr (Proxy @h) pe
  freezeShapeTree pr _ pe (ma, mb, mc, md, mg, mh) =
    (,,,,,)
      <$> freezeShapeTree pr (Proxy @a) pe ma
      <*> freezeShapeTree pr (Proxy @b) pe mb
      <*> freezeShapeTree pr (Proxy @c) pe mc
      <*> freezeShapeTree pr (Proxy @d) pe md
      <*> freezeShapeTree pr (Proxy @g) pe mg
      <*> freezeShapeTree pr (Proxy @h) pe mh
  unsafeFreezeShapeTree pr _ pe (ma, mb, mc, md, mg, mh) =
    (,,,,,)
      <$> unsafeFreezeShapeTree pr (Proxy @a) pe ma
      <*> unsafeFreezeShapeTree pr (Proxy @b) pe mb
      <*> unsafeFreezeShapeTree pr (Proxy @c) pe mc
      <*> unsafeFreezeShapeTree pr (Proxy @d) pe md
      <*> unsafeFreezeShapeTree pr (Proxy @g) pe mg
      <*> unsafeFreezeShapeTree pr (Proxy @h) pe mh
  thawShapeTree pr _ pe (a, b, c, d, g, h) =
    (,,,,,)
      <$> thawShapeTree pr (Proxy @a) pe a
      <*> thawShapeTree pr (Proxy @b) pe b
      <*> thawShapeTree pr (Proxy @c) pe c
      <*> thawShapeTree pr (Proxy @d) pe d
      <*> thawShapeTree pr (Proxy @g) pe g
      <*> thawShapeTree pr (Proxy @h) pe h
  freeShapeMutTree pr _ pe (ma, mb, mc, md, mg, mh) =
    freeShapeMutTree pr (Proxy @a) pe ma
      >> freeShapeMutTree pr (Proxy @b) pe mb
      >> freeShapeMutTree pr (Proxy @c) pe mc
      >> freeShapeMutTree pr (Proxy @d) pe md
      >> freeShapeMutTree pr (Proxy @g) pe mg
      >> freeShapeMutTree pr (Proxy @h) pe mh
  freeShapeImmTree pr _ pe (a, b, c, d, g, h) =
    freeShapeImmTree pr (Proxy @a) pe a
      >> freeShapeImmTree pr (Proxy @b) pe b
      >> freeShapeImmTree pr (Proxy @c) pe c
      >> freeShapeImmTree pr (Proxy @d) pe d
      >> freeShapeImmTree pr (Proxy @g) pe g
      >> freeShapeImmTree pr (Proxy @h) pe h
  zeroShapeTree pr _ pe =
    ( zeroShapeTree pr (Proxy @a) pe,
      zeroShapeTree pr (Proxy @b) pe,
      zeroShapeTree pr (Proxy @c) pe,
      zeroShapeTree pr (Proxy @d) pe,
      zeroShapeTree pr (Proxy @g) pe,
      zeroShapeTree pr (Proxy @h) pe
    )
  mapShapeTreeIO f _ (a, b, c, d, g, h) =
    (,,,,,)
      <$> mapShapeTreeIO f (Proxy @a) a
      <*> mapShapeTreeIO f (Proxy @b) b
      <*> mapShapeTreeIO f (Proxy @c) c
      <*> mapShapeTreeIO f (Proxy @d) d
      <*> mapShapeTreeIO f (Proxy @g) g
      <*> mapShapeTreeIO f (Proxy @h) h

-- | Allocate an uninitialized mutable tensor or tensor tree across any 'MutableRepr' (@S@ or @D@).
newMutTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  IO (TreeVal (Mut r) tree e)
newMutTree = allocShapeMutTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Copy a mutable tensor or tensor tree into an independent immutable tree (@S@ or @D@).
freezeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO (TreeVal r tree e)
freezeTree = freezeShapeTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Zero-copy conversion of a mutable tensor or tensor tree into an immutable tree (@S@ or @D@).
unsafeFreezeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO (TreeVal r tree e)
unsafeFreezeTree = unsafeFreezeShapeTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Copy an immutable tensor or tensor tree into a fresh mutable tree (@S@ or @D@).
thawTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal r tree e ->
  IO (TreeVal (Mut r) tree e)
thawTree = thawShapeTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Deterministically release all mutable buffers in a tree (no-op on host @S@, frees VRAM on @D@).
freeMutTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO ()
freeMutTree = freeShapeMutTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Deterministically release all immutable buffers in a tree (no-op on host @S@, frees VRAM on @D@).
freeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal r tree e ->
  IO ()
freeTree = freeShapeImmTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Construct a zero-initialized tensor or tensor tree (@S@ or @E@).
zeroTree ::
  forall r tree e.
  (ShapeTree tree, Fillable r e, Num e) =>
  TreeVal r tree e
zeroTree = zeroShapeTree (Proxy @r) (Proxy @tree) (Proxy @e)

-- | Exception-safe scoped allocation of a mutable tensor or tensor tree:
-- deterministically releases backing VRAM on exit or exception.
withMut ::
  forall r tree e a.
  (ShapeTree tree, MutableRepr r e) =>
  (TreeVal (Mut r) tree e -> IO a) ->
  IO a
withMut = bracket (newMutTree @r @tree @e) freeMutTree

-- | @Data.Vector.create@-style scoped builder: allocates a fresh mutable tensor or tree,
-- runs the initialization action (e.g. @runInto plan x@), and zero-copy freezes the result
-- (cleaning up automatically if an exception is thrown).
create ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  (TreeVal (Mut r) tree e -> IO ()) ->
  IO (TreeVal r tree e)
create act = do
  m <- newMutTree @r @tree @e
  (act m >> unsafeFreezeTree m) `onException` freeMutTree m

-- | Zero-allocation double-buffered (ping-pong) iterative state runner over any 'MutableRepr'
-- (@S@ on CPU or @D@ on CUDA). Pre-allocates exactly two mutable state trees and alternates
-- reading one and writing the other for @steps@ iterations (achieving 100% CUDA Graph replay
-- from step 3 onward with zero per-step memory allocations and exception-safe cleanup).
iterateMut ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  Int ->
  TreeVal r tree e ->
  (Int -> TreeVal r tree e -> TreeVal (Mut r) tree e -> IO ()) ->
  IO (TreeVal r tree e)
iterateMut steps st0 stepFn
  | steps <= 0 = return st0
  | otherwise =
      withMut @r @tree @e $ \bufA ->
        withMut @r @tree @e $ \bufB -> do
          let loop !t !cur curIsA
                | t > steps =
                    if curIsA then freezeTree bufA else freezeTree bufB
                | otherwise = do
                    let dst = if curIsA then bufB else bufA
                    stepFn t cur dst
                    nextView <- unsafeFreezeTree dst
                    loop (t + 1) nextView (not curIsA)
          stepFn 1 st0 bufA
          if steps == 1
            then freezeTree bufA
            else do
              viewA <- unsafeFreezeTree bufA
              loop 2 viewA True

withMutHostPtrs :: (Storable e) => [SomeMutTensor S e] -> ([(Int, Ptr e)] -> IO a) -> IO a
withMutHostPtrs [] cont = cont []
withMutHostPtrs (SomeMutTensor mt : rest) cont =
  let mv = toMStorableVector mt
   in unsafeWithMutTensor mt $ \p ->
        withMutHostPtrs rest (\ps -> cont ((VSM.length mv, p) : ps))

-- ============================================================================
-- Generic HKD Record Isomorphism Across All 5 States (E, S, Mut S, D, Mut D)
-- ============================================================================

class GTensorTree f where
  type GAsTree f :: Type
  gToTree :: f p -> GAsTree f
  gFromTree :: GAsTree f -> f p

instance (GTensorTree f) => GTensorTree (M1 i c f) where
  type GAsTree (M1 i c f) = GAsTree f
  gToTree (M1 x) = gToTree x
  gFromTree x = M1 (gFromTree x)

instance (TensorTree a) => GTensorTree (K1 i a) where
  type GAsTree (K1 i a) = AsTree a
  gToTree (K1 x) = toTree x
  gFromTree x = K1 (fromTree x)

instance (GTensorTree a, GTensorTree b) => GTensorTree (a :*: b) where
  type GAsTree (a :*: b) = GAsTree a :& GAsTree b
  gToTree (a :*: b) = gToTree a :& gToTree b
  gFromTree (a :& b) = gFromTree a :*: gFromTree b

class TensorTree a where
  type AsTree a :: Type
  type AsTree a = GAsTree (Rep a)

  toTree :: a -> AsTree a
  default toTree ::
    (Generic a, GTensorTree (Rep a), AsTree a ~ GAsTree (Rep a)) =>
    a ->
    AsTree a
  toTree = gToTree . from

  fromTree :: AsTree a -> a
  default fromTree ::
    (Generic a, GTensorTree (Rep a), AsTree a ~ GAsTree (Rep a)) =>
    AsTree a ->
    a
  fromTree = to . gFromTree

instance TensorTree (Tensor E sh e) where
  type AsTree (Tensor E sh e) = Tensor E sh e
  toTree = id
  fromTree = id

instance TensorTree (Tensor S sh e) where
  type AsTree (Tensor S sh e) = Tensor S sh e
  toTree = id
  fromTree = id

instance TensorTree (Tensor (Mut S) sh e) where
  type AsTree (Tensor (Mut S) sh e) = Tensor (Mut S) sh e
  toTree = id
  fromTree = id

instance (TensorTree a, TensorTree b) => TensorTree (a :& b) where
  type AsTree (a :& b) = AsTree a :& AsTree b
  toTree (a :& b) = toTree a :& toTree b
  fromTree (a :& b) = fromTree a :& fromTree b

instance (TensorTree a, TensorTree b) => TensorTree (a, b) where
  type AsTree (a, b) = (AsTree a, AsTree b)
  toTree (a, b) = (toTree a, toTree b)
  fromTree (a, b) = (fromTree a, fromTree b)

-- | Construct a zero-initialized HKD tensor record (@S@ or @E@) via injective 'TreeVal' inference.
zeroRecord ::
  (TensorTree rec, ShapeTree tree, AsTree rec ~ TreeVal r tree e, Fillable r e, Num e) =>
  rec
zeroRecord = fromTree zeroTree

-- ============================================================================
-- JIT Cache, Environment Configuration & FFI Helpers
-- ============================================================================

padHex16 :: Word64 -> String
padHex16 w =
  let s = showHex w ""
   in replicate (16 - length s) '0' ++ s

sanitizeTag :: String -> String
sanitizeTag = filter isAlphaNum

removeIfExists :: FilePath -> IO ()
removeIfExists p = do
  ex <- doesFileExist p
  when ex (removeFile p)

isTruthy :: Maybe String -> Bool
isTruthy (Just s) = map toLower s `elem` ["1", "true", "yes", "on"]
isTruthy Nothing = False

nonEmptyEnv :: Maybe String -> Maybe String
nonEmptyEnv (Just s) | not (null s) = Just s
nonEmptyEnv _ = Nothing

orElseMaybe :: Maybe a -> Maybe a -> Maybe a
orElseMaybe (Just x) _ = Just x
orElseMaybe Nothing y = y

hasFastMathFlag :: [String] -> Bool
hasFastMathFlag =
  any (`elem` ["-ffast-math", "-Ofast", "-funsafe-math-optimizations", "-ffinite-math-only", "--use_fast_math", "-use_fast_math"])

isFullFastMath :: MathFlags -> Bool
isFullFastMath mf =
  ignoreNaNs mf
    && ignoreInfs mf
    && ignoreSignedZeros mf
    && allowReassoc mf
    && allowFMA mf
    && allowApproxMath mf

envConfig :: IO CompileConfig
envConfig = do
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  mNvccFlags <- lookupEnv "HTENSOR_NVCC_FLAGS"
  envConfigWithExtraFlags (catFlagEnvs [mCFlags, mNvccFlags])
  where
    catFlagEnvs = concatMap (maybe [] words)

envConfigWithExtraFlags :: [String] -> IO CompileConfig
envConfigWithExtraFlags extraFlags = do
  mMathMode <- lookupEnv "HTENSOR_MATH_MODE"
  mFastMath <- lookupEnv "HTENSOR_FAST_MATH"
  mTF32 <- lookupEnv "HTENSOR_TF32"
  let mf = case fmap (map toLower) mMathMode of
        Just "strict" -> strictMath
        Just "balanced" -> balancedMath
        Just "fast" -> fastMath
        _
          | isTruthy mFastMath -> fastMath
          | hasFastMathFlag extraFlags -> fastMath
          | otherwise -> balancedMath
      tf32 = case mTF32 of
        Just _ -> isTruthy mTF32
        Nothing -> isFullFastMath mf
  return defaultConfig {mathFlags = mf, allowTF32 = tf32}

defaultCacheDir :: IO FilePath
defaultCacheDir = do
  mCacheDir <- lookupEnv "HTENSOR_CACHE_DIR"
  case nonEmptyEnv mCacheDir of
    Just d -> return d
    Nothing -> getXdgDirectory XdgCache "htensor-jit"

probeCommand :: String -> [String] -> IO String
probeCommand cmd args =
  ( do
      (ec, out, _) <- readProcessWithExitCode cmd args ""
      return $ case ec of
        ExitSuccess -> out
        ExitFailure _ -> ""
  )
    `catch` (\(_ :: SomeException) -> return "")

rangesOverlap :: Ptr () -> Int -> Ptr () -> Int -> Bool
rangesOverlap p1 len1 p2 len2
  | len1 <= 0 || len2 <= 0 = False
  | otherwise =
      let a1 = ptrToWordPtr p1
          b1 = a1 + fromIntegral len1
          a2 = ptrToWordPtr p2
          b2 = a2 + fromIntegral len2
       in a1 < b2 && a2 < b1

validateHostInputs :: (Storable e) => String -> Graph -> [SomeTensor S e] -> IO ()
validateHostInputs caller g inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      caller
        ++ ": expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  forM_ (IM.toList (gInputShapes g)) $ \(slot, reqDims) ->
    let reqSz = product reqDims
        inp = inputs !! slot
        declaredSz = someTensorDeclaredSize inp
        actualSz = someTensorActualSize inp
     in unless (declaredSz == reqSz && actualSz == reqSz) $
          error $
            caller
              ++ ": input slot "
              ++ show slot
              ++ " size mismatch (expected "
              ++ show reqSz
              ++ " for shape "
              ++ show reqDims
              ++ ", got declared="
              ++ show declaredSz
              ++ ", actual="
              ++ show actualSz
              ++ ")"

withConstPtrs :: [ConstVec] -> ([Ptr ()] -> IO a) -> IO a
withConstPtrs [] cont = cont []
withConstPtrs (c : cs) cont = case c of
  ConstF32 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstF64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstI64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))

withInputPtrs :: (Storable e) => [SomeTensor S e] -> ([Ptr ()] -> IO a) -> IO a
withInputPtrs [] cont = cont []
withInputPtrs (SomeTensor t : ts) cont =
  unsafeWithTensor t $ \p -> withInputPtrs ts (\ps -> cont (castPtr p : ps))

withPtrArrayOrNull :: [Ptr ()] -> (Ptr (Ptr ()) -> IO a) -> IO a
withPtrArrayOrNull [] cont = cont nullPtr
withPtrArrayOrNull ps cont = withArray ps cont
