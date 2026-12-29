{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE CPP #-}
{-# LANGUAGE DefaultSignatures #-}
{-# LANGUAGE MagicHash #-}
{-# LANGUAGE QuantifiedConstraints #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeAbstractions #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeFamilyDependencies #-}
{-# LANGUAGE UndecidableInstances #-}

module Data.Tensor.Compiler.Common
  ( (:&) (..),
    SomeTensor (..),
    SomeMutTensor (..),
    SomeTensorS,
    someTensorDeclaredDims,
    someTensorDeclaredSize,
    someTensorActualSize,
    someTensorElemBytes,
    SymbolicInputs (..),
    NormalizeInTree,
    SymbolicOutputs (..),
    Compilable (..),
    RunParam (..),
    ShapeTree (..),
    newMutTree,
    newMutTreeDyn,
    freezeTree,
    unsafeFreezeTree,
    thawTree,
    freeMutTree,
    freeTree,
    zeroTree,
    withMut,
    withMutDyn,
    create,
    createDyn,
    iterateMut,
    withMutHostPtrs,
    TensorTree (..),
    TensorTreeRepr,
    zeroRecord,
    DynLib,
    sharedLibExt,
    dynOpen,
    dynSym,
    ensureDefaultOmpWaitPolicy,
    currentProcessIdStr,
    hash128,
    padHex16,
    renderTemplate,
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
    resolveHostInputs,
    validateHostInputs,
    withConstPtrs,
    withInputPtrs,
    withPtrArrayOrNull,
    withDimArrayOrNull,
  )
where

import Control.Concurrent.MVar (MVar, modifyMVar_, newMVar)
import Control.Exception (SomeException, bracket, catch, onException)
import Control.Monad (forM_, unless, when)
import Data.Char (isAlphaNum, toLower)
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.Tensor.Compiler.IR
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic
import Data.Tensor.Symbolic.Internal (SomeTensorE (..), input)
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word64)
import Foreign.C.Types (CSize (..))
import Foreign.Marshal.Array (withArray)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr, ptrToWordPtr)
import Foreign.Storable (Storable (sizeOf))
import GHC.Exts (proxy#)
import GHC.Generics (Generic (..), K1 (..), M1 (..), (:*:) (..))
import GHC.TypeLits (KnownSymbol, symbolVal')
import Numeric (showHex)
import System.Directory
  ( XdgDirectory (..),
    doesFileExist,
    getXdgDirectory,
    removeFile,
  )
import System.Environment (lookupEnv, setEnv)
import System.Exit (ExitCode (..))
import System.IO.Unsafe (unsafePerformIO)
import System.Process (readProcessWithExitCode)

#ifdef mingw32_HOST_OS
import Foreign.C.String (CString, withCString)
import Foreign.C.Types (CInt (..))
import Foreign.Ptr (castPtrToFunPtr)
import System.Win32.DLL (getProcAddress, loadLibrary)
import System.Win32.Process (getCurrentProcessId)
import System.Win32.Types (HMODULE)

foreign import ccall unsafe "_putenv"
  c_putenv :: CString -> IO CInt

type DynLib = HMODULE

sharedLibExt :: String
sharedLibExt = ".dll"

dynOpen :: FilePath -> IO DynLib
dynOpen = loadLibrary

dynSym :: DynLib -> String -> IO (FunPtr a)
dynSym dl sym = castPtrToFunPtr <$> getProcAddress dl sym

currentProcessIdStr :: IO String
currentProcessIdStr = show <$> getCurrentProcessId

syncCRuntimeOmpPassive :: IO ()
syncCRuntimeOmpPassive = do
  _ <- withCString "OMP_WAIT_POLICY=PASSIVE" c_putenv
  return ()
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

syncCRuntimeOmpPassive :: IO ()
syncCRuntimeOmpPassive = return ()
#endif

{-# NOINLINE ompWaitPolicyInitLock #-}
ompWaitPolicyInitLock :: MVar Bool
ompWaitPolicyInitLock = unsafePerformIO (newMVar False)

-- | Default @OMP_WAIT_POLICY=PASSIVE@ before loading the first OpenMP JIT shared library
-- (unless the user explicitly set @OMP_WAIT_POLICY@), preventing OpenMP worker threads
-- from busy-spinning at 100% CPU while OpenBLAS pthreads and GHC RTS threads execute.
ensureDefaultOmpWaitPolicy :: IO ()
ensureDefaultOmpWaitPolicy =
  modifyMVar_ ompWaitPolicyInitLock $ \done ->
    if done
      then return True
      else do
        mPol <- lookupEnv "OMP_WAIT_POLICY"
        case nonEmptyEnv mPol of
          Just _ -> return True
          Nothing -> do
            setEnv "OMP_WAIT_POLICY" "PASSIVE"
            syncCRuntimeOmpPassive
            return True

-- | Right-associative heterogeneous tensor-tree combinator for arbitrary-arity
-- multi-output compilation and reverse-mode AD (e.g. @w1 :& b1 :& w2 :& b2 :& w3 :& b3@).
infixr 2 :&

data a :& b = !a :& !b
  deriving (Eq, Ord, Show, Generic)

-- | Representation-polymorphic poly-kinded existential tensor wrapper.
data SomeTensor (r :: Type) e where
  SomeTensor :: (TensorShape sh) => !(Tensor r sh e) -> SomeTensor r e
  SomeTypedTensor :: forall k (sh :: [k]) a r e. (TensorShape sh, Storable a) => !(Tensor r sh a) -> SomeTensor r e

-- | Representation-polymorphic poly-kinded existential mutable tensor wrapper.
data SomeMutTensor (r :: Type) e where
  SomeMutTensor :: (TensorShape sh) => !(Tensor (Mut r) sh e) -> SomeMutTensor r e

type SomeTensorS e = SomeTensor S e

someTensorDeclaredDims :: (TensorRepr r) => SomeTensor r e -> [Int]
someTensorDeclaredDims (SomeTensor t) = tensorDims t
someTensorDeclaredDims (SomeTypedTensor t) = tensorDims t

someTensorDeclaredSize :: (TensorRepr r) => SomeTensor r e -> Int
someTensorDeclaredSize = product . someTensorDeclaredDims

someTensorActualSize :: (Storable e) => SomeTensor S e -> Int
someTensorActualSize (SomeTensor t) = VS.length (toStorableVector t)
someTensorActualSize (SomeTypedTensor t) = VS.length (toStorableVector t)

someTensorElemBytes :: forall e. (Storable e) => SomeTensor S e -> Int
someTensorElemBytes (SomeTensor (_ :: Tensor S sh e)) = sizeOf (undefined :: e)
someTensorElemBytes (SomeTypedTensor (_ :: Tensor S sh a)) = sizeOf (undefined :: a)

-- ============================================================================
-- Symbolic Input & Output Tree Lowering
-- ============================================================================

class GSymbolicInputs f where
  type GSymInTree f :: Type
  gMkSymbolicInputs :: Int -> (f p, Int)

instance (GSymbolicInputs f) => GSymbolicInputs (M1 i c f) where
  type GSymInTree (M1 i c f) = GSymInTree f
  gMkSymbolicInputs k = let (x, k') = gMkSymbolicInputs k in (M1 x, k')

instance (SymbolicInputs a) => GSymbolicInputs (K1 i a) where
  type GSymInTree (K1 i a) = SymInTree a
  gMkSymbolicInputs k = let (x, k') = mkSymbolicInputs k in (K1 x, k')

instance
  (GSymbolicInputs a, GSymbolicInputs b) =>
  GSymbolicInputs (a :*: b)
  where
  type GSymInTree (a :*: b) = GSymInTree a :& GSymInTree b
  gMkSymbolicInputs k0 =
    let (a, k1) = gMkSymbolicInputs k0
        (b, k2) = gMkSymbolicInputs k1
     in (a :*: b, k2)

class SymbolicInputs a where
  type SymInTree a :: Type
  type SymInTree a = GSymInTree (Rep a)
  mkSymbolicInputs :: Int -> (a, Int)
  default mkSymbolicInputs :: (Generic a, GSymbolicInputs (Rep a)) => Int -> (a, Int)
  mkSymbolicInputs k = let (r, k') = gMkSymbolicInputs k in (to r, k')

instance (TensorShape sh) => SymbolicInputs (Tensor E sh e) where
  type SymInTree (Tensor E sh e) = TypedSh sh e
  mkSymbolicInputs k = (input k, k + 1)

instance (KnownSymbol name) => SymbolicInputs (DimArg name) where
  type SymInTree (DimArg name) = DimTag name
  mkSymbolicInputs k = (DimArg 0, k)

instance
  (SymbolicInputs a, SymbolicInputs b) =>
  SymbolicInputs (a :& b)

instance
  (SymbolicInputs a, SymbolicInputs b) =>
  SymbolicInputs (a, b)
  where
  type SymInTree (a, b) = (SymInTree a, SymInTree b)

instance
  (SymbolicInputs a, SymbolicInputs b, SymbolicInputs c) =>
  SymbolicInputs (a, b, c)
  where
  type SymInTree (a, b, c) = (SymInTree a, SymInTree b, SymInTree c)

instance
  (SymbolicInputs a, SymbolicInputs b, SymbolicInputs c, SymbolicInputs d) =>
  SymbolicInputs (a, b, c, d)
  where
  type SymInTree (a, b, c, d) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d)

instance
  (SymbolicInputs a, SymbolicInputs b, SymbolicInputs c, SymbolicInputs d, SymbolicInputs g) =>
  SymbolicInputs (a, b, c, d, g)
  where
  type SymInTree (a, b, c, d, g) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d, SymInTree g)

instance
  (SymbolicInputs a, SymbolicInputs b, SymbolicInputs c, SymbolicInputs d, SymbolicInputs g, SymbolicInputs h) =>
  SymbolicInputs (a, b, c, d, g, h)
  where
  type SymInTree (a, b, c, d, g, h) = (SymInTree a, SymInTree b, SymInTree c, SymInTree d, SymInTree g, SymInTree h)

-- | Normalize input shape-tree descriptors relative to a plan's primary output element type @e@:
-- homogeneous leaves @TypedSh sh e@ collapse to @Sh sh@ (preserving 100% backwards-compatible
-- @Plan@ types), while heterogeneous leaves @TypedSh sh a@ (@a /= e@) retain their explicit @a@.
type family NormalizeInTree (e :: Type) (t :: Type) :: Type where
  NormalizeInTree e (TypedSh sh e) = Sh sh
  NormalizeInTree _ (TypedSh sh a) = TypedSh sh a
  NormalizeInTree _ (DimTag name) = DimTag name
  NormalizeInTree e (a :& b) = NormalizeInTree e a :& NormalizeInTree e b
  NormalizeInTree e (a, b) = (NormalizeInTree e a, NormalizeInTree e b)
  NormalizeInTree e (a, b, c) = (NormalizeInTree e a, NormalizeInTree e b, NormalizeInTree e c)
  NormalizeInTree e (a, b, c, d) = (NormalizeInTree e a, NormalizeInTree e b, NormalizeInTree e c, NormalizeInTree e d)
  NormalizeInTree e (a, b, c, d, g) = (NormalizeInTree e a, NormalizeInTree e b, NormalizeInTree e c, NormalizeInTree e d, NormalizeInTree e g)
  NormalizeInTree e (a, b, c, d, g, h) = (NormalizeInTree e a, NormalizeInTree e b, NormalizeInTree e c, NormalizeInTree e d, NormalizeInTree e g, NormalizeInTree e h)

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

instance (TensorScalar e, TensorShape sh) => SymbolicOutputs (Tensor E sh e) where
  type SymOutTree (Tensor E sh e) = Sh sh
  type SymOutElem (Tensor E sh e) = e
  toSymbolicOutputs t = [SomeTensorE t]

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b) =>
  SymbolicOutputs (a :& b)

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b) =>
  SymbolicOutputs (a, b)
  where
  type SymOutTree (a, b) = (SymOutTree a, SymOutTree b)
  type SymOutElem (a, b) = SymOutElem a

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

instance (TensorScalar e, TensorShape sh) => Compilable (Tensor E sh e)

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b, TensorScalar (SymOutElem a)) =>
  Compilable (a :& b)

instance
  (SymbolicOutputs a, SymbolicOutputs b, SymOutElem a ~ SymOutElem b, TensorScalar (SymOutElem a)) =>
  Compilable (a, b)

instance
  ( SymbolicOutputs a,
    SymbolicOutputs b,
    SymbolicOutputs c,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    TensorScalar (SymOutElem a)
  ) =>
  Compilable (a, b, c)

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

instance
  (SymbolicInputs a, Compilable r) =>
  Compilable (a -> r)
  where
  type CompiledInputs (a -> r) = NormalizeInTree (CompiledElem r) (SymInTree a) ': CompiledInputs r
  type CompiledShape (a -> r) = CompiledShape r
  type CompiledElem (a -> r) = CompiledElem r
  toSymbolicOutputsFn k f =
    let (arg, k') = mkSymbolicInputs k
     in toSymbolicOutputsFn k' (f arg)

-- ============================================================================
-- Representation-Polymorphic Storage Trees (Unifying Host S, GPU D & Mut r)
-- ============================================================================

-- | Single input argument slot in a compiled 'Data.Tensor.Compiler.Backend.Plan'
-- (either a tensor / tensor tree 'ShapeTree', a typed heterogeneous leaf 'TypedSh',
-- or a runtime symbolic dimension 'DimTag').
class RunParam (s :: Type) where
  type RunParamVal (r :: Type) s (e :: Type) :: Type
  collectRunParam ::
    RunParamVal r s e ->
    ([(String, Int)], [SomeTensor r e]) ->
    ([(String, Int)], [SomeTensor r e])

instance (KnownSymbol name) => RunParam (DimTag name) where
  type RunParamVal r (DimTag name) e = DimArg name
  collectRunParam (DimArg val) (dims, ts) = ((symbolVal' (proxy# @name), val) : dims, ts)

instance (TensorShape sh) => RunParam (Sh sh) where
  type RunParamVal r (Sh sh) e = Tensor r sh e
  collectRunParam t (dims, ts) = (dims, SomeTensor t : ts)

instance (TensorShape sh, Storable a) => RunParam (TypedSh sh a) where
  type RunParamVal r (TypedSh sh a) e = Tensor r sh a
  collectRunParam t (dims, ts) = (dims, SomeTypedTensor t : ts)

instance (RunParam a, RunParam b) => RunParam (a :& b) where
  type RunParamVal r (a :& b) e = RunParamVal r a e :& RunParamVal r b e
  collectRunParam (xa :& xb) acc = collectRunParam @b xb (collectRunParam @a xa acc)

instance (RunParam a, RunParam b) => RunParam (a, b) where
  type RunParamVal r (a, b) e = (RunParamVal r a e, RunParamVal r b e)
  collectRunParam (xa, xb) acc = collectRunParam @b xb (collectRunParam @a xa acc)

instance (RunParam a, RunParam b, RunParam c) => RunParam (a, b, c) where
  type RunParamVal r (a, b, c) e = (RunParamVal r a e, RunParamVal r b e, RunParamVal r c e)
  collectRunParam (xa, xb, xc) acc =
    collectRunParam @c xc (collectRunParam @b xb (collectRunParam @a xa acc))

instance (RunParam a, RunParam b, RunParam c, RunParam d) => RunParam (a, b, c, d) where
  type RunParamVal r (a, b, c, d) e = (RunParamVal r a e, RunParamVal r b e, RunParamVal r c e, RunParamVal r d e)
  collectRunParam (xa, xb, xc, xd) acc =
    collectRunParam @d xd (collectRunParam @c xc (collectRunParam @b xb (collectRunParam @a xa acc)))

instance (RunParam a, RunParam b, RunParam c, RunParam d, RunParam g) => RunParam (a, b, c, d, g) where
  type RunParamVal r (a, b, c, d, g) e = (RunParamVal r a e, RunParamVal r b e, RunParamVal r c e, RunParamVal r d e, RunParamVal r g e)
  collectRunParam (xa, xb, xc, xd, xg) acc =
    collectRunParam @g xg (collectRunParam @d xd (collectRunParam @c xc (collectRunParam @b xb (collectRunParam @a xa acc))))

instance (RunParam a, RunParam b, RunParam c, RunParam d, RunParam g, RunParam h) => RunParam (a, b, c, d, g, h) where
  type RunParamVal r (a, b, c, d, g, h) e = (RunParamVal r a e, RunParamVal r b e, RunParamVal r c e, RunParamVal r d e, RunParamVal r g e, RunParamVal r h e)
  collectRunParam (xa, xb, xc, xd, xg, xh) acc =
    collectRunParam @h xh (collectRunParam @g xg (collectRunParam @d xd (collectRunParam @c xc (collectRunParam @b xb (collectRunParam @a xa acc)))))

-- | Unified shape-tree algebra over any storage representation @r@ (host 'S',
-- GPU 'Data.Tensor.Compiler.CUDA.D', or mutable @Mut r@).
-- The injective associated type family 'TreeVal' enables zero-annotation type inference
-- across 'newMutTree', 'freezeTree', 'toDevice', 'fromDevice', 'withMut', 'create', and 'iterateMut'.
class (RunParam tree) => ShapeTree (tree :: Type) where
  type TreeVal (r :: Type) tree (e :: Type) = (res :: Type) | res -> r tree e
  toTreeInputs :: TreeVal r tree e -> [SomeTensor r e]
  toMutTreeOutputs :: TreeVal (Mut r) tree e -> [SomeMutTensor r e]
  allocShapeMutTree :: (MutableRepr r e) => IO (TreeVal (Mut r) tree e)
  allocShapeMutTreeWith :: (MutableRepr r e) => [[Int]] -> IO (TreeVal (Mut r) tree e, [[Int]])
  freezeShapeTree :: (MutableRepr r e) => TreeVal (Mut r) tree e -> IO (TreeVal r tree e)
  unsafeFreezeShapeTree :: (MutableRepr r e) => TreeVal (Mut r) tree e -> IO (TreeVal r tree e)
  thawShapeTree :: (MutableRepr r e) => TreeVal r tree e -> IO (TreeVal (Mut r) tree e)
  freeShapeMutTree :: (MutableRepr r e) => TreeVal (Mut r) tree e -> IO ()
  freeShapeImmTree :: (MutableRepr r e) => TreeVal r tree e -> IO ()
  zeroShapeTree :: (Fillable r e, Num e) => TreeVal r tree e
  mapShapeTreeIO ::
    (forall k (sh :: [k]). (TensorShape sh) => Tensor r1 sh e -> IO (Tensor r2 sh e)) ->
    TreeVal r1 tree e ->
    IO (TreeVal r2 tree e)

instance (TensorShape sh) => ShapeTree (Sh sh) where
  type TreeVal r (Sh sh) e = Tensor r sh e
  toTreeInputs t = [SomeTensor t]
  toMutTreeOutputs mt = [SomeMutTensor mt]
  allocShapeMutTree =
    case traverse specAsStatic (shapeSpecs @sh) of
      Just ds -> newMutWithDims ds
      Nothing ->
        error $
          "Data.Tensor.Compiler.Common.newMutTree: symbolic shape "
            ++ formatSpecs (shapeSpecs @sh)
            ++ " requires runtime dimensions (use newMutDyn, newMutTreeDyn, withMutDyn, or createDyn)"
  allocShapeMutTreeWith [] =
    error "Data.Tensor.Compiler.Common.allocShapeMutTreeWith: insufficient runtime shapes supplied for tree"
  allocShapeMutTreeWith (ds : rest) = do
    mt <- newMutWithDims ds
    return (mt, rest)
  freezeShapeTree = freeze
  unsafeFreezeShapeTree = unsafeFreeze
  thawShapeTree = thaw
  freeShapeMutTree = freeMut
  freeShapeImmTree = freeImm
  zeroShapeTree = repeatTensorAuto 0
  mapShapeTreeIO f = f

instance (ShapeTree a, ShapeTree b) => ShapeTree (a :& b) where
  type TreeVal r (a :& b) e = TreeVal r a e :& TreeVal r b e
  toTreeInputs (a :& b) = toTreeInputs a ++ toTreeInputs b
  toMutTreeOutputs (ma :& mb) = toMutTreeOutputs ma ++ toMutTreeOutputs mb
  allocShapeMutTree = (:&) <$> allocShapeMutTree <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    return (ma :& mb, shs2)
  freezeShapeTree (ma :& mb) = (:&) <$> freezeShapeTree ma <*> freezeShapeTree mb
  unsafeFreezeShapeTree (ma :& mb) = (:&) <$> unsafeFreezeShapeTree ma <*> unsafeFreezeShapeTree mb
  thawShapeTree (a :& b) = (:&) <$> thawShapeTree a <*> thawShapeTree b
  freeShapeMutTree (ma :& mb) = freeShapeMutTree ma >> freeShapeMutTree mb
  freeShapeImmTree (a :& b) = freeShapeImmTree a >> freeShapeImmTree b
  zeroShapeTree = zeroShapeTree :& zeroShapeTree
  mapShapeTreeIO f (a :& b) = (:&) <$> mapShapeTreeIO f a <*> mapShapeTreeIO f b

instance (ShapeTree a, ShapeTree b) => ShapeTree (a, b) where
  type TreeVal r (a, b) e = (TreeVal r a e, TreeVal r b e)
  toTreeInputs (a, b) = toTreeInputs a ++ toTreeInputs b
  toMutTreeOutputs (ma, mb) = toMutTreeOutputs ma ++ toMutTreeOutputs mb
  allocShapeMutTree = (,) <$> allocShapeMutTree <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    return ((ma, mb), shs2)
  freezeShapeTree (ma, mb) = (,) <$> freezeShapeTree ma <*> freezeShapeTree mb
  unsafeFreezeShapeTree (ma, mb) = (,) <$> unsafeFreezeShapeTree ma <*> unsafeFreezeShapeTree mb
  thawShapeTree (a, b) = (,) <$> thawShapeTree a <*> thawShapeTree b
  freeShapeMutTree (ma, mb) = freeShapeMutTree ma >> freeShapeMutTree mb
  freeShapeImmTree (a, b) = freeShapeImmTree a >> freeShapeImmTree b
  zeroShapeTree = (zeroShapeTree, zeroShapeTree)
  mapShapeTreeIO f (a, b) = (,) <$> mapShapeTreeIO f a <*> mapShapeTreeIO f b

instance (ShapeTree a, ShapeTree b, ShapeTree c) => ShapeTree (a, b, c) where
  type TreeVal r (a, b, c) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e)
  toTreeInputs (a, b, c) = toTreeInputs a ++ toTreeInputs b ++ toTreeInputs c
  toMutTreeOutputs (ma, mb, mc) = toMutTreeOutputs ma ++ toMutTreeOutputs mb ++ toMutTreeOutputs mc
  allocShapeMutTree = (,,) <$> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    (mc, shs3) <- allocShapeMutTreeWith shs2
    return ((ma, mb, mc), shs3)
  freezeShapeTree (ma, mb, mc) = (,,) <$> freezeShapeTree ma <*> freezeShapeTree mb <*> freezeShapeTree mc
  unsafeFreezeShapeTree (ma, mb, mc) = (,,) <$> unsafeFreezeShapeTree ma <*> unsafeFreezeShapeTree mb <*> unsafeFreezeShapeTree mc
  thawShapeTree (a, b, c) = (,,) <$> thawShapeTree a <*> thawShapeTree b <*> thawShapeTree c
  freeShapeMutTree (ma, mb, mc) = freeShapeMutTree ma >> freeShapeMutTree mb >> freeShapeMutTree mc
  freeShapeImmTree (a, b, c) = freeShapeImmTree a >> freeShapeImmTree b >> freeShapeImmTree c
  zeroShapeTree = (zeroShapeTree, zeroShapeTree, zeroShapeTree)
  mapShapeTreeIO f (a, b, c) = (,,) <$> mapShapeTreeIO f a <*> mapShapeTreeIO f b <*> mapShapeTreeIO f c

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d) => ShapeTree (a, b, c, d) where
  type TreeVal r (a, b, c, d) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e)
  toTreeInputs (a, b, c, d) =
    toTreeInputs a ++ toTreeInputs b ++ toTreeInputs c ++ toTreeInputs d
  toMutTreeOutputs (ma, mb, mc, md) =
    toMutTreeOutputs ma ++ toMutTreeOutputs mb ++ toMutTreeOutputs mc ++ toMutTreeOutputs md
  allocShapeMutTree =
    (,,,) <$> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    (mc, shs3) <- allocShapeMutTreeWith shs2
    (md, shs4) <- allocShapeMutTreeWith shs3
    return ((ma, mb, mc, md), shs4)
  freezeShapeTree (ma, mb, mc, md) =
    (,,,) <$> freezeShapeTree ma <*> freezeShapeTree mb <*> freezeShapeTree mc <*> freezeShapeTree md
  unsafeFreezeShapeTree (ma, mb, mc, md) =
    (,,,) <$> unsafeFreezeShapeTree ma <*> unsafeFreezeShapeTree mb <*> unsafeFreezeShapeTree mc <*> unsafeFreezeShapeTree md
  thawShapeTree (a, b, c, d) =
    (,,,) <$> thawShapeTree a <*> thawShapeTree b <*> thawShapeTree c <*> thawShapeTree d
  freeShapeMutTree (ma, mb, mc, md) =
    freeShapeMutTree ma >> freeShapeMutTree mb >> freeShapeMutTree mc >> freeShapeMutTree md
  freeShapeImmTree (a, b, c, d) =
    freeShapeImmTree a >> freeShapeImmTree b >> freeShapeImmTree c >> freeShapeImmTree d
  zeroShapeTree = (zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree)
  mapShapeTreeIO f (a, b, c, d) =
    (,,,) <$> mapShapeTreeIO f a <*> mapShapeTreeIO f b <*> mapShapeTreeIO f c <*> mapShapeTreeIO f d

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d, ShapeTree g) => ShapeTree (a, b, c, d, g) where
  type TreeVal r (a, b, c, d, g) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e, TreeVal r g e)
  toTreeInputs (a, b, c, d, g) =
    toTreeInputs a ++ toTreeInputs b ++ toTreeInputs c ++ toTreeInputs d ++ toTreeInputs g
  toMutTreeOutputs (ma, mb, mc, md, mg) =
    toMutTreeOutputs ma ++ toMutTreeOutputs mb ++ toMutTreeOutputs mc ++ toMutTreeOutputs md ++ toMutTreeOutputs mg
  allocShapeMutTree =
    (,,,,) <$> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    (mc, shs3) <- allocShapeMutTreeWith shs2
    (md, shs4) <- allocShapeMutTreeWith shs3
    (mg, shs5) <- allocShapeMutTreeWith shs4
    return ((ma, mb, mc, md, mg), shs5)
  freezeShapeTree (ma, mb, mc, md, mg) =
    (,,,,) <$> freezeShapeTree ma <*> freezeShapeTree mb <*> freezeShapeTree mc <*> freezeShapeTree md <*> freezeShapeTree mg
  unsafeFreezeShapeTree (ma, mb, mc, md, mg) =
    (,,,,)
      <$> unsafeFreezeShapeTree ma
      <*> unsafeFreezeShapeTree mb
      <*> unsafeFreezeShapeTree mc
      <*> unsafeFreezeShapeTree md
      <*> unsafeFreezeShapeTree mg
  thawShapeTree (a, b, c, d, g) =
    (,,,,) <$> thawShapeTree a <*> thawShapeTree b <*> thawShapeTree c <*> thawShapeTree d <*> thawShapeTree g
  freeShapeMutTree (ma, mb, mc, md, mg) =
    freeShapeMutTree ma >> freeShapeMutTree mb >> freeShapeMutTree mc >> freeShapeMutTree md >> freeShapeMutTree mg
  freeShapeImmTree (a, b, c, d, g) =
    freeShapeImmTree a >> freeShapeImmTree b >> freeShapeImmTree c >> freeShapeImmTree d >> freeShapeImmTree g
  zeroShapeTree = (zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree)
  mapShapeTreeIO f (a, b, c, d, g) =
    (,,,,) <$> mapShapeTreeIO f a <*> mapShapeTreeIO f b <*> mapShapeTreeIO f c <*> mapShapeTreeIO f d <*> mapShapeTreeIO f g

instance (ShapeTree a, ShapeTree b, ShapeTree c, ShapeTree d, ShapeTree g, ShapeTree h) => ShapeTree (a, b, c, d, g, h) where
  type TreeVal r (a, b, c, d, g, h) e = (TreeVal r a e, TreeVal r b e, TreeVal r c e, TreeVal r d e, TreeVal r g e, TreeVal r h e)
  toTreeInputs (a, b, c, d, g, h) =
    toTreeInputs a ++ toTreeInputs b ++ toTreeInputs c ++ toTreeInputs d ++ toTreeInputs g ++ toTreeInputs h
  toMutTreeOutputs (ma, mb, mc, md, mg, mh) =
    toMutTreeOutputs ma ++ toMutTreeOutputs mb ++ toMutTreeOutputs mc ++ toMutTreeOutputs md ++ toMutTreeOutputs mg ++ toMutTreeOutputs mh
  allocShapeMutTree =
    (,,,,,)
      <$> allocShapeMutTree
      <*> allocShapeMutTree
      <*> allocShapeMutTree
      <*> allocShapeMutTree
      <*> allocShapeMutTree
      <*> allocShapeMutTree
  allocShapeMutTreeWith shs0 = do
    (ma, shs1) <- allocShapeMutTreeWith shs0
    (mb, shs2) <- allocShapeMutTreeWith shs1
    (mc, shs3) <- allocShapeMutTreeWith shs2
    (md, shs4) <- allocShapeMutTreeWith shs3
    (mg, shs5) <- allocShapeMutTreeWith shs4
    (mh, shs6) <- allocShapeMutTreeWith shs5
    return ((ma, mb, mc, md, mg, mh), shs6)
  freezeShapeTree (ma, mb, mc, md, mg, mh) =
    (,,,,,)
      <$> freezeShapeTree ma
      <*> freezeShapeTree mb
      <*> freezeShapeTree mc
      <*> freezeShapeTree md
      <*> freezeShapeTree mg
      <*> freezeShapeTree mh
  unsafeFreezeShapeTree (ma, mb, mc, md, mg, mh) =
    (,,,,,)
      <$> unsafeFreezeShapeTree ma
      <*> unsafeFreezeShapeTree mb
      <*> unsafeFreezeShapeTree mc
      <*> unsafeFreezeShapeTree md
      <*> unsafeFreezeShapeTree mg
      <*> unsafeFreezeShapeTree mh
  thawShapeTree (a, b, c, d, g, h) =
    (,,,,,)
      <$> thawShapeTree a
      <*> thawShapeTree b
      <*> thawShapeTree c
      <*> thawShapeTree d
      <*> thawShapeTree g
      <*> thawShapeTree h
  freeShapeMutTree (ma, mb, mc, md, mg, mh) =
    freeShapeMutTree ma >> freeShapeMutTree mb >> freeShapeMutTree mc >> freeShapeMutTree md >> freeShapeMutTree mg >> freeShapeMutTree mh
  freeShapeImmTree (a, b, c, d, g, h) =
    freeShapeImmTree a >> freeShapeImmTree b >> freeShapeImmTree c >> freeShapeImmTree d >> freeShapeImmTree g >> freeShapeImmTree h
  zeroShapeTree = (zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree, zeroShapeTree)
  mapShapeTreeIO f (a, b, c, d, g, h) =
    (,,,,,)
      <$> mapShapeTreeIO f a
      <*> mapShapeTreeIO f b
      <*> mapShapeTreeIO f c
      <*> mapShapeTreeIO f d
      <*> mapShapeTreeIO f g
      <*> mapShapeTreeIO f h

-- | Allocate an uninitialized mutable tensor or tensor tree across any 'MutableRepr' (@S@ or @D@).
newMutTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  IO (TreeVal (Mut r) tree e)
newMutTree = allocShapeMutTree

-- | Allocate an uninitialized mutable tensor or tensor tree given runtime shapes for each leaf.
newMutTreeDyn ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  [[Int]] ->
  IO (TreeVal (Mut r) tree e)
newMutTreeDyn shs = do
  (mt, rest) <- allocShapeMutTreeWith @tree @r @e shs
  unless (null rest) $
    error $
      "Data.Tensor.Compiler.Common.newMutTreeDyn: too many runtime shapes supplied ("
        ++ show (length rest)
        ++ " unused)"
  return mt

-- | Copy a mutable tensor or tensor tree into an independent immutable tree (@S@ or @D@).
freezeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO (TreeVal r tree e)
freezeTree = freezeShapeTree

-- | Zero-copy conversion of a mutable tensor or tensor tree into an immutable tree (@S@ or @D@).
unsafeFreezeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO (TreeVal r tree e)
unsafeFreezeTree = unsafeFreezeShapeTree

-- | Copy an immutable tensor or tensor tree into a fresh mutable tree (@S@ or @D@).
thawTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal r tree e ->
  IO (TreeVal (Mut r) tree e)
thawTree = thawShapeTree

-- | Deterministically release all mutable buffers in a tree (no-op on host @S@, frees VRAM on @D@).
freeMutTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal (Mut r) tree e ->
  IO ()
freeMutTree = freeShapeMutTree

-- | Deterministically release all immutable buffers in a tree (no-op on host @S@, frees VRAM on @D@).
freeTree ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  TreeVal r tree e ->
  IO ()
freeTree = freeShapeImmTree

-- | Construct a zero-initialized tensor or tensor tree (@S@ or @E@).
zeroTree ::
  forall r tree e.
  (ShapeTree tree, Fillable r e, Num e) =>
  TreeVal r tree e
zeroTree = zeroShapeTree

-- | Exception-safe scoped allocation of a mutable tensor or tensor tree:
-- deterministically releases backing VRAM on exit or exception.
withMut ::
  forall r tree e a.
  (ShapeTree tree, MutableRepr r e) =>
  (TreeVal (Mut r) tree e -> IO a) ->
  IO a
withMut = bracket (newMutTree @r @tree @e) freeMutTree

-- | Exception-safe scoped allocation of a mutable tensor or tensor tree with explicit runtime leaf shapes.
withMutDyn ::
  forall r tree e a.
  (ShapeTree tree, MutableRepr r e) =>
  [[Int]] ->
  (TreeVal (Mut r) tree e -> IO a) ->
  IO a
withMutDyn shs = bracket (newMutTreeDyn @r @tree @e shs) freeMutTree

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

-- | Dynamic-shape variant of 'create' allocating each output leaf with the given runtime shape.
createDyn ::
  forall r tree e.
  (ShapeTree tree, MutableRepr r e) =>
  [[Int]] ->
  (TreeVal (Mut r) tree e -> IO ()) ->
  IO (TreeVal r tree e)
createDyn shs act = do
  m <- newMutTreeDyn @r @tree @e shs
  (act m >> unsafeFreezeTree m) `onException` freeMutTree m

-- | Zero-allocation double-buffered (ping-pong) iterative state runner over any 'MutableRepr'
-- (@S@ on CPU or @D@ on CUDA), supporting both static and symbolic/dynamic state shapes.
-- Pre-allocates two mutable state trees matching @st0@'s runtime dimensions and alternates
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
      let shs = map someTensorDeclaredDims (toTreeInputs st0)
       in withMutDyn @r @tree @e shs $ \bufA ->
            withMutDyn @r @tree @e shs $ \bufB -> do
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

-- | Representation-polymorphic constraint witnessing that every @Tensor r sh e@
-- is a leaf of 'TensorTree'. Allows any user-defined HKD record (of any field count
-- or nesting depth) to derive all 5 storage states (@E@, @S@, @Mut S@, @D@, @Mut D@)
-- with a single one-line instance:
--
-- @
-- instance (TensorTreeRepr r) => TensorTree (MyModel r e)
-- @
class (forall k (sh :: [k]) e. TensorTree (Tensor r sh e)) => TensorTreeRepr r

instance TensorTreeRepr E

instance TensorTreeRepr S

instance TensorTreeRepr (Mut S)

instance (TensorTree a, TensorTree b) => TensorTree (a :& b)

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

-- | Substitute @{{key}}@ placeholders in a multiline codegen template and split into lines.
renderTemplate :: [(String, String)] -> String -> [String]
renderTemplate subs = lines . go
  where
    go [] = []
    go ('{' : '{' : rest)
      | (key, '}' : '}' : after) <- span (/= '}') rest,
        Just val <- lookup key subs =
          val ++ go after
    go (c : cs) = c : go cs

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

resolveHostInputs ::
  (Storable e) =>
  String ->
  Graph ->
  [(String, Int)] ->
  [SomeTensor S e] ->
  IO (IntMap Int, [Int])
resolveHostInputs caller g explicitDims inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      caller
        ++ ": expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  let slotShapes =
        [ (slot, someTensorDeclaredDims (inputs !! slot))
        | slot <- IM.keys (gInputShapes g)
        ]
      (dimEnv, dimValues) = unifyGraphInputs caller g explicitDims slotShapes
  forM_ slotShapes $ \(slot, declDims) -> do
    let inp = inputs !! slot
        declSz = product declDims
        actualSz = someTensorActualSize inp
        actualElemBytes = someTensorElemBytes inp
        expectedElemBytes = dtypeBytes (gInputDTypes g IM.! slot)
    unless (actualElemBytes == expectedElemBytes) $
      error $
        caller
          ++ ": input slot "
          ++ show slot
          ++ " element byte-width mismatch (expected "
          ++ show expectedElemBytes
          ++ " bytes for "
          ++ show (gInputDTypes g IM.! slot)
          ++ ", got "
          ++ show actualElemBytes
          ++ " bytes)"
    unless (actualSz == declSz) $
      error $
        caller
          ++ ": input slot "
          ++ show slot
          ++ " backing vector size mismatch (declared shape "
          ++ show declDims
          ++ " ["
          ++ show declSz
          ++ " elems], got actual="
          ++ show actualSz
          ++ ")"
  return (dimEnv, dimValues)

validateHostInputs :: (Storable e) => String -> Graph -> [SomeTensor S e] -> IO ()
validateHostInputs caller g inputs = do
  _ <- resolveHostInputs caller g [] inputs
  return ()

withConstPtrs :: [ConstVec] -> ([Ptr ()] -> IO a) -> IO a
withConstPtrs [] cont = cont []
withConstPtrs (c : cs) cont = case c of
  ConstF16 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstBF16 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstF32 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstF64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstI64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))

withInputPtrs :: (Storable e) => [SomeTensor S e] -> ([Ptr ()] -> IO a) -> IO a
withInputPtrs [] cont = cont []
withInputPtrs (st : ts) cont = case st of
  SomeTensor t ->
    unsafeWithTensor t $ \p -> withInputPtrs ts (\ps -> cont (castPtr p : ps))
  SomeTypedTensor t ->
    unsafeWithTensor t $ \p -> withInputPtrs ts (\ps -> cont (castPtr p : ps))

withPtrArrayOrNull :: [Ptr ()] -> (Ptr (Ptr ()) -> IO a) -> IO a
withPtrArrayOrNull [] cont = cont nullPtr
withPtrArrayOrNull ps cont = withArray ps cont

withDimArrayOrNull :: [Int] -> (Ptr CSize -> IO a) -> IO a
withDimArrayOrNull [] cont = cont nullPtr
withDimArrayOrNull ds cont = withArray (map fromIntegral ds) cont
