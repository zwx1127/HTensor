{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE CPP #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

module Data.Tensor.Compiler.Common
  ( SomeTensorS (..),
    someTensorDeclaredSize,
    someTensorActualSize,
    Compilable (..),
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

import Control.Exception (SomeException, catch)
import Control.Monad (forM_, unless, when)
import Data.Bits (shiftR, xor, (.&.))
import Data.Char (isAlphaNum, ord, toLower)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.List (foldl')
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic
import qualified Data.Vector.Storable as VS
import Data.Word (Word64)
import Foreign.Marshal.Array (withArray)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr, ptrToWordPtr)
import Foreign.Storable (Storable)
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
dynSym lib sym = castPtrToFunPtr <$> getProcAddress lib sym

currentProcessIdStr :: IO String
currentProcessIdStr = show <$> getCurrentProcessId
#else
import System.Posix.DynamicLinker (DL, RTLDFlags (..), dlopen, dlsym)
import System.Posix.Process (getProcessID)

type DynLib = DL

sharedLibExt :: String
sharedLibExt = ".so"

dynOpen :: FilePath -> IO DynLib
dynOpen path = dlopen path [RTLD_NOW, RTLD_LOCAL]

dynSym :: DynLib -> String -> IO (FunPtr a)
dynSym = dlsym

currentProcessIdStr :: IO String
currentProcessIdStr = show <$> getProcessID
#endif

data SomeTensorS e where
  SomeTensorS :: (Shape sh) => !(Tensor S sh e) -> SomeTensorS e

someTensorDeclaredSize :: SomeTensorS e -> Int
someTensorDeclaredSize (SomeTensorS (_ :: Tensor S sh e)) = size (Proxy @sh)

someTensorActualSize :: (Storable e) => SomeTensorS e -> Int
someTensorActualSize (SomeTensorS t) = VS.length (toStorableVector t)

-- | Polymorphic HOAS compilation for 0..N symbolic tensor arguments.
class Compilable f where
  type CompiledInputs f :: [Type]
  type CompiledShape f :: Type
  type CompiledElem f :: Type
  toSymbolic :: Int -> f -> Tensor E (CompiledShape f) (CompiledElem f)

instance (TensorScalar e, Shape sh) => Compilable (Tensor E sh e) where
  type CompiledInputs (Tensor E sh e) = '[]
  type CompiledShape (Tensor E sh e) = sh
  type CompiledElem (Tensor E sh e) = e
  toSymbolic _ expr = expr

instance
  (Shape s, Compilable r, e ~ CompiledElem r) =>
  Compilable (Tensor E s e -> r)
  where
  type CompiledInputs (Tensor E s e -> r) = s ': CompiledInputs r
  type CompiledShape (Tensor E s e -> r) = CompiledShape r
  type CompiledElem (Tensor E s e -> r) = CompiledElem r
  toSymbolic k f = toSymbolic (k + 1) (f (input k))

-- | 128-bit dual FNV-1a hash (byte-granularity, zero external dependencies).
hash128 :: String -> (Word64, Word64)
hash128 = foldl' stepChar (0xcbf29ce484222325, 0x84222325cbf29ce4)
  where
    stepChar (!h1, !h2) c =
      let cp = fromIntegral (ord c) :: Word64
          b0 = cp .&. 0xff
          b1 = (cp `shiftR` 8) .&. 0xff
          step1 (!a, !b) byte =
            ( (a `xor` byte) * 0x100000001b3,
              (b `xor` (byte `xor` 0x9e)) * 0x100000001f7
            )
       in if cp < 256
            then step1 (h1, h2) b0
            else step1 (step1 (h1, h2) b0) b1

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

-- | Resolve the default 'CompileConfig' from environment variables:
-- @HTENSOR_MATH_MODE@ (@strict@ | @balanced@ | @fast@), @HTENSOR_FAST_MATH@,
-- @HTENSOR_CFLAGS@, and @HTENSOR_NVCC_FLAGS@.
envConfig :: IO CompileConfig
envConfig = do
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  mNvccFlags <- lookupEnv "HTENSOR_NVCC_FLAGS"
  envConfigWithExtraFlags (catFlagEnvs [mCFlags, mNvccFlags])
  where
    catFlagEnvs = concatMap (maybe [] words)

-- | Backend-specific 'CompileConfig' resolution checking @HTENSOR_MATH_MODE@,
-- @HTENSOR_FAST_MATH@, and a backend-specific compiler flag list.
envConfigWithExtraFlags :: [String] -> IO CompileConfig
envConfigWithExtraFlags extraFlags = do
  mMathMode <- lookupEnv "HTENSOR_MATH_MODE"
  mFastMath <- lookupEnv "HTENSOR_FAST_MATH"
  let mf = case fmap (map toLower) mMathMode of
        Just "strict" -> strictMath
        Just "balanced" -> balancedMath
        Just "fast" -> fastMath
        _
          | isTruthy mFastMath -> fastMath
          | hasFastMathFlag extraFlags -> fastMath
          | otherwise -> balancedMath
  return defaultConfig {mathFlags = mf}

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

validateHostInputs :: (Storable e) => String -> Graph -> [SomeTensorS e] -> IO ()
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

withInputPtrs :: (Storable e) => [SomeTensorS e] -> ([Ptr ()] -> IO a) -> IO a
withInputPtrs [] cont = cont []
withInputPtrs (SomeTensorS t : ts) cont =
  unsafeWithTensor t $ \p -> withInputPtrs ts (\ps -> cont (castPtr p : ps))

withPtrArrayOrNull :: [Ptr ()] -> (Ptr (Ptr ()) -> IO a) -> IO a
withPtrArrayOrNull [] cont = cont nullPtr
withPtrArrayOrNull ps cont = withArray ps cont
