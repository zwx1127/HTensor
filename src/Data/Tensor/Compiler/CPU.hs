{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE ForeignFunctionInterface #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

module Data.Tensor.Compiler.CPU
  ( CompiledPlan (..),
    SomeTensorS (..),
    Compilable (..),
    Runnable (..),
    RunFn,
    RunIntoFn,
    envConfig,
    emitC,
    emitCWith,
    emitCGraph,
    emitCGraphWith,
    compile,
    compileWith,
    run,
    runInto,
    compute,
    computeWith,
    clonePlan,
    compileRaw,
    compileRawWith,
    runN,
    runNInto,
    runNIntoPtr,
  )
where

import Control.Concurrent (myThreadId)
import Control.Concurrent.MVar
import Control.Exception (SomeException, catch, onException)
import Control.Monad (forM_, unless, when)
import Data.Bits (shiftR, xor, (.&.))
import Data.Char (isAlphaNum, ord, toLower)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.List (foldl')
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Maybe (fromMaybe)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word64)
import Foreign.Marshal.Array (withArray)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr, ptrToWordPtr)
import Foreign.Storable (Storable, sizeOf)
import Numeric (showHex)
import System.Directory
  ( XdgDirectory (..),
    createDirectoryIfMissing,
    doesFileExist,
    getXdgDirectory,
    removeFile,
    renameFile,
  )
import System.Environment (lookupEnv)
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO.Unsafe (unsafePerformIO)
import System.Posix.DynamicLinker (DL, RTLDFlags (..), dlopen, dlsym)
import System.Posix.Process (getProcessID)
import System.Process (readProcessWithExitCode)

type RawKernelFn = Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr () -> IO ()

foreign import ccall safe "dynamic"
  mkKernelFn :: FunPtr RawKernelFn -> RawKernelFn

data SomeTensorS e where
  SomeTensorS :: (Shape sh) => !(Tensor S sh e) -> SomeTensorS e

someTensorDeclaredSize :: SomeTensorS e -> Int
someTensorDeclaredSize (SomeTensorS (_ :: Tensor S sh e)) = size (Proxy @sh)

someTensorActualSize :: (Storable e) => SomeTensorS e -> Int
someTensorActualSize (SomeTensorS t) = VS.length (toStorableVector t)

data CompiledPlan (ins :: [Type]) sh e = CompiledPlan
  { cpGraph :: !Graph,
    cpMemoryPlan :: !MemoryPlan,
    cpOptStats :: !OptStats,
    cpSourceC :: !String,
    cpKernel :: !RawKernelFn,
    cpScratch :: !(MVar [VSM.IOVector e]),
    cpConsts :: ![ConstVec],
    cpOutputSize :: !Int
  }

data CachedLib = CachedLib
  { _clDL :: !DL,
    clFn :: !RawKernelFn
  }

data JitConfig = JitConfig
  { jcCC :: !String,
    jcCompile :: !CompileConfig,
    jcCFlags :: ![String],
    jcLDFlags :: ![String],
    jcCacheDir :: !FilePath,
    jcArchFingerprint :: !String
  }

{-# NOINLINE jitCache #-}
jitCache :: MVar (Map (Word64, Word64) CachedLib)
jitCache = unsafePerformIO (newMVar Map.empty)

{-# NOINLINE archFingerprintCache #-}
archFingerprintCache :: MVar (Map (String, Bool) String)
archFingerprintCache = unsafePerformIO (newMVar Map.empty)

isFullFastMath :: MathFlags -> Bool
isFullFastMath mf =
  ignoreNaNs mf
    && ignoreInfs mf
    && ignoreSignedZeros mf
    && allowReassoc mf
    && allowFMA mf
    && allowApproxMath mf

mathFlagsToCFlags :: MathFlags -> [String]
mathFlagsToCFlags mf
  | isFullFastMath mf = ["-ffast-math"]
  | otherwise =
      [ if allowFMA mf then "-ffp-contract=fast" else "-ffp-contract=off",
        "-fno-math-errno",
        "-fno-trapping-math"
      ]
        ++ ["-fno-signed-zeros" | ignoreSignedZeros mf]
        ++ ["-ffinite-math-only" | ignoreNaNs mf && ignoreInfs mf]
        ++ ["-fassociative-math" | allowReassoc mf && ignoreSignedZeros mf]
        ++ ["-freciprocal-math" | allowApproxMath mf]

defaultCFlags :: MathFlags -> [String]
defaultCFlags mf =
  ["-O3", "-march=native"]
    ++ mathFlagsToCFlags mf
    ++ ["-fopenmp", "-shared", "-fPIC"]

hasFastMathFlag :: [String] -> Bool
hasFastMathFlag =
  any (`elem` ["-ffast-math", "-Ofast", "-funsafe-math-optimizations", "-ffinite-math-only"])

defaultLDFlags :: [String]
defaultLDFlags = ["-lopenblas", "-lm"]

isTruthy :: Maybe String -> Bool
isTruthy (Just s) = map toLower s `elem` ["1", "true", "yes", "on"]
isTruthy Nothing = False

-- | Resolve the default 'CompileConfig' from environment variables:
-- @HTENSOR_MATH_MODE@ (@strict@ | @balanced@ | @fast@), @HTENSOR_FAST_MATH@, and @HTENSOR_CFLAGS@.
envConfig :: IO CompileConfig
envConfig = do
  mMathMode <- lookupEnv "HTENSOR_MATH_MODE"
  mFastMath <- lookupEnv "HTENSOR_FAST_MATH"
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  let mf = case fmap (map toLower) mMathMode of
        Just "strict" -> strictMath
        Just "balanced" -> balancedMath
        Just "fast" -> fastMath
        _
          | isTruthy mFastMath -> fastMath
          | Just s <- mCFlags, not (null s), hasFastMathFlag (words s) -> fastMath
          | otherwise -> balancedMath
  return defaultConfig {mathFlags = mf}

getArchFingerprint :: String -> Bool -> IO String
getArchFingerprint cc isNative =
  modifyMVar archFingerprintCache $ \cache ->
    case Map.lookup (cc, isNative) cache of
      Just fp -> return (cache, fp)
      Nothing -> do
        ver <- probeCmd cc ["--version"]
        tgt <- if isNative then probeCmd cc ["-march=native", "-Q", "--help=target"] else return ""
        let fp = unlines [take 200 ver, tgt]
        return (Map.insert (cc, isNative) fp cache, fp)
  where
    probeCmd cmd args =
      ( do
          (ec, out, _) <- readProcessWithExitCode cmd args ""
          return $ case ec of
            ExitSuccess -> out
            ExitFailure _ -> ""
      )
        `catch` (\(_ :: SomeException) -> return "")

loadJitConfig :: Maybe CompileConfig -> IO JitConfig
loadJitConfig mCfgOverride = do
  mHcc <- lookupEnv "HTENSOR_CC"
  mCc <- lookupEnv "CC"
  let cc = fromMaybe "gcc" (nonEmpty mHcc `orElse` nonEmpty mCc)
  compileCfg <- maybe envConfig return mCfgOverride
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  let cflags = case nonEmpty mCFlags of
        Just s -> words s
        Nothing -> defaultCFlags (mathFlags compileCfg)
  mLDFlags <- lookupEnv "HTENSOR_LDFLAGS"
  let ldflags = case nonEmpty mLDFlags of
        Just s -> words s
        Nothing -> defaultLDFlags
  mCacheDir <- lookupEnv "HTENSOR_CACHE_DIR"
  cacheDir <- case nonEmpty mCacheDir of
    Just d -> return d
    Nothing -> getXdgDirectory XdgCache "htensor-jit"
  fp <- getArchFingerprint cc ("-march=native" `elem` cflags)
  return
    JitConfig
      { jcCC = cc,
        jcCompile = compileCfg,
        jcCFlags = cflags,
        jcLDFlags = ldflags,
        jcCacheDir = cacheDir,
        jcArchFingerprint = fp
      }
  where
    nonEmpty (Just s) | not (null s) = Just s
    nonEmpty _ = Nothing
    orElse (Just x) _ = Just x
    orElse Nothing y = y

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

compileAndLoadC :: JitConfig -> String -> IO RawKernelFn
compileAndLoadC cfg src = do
  let cacheKey =
        unlines
          ( [jcCC cfg, show (jcCompile cfg), jcArchFingerprint cfg]
              ++ jcCFlags cfg
              ++ ["--"]
              ++ jcLDFlags cfg
          )
          ++ "\n"
          ++ src
      h@(h1, h2) = hash128 cacheKey
  -- Fast path: check in-memory cache without blocking concurrent compilations
  cached <- Map.lookup h <$> readMVar jitCache
  case cached of
    Just lib -> return (clFn lib)
    Nothing -> do
      let cacheDir = jcCacheDir cfg
      createDirectoryIfMissing True cacheDir
      let tag = padHex16 h1 ++ padHex16 h2
          soPath = cacheDir </> ("htensor_" ++ tag ++ ".so")
      exists <- doesFileExist soPath
      unless exists $ do
        pid <- getProcessID
        tid <- myThreadId
        let uniq = show pid ++ "_" ++ sanitizeTag (show tid)
            tmpC = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ ".c")
            tmpSo = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ ".so.tmp")
            args = jcCFlags cfg ++ [tmpC, "-o", tmpSo] ++ jcLDFlags cfg
        writeFile tmpC src
        let cleanup = removeIfExists tmpC >> removeIfExists tmpSo
        (ec, _out, err) <- readProcessWithExitCode (jcCC cfg) args "" `onException` cleanup
        case ec of
          ExitSuccess -> do
            renameFile tmpSo soPath `onException` cleanup
            removeIfExists tmpC
          ExitFailure code -> do
            cleanup
            error $
              "CPU JIT compilation failed ("
                ++ jcCC cfg
                ++ " exit "
                ++ show code
                ++ "):\n"
                ++ err
                ++ "\n--- Generated C ---\n"
                ++ src
      modifyMVar jitCache $ \cache ->
        case Map.lookup h cache of
          Just lib -> return (cache, clFn lib)
          Nothing -> do
            dl <- dlopen soPath [RTLD_NOW, RTLD_LOCAL]
            fp <- dlsym dl "htensor_kernel"
            let fn = mkKernelFn fp
                lib = CachedLib dl fn
            return (Map.insert h lib cache, fn)

-- C99 + OpenMP/SIMD + OpenBLAS code generation
emitC :: (TensorScalar e, Shape sh) => Tensor E sh e -> String
emitC = emitCWith defaultConfig

emitCWith :: (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
emitCWith cfg arr =
  let (optG, plan, _stats) = optimizeGraphWith cfg (lowerTensor arr)
   in emitCGraphWith cfg optG plan

emitCGraph :: Graph -> MemoryPlan -> String
emitCGraph = emitCGraphWith defaultConfig

hasNonEmptySumAll :: [IRNode] -> Bool
hasNonEmptySumAll = any (\n -> case nodeOp n of OpSumAll _ len -> len > 0; _ -> False)

detSumHelperC :: DType -> [String]
detSumHelperC dt =
  let ty = cTypeName dt
      sfx = case dt of
        F32 -> "f32"
        F64 -> "f64"
        I64 -> error "detSumHelperC: only for floating-point dtypes"
      zero = cZeroLit dt
   in [ "static inline " ++ ty ++ " htensor_sum_block_" ++ sfx ++ "(const " ++ ty ++ "* restrict src, size_t len) {",
        "  " ++ ty ++ " a0 = " ++ zero ++ ", a1 = " ++ zero ++ ", a2 = " ++ zero ++ ", a3 = " ++ zero ++ ";",
        "  " ++ ty ++ " a4 = " ++ zero ++ ", a5 = " ++ zero ++ ", a6 = " ++ zero ++ ", a7 = " ++ zero ++ ";",
        "  size_t i = 0;",
        "  for (; i + 8ULL <= len; i += 8ULL) {",
        "    a0 += src[i + 0ULL]; a1 += src[i + 1ULL]; a2 += src[i + 2ULL]; a3 += src[i + 3ULL];",
        "    a4 += src[i + 4ULL]; a5 += src[i + 5ULL]; a6 += src[i + 6ULL]; a7 += src[i + 7ULL];",
        "  }",
        "  if (i + 0ULL < len) a0 += src[i + 0ULL];",
        "  if (i + 1ULL < len) a1 += src[i + 1ULL];",
        "  if (i + 2ULL < len) a2 += src[i + 2ULL];",
        "  if (i + 3ULL < len) a3 += src[i + 3ULL];",
        "  if (i + 4ULL < len) a4 += src[i + 4ULL];",
        "  if (i + 5ULL < len) a5 += src[i + 5ULL];",
        "  if (i + 6ULL < len) a6 += src[i + 6ULL];",
        "  return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));",
        "}",
        "static " ++ ty ++ " htensor_sum_det_" ++ sfx ++ "(const " ++ ty ++ "* restrict src, size_t len) {",
        "  if (len == 0ULL) return " ++ zero ++ ";",
        "  const size_t BLK = 1024ULL;",
        "  if (len <= BLK) return htensor_sum_block_" ++ sfx ++ "(src, len);",
        "  size_t nblocks = (len + BLK - 1ULL) / BLK;",
        "  " ++ ty ++ " stack_buf[256];",
        "  " ++ ty ++ "* partials = (nblocks <= 256ULL) ? stack_buf : (" ++ ty ++ "*)malloc(nblocks * sizeof(" ++ ty ++ "));",
        "  if (!partials) {",
        "    " ++ ty ++ " acc = " ++ zero ++ ";",
        "    for (size_t b = 0; b < nblocks; ++b) {",
        "      size_t off = b * BLK;",
        "      size_t blen = (len - off < BLK) ? (len - off) : BLK;",
        "      acc += htensor_sum_block_" ++ sfx ++ "(src + off, blen);",
        "    }",
        "    return acc;",
        "  }",
        "  #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)",
        "  for (size_t b = 0; b < nblocks; ++b) {",
        "    size_t off = b * BLK;",
        "    size_t blen = (len - off < BLK) ? (len - off) : BLK;",
        "    partials[b] = htensor_sum_block_" ++ sfx ++ "(src + off, blen);",
        "  }",
        "  size_t count = nblocks;",
        "  while (count > 1ULL) {",
        "    size_t pairs = count / 2ULL;",
        "    for (size_t p = 0; p < pairs; ++p) {",
        "      partials[p] = partials[2ULL * p] + partials[2ULL * p + 1ULL];",
        "    }",
        "    if (count & 1ULL) {",
        "      partials[pairs] = partials[count - 1ULL];",
        "      count = pairs + 1ULL;",
        "    } else {",
        "      count = pairs;",
        "    }",
        "  }",
        "  " ++ ty ++ " total = partials[0];",
        "  if (partials != stack_buf) free(partials);",
        "  return total;",
        "}",
        ""
      ]

emitCGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String
emitCGraphWith cfg g mp =
  let mf = mathFlags cfg
      dt = gDType g
      ty = cTypeName dt
      locOf nid = mpNodeLoc mp IM.! nid
      ptrExpr loc = case loc of
        LocInput k -> "inputs[" ++ show k ++ "]"
        LocConst k -> "consts[" ++ show k ++ "]"
        LocScratch s -> "scratch[" ++ show s ++ "]"
        LocOutput -> "output"
      nodePtr nid = ptrExpr (locOf nid)
      outNode = findOutputNode g
      bodyStmts = concatMap (emitNodeC mf dt ty nodePtr) (gNodes g)
      copyOutStmt =
        if mpOutputNeedsCopy mp && nodeSize outNode > 0
          then
            [ "  memcpy(output, "
                ++ nodePtr (gOutput g)
                ++ ", (size_t)"
                ++ show (nodeSize outNode)
                ++ "ULL * sizeof("
                ++ ty
                ++ "));"
            ]
          else []
      needsDetSum = dt /= I64 && allowReassoc mf && hasNonEmptySumAll (gNodes g)
      typeHelpers =
        cMathHelpers "" mf dt (graphScalarFeatures g)
          ++ (if needsDetSum then detSumHelperC dt else [])
   in unlines $
        [ "#include <cblas.h>",
          "#include <math.h>",
          "#include <stddef.h>",
          "#include <stdint.h>",
          "#include <stdlib.h>",
          "#include <string.h>",
          "#include <omp.h>",
          ""
        ]
          ++ typeHelpers
          ++ [ "void htensor_kernel(const void* const* raw_inputs,",
               "                    const void* const* raw_consts,",
               "                    void* const* raw_scratch,",
               "                    void* raw_output) {",
               "  const " ++ ty ++ "* const* inputs = (const " ++ ty ++ "* const*)raw_inputs;",
               "  const " ++ ty ++ "* const* consts = (const " ++ ty ++ "* const*)raw_consts;",
               "  " ++ ty ++ "* const* scratch = (" ++ ty ++ "* const*)raw_scratch;",
               "  " ++ ty ++ "* output = (" ++ ty ++ "*)raw_output;",
               "  (void)inputs; (void)consts; (void)scratch; (void)output;"
             ]
          ++ bodyStmts
          ++ copyOutStmt
          ++ ["}"]

emitBlockBodyC :: MathFlags -> DType -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockBodyC mf dt ty indent argExpr dstElem (ScalarBlock bs res) =
  [ indent ++ "const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ dstElem ++ " = " ++ emitScalarCExpr mf dt argExpr res ++ ";"]

has2DBroadcast :: [(NodeId, AccessMode)] -> Bool
has2DBroadcast = any (\(_, m) -> case m of AccessBroadcastRow _ -> True; AccessBroadcastCol _ -> True; _ -> False)

emitNodeC :: MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitNodeC mf dt ty nodePtr n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpReshape _ -> []
        OpElementwise _ _ | sz == 0 -> []
        OpElementwise xs blk ->
          let ompThresh = if blockHasTranscendental blk then 16384 else 65536
              argDecls =
                [ "    const " ++ ty ++ "* restrict a" ++ show i ++ " = " ++ nodePtr dep ++ ";"
                | (i, (dep, _)) <- zip [0 :: Int ..] xs
                ]
              scalarHoists =
                [ "    const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[0];"
                | (i, (_, AccessScalar)) <- zip [0 :: Int ..] xs
                ]
           in case nodeDims n of
                [m, n']
                  | has2DBroadcast xs ->
                      let ompOuter =
                            if sz >= ompThresh
                              then "    #pragma omp parallel for schedule(static)"
                              else ""
                          colHoists =
                            concat
                              [ case mode of
                                  AccessBroadcastRow _ ->
                                    ["      const " ++ ty ++ " b" ++ show i ++ " = a" ++ show i ++ "[j];"]
                                  AccessLinear ->
                                    ["      const " ++ ty ++ "* restrict c" ++ show i ++ " = a" ++ show i ++ " + j * (size_t)" ++ show m ++ "ULL;"]
                                  _ -> []
                              | (i, (_, mode)) <- zip [0 :: Int ..] xs
                              ]
                          argExpr2D i = case snd (xs !! i) of
                            AccessLinear -> "c" ++ show i ++ "[i]"
                            AccessScalar -> "s" ++ show i
                            AccessBroadcastRow _ -> "b" ++ show i
                            AccessBroadcastCol _ -> "a" ++ show i ++ "[i]"
                          innerBody = emitBlockBodyC mf dt ty "        " argExpr2D "dst_col[i]" blk
                       in ["  { /* %" ++ nidStr ++ " elementwise (2D fused broadcast) */"]
                            ++ argDecls
                            ++ ["    " ++ ty ++ "* restrict dst = " ++ dst ++ ";"]
                            ++ scalarHoists
                            ++ [ ompOuter,
                                 "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                                 "      " ++ ty ++ "* restrict dst_col = dst + j * (size_t)" ++ show m ++ "ULL;"
                               ]
                            ++ colHoists
                            ++ [ "      #pragma omp simd",
                                 "      for (size_t i = 0; i < (size_t)" ++ show m ++ "ULL; ++i) {"
                               ]
                            ++ innerBody
                            ++ [ "      }",
                                 "    }",
                                 "  }"
                               ]
                _ ->
                  let pragma =
                        if sz >= ompThresh
                          then "    #pragma omp parallel for simd schedule(static)"
                          else "    #pragma omp simd"
                      argExpr1D i = case snd (xs !! i) of
                        AccessLinear -> "a" ++ show i ++ "[i]"
                        AccessScalar -> "s" ++ show i
                        AccessBroadcastRow m -> "a" ++ show i ++ "[i / (size_t)" ++ show m ++ "ULL]"
                        AccessBroadcastCol m -> "a" ++ show i ++ "[i % (size_t)" ++ show m ++ "ULL]"
                      loopBody = emitBlockBodyC mf dt ty "      " argExpr1D "dst[i]" blk
                   in ["  { /* %" ++ nidStr ++ " elementwise */"]
                        ++ argDecls
                        ++ ["    " ++ ty ++ "* restrict dst = " ++ dst ++ ";"]
                        ++ scalarHoists
                        ++ [ pragma,
                             "    for (size_t i = 0; i < (size_t)" ++ show sz ++ "ULL; ++i) {"
                           ]
                        ++ loopBody
                        ++ [ "    }",
                             "  }"
                           ]
        OpMatMul _ _ _ _ m p n'
          | m == 0 || n' == 0 -> []
          | p == 0 ->
              [ "  { /* %" ++ nidStr ++ " zero-k gemm */",
                "    memset(" ++ dst ++ ", 0, (size_t)" ++ show (m * n') ++ "ULL * sizeof(" ++ ty ++ "));",
                "  }"
              ]
        OpMatMul a ta b tb m p n' ->
          let aPtr = nodePtr a
              bPtr = nodePtr b
              flops = (fromIntegral m :: Integer) * fromIntegral p * fromIntegral n'
              useBlas = dt /= I64 && flops >= 2048
              blasFn = case dt of
                F32 -> "cblas_sgemm"
                F64 -> "cblas_dgemm"
                I64 -> error "unreachable: BLAS not used for I64"
              cTa = if ta then "CblasTrans" else "CblasNoTrans"
              cTb = if tb then "CblasTrans" else "CblasNoTrans"
              lda = if ta then p else m
              ldb = if tb then n' else p
              ldc = m
              aElem = if ta then "A[k + (size_t)" ++ show p ++ "ULL * i]" else "A[i + (size_t)" ++ show m ++ "ULL * k]"
              bElem = if tb then "B[j + (size_t)" ++ show n' ++ "ULL * k]" else "B[k + (size_t)" ++ show p ++ "ULL * j]"
              ompGemm =
                if flops >= 65536
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
              gemmReducePragma =
                if dt == I64 || allowReassoc mf
                  then ["        #pragma omp simd reduction(+:acc)"]
                  else []
           in if useBlas
                then
                  [ "  { /* %" ++ nidStr ++ " gemm */",
                    "    "
                      ++ blasFn
                      ++ "(CblasColMajor, "
                      ++ cTa
                      ++ ", "
                      ++ cTb
                      ++ ", "
                      ++ show m
                      ++ ", "
                      ++ show n'
                      ++ ", "
                      ++ show p
                      ++ ", "
                      ++ cOneLit dt
                      ++ ", "
                      ++ aPtr
                      ++ ", "
                      ++ show lda
                      ++ ", "
                      ++ bPtr
                      ++ ", "
                      ++ show ldb
                      ++ ", "
                      ++ cZeroLit dt
                      ++ ", "
                      ++ dst
                      ++ ", "
                      ++ show ldc
                      ++ ");",
                    "  }"
                  ]
                else
                  [ "  { /* %" ++ nidStr ++ " inline gemm */",
                    "    const " ++ ty ++ "* restrict A = " ++ aPtr ++ ";",
                    "    const " ++ ty ++ "* restrict B = " ++ bPtr ++ ";",
                    "    " ++ ty ++ "* restrict C = " ++ dst ++ ";",
                    ompGemm,
                    "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                    "      for (size_t i = 0; i < (size_t)" ++ show m ++ "ULL; ++i) {",
                    "        " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";"
                  ]
                    ++ gemmReducePragma
                    ++ [ "        for (size_t k = 0; k < (size_t)" ++ show p ++ "ULL; ++k) {",
                         "          acc += " ++ aElem ++ " * " ++ bElem ++ ";",
                         "        }",
                         "        C[i + (size_t)" ++ show m ++ "ULL * j] = acc;",
                         "      }",
                         "    }",
                         "  }"
                       ]
        OpBroadcastRow _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastRow x m n' ->
          let ompB =
                if m * n' >= 65536
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " broadcast_row */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                ompB,
                "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                "      const " ++ ty ++ " val = src[j];",
                "      " ++ ty ++ "* restrict col = dst + j * (size_t)" ++ show m ++ "ULL;",
                "      #pragma omp simd",
                "      for (size_t i = 0; i < (size_t)" ++ show m ++ "ULL; ++i) {",
                "        col[i] = val;",
                "      }",
                "    }",
                "  }"
              ]
        OpBroadcastCol _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastCol x m n' ->
          let ompB =
                if m * n' >= 65536
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " broadcast_col */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                ompB,
                "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                "      memcpy(dst + j * (size_t)" ++ show m ++ "ULL, src, (size_t)" ++ show m ++ "ULL * sizeof(" ++ ty ++ "));",
                "    }",
                "  }"
              ]
        OpBroadcastScalar _ len | len == 0 -> []
        OpBroadcastScalar x len ->
          let pragma =
                if len >= 65536
                  then "    #pragma omp parallel for simd schedule(static)"
                  else "    #pragma omp simd"
           in [ "  { /* %" ++ nidStr ++ " broadcast_scalar */",
                "    const " ++ ty ++ " val = (" ++ nodePtr x ++ ")[0];",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                pragma,
                "    for (size_t i = 0; i < (size_t)" ++ show len ++ "ULL; ++i) {",
                "      dst[i] = val;",
                "    }",
                "  }"
              ]
        OpTranspose _ m n' | m == 0 || n' == 0 -> []
        OpTranspose x m n' ->
          let srcPtr = nodePtr x
              ompLine =
                if m * n' >= 65536
                  then "    #pragma omp parallel for collapse(2) schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " transpose */",
                "    const " ++ ty ++ "* restrict src = " ++ srcPtr ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                "    const size_t BLK = 32;",
                ompLine,
                "    for (size_t jb = 0; jb < (size_t)" ++ show n' ++ "ULL; jb += BLK) {",
                "      for (size_t ib = 0; ib < (size_t)" ++ show m ++ "ULL; ib += BLK) {",
                "        size_t jend = jb + BLK < (size_t)" ++ show n' ++ "ULL ? jb + BLK : (size_t)" ++ show n' ++ "ULL;",
                "        size_t iend = ib + BLK < (size_t)" ++ show m ++ "ULL ? ib + BLK : (size_t)" ++ show m ++ "ULL;",
                "        for (size_t j = jb; j < jend; ++j) {",
                "          for (size_t i = ib; i < iend; ++i) {",
                "            dst[j + (size_t)" ++ show n' ++ "ULL * i] = src[i + (size_t)" ++ show m ++ "ULL * j];",
                "          }",
                "        }",
                "      }",
                "    }",
                "  }"
              ]
        OpRow _ _ _ n' | n' == 0 -> []
        OpRow x rowIdx m n' ->
          [ "  { /* %" ++ nidStr ++ " row */",
            "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
            "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
            "    #pragma omp simd",
            "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
            "      dst[j] = src[(size_t)" ++ show rowIdx ++ "ULL + (size_t)" ++ show m ++ "ULL * j];",
            "    }",
            "  }"
          ]
        OpCol _ _ m _ | m == 0 -> []
        OpCol x colIdx m _n' ->
          [ "  { /* %" ++ nidStr ++ " col */",
            "    memcpy("
              ++ dst
              ++ ", "
              ++ nodePtr x
              ++ " + (size_t)"
              ++ show (m * colIdx)
              ++ "ULL, (size_t)"
              ++ show m
              ++ "ULL * sizeof("
              ++ ty
              ++ "));",
            "  }"
          ]
        OpDiag _ n' | n' == 0 -> []
        OpDiag x n' ->
          [ "  { /* %" ++ nidStr ++ " diag */",
            "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
            "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
            "    #pragma omp simd",
            "    for (size_t i = 0; i < (size_t)" ++ show n' ++ "ULL; ++i) {",
            "      dst[i] = src[i + (size_t)" ++ show n' ++ "ULL * i];",
            "    }",
            "  }"
          ]
        OpSumAll _ 0 ->
          [ "  { /* %" ++ nidStr ++ " sum_all (empty) */",
            "    (" ++ dst ++ ")[0] = " ++ cZeroLit dt ++ ";",
            "  }"
          ]
        OpSumAll x len ->
          case dt of
            I64 ->
              let pragma =
                    if len >= 65536
                      then "    #pragma omp parallel for reduction(+:acc) schedule(static)"
                      else "    #pragma omp simd reduction(+:acc)"
               in [ "  { /* %" ++ nidStr ++ " sum_all (i64) */",
                    "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                    "    " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                    pragma,
                    "    for (size_t i = 0; i < (size_t)" ++ show len ++ "ULL; ++i) {",
                    "      acc += src[i];",
                    "    }",
                    "    (" ++ dst ++ ")[0] = acc;",
                    "  }"
                  ]
            F32
              | allowReassoc mf ->
                  [ "  { /* %" ++ nidStr ++ " sum_all (deterministic pairwise) */",
                    "    (" ++ dst ++ ")[0] = htensor_sum_det_f32(" ++ nodePtr x ++ ", (size_t)" ++ show len ++ "ULL);",
                    "  }"
                  ]
            F64
              | allowReassoc mf ->
                  [ "  { /* %" ++ nidStr ++ " sum_all (deterministic pairwise) */",
                    "    (" ++ dst ++ ")[0] = htensor_sum_det_f64(" ++ nodePtr x ++ ", (size_t)" ++ show len ++ "ULL);",
                    "  }"
                  ]
            _ ->
              [ "  { /* %" ++ nidStr ++ " sum_all (strict sequential) */",
                    "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                    "    " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                    "    for (size_t i = 0; i < (size_t)" ++ show len ++ "ULL; ++i) {",
                    "      acc += src[i];",
                    "    }",
                    "    (" ++ dst ++ ")[0] = acc;",
                    "  }"
                  ]

-- Compilation API
compileRaw :: forall ins sh e. (TensorScalar e, Shape sh) => Tensor E sh e -> IO (CompiledPlan ins sh e)
compileRaw arr = do
  cfg <- loadJitConfig Nothing
  compileRawWithConfig cfg arr

compileRawWith :: forall ins sh e. (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> IO (CompiledPlan ins sh e)
compileRawWith compileCfg arr = do
  cfg <- loadJitConfig (Just compileCfg)
  compileRawWithConfig cfg arr

compileRawWithConfig :: forall ins sh e. (TensorScalar e, Shape sh) => JitConfig -> Tensor E sh e -> IO (CompiledPlan ins sh e)
compileRawWithConfig cfg arr = do
  let rawG = lowerTensor arr
      (optG, plan, stats) = optimizeGraphWith (jcCompile cfg) rawG
      srcC = emitCGraphWith (jcCompile cfg) optG plan
      outSz = nodeSize (findOutputNode optG)
  fn <- compileAndLoadC cfg srcC
  scratches <- mapM VSM.new (mpSlotSizes plan)
  scratchLock <- newMVar scratches
  return
    CompiledPlan
      { cpGraph = optG,
        cpMemoryPlan = plan,
        cpOptStats = stats,
        cpSourceC = srcC,
        cpKernel = fn,
        cpScratch = scratchLock,
        cpConsts = gConsts optG,
        cpOutputSize = outSz
      }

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

compile ::
  (Compilable f, TensorScalar (CompiledElem f), Shape (CompiledShape f)) =>
  f ->
  IO (CompiledPlan (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compile f = compileRaw (toSymbolic 0 f)

compileWith ::
  (Compilable f, TensorScalar (CompiledElem f), Shape (CompiledShape f)) =>
  CompileConfig ->
  f ->
  IO (CompiledPlan (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileWith cfg f = compileRawWith cfg (toSymbolic 0 f)

clonePlan :: (Storable e) => CompiledPlan ins sh e -> IO (CompiledPlan ins sh e)
clonePlan plan = do
  scratches <- mapM VSM.new (mpSlotSizes (cpMemoryPlan plan))
  scratchLock <- newMVar scratches
  return plan {cpScratch = scratchLock}

-- Execution API
withConstPtrs :: [ConstVec] -> ([Ptr ()] -> IO a) -> IO a
withConstPtrs [] cont = cont []
withConstPtrs (c : cs) cont = case c of
  ConstF32 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstF64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))
  ConstI64 v -> VS.unsafeWith v $ \p -> withConstPtrs cs (\ps -> cont (castPtr p : ps))

withScratchPtrs :: (Storable e) => [VSM.IOVector e] -> ([Ptr ()] -> IO a) -> IO a
withScratchPtrs [] cont = cont []
withScratchPtrs (v : vs) cont =
  VSM.unsafeWith v $ \p -> withScratchPtrs vs (\ps -> cont (castPtr p : ps))

withInputPtrs :: (Storable e) => [SomeTensorS e] -> ([Ptr ()] -> IO a) -> IO a
withInputPtrs [] cont = cont []
withInputPtrs (SomeTensorS t : ts) cont =
  unsafeWithTensor t $ \p -> withInputPtrs ts (\ps -> cont (castPtr p : ps))

withPtrArrayOrNull :: [Ptr ()] -> (Ptr (Ptr ()) -> IO a) -> IO a
withPtrArrayOrNull [] cont = cont nullPtr
withPtrArrayOrNull ps cont = withArray ps cont

rangesOverlap :: Ptr () -> Int -> Ptr () -> Int -> Bool
rangesOverlap p1 len1 p2 len2
  | len1 <= 0 || len2 <= 0 = False
  | otherwise =
      let a1 = ptrToWordPtr p1
          b1 = a1 + fromIntegral len1
          a2 = ptrToWordPtr p2
          b2 = a2 + fromIntegral len2
       in a1 < b2 && a2 < b1

validateInputs :: (Storable e) => Graph -> [SomeTensorS e] -> IO ()
validateInputs g inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      "Data.Tensor.Compiler.CPU.runNIntoPtr: expected at least "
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
            "Data.Tensor.Compiler.CPU.runNIntoPtr: input slot "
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

runNIntoPtr :: forall ins sh e. (Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> Ptr e -> IO ()
runNIntoPtr plan inputs outPtr = do
  validateInputs (cpGraph plan) inputs
  let elemBytes = sizeOf (undefined :: e)
      outBytes = cpOutputSize plan * elemBytes
      outRaw = castPtr outPtr
  withMVar (cpScratch plan) $ \scratches ->
    withInputPtrs inputs $ \inPtrs -> do
      forM_ (zip [0 :: Int ..] (zip inPtrs inputs)) $ \(slot, (inPtr, inp)) ->
        let inBytes = someTensorActualSize inp * elemBytes
         in when (rangesOverlap outRaw outBytes inPtr inBytes) $
              error $
                "Data.Tensor.Compiler.CPU.runNIntoPtr: output buffer overlaps input slot "
                  ++ show slot
                  ++ " (in-place aliasing is disallowed; use a separate MTensor buffer)"
      withConstPtrs (cpConsts plan) $ \cPtrs ->
        withScratchPtrs scratches $ \sPtrs ->
          withPtrArrayOrNull inPtrs $ \inArr ->
            withPtrArrayOrNull cPtrs $ \cArr ->
              withPtrArrayOrNull sPtrs $ \sArr ->
                cpKernel plan inArr cArr sArr outRaw

runN :: forall ins sh e. (Shape sh, Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> IO (Tensor S sh e)
runN plan inputs = do
  let outLen = size (Proxy @sh)
  outMVec <- VSM.new outLen
  VSM.unsafeWith outMVec $ \outPtr ->
    runNIntoPtr plan inputs outPtr
  outVec <- VS.unsafeFreeze outMVec
  return (TStorable @sh outVec)

runNInto :: (Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> MTensor sh e -> IO ()
runNInto plan inputs (MTensor mv) = do
  let expected = cpOutputSize plan
      actual = VSM.length mv
  unless (actual == expected) $
    error $
      "Data.Tensor.Compiler.CPU.runNInto: output MTensor length mismatch (expected "
        ++ show expected
        ++ ", got "
        ++ show actual
        ++ ")"
  VSM.unsafeWith mv $ \outPtr ->
    runNIntoPtr plan inputs outPtr

type family RunFn (ins :: [Type]) sh e :: Type where
  RunFn '[] sh e = IO (Tensor S sh e)
  RunFn (s ': ss) sh e = Tensor S s e -> RunFn ss sh e

type family RunIntoFn (ins :: [Type]) sh e :: Type where
  RunIntoFn '[] sh e = MTensor sh e -> IO ()
  RunIntoFn (s ': ss) sh e = Tensor S s e -> RunIntoFn ss sh e

popInputPlan :: CompiledPlan (s ': ss) sh e -> CompiledPlan ss sh e
popInputPlan p =
  CompiledPlan
    { cpGraph = cpGraph p,
      cpMemoryPlan = cpMemoryPlan p,
      cpOptStats = cpOptStats p,
      cpSourceC = cpSourceC p,
      cpKernel = cpKernel p,
      cpScratch = cpScratch p,
      cpConsts = cpConsts p,
      cpOutputSize = cpOutputSize p
    }

-- | Polymorphic type-safe plan execution for 0..N tensor inputs.
class Runnable (ins :: [Type]) where
  runGo :: (Shape sh, Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> RunFn ins sh e
  runIntoGo :: (Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> RunIntoFn ins sh e

instance Runnable '[] where
  runGo plan acc = runN plan (reverse acc)
  runIntoGo plan acc = runNInto plan (reverse acc)

instance (Shape s, Runnable ss) => Runnable (s ': ss) where
  runGo plan acc x = runGo (popInputPlan plan) (SomeTensorS x : acc)
  runIntoGo plan acc x = runIntoGo (popInputPlan plan) (SomeTensorS x : acc)

run :: (Runnable ins, Shape sh, Storable e) => CompiledPlan ins sh e -> RunFn ins sh e
run plan = runGo plan []

runInto :: (Runnable ins, Storable e) => CompiledPlan ins sh e -> RunIntoFn ins sh e
runInto plan = runIntoGo plan []

compute :: (TensorScalar e, Shape sh) => Tensor E sh e -> IO (Tensor S sh e)
compute arr = do
  plan <- compile arr
  run plan

computeWith :: (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> IO (Tensor S sh e)
computeWith cfg arr = do
  plan <- compileWith cfg arr
  run plan
