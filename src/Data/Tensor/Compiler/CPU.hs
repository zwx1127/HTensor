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
  ( CPU,
    SomeTensorS,
    SomeTensor (..),
    SomeMutTensor (..),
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
    runIntoAsync,
    syncPlan,
    runHost,
    runHostInto,
    compute,
    computeWith,
    clonePlan,
    compileRaw,
    compileRawWith,
    runN,
    runNInto,
    runNIntoAsync,
    runHostN,
    runHostNInto,
    runHostNIntoPtrs,
  )
where

import Control.Concurrent (myThreadId)
import Control.Concurrent.MVar
import Control.Exception (onException)
import Control.Monad (forM_, unless, when)
import qualified Data.IntMap.Strict as IM
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Maybe (fromMaybe)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Backend
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph (cpuCostModel)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Source.Storable (S)
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word64)
import Foreign.Ptr (FunPtr, Ptr, castPtr)
import Foreign.Storable (Storable, sizeOf)
import System.Directory
  ( createDirectoryIfMissing,
    doesFileExist,
    renameFile,
  )
import System.Environment (lookupEnv)
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO.Unsafe (unsafePerformIO)
import System.Process (readProcessWithExitCode)

-- | Backend tag for CPU C99 + OpenMP/SIMD + OpenBLAS JIT execution.
data CPU

type RawKernelFn = Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> IO ()

foreign import ccall safe "dynamic"
  mkKernelFn :: FunPtr RawKernelFn -> RawKernelFn

data CachedLib = CachedLib
  { _clDL :: !DynLib,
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

defaultLDFlags :: [String]
defaultLDFlags = ["-lopenblas", "-lm"]

getArchFingerprint :: String -> Bool -> IO String
getArchFingerprint cc isNative =
  modifyMVar archFingerprintCache $ \cache ->
    case Map.lookup (cc, isNative) cache of
      Just fp -> return (cache, fp)
      Nothing -> do
        ver <- probeCommand cc ["--version"]
        tgt <- if isNative then probeCommand cc ["-march=native", "-Q", "--help=target"] else return ""
        let fp = unlines [take 200 ver, tgt]
        return (Map.insert (cc, isNative) fp cache, fp)

-- | Mandatory semantic compiler flags enforced by 'MathFlags' even when a custom
-- @HTENSOR_CFLAGS@ baseline is supplied (e.g. preventing FMA contraction in 'strictConfig').
mathFlagsPolicyFlags :: MathFlags -> [String]
mathFlagsPolicyFlags mf
  | not (allowFMA mf) = ["-ffp-contract=off"]
  | otherwise = []

resolveCPUConfig :: Maybe CompileConfig -> IO CompileConfig
resolveCPUConfig (Just cfg) = return cfg
resolveCPUConfig Nothing = do
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  mExtraCFlags <- lookupEnv "HTENSOR_EXTRA_CFLAGS"
  envConfigWithExtraFlags (maybe [] words mCFlags ++ maybe [] words mExtraCFlags)

loadJitConfig :: CompileConfig -> IO JitConfig
loadJitConfig compileCfg = do
  mHcc <- lookupEnv "HTENSOR_CC"
  mCc <- lookupEnv "CC"
  let cc = fromMaybe "gcc" (nonEmptyEnv mHcc `orElseMaybe` nonEmptyEnv mCc)
      mf = mathFlags compileCfg
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  mExtraCFlags <- lookupEnv "HTENSOR_EXTRA_CFLAGS"
  let extraCFlags = maybe [] words (nonEmptyEnv mExtraCFlags)
      baseCFlags = case nonEmptyEnv mCFlags of
        Just s -> words s ++ mathFlagsPolicyFlags mf
        Nothing -> defaultCFlags mf
      cflags = baseCFlags ++ extraCFlags
  mLDFlags <- lookupEnv "HTENSOR_LDFLAGS"
  mExtraLDFlags <- lookupEnv "HTENSOR_EXTRA_LDFLAGS"
  let extraLDFlags = maybe [] words (nonEmptyEnv mExtraLDFlags)
      baseLDFlags = case nonEmptyEnv mLDFlags of
        Just s -> words s
        Nothing -> defaultLDFlags
      ldflags = baseLDFlags ++ extraLDFlags
  cacheDir <- defaultCacheDir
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
          soPath = cacheDir </> ("htensor_" ++ tag ++ sharedLibExt)
      exists <- doesFileExist soPath
      unless exists $ do
        pid <- currentProcessIdStr
        tid <- myThreadId
        let uniq = pid ++ "_" ++ sanitizeTag (show tid)
            tmpC = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ ".c")
            tmpSo = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ sharedLibExt ++ ".tmp")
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
            dl <- dynOpen soPath
            fp <- dynSym dl "htensor_kernel"
            let fn = mkKernelFn fp
                lib = CachedLib dl fn
            return (Map.insert h lib cache, fn)

-- C99 + OpenMP/SIMD + OpenBLAS code generation
emitC :: (Compilable f, TensorScalar (CompiledElem f)) => f -> String
emitC = emitOn @CPU

emitCWith :: (Compilable f, TensorScalar (CompiledElem f)) => CompileConfig -> f -> String
emitCWith = emitOnWith @CPU

emitCGraph :: Graph -> MemoryPlan -> String
emitCGraph = emitCGraphWith defaultConfig

isDirectContigSumAll :: IRNode -> Bool
isDirectContigSumAll n = case nodeOp n of
  OpMapReduce [ViewRef _ lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
    | nodeSize n == 1 && len > 0 && isIdentityLayout len lay -> True
  _ -> False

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
        LocOutput k -> "outputs[" ++ show k ++ "]"
      nodePtr nid = ptrExpr (locOf nid)
      outNodes = findOutputNodes g
      bodyStmts = concatMap (emitNodeC mf dt ty nodePtr) (gNodes g)
      copyOutStmts =
        concat
          [ if needsCopy && nodeSize outNode > 0
              then
                [ "  memcpy(outputs["
                    ++ show outIdx
                    ++ "], "
                    ++ nodePtr (nodeId outNode)
                    ++ ", (size_t)"
                    ++ show (nodeSize outNode)
                    ++ "ULL * sizeof("
                    ++ ty
                    ++ "));"
                ]
              else []
          | (outIdx, outNode, needsCopy) <- zip3 [0 :: Int ..] outNodes (mpOutputsNeedsCopy mp)
          ]
      needsDetSum = dt /= I64 && allowReassoc mf && any isDirectContigSumAll (gNodes g)
      typeHelpers =
        cMathHelpers "" mf dt (graphScalarFeatures g)
          ++ (if needsDetSum then detSumHelperC dt else [])
   in unlines $
        [ "#if defined(__has_include)",
          "#if __has_include(<cblas.h>)",
          "#include <cblas.h>",
          "#elif __has_include(<openblas/cblas.h>)",
          "#include <openblas/cblas.h>",
          "#else",
          "#include <cblas.h>",
          "#endif",
          "#else",
          "#include <cblas.h>",
          "#endif",
          "#include <math.h>",
          "#include <stddef.h>",
          "#include <stdint.h>",
          "#include <stdlib.h>",
          "#include <string.h>",
          "#include <omp.h>",
          "",
          "#ifdef _WIN32",
          "#define HTENSOR_CPU_EXPORT __declspec(dllexport)",
          "#else",
          "#define HTENSOR_CPU_EXPORT __attribute__((visibility(\"default\")))",
          "#endif",
          ""
        ]
          ++ typeHelpers
          ++ [ "HTENSOR_CPU_EXPORT void htensor_kernel(const void* const* raw_inputs,",
               "                    const void* const* raw_consts,",
               "                    void* const* raw_scratch,",
               "                    void* const* raw_outputs) {",
               "  const " ++ ty ++ "* const* inputs = (const " ++ ty ++ "* const*)raw_inputs;",
               "  const " ++ ty ++ "* const* consts = (const " ++ ty ++ "* const*)raw_consts;",
               "  " ++ ty ++ "* const* scratch = (" ++ ty ++ "* const*)raw_scratch;",
               "  " ++ ty ++ "* const* outputs = (" ++ ty ++ "* const*)raw_outputs;",
               "  (void)inputs; (void)consts; (void)scratch; (void)outputs;"
             ]
          ++ bodyStmts
          ++ copyOutStmts
          ++ ["}"]

emitBlockBodyC :: MathFlags -> DType -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockBodyC mf dt ty indent argExpr dstElem (ScalarBlock bs res) =
  [ indent ++ "const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ dstElem ++ " = " ++ emitScalarCExpr mf dt argExpr res ++ ";"]

emitBlockValC :: MathFlags -> DType -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockValC mf dt ty indent argExpr valName (ScalarBlock bs res) =
  [ indent ++ "const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ "const " ++ ty ++ " " ++ valName ++ " = " ++ emitScalarCExpr mf dt argExpr res ++ ";"]

emitReduceCombineC :: MathFlags -> DType -> ReduceOp -> String -> String -> String
emitReduceCombineC mf dt rop a b =
  let fastMinMax = ignoreSignedZeros mf
   in case rop of
        RedSum -> "(" ++ a ++ " + " ++ b ++ ")"
        RedMax -> case dt of
          I64 -> "htensor_imax64(" ++ a ++ ", " ++ b ++ ")"
          F32 -> (if fastMinMax then "fmaxf" else "htensor_fmax_f32") ++ "(" ++ a ++ ", " ++ b ++ ")"
          F64 -> (if fastMinMax then "fmax" else "htensor_fmax_f64") ++ "(" ++ a ++ ", " ++ b ++ ")"
        RedMin -> case dt of
          I64 -> "htensor_imin64(" ++ a ++ ", " ++ b ++ ")"
          F32 -> (if fastMinMax then "fminf" else "htensor_fmin_f32") ++ "(" ++ a ++ ", " ++ b ++ ")"
          F64 -> (if fastMinMax then "fmin" else "htensor_fmin_f64") ++ "(" ++ a ++ ", " ++ b ++ ")"

canUse2DFastPath :: Int -> Int -> [ViewRef] -> Bool
canUse2DFastPath m n' xs =
  let sz = m * n'
      hasBcast = any (\vr -> isBroadcastRow2D m n' (vrLayout vr) /= Nothing || isBroadcastCol2D m n' (vrLayout vr) /= Nothing) xs
      allSupported = all (isFast2D sz . vrLayout) xs
   in hasBcast && allSupported
  where
    isFast2D sz lay =
      isIdentityLayout sz lay
        || isScalarLayout lay
        || isBroadcastRow2D m n' lay /= Nothing
        || isBroadcastCol2D m n' lay /= Nothing

ptrWithOffset :: String -> Int -> String
ptrWithOffset base 0 = base
ptrWithOffset base off = "(" ++ base ++ " + (size_t)" ++ show off ++ "ULL)"

emitNodeC :: MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitNodeC mf dt ty nodePtr n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpView (ViewRef src lay)
          | sz == 0 || dst == nodePtr src -> []
          | isContiguousLayout sz lay ->
              [ "  { /* %" ++ nidStr ++ " contiguous view copy */",
                "    memcpy("
                  ++ dst
                  ++ ", "
                  ++ ptrWithOffset (nodePtr src) (layOffset lay)
                  ++ ", (size_t)"
                  ++ show sz
                  ++ "ULL * sizeof("
                  ++ ty
                  ++ "));",
                "  }"
              ]
          | [outR, outC] <- nodeDims n,
            Just (origM, origN) <- matchTransposeLayout outR outC lay ->
              let srcPtr = nodePtr src
                  ompLine =
                    if origM * origN >= 65536
                      then "    #pragma omp parallel for collapse(2) schedule(static)"
                      else ""
               in [ "  { /* %" ++ nidStr ++ " transpose */",
                    "    const " ++ ty ++ "* restrict src = " ++ srcPtr ++ ";",
                    "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                    "    const size_t BLK = 32;",
                    ompLine,
                    "    for (size_t jb = 0; jb < (size_t)" ++ show origN ++ "ULL; jb += BLK) {",
                    "      for (size_t ib = 0; ib < (size_t)" ++ show origM ++ "ULL; ib += BLK) {",
                    "        size_t jend = jb + BLK < (size_t)" ++ show origN ++ "ULL ? jb + BLK : (size_t)" ++ show origN ++ "ULL;",
                    "        size_t iend = ib + BLK < (size_t)" ++ show origM ++ "ULL ? ib + BLK : (size_t)" ++ show origM ++ "ULL;",
                    "        for (size_t j = jb; j < jend; ++j) {",
                    "          for (size_t i = ib; i < iend; ++i) {",
                    "            dst[j + (size_t)" ++ show origN ++ "ULL * i] = src[i + (size_t)" ++ show origM ++ "ULL * j];",
                    "          }",
                    "        }",
                    "      }",
                    "    }",
                    "  }"
                  ]
          | isScalarLayout lay ->
              let pragma =
                    if sz >= 65536
                      then "    #pragma omp parallel for simd schedule(static)"
                      else "    #pragma omp simd"
               in [ "  { /* %" ++ nidStr ++ " scalar broadcast view */",
                    "    const " ++ ty ++ " val = (" ++ nodePtr src ++ ")[" ++ show (layOffset lay) ++ "ULL];",
                    "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                    pragma,
                    "    for (size_t i = 0; i < (size_t)" ++ show sz ++ "ULL; ++i) {",
                    "      dst[i] = val;",
                    "    }",
                    "  }"
                  ]
          | [m, n'] <- nodeDims n,
            Just off <- isBroadcastRow2D m n' lay ->
              let ompB =
                    if m * n' >= 65536
                      then "    #pragma omp parallel for schedule(static)"
                      else ""
               in [ "  { /* %" ++ nidStr ++ " broadcast_row view */",
                    "    const " ++ ty ++ "* restrict src = " ++ ptrWithOffset (nodePtr src) off ++ ";",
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
          | [m, n'] <- nodeDims n,
            Just off <- isBroadcastCol2D m n' lay ->
              let ompB =
                    if m * n' >= 65536
                      then "    #pragma omp parallel for schedule(static)"
                      else ""
               in [ "  { /* %" ++ nidStr ++ " broadcast_col view */",
                    "    const " ++ ty ++ "* restrict src = " ++ ptrWithOffset (nodePtr src) off ++ ";",
                    "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                    ompB,
                    "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                    "      memcpy(dst + j * (size_t)" ++ show m ++ "ULL, src, (size_t)" ++ show m ++ "ULL * sizeof(" ++ ty ++ "));",
                    "    }",
                    "  }"
                  ]
          | otherwise ->
              let pragma =
                    if sz >= 65536
                      then "    #pragma omp parallel for simd schedule(static)"
                      else "    #pragma omp simd"
               in [ "  { /* %" ++ nidStr ++ " layout view */",
                    "    const " ++ ty ++ "* restrict src = " ++ nodePtr src ++ ";",
                    "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                    pragma,
                    "    for (size_t i = 0; i < (size_t)" ++ show sz ++ "ULL; ++i) {",
                    "      dst[i] = src[" ++ emitLayoutIndexC "i" lay ++ "];",
                    "    }",
                    "  }"
                  ]
        OpMapReduce _ _ Nothing | sz == 0 -> []
        OpMapReduce xs blk Nothing ->
          let ompThresh = if blockHasTranscendental blk then 16384 else 65536
              hasInPlaceAlias = any (\vr -> nodePtr (vrNode vr) == dst) xs
              rQual = if hasInPlaceAlias then "" else " restrict"
              argDecls =
                [ "    const " ++ ty ++ "*" ++ rQual ++ " a" ++ show i ++ " = " ++ nodePtr (vrNode vr) ++ ";"
                | (i, vr) <- zip [0 :: Int ..] xs
                ]
              scalarHoists =
                [ "    const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ show (layOffset (vrLayout vr)) ++ "ULL];"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
           in case nodeDims n of
                [m, n']
                  | canUse2DFastPath m n' xs ->
                      let ompOuter =
                            if sz >= ompThresh
                              then "    #pragma omp parallel for schedule(static)"
                              else ""
                          colHoists =
                            concat
                              [ case isBroadcastRow2D m n' (vrLayout vr) of
                                  Just off ->
                                    ["      const " ++ ty ++ " b" ++ show i ++ " = a" ++ show i ++ "[" ++ (if off == 0 then "j" else show off ++ "ULL + j") ++ "];"]
                                  Nothing
                                    | isIdentityLayout sz (vrLayout vr) ->
                                        ["      const " ++ ty ++ "*" ++ rQual ++ " c" ++ show i ++ " = a" ++ show i ++ " + j * (size_t)" ++ show m ++ "ULL;"]
                                    | otherwise -> []
                              | (i, vr) <- zip [0 :: Int ..] xs
                              ]
                          argExpr2D i =
                            let lay = vrLayout (xs !! i)
                             in if isScalarLayout lay
                                  then "s" ++ show i
                                  else case isBroadcastRow2D m n' lay of
                                    Just _ -> "b" ++ show i
                                    Nothing -> case isBroadcastCol2D m n' lay of
                                      Just off ->
                                        "a" ++ show i ++ "[" ++ (if off == 0 then "i" else show off ++ "ULL + i") ++ "]"
                                      Nothing -> "c" ++ show i ++ "[i]"
                          innerBody = emitBlockBodyC mf dt ty "        " argExpr2D "dst_col[i]" blk
                       in ["  { /* %" ++ nidStr ++ " elementwise (2D fused broadcast) */"]
                            ++ argDecls
                            ++ ["    " ++ ty ++ "*" ++ rQual ++ " dst = " ++ dst ++ ";"]
                            ++ scalarHoists
                            ++ [ ompOuter,
                                 "    for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                                 "      " ++ ty ++ "*" ++ rQual ++ " dst_col = dst + j * (size_t)" ++ show m ++ "ULL;"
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
                      argExpr1D i =
                        let lay = vrLayout (xs !! i)
                         in if isScalarLayout lay
                              then "s" ++ show i
                              else "a" ++ show i ++ "[" ++ emitLayoutIndexC "i" lay ++ "]"
                      loopBody = emitBlockBodyC mf dt ty "      " argExpr1D "dst[i]" blk
                   in ["  { /* %" ++ nidStr ++ " elementwise */"]
                        ++ argDecls
                        ++ ["    " ++ ty ++ "*" ++ rQual ++ " dst = " ++ dst ++ ";"]
                        ++ scalarHoists
                        ++ [ pragma,
                             "    for (size_t i = 0; i < (size_t)" ++ show sz ++ "ULL; ++i) {"
                           ]
                        ++ loopBody
                        ++ [ "    }",
                             "  }"
                           ]
        OpMapReduce _ _ (Just _) | sz == 0 -> []
        OpMapReduce _ _ (Just (ReduceSpec _ 0)) ->
          [ "  { /* %" ++ nidStr ++ " reduce (empty) */",
            "    memset(" ++ dst ++ ", 0, (size_t)" ++ show sz ++ "ULL * sizeof(" ++ ty ++ "));",
            "  }"
          ]
        OpMapReduce xs blk (Just (ReduceSpec rop rlen)) ->
          emitMapReduceCPU mf dt ty nodePtr dst nidStr sz xs blk rop rlen
        OpContract cs ->
          emitContractCPU mf dt ty nodePtr dst nidStr cs
        OpScatter bg ps ->
          emitScatterCPU dt ty nodePtr dst nidStr sz bg ps

emitMapReduceCPU ::
  MathFlags ->
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  Int ->
  [ViewRef] ->
  ScalarBlock ->
  ReduceOp ->
  Int ->
  [String]
emitMapReduceCPU mf dt ty nodePtr dst nidStr sz xs blk rop rlen
  -- Fast path for direct contiguous sumAll (preserves shared deterministic pairwise helper)
  | sz == 1,
    rop == RedSum,
    [ViewRef dep lay] <- xs,
    isIdentityLayout rlen lay,
    ScalarBlock [] (SArg 0) <- blk,
    dt /= I64,
    allowReassoc mf =
      let fn = case dt of
            F32 -> "htensor_sum_det_f32"
            F64 -> "htensor_sum_det_f64"
            I64 -> error "unreachable"
       in [ "  { /* %" ++ nidStr ++ " sum_all (deterministic pairwise) */",
            "    (" ++ dst ++ ")[0] = " ++ fn ++ "(" ++ nodePtr dep ++ ", (size_t)" ++ show rlen ++ "ULL);",
            "  }"
          ]
  | otherwise =
      let argDecls =
            [ "    const " ++ ty ++ "* restrict a" ++ show i ++ " = " ++ nodePtr (vrNode vr) ++ ";"
            | (i, vr) <- zip [0 :: Int ..] xs
            ]
          scalarHoists =
            [ "    const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ show (layOffset (vrLayout vr)) ++ "ULL];"
            | (i, vr) <- zip [0 :: Int ..] xs,
              isScalarLayout (vrLayout vr)
            ]
          argAt idxVar i =
            let lay = vrLayout (xs !! i)
             in if isScalarLayout lay
                  then "s" ++ show i
                  else "a" ++ show i ++ "[" ++ emitLayoutIndexC idxVar lay ++ "]"
          comb = emitReduceCombineC mf dt rop
          zero = cZeroLit dt
       in if sz == 1
            then case rop of
              RedSum
                | dt == I64 ->
                    let pragma =
                          if rlen >= 65536
                            then "    #pragma omp parallel for reduction(+:acc) schedule(static)"
                            else "    #pragma omp simd reduction(+:acc)"
                        evalBody = emitBlockValC mf dt ty "      " (argAt "i") "v" blk
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (i64) */"]
                          ++ argDecls
                          ++ scalarHoists
                          ++ [ "    " ++ ty ++ " acc = " ++ zero ++ ";",
                               pragma,
                               "    for (size_t i = 0; i < (size_t)" ++ show rlen ++ "ULL; ++i) {"
                             ]
                          ++ evalBody
                          ++ [ "      acc += v;",
                               "    }",
                               "    (" ++ dst ++ ")[0] = acc;",
                               "  }"
                             ]
                | allowReassoc mf ->
                    -- Deterministic fused block + explicit 8-way unrolled SIMD + pairwise tree reduction (0 scratch!)
                    let emitLane indent idxExpr accName =
                          [indent ++ "{"]
                            ++ emitBlockValC mf dt ty (indent ++ "  ") (argAt idxExpr) "v" blk
                            ++ [indent ++ "  " ++ accName ++ " += v;", indent ++ "}"]
                        unrolled8 =
                          concat
                            [ emitLane "        " ("(i + " ++ show lane ++ "ULL)") ("p" ++ show lane)
                            | lane <- [0 :: Int .. 7]
                            ]
                        tailLanes =
                          concat
                            [ [ "      if (i + " ++ show lane ++ "ULL < bend) {" ]
                                ++ emitBlockValC mf dt ty "        " (argAt ("(i + " ++ show lane ++ "ULL)")) "v" blk
                                ++ [ "        p" ++ show lane ++ " += v;", "      }" ]
                            | lane <- [0 :: Int .. 6]
                            ]
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (deterministic pairwise) */"]
                          ++ argDecls
                          ++ scalarHoists
                          ++ [ "    const size_t LEN = (size_t)" ++ show rlen ++ "ULL;",
                               "    const size_t BLK = 1024ULL;",
                               "    size_t nblocks = (LEN + BLK - 1ULL) / BLK;",
                               "    " ++ ty ++ " stack_buf[256];",
                               "    " ++ ty ++ "* partials = (nblocks <= 256ULL) ? stack_buf : (" ++ ty ++ "*)malloc(nblocks * sizeof(" ++ ty ++ "));",
                               "    #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)",
                               "    for (size_t b = 0; b < nblocks; ++b) {",
                               "      size_t off = b * BLK;",
                               "      size_t bend = (off + BLK < LEN) ? (off + BLK) : LEN;",
                               "      " ++ ty ++ " p0 = " ++ zero ++ ", p1 = " ++ zero ++ ", p2 = " ++ zero ++ ", p3 = " ++ zero ++ ";",
                               "      " ++ ty ++ " p4 = " ++ zero ++ ", p5 = " ++ zero ++ ", p6 = " ++ zero ++ ", p7 = " ++ zero ++ ";",
                               "      size_t i = off;",
                               "      for (; i + 8ULL <= bend; i += 8ULL) {"
                             ]
                          ++ unrolled8
                          ++ ["      }"]
                          ++ tailLanes
                          ++ [ "      partials[b] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));",
                               "    }",
                               "    size_t count = nblocks;",
                               "    while (count > 1ULL) {",
                               "      size_t pairs = count / 2ULL;",
                               "      for (size_t p = 0; p < pairs; ++p) {",
                               "        partials[p] = partials[2ULL * p] + partials[2ULL * p + 1ULL];",
                               "      }",
                               "      if (count & 1ULL) { partials[pairs] = partials[count - 1ULL]; count = pairs + 1ULL; } else { count = pairs; }",
                               "    }",
                               "    (" ++ dst ++ ")[0] = partials[0];",
                               "    if (partials != stack_buf) free(partials);",
                               "  }"
                             ]
                | otherwise ->
                    let evalBody = emitBlockValC mf dt ty "      " (argAt "i") "v" blk
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (strict sequential) */"]
                          ++ argDecls
                          ++ scalarHoists
                          ++ [ "    " ++ ty ++ " acc = " ++ zero ++ ";",
                               "    for (size_t i = 0; i < (size_t)" ++ show rlen ++ "ULL; ++i) {"
                             ]
                          ++ evalBody
                          ++ [ "      acc += v;",
                               "    }",
                               "    (" ++ dst ++ ")[0] = acc;",
                               "  }"
                             ]
              _ ->
                -- RedMax / RedMin full reduction
                let evalInit = emitBlockValC mf dt ty "      " (argAt "off") "acc" blk
                    evalStep = emitBlockValC mf dt ty "        " (argAt "i") "v" blk
                 in ["  { /* %" ++ nidStr ++ " fused extremum_all */"]
                      ++ argDecls
                      ++ scalarHoists
                      ++ [ "    const size_t LEN = (size_t)" ++ show rlen ++ "ULL;",
                           "    const size_t BLK = 1024ULL;",
                           "    size_t nblocks = (LEN + BLK - 1ULL) / BLK;",
                           "    " ++ ty ++ " stack_buf[256];",
                           "    " ++ ty ++ "* partials = (nblocks <= 256ULL) ? stack_buf : (" ++ ty ++ "*)malloc(nblocks * sizeof(" ++ ty ++ "));",
                           "    #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)",
                           "    for (size_t b = 0; b < nblocks; ++b) {",
                           "      size_t off = b * BLK;",
                           "      size_t bend = (off + BLK < LEN) ? (off + BLK) : LEN;"
                         ]
                      ++ evalInit
                      ++ [ "      " ++ ty ++ " bacc = acc;",
                           "      for (size_t i = off + 1ULL; i < bend; ++i) {"
                         ]
                      ++ evalStep
                      ++ [ "        bacc = " ++ comb "bacc" "v" ++ ";",
                           "      }",
                           "      partials[b] = bacc;",
                           "    }",
                           "    size_t count = nblocks;",
                           "    while (count > 1ULL) {",
                           "      size_t pairs = count / 2ULL;",
                           "      for (size_t p = 0; p < pairs; ++p) {",
                           "        partials[p] = " ++ comb "partials[2ULL * p]" "partials[2ULL * p + 1ULL]" ++ ";",
                           "      }",
                           "      if (count & 1ULL) { partials[pairs] = partials[count - 1ULL]; count = pairs + 1ULL; } else { count = pairs; }",
                           "    }",
                           "    (" ++ dst ++ ")[0] = partials[0];",
                           "    if (partials != stack_buf) free(partials);",
                           "  }"
                         ]
            else
              -- Axis reduction (sz > 1): canonical idx = r + rlen * o
              let ompOuter =
                    if sz * rlen >= 16384 && sz >= 4
                      then "    #pragma omp parallel for schedule(static)"
                      else ""
                  innerLines = case rop of
                    RedSum
                      | dt /= I64 && allowReassoc mf && rlen >= 16 ->
                          let emitAxisLane indent idxExpr accName =
                                [indent ++ "{"]
                                  ++ emitBlockValC mf dt ty (indent ++ "  ") (argAt idxExpr) "v" blk
                                  ++ [indent ++ "  " ++ accName ++ " += v;", indent ++ "}"]
                              unrolledAxis8 =
                                concat
                                  [ emitAxisLane "        " ("(base + r + " ++ show lane ++ "ULL)") ("p" ++ show lane)
                                  | lane <- [0 :: Int .. 7]
                                  ]
                              tailAxisLanes =
                                concat
                                  [ [ "      if (r + " ++ show lane ++ "ULL < (size_t)" ++ show rlen ++ "ULL) {" ]
                                      ++ emitBlockValC mf dt ty "        " (argAt ("(base + r + " ++ show lane ++ "ULL)")) "v" blk
                                      ++ [ "        p" ++ show lane ++ " += v;", "      }" ]
                                  | lane <- [0 :: Int .. 6]
                                  ]
                           in [ "      " ++ ty ++ " p0 = " ++ zero ++ ", p1 = " ++ zero ++ ", p2 = " ++ zero ++ ", p3 = " ++ zero ++ ";",
                                "      " ++ ty ++ " p4 = " ++ zero ++ ", p5 = " ++ zero ++ ", p6 = " ++ zero ++ ", p7 = " ++ zero ++ ";",
                                "      size_t r = 0;",
                                "      for (; r + 8ULL <= (size_t)" ++ show rlen ++ "ULL; r += 8ULL) {"
                              ]
                                ++ unrolledAxis8
                                ++ ["      }"]
                                ++ tailAxisLanes
                                ++ ["      dst[o] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));"]
                      | otherwise ->
                          let evalBody = emitBlockValC mf dt ty "        " (argAt "idx") "v" blk
                           in [ "      " ++ ty ++ " acc = " ++ zero ++ ";",
                                "      for (size_t r = 0; r < (size_t)" ++ show rlen ++ "ULL; ++r) {",
                                "        const size_t idx = base + r;"
                              ]
                                ++ evalBody
                                ++ [ "        acc += v;",
                                     "      }",
                                     "      dst[o] = acc;"
                                   ]
                    _ ->
                      let evalFirst = emitBlockValC mf dt ty "      " (argAt "base") "v0" blk
                          evalRest = emitBlockValC mf dt ty "        " (argAt "idx") "v" blk
                       in evalFirst
                            ++ [ "      " ++ ty ++ " acc = v0;",
                                 "      for (size_t r = 1; r < (size_t)" ++ show rlen ++ "ULL; ++r) {",
                                 "        const size_t idx = base + r;"
                               ]
                            ++ evalRest
                            ++ [ "        acc = " ++ comb "acc" "v" ++ ";",
                                 "      }",
                                 "      dst[o] = acc;"
                               ]
               in ["  { /* %" ++ nidStr ++ " fused reduce_axis */"]
                    ++ argDecls
                    ++ ["    " ++ ty ++ "* restrict dst = " ++ dst ++ ";"]
                    ++ scalarHoists
                    ++ [ ompOuter,
                         "    for (size_t o = 0; o < (size_t)" ++ show sz ++ "ULL; ++o) {",
                         "      const size_t base = o * (size_t)" ++ show rlen ++ "ULL;"
                       ]
                    ++ innerLines
                    ++ [ "    }",
                         "  }"
                       ]

emitContractCPU ::
  MathFlags ->
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  ContractSpec ->
  [String]
emitContractCPU mf dt ty nodePtr dst nidStr cs
  | batch == 0 || m == 0 || n' == 0 = []
  | k == 0 =
      case ctC cs of
        Nothing ->
          [ "  { /* %" ++ nidStr ++ " zero-k gemm */",
            "    memset(" ++ dst ++ ", 0, (size_t)" ++ show (batch * m * n') ++ "ULL * sizeof(" ++ ty ++ "));",
            "  }"
          ]
        Just (ViewRef cId cLay) ->
          [ "  { /* %" ++ nidStr ++ " zero-k gemm with accum */",
            "    const " ++ ty ++ "* restrict Csrc = " ++ ptrWithOffset (nodePtr cId) (layOffset cLay) ++ ";",
            "    " ++ ty ++ "* restrict Cdst = " ++ dst ++ ";",
            "    for (size_t i = 0; i < (size_t)" ++ show (batch * m * n') ++ "ULL; ++i) {",
            "      Cdst[i] = " ++ cLiteral dt (ctBeta cs) ++ " * Csrc[i];",
            "    }",
            "  }"
          ]
  | otherwise =
      let BatchedMatrixLayout offA ta lda strideA =
            case matchBatchedMatrixLayout m k batch (vrLayout (ctA cs)) of
              Just ml -> ml
              Nothing -> error ("Data.Tensor.Compiler.CPU: non-BLAS layout on ctA of %" ++ nidStr)
          BatchedMatrixLayout offB tb ldb strideB =
            case matchBatchedMatrixLayout k n' batch (vrLayout (ctB cs)) of
              Just ml -> ml
              Nothing -> error ("Data.Tensor.Compiler.CPU: non-BLAS layout on ctB of %" ++ nidStr)
          aBase = ptrWithOffset (nodePtr (vrNode (ctA cs))) offA
          bBase = ptrWithOffset (nodePtr (vrNode (ctB cs))) offB
          totalElems = batch * m * n'
          prepC = case ctC cs of
            Nothing -> []
            Just (ViewRef cId cLay)
              | nodePtr cId == dst && layOffset cLay == 0 -> []
              | otherwise ->
                  [ "    memcpy("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (nodePtr cId) (layOffset cLay)
                      ++ ", (size_t)"
                      ++ show totalElems
                      ++ "ULL * sizeof("
                      ++ ty
                      ++ "));"
                  ]
          alphaStr = cLiteral dt (ctAlpha cs)
          betaStr = case ctC cs of
            Nothing -> cZeroLit dt
            Just _ -> cLiteral dt (ctBeta cs)
          flops = (fromIntegral m :: Integer) * fromIntegral k * fromIntegral n'
          useBlas = dt /= I64 && flops >= 2048
          blasFn = case dt of
            F32 -> "cblas_sgemm"
            F64 -> "cblas_dgemm"
            I64 -> error "unreachable: BLAS not used for I64"
          cTa = if ta then "CblasTrans" else "CblasNoTrans"
          cTb = if tb then "CblasTrans" else "CblasNoTrans"
          ldc = m
          aElem =
            if ta
              then "Ab[p + (size_t)" ++ show lda ++ "ULL * i]"
              else "Ab[i + (size_t)" ++ show lda ++ "ULL * p]"
          bElem =
            if tb
              then "Bb[j + (size_t)" ++ show ldb ++ "ULL * p]"
              else "Bb[p + (size_t)" ++ show ldb ++ "ULL * j]"
          ompInline =
            if batch > 1
              then "    #pragma omp parallel for schedule(static)"
              else
                if flops >= 65536
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
          gemmReducePragma =
            if dt == I64 || allowReassoc mf
              then ["          #pragma omp simd reduction(+:acc)"]
              else []
          scaledAcc =
            if isOneLit (ctAlpha cs)
              then "acc"
              else "(" ++ alphaStr ++ " * acc)"
          writeElem = case ctC cs of
            Nothing -> "Cb[i + (size_t)" ++ show m ++ "ULL * j] = " ++ scaledAcc ++ ";"
            Just _ ->
              let betaTerm =
                    if isOneLit (ctBeta cs)
                      then "Cb[i + (size_t)" ++ show m ++ "ULL * j]"
                      else "(" ++ betaStr ++ " * Cb[i + (size_t)" ++ show m ++ "ULL * j])"
               in "Cb[i + (size_t)" ++ show m ++ "ULL * j] = " ++ scaledAcc ++ " + " ++ betaTerm ++ ";"
       in if useBlas
            then
              if batch == 1
                then
                  ["  { /* %" ++ nidStr ++ " gemm */"]
                    ++ prepC
                    ++ [ "    "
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
                           ++ show k
                           ++ ", "
                           ++ alphaStr
                           ++ ", "
                           ++ aBase
                           ++ ", "
                           ++ show lda
                           ++ ", "
                           ++ bBase
                           ++ ", "
                           ++ show ldb
                           ++ ", "
                           ++ betaStr
                           ++ ", "
                           ++ dst
                           ++ ", "
                           ++ show ldc
                           ++ ");",
                         "  }"
                       ]
                else
                  ["  { /* %" ++ nidStr ++ " batched gemm */"]
                    ++ prepC
                    ++ [ "    #pragma omp parallel for schedule(static) if(" ++ show batch ++ " >= 2)",
                         "    for (size_t b = 0; b < (size_t)" ++ show batch ++ "ULL; ++b) {",
                         "      "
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
                           ++ show k
                           ++ ", "
                           ++ alphaStr
                           ++ ", "
                           ++ aBase
                           ++ " + b * (size_t)"
                           ++ show strideA
                           ++ "ULL, "
                           ++ show lda
                           ++ ", "
                           ++ bBase
                           ++ " + b * (size_t)"
                           ++ show strideB
                           ++ "ULL, "
                           ++ show ldb
                           ++ ", "
                           ++ betaStr
                           ++ ", "
                           ++ dst
                           ++ " + b * (size_t)"
                           ++ show (m * n')
                           ++ "ULL, "
                           ++ show ldc
                           ++ ");",
                         "    }",
                         "  }"
                       ]
            else
              ["  { /* %" ++ nidStr ++ " inline gemm */"]
                ++ prepC
                ++ [ "    const " ++ ty ++ "* restrict A = " ++ aBase ++ ";",
                     "    const " ++ ty ++ "* restrict B = " ++ bBase ++ ";",
                     "    " ++ ty ++ "* restrict C = " ++ dst ++ ";",
                     if batch > 1 then ompInline else "",
                     "    for (size_t b = 0; b < (size_t)" ++ show batch ++ "ULL; ++b) {",
                     "      const " ++ ty ++ "* restrict Ab = A + b * (size_t)" ++ show strideA ++ "ULL;",
                     "      const " ++ ty ++ "* restrict Bb = B + b * (size_t)" ++ show strideB ++ "ULL;",
                     "      " ++ ty ++ "* restrict Cb = C + b * (size_t)" ++ show (m * n') ++ "ULL;",
                     if batch == 1 then ompInline else "",
                     "      for (size_t j = 0; j < (size_t)" ++ show n' ++ "ULL; ++j) {",
                     "        for (size_t i = 0; i < (size_t)" ++ show m ++ "ULL; ++i) {",
                     "          " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";"
                   ]
                ++ gemmReducePragma
                ++ [ "          for (size_t p = 0; p < (size_t)" ++ show k ++ "ULL; ++p) {",
                     "            acc += " ++ aElem ++ " * " ++ bElem ++ ";",
                     "          }",
                     "          " ++ writeElem,
                     "        }",
                     "      }",
                     "    }",
                     "  }"
                   ]
  where
    batch = ctBatch cs
    m = ctM cs
    k = ctK cs
    n' = ctN cs

emitScatterCPU ::
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  Int ->
  ScalarLit ->
  [ScatterPiece] ->
  [String]
emitScatterCPU dt ty nodePtr dst nidStr sz bg ps
  | sz == 0 = []
  | otherwise =
      let covered = sum [layoutSize (spDstLayout p) | p <- ps]
          bgStmts
            | covered >= sz = []
            | isPosZeroLit bg || (dt == I64 && isAnyZeroLit bg) =
                [ "    memset(dst, 0, (size_t)" ++ show sz ++ "ULL * sizeof(" ++ ty ++ "));"
                ]
            | otherwise =
                let pragma =
                      if sz >= 65536
                        then "    #pragma omp parallel for simd schedule(static)"
                        else "    #pragma omp simd"
                 in [ "    const " ++ ty ++ " bg_val = " ++ cLiteral dt bg ++ ";",
                      pragma,
                      "    for (size_t i = 0; i < (size_t)" ++ show sz ++ "ULL; ++i) {",
                      "      dst[i] = bg_val;",
                      "    }"
                    ]
          pieceStmts = concatMap emitPiece (zip [0 :: Int ..] ps)
          emitPiece (pIdx, ScatterPiece (ViewRef srcId srcLay) dstLay) =
            let pSz = layoutSize dstLay
             in if pSz == 0
                  then []
                  else
                    if isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay
                      then
                        [ "    memcpy("
                            ++ ptrWithOffset "dst" (layOffset dstLay)
                            ++ ", "
                            ++ ptrWithOffset (nodePtr srcId) (layOffset srcLay)
                            ++ ", (size_t)"
                            ++ show pSz
                            ++ "ULL * sizeof("
                            ++ ty
                            ++ "));"
                        ]
                      else
                        let pragma =
                              if pSz >= 65536
                                then "      #pragma omp parallel for simd schedule(static)"
                                else "      #pragma omp simd"
                            srcVar = "src_p" ++ show pIdx
                            srcElem =
                              if isScalarLayout srcLay
                                then srcVar ++ "[" ++ show (layOffset srcLay) ++ "ULL]"
                                else srcVar ++ "[" ++ emitLayoutIndexC "i" srcLay ++ "]"
                         in [ "    {",
                              "      const " ++ ty ++ "* restrict " ++ srcVar ++ " = " ++ nodePtr srcId ++ ";",
                              pragma,
                              "      for (size_t i = 0; i < (size_t)" ++ show pSz ++ "ULL; ++i) {",
                              "        dst[" ++ emitLayoutIndexC "i" dstLay ++ "] = " ++ srcElem ++ ";",
                              "      }",
                              "    }"
                            ]
       in [ "  { /* %" ++ nidStr ++ " scatter */",
            "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";"
          ]
            ++ bgStmts
            ++ pieceStmts
            ++ ["  }"]

-- Backend CPU instance & CPU-defaulted convenience API
withScratchPtrs :: (Storable e) => [VSM.IOVector e] -> ([Ptr ()] -> IO a) -> IO a
withScratchPtrs [] cont = cont []
withScratchPtrs (v : vs) cont =
  VSM.unsafeWith v $ \p -> withScratchPtrs vs (\ps -> cont (castPtr p : ps))

instance Backend CPU where
  type NativeRepr CPU = S
  data BackendState CPU e = CPUBackendState
    { cpuKernel :: !RawKernelFn,
      cpuScratch :: !(MVar [VSM.IOVector e]),
      cpuConsts :: ![ConstVec]
    }

  backendCostModel _ = cpuCostModel

  backendEmitGraphWith _ = emitCGraphWith

  backendResolveConfig _ = resolveCPUConfig

  backendBuildState _ compileCfg optG mp _outSzs = do
    jitCfg <- loadJitConfig compileCfg
    let srcC = emitCGraphWith compileCfg optG mp
    fn <- compileAndLoadC jitCfg srcC
    scratches <- mapM VSM.new (mpSlotSizes mp)
    scratchLock <- newMVar scratches
    return
      ( srcC,
        CPUBackendState
          { cpuKernel = fn,
            cpuScratch = scratchLock,
            cpuConsts = gConsts optG
          }
      )

  backendCloneState _ _ mp _ st = do
    scratches <- mapM VSM.new (mpSlotSizes mp)
    scratchLock <- newMVar scratches
    return st {cpuScratch = scratchLock}

  backendCreateNative _ = create

  backendRunNativeInto _ _ plan inputs mutOuts =
    withMutHostPtrs mutOuts $ \lenPtrs -> do
      let expectedSzs = planOutputSizes plan
      unless (length lenPtrs == length expectedSzs) $
        error $
          "Data.Tensor.Compiler.CPU.runInto: output count mismatch (expected "
            ++ show (length expectedSzs)
            ++ ", got "
            ++ show (length lenPtrs)
            ++ ")"
      forM_ (zip3 [0 :: Int ..] expectedSzs lenPtrs) $ \(k, expected, (actual, _)) ->
        unless (actual == expected) $
          error $
            "Data.Tensor.Compiler.CPU.runInto: output "
              ++ show k
              ++ " mutable buffer length mismatch (expected "
              ++ show expected
              ++ ", got "
              ++ show actual
              ++ ")"
      backendRunHostIntoPtrs (Proxy @CPU) (planGraph plan) expectedSzs (planBackendState plan) inputs (map snd lenPtrs)

  backendRunHostIntoPtrs _ g outSzs st inputs (outPtrs :: [Ptr e]) = do
    validateHostInputs "Data.Tensor.Compiler.CPU.runHostNIntoPtrs" g inputs
    unless (length outPtrs == length outSzs) $
      error $
        "Data.Tensor.Compiler.CPU.runHostNIntoPtrs: output pointer count mismatch (expected "
          ++ show (length outSzs)
          ++ ", got "
          ++ show (length outPtrs)
          ++ ")"
    let elemBytes = sizeOf (undefined :: e)
        outRaws = map castPtr outPtrs
        outBytesList = map (* elemBytes) outSzs
    withMVar (cpuScratch st) $ \scratches ->
      withInputPtrs inputs $ \inPtrs -> do
        forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(outIdx, outRaw, outBytes) -> do
          forM_ (zip [0 :: Int ..] (zip inPtrs inputs)) $ \(slot, (inPtr, inp)) ->
            let inBytes = someTensorActualSize inp * elemBytes
             in when (rangesOverlap outRaw outBytes inPtr inBytes) $
                  error $
                    "Data.Tensor.Compiler.CPU.runHostNIntoPtrs: output buffer "
                      ++ show outIdx
                      ++ " overlaps input slot "
                      ++ show slot
                      ++ " (in-place aliasing is disallowed; use a separate mutable output buffer)"
          forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(otherIdx, otherRaw, otherBytes) ->
            when (outIdx < otherIdx && rangesOverlap outRaw outBytes otherRaw otherBytes) $
              error $
                "Data.Tensor.Compiler.CPU.runHostNIntoPtrs: output buffer "
                  ++ show outIdx
                  ++ " overlaps output buffer "
                  ++ show otherIdx
                  ++ " (aliasing between distinct outputs is disallowed)"
        withConstPtrs (cpuConsts st) $ \cPtrs ->
          withScratchPtrs scratches $ \sPtrs ->
            withPtrArrayOrNull inPtrs $ \inArr ->
              withPtrArrayOrNull cPtrs $ \cArr ->
                withPtrArrayOrNull sPtrs $ \sArr ->
                  withPtrArrayOrNull outRaws $ \outArr ->
                    cpuKernel st inArr cArr sArr outArr

compileRaw ::
  forall ins t.
  (SymbolicOutputs t, TensorScalar (SymOutElem t)) =>
  t ->
  IO (Plan CPU ins (SymOutTree t) (SymOutElem t))
compileRaw = compileRawOn @CPU

compileRawWith ::
  forall ins t.
  (SymbolicOutputs t, TensorScalar (SymOutElem t)) =>
  CompileConfig ->
  t ->
  IO (Plan CPU ins (SymOutTree t) (SymOutElem t))
compileRawWith = compileRawOnWith @CPU

compile ::
  (Compilable f, TensorScalar (CompiledElem f)) =>
  f ->
  IO (Plan CPU (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compile = compileOn @CPU

compileWith ::
  (Compilable f, TensorScalar (CompiledElem f)) =>
  CompileConfig ->
  f ->
  IO (Plan CPU (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileWith = compileOnWith @CPU

compute ::
  (SymbolicOutputs t, ShapeTree (SymOutTree t), TensorScalar (SymOutElem t)) =>
  t ->
  IO (TreeVal S (SymOutTree t) (SymOutElem t))
compute = computeOn @CPU

computeWith ::
  (SymbolicOutputs t, ShapeTree (SymOutTree t), TensorScalar (SymOutElem t)) =>
  CompileConfig ->
  t ->
  IO (TreeVal S (SymOutTree t) (SymOutElem t))
computeWith = computeOnWith @CPU
