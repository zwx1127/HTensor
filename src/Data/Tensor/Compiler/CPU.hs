{-# LANGUAGE MultilineStrings #-}
{-# LANGUAGE OrPatterns #-}
{-# LANGUAGE TypeFamilies #-}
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
import Control.Monad (forM, forM_, unless, when)
import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import qualified Data.IntMap.Strict as IM
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Maybe (fromMaybe)
import Data.Tensor.Compiler.Backend
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph (cpuCostModel)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Compiler.SymDim
import Data.Tensor.Source.Storable (S)
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word8, Word64)
import Foreign.C.Types (CSize (..))
import Foreign.Ptr (FunPtr, Ptr, castPtr)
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

type RawKernelFn = Ptr CSize -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> Ptr (Ptr ()) -> IO ()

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
            ensureDefaultOmpWaitPolicy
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

isDirectContigSumAll :: IM.IntMap DType -> IRNode -> Bool
isDirectContigSumAll dtMap n = case nodeOp n of
  OpMapReduce [ViewRef dep lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
    | (nodeDType n == F32 || nodeDType n == F64)
        && (dtMap IM.! dep) == nodeDType n
        && sdIsOne (nodeSize n)
        && sdIsPos len
        && isIdentityLayout len lay ->
        True
  _ -> False

detSumHelperC :: DType -> [String]
detSumHelperC dt =
  let ty = cTypeName dt
      sfx = case dt of
        F32 -> "f32"
        F64 -> "f64"
        (F16; BF16; I64) -> error "detSumHelperC: only for F32/F64 dtypes"
      zero = cZeroLit dt
   in renderTemplate
        [("ty", ty), ("sfx", sfx), ("zero", zero)]
        """
        static inline {{ty}} htensor_sum_block_{{sfx}}(const {{ty}}* restrict src, size_t len) {
          {{ty}} a0 = {{zero}}, a1 = {{zero}}, a2 = {{zero}}, a3 = {{zero}};
          {{ty}} a4 = {{zero}}, a5 = {{zero}}, a6 = {{zero}}, a7 = {{zero}};
          size_t i = 0;
          for (; i + 8ULL <= len; i += 8ULL) {
            a0 += src[i + 0ULL]; a1 += src[i + 1ULL]; a2 += src[i + 2ULL]; a3 += src[i + 3ULL];
            a4 += src[i + 4ULL]; a5 += src[i + 5ULL]; a6 += src[i + 6ULL]; a7 += src[i + 7ULL];
          }
          if (i + 0ULL < len) a0 += src[i + 0ULL];
          if (i + 1ULL < len) a1 += src[i + 1ULL];
          if (i + 2ULL < len) a2 += src[i + 2ULL];
          if (i + 3ULL < len) a3 += src[i + 3ULL];
          if (i + 4ULL < len) a4 += src[i + 4ULL];
          if (i + 5ULL < len) a5 += src[i + 5ULL];
          if (i + 6ULL < len) a6 += src[i + 6ULL];
          return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        }
        static {{ty}} htensor_sum_det_{{sfx}}(const {{ty}}* restrict src, size_t len) {
          if (len == 0ULL) return {{zero}};
          const size_t BLK = 1024ULL;
          if (len <= BLK) return htensor_sum_block_{{sfx}}(src, len);
          size_t nblocks = (len + BLK - 1ULL) / BLK;
          {{ty}} stack_buf[256];
          {{ty}}* partials = (nblocks <= 256ULL) ? stack_buf : ({{ty}}*)malloc(nblocks * sizeof({{ty}}));
          if (!partials) {
            {{ty}} acc = {{zero}};
            for (size_t b = 0; b < nblocks; ++b) {
              size_t off = b * BLK;
              size_t blen = (len - off < BLK) ? (len - off) : BLK;
              acc += htensor_sum_block_{{sfx}}(src + off, blen);
            }
            return acc;
          }
          #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)
          for (size_t b = 0; b < nblocks; ++b) {
            size_t off = b * BLK;
            size_t blen = (len - off < BLK) ? (len - off) : BLK;
            partials[b] = htensor_sum_block_{{sfx}}(src + off, blen);
          }
          size_t count = nblocks;
          while (count > 1ULL) {
            size_t pairs = count / 2ULL;
            for (size_t p = 0; p < pairs; ++p) {
              partials[p] = partials[2ULL * p] + partials[2ULL * p + 1ULL];
            }
            if (count & 1ULL) {
              partials[pairs] = partials[count - 1ULL];
              count = pairs + 1ULL;
            } else {
              count = pairs;
            }
          }
          {{ty}} total = partials[0];
          if (partials != stack_buf) free(partials);
          return total;
        }
        """
        ++ [""]

cSz :: SymDim -> String
cSz = emitSymDimDefaultC

cCastSz :: SymDim -> String
cCastSz s = "(size_t)" ++ cSz s

cBlasInt :: SymDim -> String
cBlasInt s = case sdAsConst s of
  Just c -> show c
  Nothing -> "(int)(" ++ cSz s ++ ")"

ompParFor :: String -> String -> SymDim -> Int -> String
ompParFor indent extra sz thresh = case sdAsConst sz of
  Just c ->
    if c >= thresh
      then indent ++ "#pragma omp parallel for" ++ extra ++ " schedule(static)"
      else ""
  Nothing ->
    indent ++ "#pragma omp parallel for" ++ extra ++ " schedule(static) if(" ++ cSz sz ++ " >= " ++ show thresh ++ "ULL)"

ompParForSimd :: String -> SymDim -> Int -> String
ompParForSimd indent sz thresh = case sdAsConst sz of
  Just c ->
    if c >= thresh
      then indent ++ "#pragma omp parallel for simd schedule(static)"
      else indent ++ "#pragma omp simd"
  Nothing ->
    indent ++ "#pragma omp parallel for simd schedule(static) if(" ++ cSz sz ++ " >= " ++ show thresh ++ "ULL)"

emitCGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String
emitCGraphWith cfg g mp =
  let mf = mathFlags cfg
      hints = graphHintMap cfg g
      dtMap = IM.fromList [(nodeId n, nodeDType n) | n <- gNodes g]
      dtOf nid = dtMap IM.! nid
      locOf nid = mpNodeLoc mp IM.! nid
      rawPtr loc = case loc of
        LocInput k -> "raw_inputs[" ++ show k ++ "]"
        LocConst k -> "raw_consts[" ++ show k ++ "]"
        LocScratch s -> "raw_scratch[" ++ show s ++ "]"
        LocOutput k -> "raw_outputs[" ++ show k ++ "]"
      srcPtr nid = "((const " ++ cStorageTypeCPU (dtOf nid) ++ "*)" ++ rawPtr (locOf nid) ++ ")"
      dstPtr nid = "((" ++ cStorageTypeCPU (dtOf nid) ++ "*)" ++ rawPtr (locOf nid) ++ ")"
      outNodes = findOutputNodes g
      dimUnpacks =
        [ "  const size_t d"
            ++ show (unDimId (dpId dp))
            ++ " = raw_dims["
            ++ show (unDimId (dpId dp))
            ++ "]; (void)d"
            ++ show (unDimId (dpId dp))
            ++ ";"
        | dp <- gDimParams g
        ]
      bodyStmts = concatMap (emitNodeC hints mf dtOf locOf srcPtr dstPtr) (gNodes g)
      copyOutStmts =
        concat
          [ if needsCopy && not (sdIsZero (nodeSize outNode))
              then
                let outSzExpr = cCastSz (nodeSize outNode)
                    outStTy = cStorageTypeCPU (nodeDType outNode)
                    mcpy =
                      "memcpy(raw_outputs["
                        ++ show outIdx
                        ++ "], "
                        ++ rawPtr (locOf (nodeId outNode))
                        ++ ", "
                        ++ outSzExpr
                        ++ " * sizeof("
                        ++ outStTy
                        ++ "));"
                 in if sdIsPos (nodeSize outNode)
                      then ["  " ++ mcpy]
                      else ["  if (" ++ cSz (nodeSize outNode) ++ " > 0ULL) { " ++ mcpy ++ " }"]
              else []
          | (outIdx, outNode, needsCopy) <- zip3 [0 :: Int ..] outNodes (mpOutputsNeedsCopy mp)
          ]
      needsDetSumF32 = allowReassoc mf && any (\n -> nodeDType n == F32 && isDirectContigSumAll dtMap n) (gNodes g)
      needsDetSumF64 = allowReassoc mf && any (\n -> nodeDType n == F64 && isDirectContigSumAll dtMap n) (gNodes g)
      typeHelpers =
        cGraphHelpers False mf g
          ++ (if needsDetSumF32 then detSumHelperC F32 else [])
          ++ (if needsDetSumF64 then detSumHelperC F64 else [])
   in unlines $
        [ """
          #if defined(__has_include)
          #if __has_include(<cblas.h>)
          #include <cblas.h>
          #elif __has_include(<openblas/cblas.h>)
          #include <openblas/cblas.h>
          #else
          #include <cblas.h>
          #endif
          #else
          #include <cblas.h>
          #endif
          #include <math.h>
          #include <stddef.h>
          #include <stdint.h>
          #include <stdlib.h>
          #include <string.h>
          #include <omp.h>

          #ifdef _WIN32
          #define HTENSOR_CPU_EXPORT __declspec(dllexport)
          #else
          #define HTENSOR_CPU_EXPORT __attribute__((visibility("default")))
          #endif
          """
        ]
          ++ typeHelpers
          ++ [ "HTENSOR_CPU_EXPORT void htensor_kernel(const size_t* restrict raw_dims,",
               "                    const void* const* raw_inputs,",
               "                    const void* const* raw_consts,",
               "                    void* const* raw_scratch,",
               "                    void* const* raw_outputs) {",
               "  (void)raw_dims; (void)raw_inputs; (void)raw_consts; (void)raw_scratch; (void)raw_outputs;"
             ]
          ++ dimUnpacks
          ++ bodyStmts
          ++ copyOutStmts
          ++ ["}"]

emitBlockBodyC :: MathFlags -> DType -> DType -> String -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockBodyC mf outDt compDt compTy indent idxExpr argExpr dstElem (ScalarBlock bs res) =
  [ indent ++ "const " ++ compTy ++ " t" ++ show k ++ " = " ++ emitScalarCExprFull False mf compDt idxExpr argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ dstElem ++ " = " ++ cStoreFromComputeCPU outDt compDt (emitScalarCExprFull False mf compDt idxExpr argExpr res) ++ ";"]

emitBlockValC :: MathFlags -> DType -> String -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockValC mf compDt compTy indent idxExpr argExpr valName (ScalarBlock bs res) =
  [ indent ++ "const " ++ compTy ++ " t" ++ show k ++ " = " ++ emitScalarCExprFull False mf compDt idxExpr argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ "const " ++ compTy ++ " " ++ valName ++ " = " ++ emitScalarCExprFull False mf compDt idxExpr argExpr res ++ ";"]

emitReduceCombineC :: MathFlags -> DType -> ReduceOp -> String -> String -> String
emitReduceCombineC mf dt rop a b =
  let fastMinMax = ignoreSignedZeros mf
   in case rop of
        RedSum -> "(" ++ a ++ " + " ++ b ++ ")"
        RedMax -> case computeDType dt of
          I64 -> "htensor_imax64(" ++ a ++ ", " ++ b ++ ")"
          F64 -> (if fastMinMax then "fmax" else "htensor_fmax_f64") ++ "(" ++ a ++ ", " ++ b ++ ")"
          _ -> (if fastMinMax then "fmaxf" else "htensor_fmax_f32") ++ "(" ++ a ++ ", " ++ b ++ ")"
        RedMin -> case computeDType dt of
          I64 -> "htensor_imin64(" ++ a ++ ", " ++ b ++ ")"
          F64 -> (if fastMinMax then "fmin" else "htensor_fmin_f64") ++ "(" ++ a ++ ", " ++ b ++ ")"
          _ -> (if fastMinMax then "fminf" else "htensor_fmin_f32") ++ "(" ++ a ++ ", " ++ b ++ ")"

canUse2DFastPath :: SymDim -> SymDim -> [ViewRef] -> Bool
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

ptrWithOffset :: String -> SymDim -> String
ptrWithOffset base off
  | sdIsZero off = base
  | otherwise = "(" ++ base ++ " + " ++ cCastSz off ++ ")"

emitNodeC ::
  IM.IntMap Int ->
  MathFlags ->
  (NodeId -> DType) ->
  (NodeId -> BufferLoc) ->
  (NodeId -> String) ->
  (NodeId -> String) ->
  IRNode ->
  [String]
emitNodeC hints mf dtOf locOf srcPtr dstPtr n =
  let outDt = nodeDType n
      outStTy = cStorageTypeCPU outDt
      compDt = computeDType outDt
      compTy = cTypeName compDt
      dst = dstPtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
   in case nodeOp n of
        (OpInput _; OpConst _) -> []
        OpView (ViewRef src lay)
          | sdIsZero sz || locOf (nodeId n) == locOf src -> []
          | isContiguousLayout sz lay ->
              let cpy =
                    "memcpy("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (srcPtr src) (layOffset lay)
                      ++ ", "
                      ++ cCastSz sz
                      ++ " * sizeof("
                      ++ outStTy
                      ++ "));"
               in [ "  { /* %" ++ nidStr ++ " contiguous view copy */",
                    if sdIsPos sz then "    " ++ cpy else "    if (" ++ cSz sz ++ " > 0ULL) { " ++ cpy ++ " }",
                    "  }"
                  ]
          | [outR, outC] <- nodeDims n,
            Just (origM, origN) <- matchTransposeLayout outR outC lay ->
              let ompLine = ompParFor "    " " collapse(2)" (origM * origN) 65536
                  mE = cCastSz origM
                  nE = cCastSz origN
               in [ "  { /* %" ++ nidStr ++ " transpose */",
                    "    const " ++ outStTy ++ "* restrict src = " ++ srcPtr src ++ ";",
                    "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
                    "    const size_t BLK = 32;",
                    ompLine,
                    "    for (size_t jb = 0; jb < " ++ nE ++ "; jb += BLK) {",
                    "      for (size_t ib = 0; ib < " ++ mE ++ "; ib += BLK) {",
                    "        size_t jend = jb + BLK < " ++ nE ++ " ? jb + BLK : " ++ nE ++ ";",
                    "        size_t iend = ib + BLK < " ++ mE ++ " ? ib + BLK : " ++ mE ++ ";",
                    "        for (size_t j = jb; j < jend; ++j) {",
                    "          for (size_t i = ib; i < iend; ++i) {",
                    "            dst[j + " ++ nE ++ " * i] = src[i + " ++ mE ++ " * j];",
                    "          }",
                    "        }",
                    "      }",
                    "    }",
                    "  }"
                  ]
          | isScalarLayout lay ->
              let pragma = ompParForSimd "    " sz 65536
               in [ "  { /* %" ++ nidStr ++ " scalar broadcast view */",
                    "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
                    "    if (" ++ cSz sz ++ " > 0ULL) {",
                    "      const " ++ outStTy ++ " val = (" ++ srcPtr src ++ ")[" ++ cSz (layOffset lay) ++ "];",
                    pragma,
                    "      for (size_t i = 0; i < " ++ cCastSz sz ++ "; ++i) {",
                    "        dst[i] = val;",
                    "      }",
                    "    }",
                    "  }"
                  ]
          | [m, n'] <- nodeDims n,
            Just off <- isBroadcastRow2D m n' lay ->
              let ompB = ompParFor "    " "" (m * n') 65536
                  mE = cCastSz m
                  nE = cCastSz n'
               in [ "  { /* %" ++ nidStr ++ " broadcast_row view */",
                    "    const " ++ outStTy ++ "* restrict src = " ++ ptrWithOffset (srcPtr src) off ++ ";",
                    "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
                    ompB,
                    "    for (size_t j = 0; j < " ++ nE ++ "; ++j) {",
                    "      const " ++ outStTy ++ " val = src[j];",
                    "      " ++ outStTy ++ "* restrict col = dst + j * " ++ mE ++ ";",
                    "      #pragma omp simd",
                    "      for (size_t i = 0; i < " ++ mE ++ "; ++i) {",
                    "        col[i] = val;",
                    "      }",
                    "    }",
                    "  }"
                  ]
          | [m, n'] <- nodeDims n,
            Just off <- isBroadcastCol2D m n' lay ->
              let ompB = ompParFor "    " "" (m * n') 65536
                  mE = cCastSz m
                  nE = cCastSz n'
               in [ "  { /* %" ++ nidStr ++ " broadcast_col view */",
                    "    const " ++ outStTy ++ "* restrict src = " ++ ptrWithOffset (srcPtr src) off ++ ";",
                    "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
                    ompB,
                    "    for (size_t j = 0; j < " ++ nE ++ "; ++j) {",
                    "      if (" ++ cSz m ++ " > 0ULL) memcpy(dst + j * " ++ mE ++ ", src, " ++ mE ++ " * sizeof(" ++ outStTy ++ "));",
                    "    }",
                    "  }"
                  ]
          | otherwise ->
              let pragma = ompParForSimd "    " sz 65536
               in [ "  { /* %" ++ nidStr ++ " layout view */",
                    "    const " ++ outStTy ++ "* restrict src = " ++ srcPtr src ++ ";",
                    "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
                    pragma,
                    "    for (size_t i = 0; i < " ++ cCastSz sz ++ "; ++i) {",
                    "      dst[i] = src[" ++ emitLayoutIndexC "i" lay ++ "];",
                    "    }",
                    "  }"
                  ]
        OpMapReduce _ _ Nothing | sdIsZero sz -> []
        OpMapReduce xs blk Nothing ->
          let ompThresh = if blockHasTranscendental blk then 16384 else 65536
              hasInPlaceAlias = any (\vr -> locOf (vrNode vr) == locOf (nodeId n)) xs
              rQual = if hasInPlaceAlias then "" else " restrict"
              argDt i = dtOf (vrNode (xs !! i))
              argStTy i = cStorageTypeCPU (argDt i)
              loadArg i expr = cLoadToComputeCPU (argDt i) compDt expr
              argDecls =
                [ "    const " ++ argStTy i ++ "*" ++ rQual ++ " a" ++ show i ++ " = " ++ srcPtr (vrNode vr) ++ ";"
                | (i, vr) <- zip [0 :: Int ..] xs
                ]
              scalarHoists =
                [ "    const " ++ compTy ++ " s" ++ show i ++ " = " ++ loadArg i ("a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "]") ++ ";"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
              wrapNonEmpty stmts =
                if sdIsPos sz || null scalarHoists
                  then stmts
                  else ["  if (" ++ cSz sz ++ " > 0ULL) {"] ++ map ("  " ++) stmts ++ ["  }"]
           in wrapNonEmpty $ case nodeDims n of
                [m, n']
                  | canUse2DFastPath m n' xs ->
                      let ompOuter = ompParFor "    " "" sz ompThresh
                          mE = cCastSz m
                          nE = cCastSz n'
                          colHoists =
                            concat
                              [ case isBroadcastRow2D m n' (vrLayout vr) of
                                  Just off ->
                                    [ "      const "
                                        ++ compTy
                                        ++ " b"
                                        ++ show i
                                        ++ " = "
                                        ++ loadArg i ("a" ++ show i ++ "[" ++ (if sdIsZero off then "j" else cSz off ++ " + j") ++ "]")
                                        ++ ";"
                                    ]
                                  Nothing
                                    | isIdentityLayout sz (vrLayout vr) ->
                                        ["      const " ++ argStTy i ++ "*" ++ rQual ++ " c" ++ show i ++ " = a" ++ show i ++ " + j * " ++ mE ++ ";"]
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
                                        loadArg i ("a" ++ show i ++ "[" ++ (if sdIsZero off then "i" else cSz off ++ " + i") ++ "]")
                                      Nothing -> loadArg i ("c" ++ show i ++ "[i]")
                          innerBody = emitBlockBodyC mf outDt compDt compTy "        " ("(i + j * " ++ mE ++ ")") argExpr2D "dst_col[i]" blk
                       in ["  { /* %" ++ nidStr ++ " elementwise (2D fused broadcast) */"]
                            ++ argDecls
                            ++ ["    " ++ outStTy ++ "*" ++ rQual ++ " dst = " ++ dst ++ ";"]
                            ++ scalarHoists
                            ++ [ ompOuter,
                                 "    for (size_t j = 0; j < " ++ nE ++ "; ++j) {",
                                 "      " ++ outStTy ++ "*" ++ rQual ++ " dst_col = dst + j * " ++ mE ++ ";"
                               ]
                            ++ colHoists
                            ++ [ "      #pragma omp simd",
                                 "      for (size_t i = 0; i < " ++ mE ++ "; ++i) {"
                               ]
                            ++ innerBody
                            ++ [ "      }",
                                 "    }",
                                 "  }"
                               ]
                _ ->
                  let pragma = ompParForSimd "    " sz ompThresh
                      argExpr1D i =
                        let lay = vrLayout (xs !! i)
                         in if isScalarLayout lay
                              then "s" ++ show i
                              else loadArg i ("a" ++ show i ++ "[" ++ emitLayoutIndexC "i" lay ++ "]")
                      loopBody = emitBlockBodyC mf outDt compDt compTy "      " "i" argExpr1D "dst[i]" blk
                   in ["  { /* %" ++ nidStr ++ " elementwise */"]
                        ++ argDecls
                        ++ ["    " ++ outStTy ++ "*" ++ rQual ++ " dst = " ++ dst ++ ";"]
                        ++ scalarHoists
                        ++ [ pragma,
                             "    for (size_t i = 0; i < " ++ cCastSz sz ++ "; ++i) {"
                           ]
                        ++ loopBody
                        ++ [ "    }",
                             "  }"
                           ]
        OpMapReduce _ _ (Just _) | sdIsZero sz -> []
        OpMapReduce _ _ (Just (ReduceSpec _ rlen)) | sdIsZero rlen ->
          [ "  { /* %" ++ nidStr ++ " reduce (empty) */",
            "    if (" ++ cSz sz ++ " > 0ULL) memset(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));",
            "  }"
          ]
        OpMapReduce xs blk (Just (ReduceSpec rop rlen)) ->
          emitMapReduceCPU hints mf outDt outStTy compDt compTy dtOf srcPtr dst nidStr sz xs blk rop rlen
        OpArgExtremum isMax vr rlen ->
          emitArgExtremumCPU dtOf srcPtr dst nidStr sz isMax vr rlen
        OpContract cs ->
          emitContractCPU hints mf outDt outStTy compDt compTy locOf srcPtr dst nidStr cs
        OpScatter bg ps ->
          emitScatterCPU outDt outStTy srcPtr dst nidStr sz bg ps
        OpGather gs ->
          emitGatherCPU outDt outStTy srcPtr dst nidStr sz gs
        OpScatterAdd gs ->
          emitScatterAddCPU outDt outStTy srcPtr dst nidStr sz gs

emitArgExtremumCPU ::
  (NodeId -> DType) ->
  (NodeId -> String) ->
  String ->
  String ->
  SymDim ->
  Bool ->
  ViewRef ->
  SymDim ->
  [String]
emitArgExtremumCPU dtOf srcPtr dst nidStr sz isMax (ViewRef srcId lay) rlen
  | sdIsZero sz || sdIsZero rlen = []
  | otherwise =
      let srcDt = dtOf srcId
          srcStTy = cStorageTypeCPU srcDt
          vCompDt = computeDType srcDt
          vCompTy = cTypeName vCompDt
          cmpOp = if isMax then ">" else "<"
          rlenE = cCastSz rlen
          loadAt idxVar =
            let raw =
                  if isScalarLayout lay
                    then "src[" ++ cSz (layOffset lay) ++ "]"
                    else "src[" ++ emitLayoutIndexC idxVar lay ++ "]"
             in cLoadToComputeCPU srcDt vCompDt raw
          ompOuter =
            case (sdAsConst sz, sdAsConst rlen) of
              (Just cSzI, Just cRlI) ->
                if cSzI * cRlI >= 16384 && cSzI >= 4
                  then "      #pragma omp parallel for schedule(static)"
                  else ""
              _ ->
                "      #pragma omp parallel for schedule(static) if(" ++ cSz (sz * rlen) ++ " >= 16384ULL && " ++ cSz sz ++ " >= 4ULL)"
       in [ "  { /* %" ++ nidStr ++ (if isMax then " argmax_axis" else " argmin_axis") ++ " */",
            "    const " ++ srcStTy ++ "* restrict src = " ++ srcPtr srcId ++ ";",
            "    int64_t* restrict dst = " ++ dst ++ ";",
            "    if (" ++ cSz sz ++ " > 0ULL && " ++ cSz rlen ++ " > 0ULL) {",
            ompOuter,
            "      for (size_t o = 0; o < " ++ cCastSz sz ++ "; ++o) {",
            "        const size_t base = o * " ++ rlenE ++ ";",
            "        " ++ vCompTy ++ " best_val = " ++ loadAt "base" ++ ";",
            "        int64_t best_idx = 0LL;",
            "        for (size_t r = 1; r < " ++ rlenE ++ "; ++r) {",
            "          const size_t idx = base + r;",
            "          const " ++ vCompTy ++ " v = " ++ loadAt "idx" ++ ";",
            "          if (v " ++ cmpOp ++ " best_val) { best_val = v; best_idx = (int64_t)r; }",
            "        }",
            "        dst[o] = best_idx;",
            "      }",
            "    }",
            "  }"
          ]

emitMapReduceCPU ::
  IM.IntMap Int ->
  MathFlags ->
  DType ->
  String ->
  DType ->
  String ->
  (NodeId -> DType) ->
  (NodeId -> String) ->
  String ->
  String ->
  SymDim ->
  [ViewRef] ->
  ScalarBlock ->
  ReduceOp ->
  SymDim ->
  [String]
emitMapReduceCPU hints mf outDt outStTy compDt compTy dtOf srcPtr dst nidStr sz xs blk rop rlen
  -- Fast path for direct contiguous F32/F64 sumAll (preserves shared deterministic pairwise helper)
  | sdIsOne sz,
    rop == RedSum,
    [ViewRef dep lay] <- xs,
    isIdentityLayout rlen lay,
    ScalarBlock [] (SArg 0) <- blk,
    (outDt == F32 || outDt == F64),
    dtOf dep == outDt,
    allowReassoc mf =
      let fn = case outDt of
            F32 -> "htensor_sum_det_f32"
            F64 -> "htensor_sum_det_f64"
            _ -> error "unreachable"
       in [ "  { /* %" ++ nidStr ++ " sum_all (deterministic pairwise) */",
            "    (" ++ dst ++ ")[0] = " ++ fn ++ "(" ++ srcPtr dep ++ ", " ++ cCastSz rlen ++ ");",
            "  }"
          ]
  | otherwise =
      let argDt i = dtOf (vrNode (xs !! i))
          argStTy i = cStorageTypeCPU (argDt i)
          loadArg i expr = cLoadToComputeCPU (argDt i) compDt expr
          storeRes expr = cStoreFromComputeCPU outDt compDt expr
          argDecls =
            [ "    const " ++ argStTy i ++ "* restrict a" ++ show i ++ " = " ++ srcPtr (vrNode vr) ++ ";"
            | (i, vr) <- zip [0 :: Int ..] xs
            ]
          scalarHoists =
            [ "    const " ++ compTy ++ " s" ++ show i ++ " = " ++ loadArg i ("a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "]") ++ ";"
            | (i, vr) <- zip [0 :: Int ..] xs,
              isScalarLayout (vrLayout vr)
            ]
          argAt idxVar i =
            let lay = vrLayout (xs !! i)
             in if isScalarLayout lay
                  then "s" ++ show i
                  else loadArg i ("a" ++ show i ++ "[" ++ emitLayoutIndexC idxVar lay ++ "]")
          comb = emitReduceCombineC mf compDt rop
          zero = cZeroLit compDt
          rlenHint = evalSymDimHint hints defaultDimHint rlen
       in if sdIsOne sz
            then case rop of
              RedSum
                | compDt == I64 ->
                    let pragma =
                          case sdAsConst rlen of
                            Just c ->
                              if c >= 65536
                                then "    #pragma omp parallel for reduction(+:acc) schedule(static)"
                                else "    #pragma omp simd reduction(+:acc)"
                            Nothing ->
                              "    #pragma omp parallel for reduction(+:acc) schedule(static) if(" ++ cSz rlen ++ " >= 65536ULL)"
                        evalBody = emitBlockValC mf compDt compTy "      " "i" (argAt "i") "v" blk
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (i64) */"]
                          ++ argDecls
                          ++ scalarHoists
                          ++ [ "    " ++ compTy ++ " acc = " ++ zero ++ ";",
                               pragma,
                               "    for (size_t i = 0; i < " ++ cCastSz rlen ++ "; ++i) {"
                             ]
                          ++ evalBody
                          ++ [ "      acc += v;",
                               "    }",
                               "    (" ++ dst ++ ")[0] = " ++ storeRes "acc" ++ ";",
                               "  }"
                             ]
                | allowReassoc mf ->
                    let emitLane indent idxExpr accName =
                          [indent ++ "{"]
                            ++ emitBlockValC mf compDt compTy (indent ++ "  ") idxExpr (argAt idxExpr) "v" blk
                            ++ [indent ++ "  " ++ accName ++ " += v;", indent ++ "}"]
                        unrolled8 =
                          concat
                            [ emitLane "        " ("(i + " ++ show lane ++ "ULL)") ("p" ++ show lane)
                            | lane <- [0 :: Int .. 7]
                            ]
                        tailLanes =
                          concat
                            [ [ "      if (i + " ++ show lane ++ "ULL < bend) {" ]
                                ++ emitBlockValC mf compDt compTy "        " ("(i + " ++ show lane ++ "ULL)") (argAt ("(i + " ++ show lane ++ "ULL)")) "v" blk
                                ++ [ "        p" ++ show lane ++ " += v;", "      }" ]
                            | lane <- [0 :: Int .. 6]
                            ]
                        bodyLines =
                          argDecls
                            ++ scalarHoists
                            ++ [ "    const size_t LEN = " ++ cCastSz rlen ++ ";",
                                 "    if (LEN == 0ULL) { (" ++ dst ++ ")[0] = " ++ storeRes zero ++ "; } else {",
                                 "    const size_t BLK = 1024ULL;",
                                 "    size_t nblocks = (LEN + BLK - 1ULL) / BLK;",
                                 "    " ++ compTy ++ " stack_buf[256];",
                                 "    " ++ compTy ++ "* partials = (nblocks <= 256ULL) ? stack_buf : (" ++ compTy ++ "*)malloc(nblocks * sizeof(" ++ compTy ++ "));",
                                 "    #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)",
                                 "    for (size_t b = 0; b < nblocks; ++b) {",
                                 "      size_t off = b * BLK;",
                                 "      size_t bend = (off + BLK < LEN) ? (off + BLK) : LEN;",
                                 "      " ++ compTy ++ " p0 = " ++ zero ++ ", p1 = " ++ zero ++ ", p2 = " ++ zero ++ ", p3 = " ++ zero ++ ";",
                                 "      " ++ compTy ++ " p4 = " ++ zero ++ ", p5 = " ++ zero ++ ", p6 = " ++ zero ++ ", p7 = " ++ zero ++ ";",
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
                                 "    (" ++ dst ++ ")[0] = " ++ storeRes "partials[0]" ++ ";",
                                 "    if (partials != stack_buf) free(partials);",
                                 "    }"
                               ]
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (deterministic pairwise) */"]
                          ++ bodyLines
                          ++ ["  }"]
                | otherwise ->
                    let evalBody = emitBlockValC mf compDt compTy "      " "i" (argAt "i") "v" blk
                     in ["  { /* %" ++ nidStr ++ " fused sum_all (strict sequential) */"]
                          ++ argDecls
                          ++ [ "    " ++ compTy ++ " acc = " ++ zero ++ ";",
                               "    if (" ++ cSz rlen ++ " > 0ULL) {"
                             ]
                          ++ scalarHoists
                          ++ [ "    for (size_t i = 0; i < " ++ cCastSz rlen ++ "; ++i) {"
                             ]
                          ++ evalBody
                          ++ [ "      acc += v;",
                               "    }",
                               "    }",
                               "    (" ++ dst ++ ")[0] = " ++ storeRes "acc" ++ ";",
                               "  }"
                             ]
              _ ->
                let evalInit = emitBlockValC mf compDt compTy "      " "off" (argAt "off") "acc" blk
                    evalStep = emitBlockValC mf compDt compTy "        " "i" (argAt "i") "v" blk
                 in ["  { /* %" ++ nidStr ++ " fused extremum_all */"]
                      ++ argDecls
                      ++ scalarHoists
                      ++ [ "    const size_t LEN = " ++ cCastSz rlen ++ ";",
                           "    const size_t BLK = 1024ULL;",
                           "    size_t nblocks = (LEN + BLK - 1ULL) / BLK;",
                           "    " ++ compTy ++ " stack_buf[256];",
                           "    " ++ compTy ++ "* partials = (nblocks <= 256ULL) ? stack_buf : (" ++ compTy ++ "*)malloc(nblocks * sizeof(" ++ compTy ++ "));",
                           "    #pragma omp parallel for schedule(static) if(nblocks >= 16ULL)",
                           "    for (size_t b = 0; b < nblocks; ++b) {",
                           "      size_t off = b * BLK;",
                           "      size_t bend = (off + BLK < LEN) ? (off + BLK) : LEN;"
                         ]
                      ++ evalInit
                      ++ [ "      " ++ compTy ++ " bacc = acc;",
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
                           "    (" ++ dst ++ ")[0] = " ++ storeRes "partials[0]" ++ ";",
                           "    if (partials != stack_buf) free(partials);",
                           "  }"
                         ]
            else
              -- Axis reduction (sz != 1): canonical idx = r + rlen * o
              let ompOuter =
                    case (sdAsConst sz, sdAsConst rlen) of
                      (Just cSzI, Just cRlI) ->
                        if cSzI * cRlI >= 16384 && cSzI >= 4
                          then "    #pragma omp parallel for schedule(static)"
                          else ""
                      _ ->
                        "    #pragma omp parallel for schedule(static) if(" ++ cSz (sz * rlen) ++ " >= 16384ULL && " ++ cSz sz ++ " >= 4ULL)"
                  rlenE = cCastSz rlen
                  innerLines = case rop of
                    RedSum
                      | compDt /= I64 && allowReassoc mf && rlenHint >= 16 ->
                          let emitAxisLane indent idxExpr accName =
                                [indent ++ "{"]
                                  ++ emitBlockValC mf compDt compTy (indent ++ "  ") idxExpr (argAt idxExpr) "v" blk
                                  ++ [indent ++ "  " ++ accName ++ " += v;", indent ++ "}"]
                              unrolledAxis8 =
                                concat
                                  [ emitAxisLane "        " ("(base + r + " ++ show lane ++ "ULL)") ("p" ++ show lane)
                                  | lane <- [0 :: Int .. 7]
                                  ]
                              tailAxisLanes =
                                concat
                                  [ [ "      if (r + " ++ show lane ++ "ULL < " ++ rlenE ++ ") {" ]
                                      ++ emitBlockValC mf compDt compTy "        " ("(base + r + " ++ show lane ++ "ULL)") (argAt ("(base + r + " ++ show lane ++ "ULL)")) "v" blk
                                      ++ [ "        p" ++ show lane ++ " += v;", "      }" ]
                                  | lane <- [0 :: Int .. 6]
                                  ]
                           in [ "      " ++ compTy ++ " p0 = " ++ zero ++ ", p1 = " ++ zero ++ ", p2 = " ++ zero ++ ", p3 = " ++ zero ++ ";",
                                "      " ++ compTy ++ " p4 = " ++ zero ++ ", p5 = " ++ zero ++ ", p6 = " ++ zero ++ ", p7 = " ++ zero ++ ";",
                                "      size_t r = 0;",
                                "      for (; r + 8ULL <= " ++ rlenE ++ "; r += 8ULL) {"
                              ]
                                ++ unrolledAxis8
                                ++ ["      }"]
                                ++ tailAxisLanes
                                ++ ["      dst[o] = " ++ storeRes "(((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)))" ++ ";"]
                      | otherwise ->
                          let evalBody = emitBlockValC mf compDt compTy "        " "idx" (argAt "idx") "v" blk
                           in [ "      " ++ compTy ++ " acc = " ++ zero ++ ";",
                                "      for (size_t r = 0; r < " ++ rlenE ++ "; ++r) {",
                                "        const size_t idx = base + r;"
                              ]
                                ++ evalBody
                                ++ [ "        acc += v;",
                                     "      }",
                                     "      dst[o] = " ++ storeRes "acc" ++ ";"
                                   ]
                    _ ->
                      let evalFirst = emitBlockValC mf compDt compTy "      " "base" (argAt "base") "v0" blk
                          evalRest = emitBlockValC mf compDt compTy "        " "idx" (argAt "idx") "v" blk
                       in evalFirst
                            ++ [ "      " ++ compTy ++ " acc = v0;",
                                 "      for (size_t r = 1; r < " ++ rlenE ++ "; ++r) {",
                                 "        const size_t idx = base + r;"
                               ]
                            ++ evalRest
                            ++ [ "        acc = " ++ comb "acc" "v" ++ ";",
                                 "      }",
                                 "      dst[o] = " ++ storeRes "acc" ++ ";"
                               ]
                  blockBody =
                    [ "  { /* %" ++ nidStr ++ " fused reduce_axis */",
                      "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";"
                    ]
                      ++ argDecls
                      ++ [ "    if (" ++ cSz sz ++ " > 0ULL) {"
                         ]
                      ++ ( if sdIsPos rlen
                             then
                               scalarHoists
                                 ++ [ ompOuter,
                                      "    for (size_t o = 0; o < " ++ cCastSz sz ++ "; ++o) {",
                                      "      const size_t base = o * " ++ rlenE ++ ";"
                                    ]
                                 ++ innerLines
                                 ++ ["    }"]
                             else
                               [ "    if (" ++ cSz rlen ++ " == 0ULL) {",
                                 "      memset(dst, 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));",
                                 "    } else {"
                               ]
                                 ++ scalarHoists
                                 ++ [ ompOuter,
                                      "    for (size_t o = 0; o < " ++ cCastSz sz ++ "; ++o) {",
                                      "      const size_t base = o * " ++ rlenE ++ ";"
                                    ]
                                 ++ innerLines
                                 ++ ["    }", "    }"]
                         )
                      ++ ["    }", "  }"]
               in blockBody

emitContractCPU ::
  IM.IntMap Int ->
  MathFlags ->
  DType ->
  String ->
  DType ->
  String ->
  (NodeId -> BufferLoc) ->
  (NodeId -> String) ->
  String ->
  String ->
  ContractSpec ->
  [String]
emitContractCPU hints mf outDt outStTy compDt compTy locOf srcPtr dst nidStr cs
  | sdIsZero batch || sdIsZero m || sdIsZero n' = []
  | sdIsZero k =
      case ctC cs of
        Nothing ->
          [ "  { /* %" ++ nidStr ++ " zero-k gemm */",
            "    if (" ++ cSz (batch * m * n') ++ " > 0ULL) memset(" ++ dst ++ ", 0, " ++ cCastSz (batch * m * n') ++ " * sizeof(" ++ outStTy ++ "));",
            "  }"
          ]
        Just (ViewRef cId cLay) ->
          let cLoad = cLoadToComputeCPU outDt compDt "Csrc[i]"
              cExpr = cLiteral compDt (ctBeta cs) ++ " * " ++ cLoad
           in [ "  { /* %" ++ nidStr ++ " zero-k gemm with accum */",
                "    const " ++ outStTy ++ "* " ++ (if locOf cId == locOf (read nidStr) then "" else "restrict ") ++ "Csrc = " ++ ptrWithOffset (srcPtr cId) (layOffset cLay) ++ ";",
                "    " ++ outStTy ++ "* Cdst = " ++ dst ++ ";",
                "    for (size_t i = 0; i < " ++ cCastSz (batch * m * n') ++ "; ++i) {",
                "      Cdst[i] = " ++ cStoreFromComputeCPU outDt compDt cExpr ++ ";",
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
          aBase = ptrWithOffset (srcPtr (vrNode (ctA cs))) offA
          bBase = ptrWithOffset (srcPtr (vrNode (ctB cs))) offB
          totalElems = batch * m * n'
          selfNid = read nidStr :: NodeId
          prepC = case ctC cs of
            Nothing -> []
            Just (ViewRef cId cLay)
              | locOf cId == locOf selfNid && sdIsZero (layOffset cLay) -> []
              | otherwise ->
                  [ "    memcpy("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (srcPtr cId) (layOffset cLay)
                      ++ ", "
                      ++ cCastSz totalElems
                      ++ " * sizeof("
                      ++ outStTy
                      ++ "));"
                  ]
          alphaStr = cLiteral compDt (ctAlpha cs)
          betaStr = case ctC cs of
            Nothing -> cZeroLit compDt
            Just _ -> cLiteral compDt (ctBeta cs)
          mH = fromIntegral (evalSymDimHint hints defaultDimHint m) :: Integer
          kH = fromIntegral (evalSymDimHint hints defaultDimHint k) :: Integer
          nH = fromIntegral (evalSymDimHint hints defaultDimHint n') :: Integer
          flops = mH * kH * nH
          isStaticAll = sdAsConst m /= Nothing && sdAsConst k /= Nothing && sdAsConst n' /= Nothing
          useBlas = outDt /= I64 && (not isStaticAll || flops >= 2048)
          cTa = if ta then "CblasTrans" else "CblasNoTrans"
          cTb = if tb then "CblasTrans" else "CblasNoTrans"
          ldc = sdMax1 m
          rawAElem =
            if ta
              then "Ab[p + " ++ cCastSz lda ++ " * i]"
              else "Ab[i + " ++ cCastSz lda ++ " * p]"
          rawBElem =
            if tb
              then "Bb[j + " ++ cCastSz ldb ++ " * p]"
              else "Bb[p + " ++ cCastSz ldb ++ " * j]"
          aElem = cLoadToComputeCPU outDt compDt rawAElem
          bElem = cLoadToComputeCPU outDt compDt rawBElem
          ompInline =
            if not (sdIsOne batch)
              then "    #pragma omp parallel for schedule(static) if(" ++ cSz batch ++ " >= 2ULL)"
              else
                if flops >= 65536
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
          gemmReducePragma =
            if outDt == I64 || allowReassoc mf
              then ["          #pragma omp simd reduction(+:acc)"]
              else []
          scaledAcc =
            if isOneLit (ctAlpha cs)
              then "acc"
              else "(" ++ alphaStr ++ " * acc)"
          writeElem = case ctC cs of
            Nothing ->
              "Cb[i + " ++ cCastSz m ++ " * j] = " ++ cStoreFromComputeCPU outDt compDt scaledAcc ++ ";"
            Just _ ->
              let cVal = cLoadToComputeCPU outDt compDt ("Cb[i + " ++ cCastSz m ++ " * j]")
                  betaTerm =
                    if isOneLit (ctBeta cs)
                      then cVal
                      else "(" ++ betaStr ++ " * " ++ cVal ++ ")"
               in "Cb[i + " ++ cCastSz m ++ " * j] = " ++ cStoreFromComputeCPU outDt compDt (scaledAcc ++ " + " ++ betaTerm) ++ ";"
          coreBody
            | useBlas && isHalfDType outDt =
                let mE = cCastSz m
                    kE = cCastSz k
                    nE = cCastSz n'
                    mkE = "(" ++ mE ++ " * " ++ kE ++ ")"
                    knE = "(" ++ kE ++ " * " ++ nE ++ ")"
                    mnE = "(" ++ mE ++ " * " ++ nE ++ ")"
                    unpackC = case ctC cs of
                      Nothing -> []
                      Just _ ->
                        [ "      for (size_t idx = 0; idx < " ++ mnE ++ "; ++idx) fC[idx] = " ++ cLoadToComputeCPU outDt F32 "Cb[idx]" ++ ";"
                        ]
                 in prepC
                      ++ [ "    const uint16_t* restrict A = " ++ aBase ++ ";",
                           "    const uint16_t* restrict B = " ++ bBase ++ ";",
                           "    uint16_t* restrict C = " ++ dst ++ ";",
                           "    const int htensor_par_batch = (" ++ cSz batch ++ " >= 2ULL) && ((" ++ cSz batch ++ " >= 4ULL) || (" ++ mkE ++ " * " ++ nE ++ " < 262144ULL));",
                           "    #ifdef OPENBLAS_VERSION",
                           "    const int htensor_prev_blas_threads = openblas_get_num_threads();",
                           "    if (htensor_par_batch && htensor_prev_blas_threads > 1) openblas_set_num_threads(1);",
                           "    #endif",
                           if not (sdIsOne batch) then "    #pragma omp parallel for schedule(static) if(htensor_par_batch)" else "    (void)htensor_par_batch;",
                           "    for (size_t b = 0; b < " ++ cCastSz batch ++ "; ++b) {",
                           "      const uint16_t* restrict Ab = A + b * " ++ cCastSz strideA ++ ";",
                           "      const uint16_t* restrict Bb = B + b * " ++ cCastSz strideB ++ ";",
                           "      uint16_t* restrict Cb = C + b * " ++ mnE ++ ";",
                           "      const size_t need = " ++ mkE ++ " + " ++ knE ++ " + " ++ mnE ++ ";",
                           "      float stack_ws[1024];",
                           "      float* ws = (need <= 1024ULL) ? stack_ws : (float*)malloc(need * sizeof(float));",
                           "      float* fA = ws;",
                           "      float* fB = ws + " ++ mkE ++ ";",
                           "      float* fC = fB + " ++ knE ++ ";",
                           "      for (size_t p = 0; p < " ++ kE ++ "; ++p) {",
                           "        for (size_t i = 0; i < " ++ mE ++ "; ++i) {",
                           "          fA[i + " ++ mE ++ " * p] = " ++ aElem ++ ";",
                           "        }",
                           "      }",
                           "      for (size_t j = 0; j < " ++ nE ++ "; ++j) {",
                           "        for (size_t p = 0; p < " ++ kE ++ "; ++p) {",
                           "          fB[p + " ++ kE ++ " * j] = " ++ bElem ++ ";",
                           "        }",
                           "      }"
                         ]
                      ++ unpackC
                      ++ [ "      cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, "
                             ++ cBlasInt m
                             ++ ", "
                             ++ cBlasInt n'
                             ++ ", "
                             ++ cBlasInt k
                             ++ ", "
                             ++ alphaStr
                             ++ ", fA, "
                             ++ cBlasInt ldc
                             ++ ", fB, "
                             ++ cBlasInt (sdMax1 k)
                             ++ ", "
                             ++ betaStr
                             ++ ", fC, "
                             ++ cBlasInt ldc
                             ++ ");",
                           "      for (size_t idx = 0; idx < " ++ mnE ++ "; ++idx) Cb[idx] = " ++ cStoreFromComputeCPU outDt F32 "fC[idx]" ++ ";",
                           "      if (ws != stack_ws) free(ws);",
                           "    }",
                           "    #ifdef OPENBLAS_VERSION",
                           "    if (htensor_par_batch && htensor_prev_blas_threads > 1) openblas_set_num_threads(htensor_prev_blas_threads);",
                           "    #endif"
                         ]
            | useBlas =
                let blasFn = case outDt of
                      F32 -> "cblas_sgemm"
                      F64 -> "cblas_dgemm"
                      _ -> error "unreachable: direct BLAS only for F32/F64"
                 in if sdIsOne batch
                      then
                        prepC
                          ++ [ "    "
                                 ++ blasFn
                                 ++ "(CblasColMajor, "
                                 ++ cTa
                                 ++ ", "
                                 ++ cTb
                                 ++ ", "
                                 ++ cBlasInt m
                                 ++ ", "
                                 ++ cBlasInt n'
                                 ++ ", "
                                 ++ cBlasInt k
                                 ++ ", "
                                 ++ alphaStr
                                 ++ ", "
                                 ++ aBase
                                 ++ ", "
                                 ++ cBlasInt lda
                                 ++ ", "
                                 ++ bBase
                                 ++ ", "
                                 ++ cBlasInt ldb
                                 ++ ", "
                                 ++ betaStr
                                 ++ ", "
                                 ++ dst
                                 ++ ", "
                                 ++ cBlasInt ldc
                                 ++ ");"
                             ]
                      else
                        prepC
                          ++ [ "    const int htensor_par_batch = (" ++ cSz batch ++ " >= 2ULL) && ((" ++ cSz batch ++ " >= 4ULL) || (" ++ cCastSz (m * k * n') ++ " < 262144ULL));",
                               "    #ifdef OPENBLAS_VERSION",
                               "    const int htensor_prev_blas_threads = openblas_get_num_threads();",
                               "    if (htensor_par_batch && htensor_prev_blas_threads > 1) openblas_set_num_threads(1);",
                               "    #endif",
                               "    #pragma omp parallel for schedule(static) if(htensor_par_batch)",
                               "    for (size_t b = 0; b < " ++ cCastSz batch ++ "; ++b) {",
                               "      "
                                 ++ blasFn
                                 ++ "(CblasColMajor, "
                                 ++ cTa
                                 ++ ", "
                                 ++ cTb
                                 ++ ", "
                                 ++ cBlasInt m
                                 ++ ", "
                                 ++ cBlasInt n'
                                 ++ ", "
                                 ++ cBlasInt k
                                 ++ ", "
                                 ++ alphaStr
                                 ++ ", "
                                 ++ aBase
                                 ++ " + b * "
                                 ++ cCastSz strideA
                                 ++ ", "
                                 ++ cBlasInt lda
                                 ++ ", "
                                 ++ bBase
                                 ++ " + b * "
                                 ++ cCastSz strideB
                                 ++ ", "
                                 ++ cBlasInt ldb
                                 ++ ", "
                                 ++ betaStr
                                 ++ ", "
                                 ++ dst
                                 ++ " + b * "
                                 ++ cCastSz (m * n')
                                 ++ ", "
                                 ++ cBlasInt ldc
                                 ++ ");",
                               "    }",
                               "    #ifdef OPENBLAS_VERSION",
                               "    if (htensor_par_batch && htensor_prev_blas_threads > 1) openblas_set_num_threads(htensor_prev_blas_threads);",
                               "    #endif"
                             ]
            | otherwise =
                prepC
                  ++ [ "    const " ++ outStTy ++ "* restrict A = " ++ aBase ++ ";",
                       "    const " ++ outStTy ++ "* restrict B = " ++ bBase ++ ";",
                       "    " ++ outStTy ++ "* restrict C = " ++ dst ++ ";",
                       if not (sdIsOne batch) then ompInline else "",
                       "    for (size_t b = 0; b < " ++ cCastSz batch ++ "; ++b) {",
                       "      const " ++ outStTy ++ "* restrict Ab = A + b * " ++ cCastSz strideA ++ ";",
                       "      const " ++ outStTy ++ "* restrict Bb = B + b * " ++ cCastSz strideB ++ ";",
                       "      " ++ outStTy ++ "* restrict Cb = C + b * " ++ cCastSz (m * n') ++ ";",
                       if sdIsOne batch then ompInline else "",
                       "      for (size_t j = 0; j < " ++ cCastSz n' ++ "; ++j) {",
                       "        for (size_t i = 0; i < " ++ cCastSz m ++ "; ++i) {",
                       "          " ++ compTy ++ " acc = " ++ cZeroLit compDt ++ ";"
                     ]
                  ++ gemmReducePragma
                  ++ [ "          for (size_t p = 0; p < " ++ cCastSz k ++ "; ++p) {",
                       "            acc += " ++ aElem ++ " * " ++ bElem ++ ";",
                       "          }",
                       "          " ++ writeElem,
                       "        }",
                       "      }",
                       "    }"
                     ]
          guardedK =
            if sdIsPos k
              then coreBody
              else
                ( case ctC cs of
                    Nothing ->
                      [ "    if (" ++ cSz k ++ " == 0ULL) {",
                        "      memset(" ++ dst ++ ", 0, " ++ cCastSz totalElems ++ " * sizeof(" ++ outStTy ++ "));",
                        "    } else {"
                      ]
                    Just (ViewRef cId cLay) ->
                      let cLoad = cLoadToComputeCPU outDt compDt "Csrc[i]"
                          cExpr = betaStr ++ " * " ++ cLoad
                       in [ "    if (" ++ cSz k ++ " == 0ULL) {",
                            "      const " ++ outStTy ++ "* Csrc = " ++ ptrWithOffset (srcPtr cId) (layOffset cLay) ++ ";",
                            "      " ++ outStTy ++ "* Cdst = " ++ dst ++ ";",
                            "      for (size_t i = 0; i < " ++ cCastSz totalElems ++ "; ++i) { Cdst[i] = " ++ cStoreFromComputeCPU outDt compDt cExpr ++ "; }",
                            "    } else {"
                          ]
                )
                  ++ coreBody
                  ++ ["    }"]
          guardedOut =
            if sdIsPos totalElems
              then guardedK
              else ["    if (" ++ cSz totalElems ++ " > 0ULL) {"] ++ guardedK ++ ["    }"]
       in ["  { /* %" ++ nidStr ++ " gemm */"] ++ guardedOut ++ ["  }"]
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
  SymDim ->
  ScalarLit ->
  [ScatterPiece] ->
  [String]
emitScatterCPU outDt outStTy srcPtr dst nidStr sz bg ps
  | sdIsZero sz = []
  | otherwise =
      let covered = sum [symLayoutSize (spDstLayout p) | p <- ps]
          bgStmts
            | sdGe covered sz = []
            | isPosZeroLit bg || (outDt == I64 && isAnyZeroLit bg) =
                [ "    if (" ++ cSz sz ++ " > 0ULL) memset(dst, 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));"
                ]
            | otherwise =
                let pragma = ompParForSimd "    " sz 65536
                 in [ "    const " ++ outStTy ++ " bg_val = " ++ cStorageLitCPU outDt bg ++ ";",
                      pragma,
                      "    for (size_t i = 0; i < " ++ cCastSz sz ++ "; ++i) {",
                      "      dst[i] = bg_val;",
                      "    }"
                    ]
          pieceStmts = concatMap emitPiece (zip [0 :: Int ..] ps)
          emitPiece (pIdx, ScatterPiece (ViewRef srcId srcLay) dstLay) =
            let pSz = symLayoutSize dstLay
             in if sdIsZero pSz
                  then []
                  else
                    if isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay
                      then
                        let cpy =
                              "memcpy("
                                ++ ptrWithOffset "dst" (layOffset dstLay)
                                ++ ", "
                                ++ ptrWithOffset (srcPtr srcId) (layOffset srcLay)
                                ++ ", "
                                ++ cCastSz pSz
                                ++ " * sizeof("
                                ++ outStTy
                                ++ "));"
                         in [if sdIsPos pSz then "    " ++ cpy else "    if (" ++ cSz pSz ++ " > 0ULL) " ++ cpy]
                      else
                        let pragma = ompParForSimd "      " pSz 65536
                            srcVar = "src_p" ++ show pIdx
                            srcElem =
                              if isScalarLayout srcLay
                                then srcVar ++ "[" ++ cSz (layOffset srcLay) ++ "]"
                                else srcVar ++ "[" ++ emitLayoutIndexC "i" srcLay ++ "]"
                         in [ "    if (" ++ cSz pSz ++ " > 0ULL) {",
                              "      const " ++ outStTy ++ "* restrict " ++ srcVar ++ " = " ++ srcPtr srcId ++ ";",
                              pragma,
                              "      for (size_t i = 0; i < " ++ cCastSz pSz ++ "; ++i) {",
                              "        dst[" ++ emitLayoutIndexC "i" dstLay ++ "] = " ++ srcElem ++ ";",
                              "      }",
                              "    }"
                            ]
       in [ "  { /* %" ++ nidStr ++ " scatter */",
            "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";"
          ]
            ++ bgStmts
            ++ pieceStmts
            ++ ["  }"]

emitGatherCPU ::
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  SymDim ->
  GatherSpec ->
  [String]
emitGatherCPU outDt outStTy srcPtr dst nidStr sz gs
  | sdIsZero sz = []
  | sdIsZero (gsAxisLen gs) =
      [ "  { /* %" ++ nidStr ++ " gather (zero axis_len) */",
        "    if (" ++ cSz sz ++ " > 0ULL) memset(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));",
        "  }"
      ]
  | otherwise =
      let ViewRef dataId dataLay = gsData gs
          ViewRef idxId idxLay = gsIndices gs
          inner = gsInner gs
          axisLen = gsAxisLen gs
          idxLen = gsIdxLen gs
          outer = gsOuter gs
          innerE = cCastSz inner
          axisLenE = cCastSz axisLen
          idxLenE = cCastSz idxLen
          zeroSt = cStorageLitCPU outDt (litZero outDt)
          ompLine = ompParFor "    " "" sz 16384
          dataLinExpr
            | sdIsOne inner && sdIsOne outer = "(size_t)k"
            | sdIsOne outer = "(u % " ++ innerE ++ ") + " ++ innerE ++ " * (size_t)k"
            | sdIsOne inner && sdIsOne idxLen = "(size_t)k + " ++ axisLenE ++ " * u"
            | sdIsOne inner = "(size_t)k + " ++ axisLenE ++ " * (u / " ++ idxLenE ++ ")"
            | otherwise =
                "(u % " ++ innerE ++ ") + " ++ innerE ++ " * ((size_t)k + " ++ axisLenE ++ " * ((u / " ++ innerE ++ ") / " ++ idxLenE ++ "))"
          idxElem =
            if isScalarLayout idxLay
              then "idx_ptr[" ++ cSz (layOffset idxLay) ++ "]"
              else "idx_ptr[" ++ emitLayoutIndexC "u" idxLay ++ "]"
          dataElem =
            if isScalarLayout dataLay
              then "data_ptr[" ++ cSz (layOffset dataLay) ++ "]"
              else "data_ptr[" ++ emitLayoutIndexC "data_lin" dataLay ++ "]"
       in [ "  { /* %" ++ nidStr ++ " gather */",
            "    const " ++ outStTy ++ "* restrict data_ptr = " ++ srcPtr dataId ++ ";",
            "    const int64_t* restrict idx_ptr = " ++ srcPtr idxId ++ ";",
            "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
            "    const size_t axis_len = " ++ axisLenE ++ ";",
            ompLine,
            "    for (size_t u = 0; u < " ++ cCastSz sz ++ "; ++u) {",
            "      const int64_t k = " ++ idxElem ++ ";",
            "      if (k >= 0LL && (size_t)k < axis_len) {",
            "        const size_t data_lin = " ++ dataLinExpr ++ ";",
            "        dst[u] = " ++ dataElem ++ ";",
            "      } else {",
            "        dst[u] = " ++ zeroSt ++ ";",
            "      }",
            "    }",
            "  }"
          ]

emitScatterAddCPU ::
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  SymDim ->
  GatherSpec ->
  [String]
emitScatterAddCPU outDt outStTy srcPtr dst nidStr sz gs
  | sdIsZero sz = []
  | sdIsZero srcSz =
      [ "  { /* %" ++ nidStr ++ " scatter_add (empty src) */",
        "    if (" ++ cSz sz ++ " > 0ULL) memset(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));",
        "  }"
      ]
  | otherwise =
      let ViewRef srcId srcLay = gsData gs
          ViewRef idxId idxLay = gsIndices gs
          innerE = cCastSz inner
          axisLenE = cCastSz axisLen
          idxLenE = cCastSz idxLen
          ioTotal = inner * outer
          ompOuter =
            case (sdAsConst ioTotal, sdAsConst srcSz) of
              (Just cIo, Just cSrc) ->
                if cSrc >= 16384 && cIo >= 4
                  then "      #pragma omp parallel for schedule(static)"
                  else ""
              _ ->
                "      #pragma omp parallel for schedule(static) if(" ++ cSz srcSz ++ " >= 16384ULL && " ++ cSz ioTotal ++ " >= 4ULL)"
          iExpr = if sdIsOne inner then "0ULL" else "(io % " ++ innerE ++ ")"
          oExpr
            | sdIsOne outer = "0ULL"
            | sdIsOne inner = "io"
            | otherwise = "(io / " ++ innerE ++ ")"
          uExpr
            | sdIsOne inner && sdIsOne outer = "m_idx"
            | sdIsOne outer = "i_coord + " ++ innerE ++ " * m_idx"
            | sdIsOne inner && sdIsOne idxLen = "o_coord"
            | sdIsOne inner = "m_idx + " ++ idxLenE ++ " * o_coord"
            | otherwise = "i_coord + " ++ innerE ++ " * (m_idx + " ++ idxLenE ++ " * o_coord)"
          dstLinExpr
            | sdIsOne inner && sdIsOne outer = "(size_t)k"
            | sdIsOne outer = "i_coord + " ++ innerE ++ " * (size_t)k"
            | sdIsOne inner = "(size_t)k + " ++ axisLenE ++ " * o_coord"
            | otherwise = "i_coord + " ++ innerE ++ " * ((size_t)k + " ++ axisLenE ++ " * o_coord)"
          idxElem =
            if isScalarLayout idxLay
              then "idx_ptr[" ++ cSz (layOffset idxLay) ++ "]"
              else "idx_ptr[" ++ emitLayoutIndexC "u" idxLay ++ "]"
          srcElemRaw =
            if isScalarLayout srcLay
              then "src_ptr[" ++ cSz (layOffset srcLay) ++ "]"
              else "src_ptr[" ++ emitLayoutIndexC "u" srcLay ++ "]"
          accumStmt
            | isHalfDType outDt =
                let sumF = cLoadToComputeCPU outDt F32 "dst[dst_lin]" ++ " + " ++ cLoadToComputeCPU outDt F32 srcElemRaw
                 in "dst[dst_lin] = " ++ cStoreFromComputeCPU outDt F32 sumF ++ ";"
            | otherwise = "dst[dst_lin] += " ++ srcElemRaw ++ ";"
       in [ "  { /* %" ++ nidStr ++ " scatter_add */",
            "    " ++ outStTy ++ "* restrict dst = " ++ dst ++ ";",
            "    if (" ++ cSz sz ++ " > 0ULL) {",
            "      memset(dst, 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "));",
            "      if (" ++ cSz srcSz ++ " > 0ULL) {",
            "        const " ++ outStTy ++ "* restrict src_ptr = " ++ srcPtr srcId ++ ";",
            "        const int64_t* restrict idx_ptr = " ++ srcPtr idxId ++ ";",
            "        const size_t axis_len = " ++ axisLenE ++ ";",
            ompOuter,
            "        for (size_t io = 0; io < " ++ cCastSz ioTotal ++ "; ++io) {",
            "          const size_t i_coord = " ++ iExpr ++ "; (void)i_coord;",
            "          const size_t o_coord = " ++ oExpr ++ "; (void)o_coord;",
            "          for (size_t m_idx = 0; m_idx < " ++ idxLenE ++ "; ++m_idx) {",
            "            const size_t u = " ++ uExpr ++ "; (void)u;",
            "            const int64_t k = " ++ idxElem ++ ";",
            "            if (k >= 0LL && (size_t)k < axis_len) {",
            "              const size_t dst_lin = " ++ dstLinExpr ++ ";",
            "              " ++ accumStmt,
            "            }",
            "          }",
            "        }",
            "      }",
            "    }",
            "  }"
          ]
  where
    inner = gsInner gs
    axisLen = gsAxisLen gs
    idxLen = gsIdxLen gs
    outer = gsOuter gs
    srcSz = inner * idxLen * outer

-- Backend CPU instance & CPU-defaulted convenience API
withScratchPtrs :: [VSM.IOVector Word8] -> ([Ptr ()] -> IO a) -> IO a
withScratchPtrs [] cont = cont []
withScratchPtrs (v : vs) cont =
  VSM.unsafeWith v $ \p -> withScratchPtrs vs (\ps -> cont (castPtr p : ps))

ensureScratchVecs :: [Int] -> [VSM.IOVector Word8] -> IO ([VSM.IOVector Word8], Bool)
ensureScratchVecs reqByteSzs curVecs = do
  pairs <- forM (zip reqByteSzs curVecs) $ \(req, v) ->
    let cur = VSM.length v
     in if req <= cur
          then return (v, False)
          else do
            v' <- VSM.new (max req (cur + max 64 (cur `quot` 2)))
            return (v', True)
  return (map fst pairs, any snd pairs)

instance Backend CPU where
  type NativeRepr CPU = S
  data BackendState CPU e = CPUBackendState
    { cpuKernel :: !RawKernelFn,
      cpuScratch :: !(MVar (IORef [VSM.IOVector Word8])),
      cpuConsts :: ![ConstVec]
    }

  backendCostModel = cpuCostModel

  backendEmitGraphWith = emitCGraphWith

  backendResolveConfig = resolveCPUConfig

  backendBuildState compileCfg optG mp _outSzs = do
    jitCfg <- loadJitConfig compileCfg
    let srcC = emitCGraphWith compileCfg optG mp
    fn <- compileAndLoadC jitCfg srcC
    scratches <- mapM VSM.new (mpSlotBytes mp)
    scratchRef <- newIORef scratches
    scratchLock <- newMVar scratchRef
    return
      ( srcC,
        CPUBackendState
          { cpuKernel = fn,
            cpuScratch = scratchLock,
            cpuConsts = gConsts optG
          }
      )

  backendCloneState _ mp _ st = do
    scratches <- mapM VSM.new (mpSlotBytes mp)
    scratchRef <- newIORef scratches
    scratchLock <- newMVar scratchRef
    return st {cpuScratch = scratchLock}

  backendCreateNative = createDyn

  backendRunNativeInto _ plan explicitDims inputs mutOuts =
    withMutHostPtrs mutOuts $ \lenPtrs -> do
      (dimEnv, _) <- resolveHostInputs "Data.Tensor.Compiler.CPU.runInto" (planGraph plan) explicitDims inputs
      let expectedSzs = [product (map (evalSymDim dimEnv) sds) | sds <- planOutputShapes plan]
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
      backendRunHostIntoPtrs (planGraph plan) (planMemoryPlan plan) (planOutputShapes plan) (planBackendState plan) explicitDims inputs (map snd lenPtrs)

  backendRunHostIntoPtrs g mp outShapeExprs st explicitDims inputs (outPtrs :: [Ptr e]) = do
    (dimEnv, dimValues) <- resolveHostInputs "Data.Tensor.Compiler.CPU.runHostNIntoPtrs" g explicitDims inputs
    let outSzs = [product (map (evalSymDim dimEnv) sds) | sds <- outShapeExprs]
        outNodes = findOutputNodes g
        reqScratchBytes = evalMemoryPlanSlotBytes dimEnv mp
    unless (length outPtrs == length outSzs) $
      error $
        "Data.Tensor.Compiler.CPU.runHostNIntoPtrs: output pointer count mismatch (expected "
          ++ show (length outSzs)
          ++ ", got "
          ++ show (length outPtrs)
          ++ ")"
    let outRaws = map castPtr outPtrs
        outBytesList = zipWith (\sz n -> sz * dtypeBytes (nodeDType n)) outSzs outNodes
    withMVar (cpuScratch st) $ \scratchRef -> do
      curScratches <- readIORef scratchRef
      (scratches, grew) <- ensureScratchVecs reqScratchBytes curScratches
      when grew (writeIORef scratchRef scratches)
      withInputPtrs inputs $ \inPtrs -> do
        forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(outIdx, outRaw, outBytes) -> do
          forM_ (zip [0 :: Int ..] (zip inPtrs inputs)) $ \(slot, (inPtr, inp)) ->
            let inBytes = someTensorActualSize inp * someTensorElemBytes inp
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
        withDimArrayOrNull dimValues $ \dimArr ->
          withConstPtrs (cpuConsts st) $ \cPtrs ->
            withScratchPtrs scratches $ \sPtrs ->
              withPtrArrayOrNull inPtrs $ \inArr ->
                withPtrArrayOrNull cPtrs $ \cArr ->
                  withPtrArrayOrNull sPtrs $ \sArr ->
                    withPtrArrayOrNull outRaws $ \outArr ->
                      cpuKernel st dimArr inArr cArr sArr outArr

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
