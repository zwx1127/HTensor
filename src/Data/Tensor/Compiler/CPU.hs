{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ForeignFunctionInterface #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

module Data.Tensor.Compiler.CPU
  ( CompiledPlan (..),
    SomeTensorS (..),
    emitC,
    emitCGraph,
    compile0,
    compile1,
    compile2,
    compile3,
    compile4,
    clonePlan,
    compute,
    run0,
    run1,
    run2,
    run3,
    run4,
    run0Into,
    run1Into,
    run2Into,
    run3Into,
    run4Into,
    compileRaw,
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

defaultCFlags :: Bool -> [String]
defaultCFlags useFastMath =
  ["-O3", "-march=native"]
    ++ ( if useFastMath
           then ["-ffast-math"]
           else ["-fno-math-errno", "-fno-trapping-math", "-fassociative-math"]
       )
    ++ ["-fopenmp", "-shared", "-fPIC"]

defaultLDFlags :: [String]
defaultLDFlags = ["-lopenblas", "-lm"]

isTruthy :: Maybe String -> Bool
isTruthy (Just s) = map toLower s `elem` ["1", "true", "yes", "on"]
isTruthy Nothing = False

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

loadJitConfig :: IO JitConfig
loadJitConfig = do
  mHcc <- lookupEnv "HTENSOR_CC"
  mCc <- lookupEnv "CC"
  let cc = fromMaybe "gcc" (nonEmpty mHcc `orElse` nonEmpty mCc)
  mCFlags <- lookupEnv "HTENSOR_CFLAGS"
  mFastMath <- lookupEnv "HTENSOR_FAST_MATH"
  let cflags = case nonEmpty mCFlags of
        Just s -> words s
        Nothing -> defaultCFlags (isTruthy mFastMath)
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

compileAndLoadC :: String -> IO RawKernelFn
compileAndLoadC src = do
  cfg <- loadJitConfig
  let cacheKey =
        unlines
          ( [jcCC cfg, jcArchFingerprint cfg]
              ++ jcCFlags cfg
              ++ ["--"]
              ++ jcLDFlags cfg
          )
          ++ "\n"
          ++ src
      h@(h1, h2) = hash128 cacheKey
  modifyMVar jitCache $ \cache ->
    case Map.lookup h cache of
      Just lib -> return (cache, clFn lib)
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
        dl <- dlopen soPath [RTLD_NOW, RTLD_LOCAL]
        fp <- dlsym dl "htensor_kernel"
        let fn = mkKernelFn fp
            lib = CachedLib dl fn
        return (Map.insert h lib cache, fn)

-- C99 + OpenMP/SIMD + OpenBLAS code generation
emitC :: (TensorScalar e, Shape sh) => Tensor E sh e -> String
emitC arr =
  let (optG, plan, _stats) = optimizeGraph (lowerTensor arr)
   in emitCGraph optG plan

emitCGraph :: Graph -> MemoryPlan -> String
emitCGraph g mp =
  let dt = gDType g
      ty = cTypeName dt
      locOf nid = mpNodeLoc mp IM.! nid
      ptrExpr loc = case loc of
        LocInput k -> "inputs[" ++ show k ++ "]"
        LocConst k -> "consts[" ++ show k ++ "]"
        LocScratch s -> "scratch[" ++ show s ++ "]"
        LocOutput -> "output"
      nodePtr nid = ptrExpr (locOf nid)
      outNode = lastNode (gNodes g) (gOutput g)
      bodyStmts = concatMap (emitNodeC dt ty nodePtr locOf) (gNodes g)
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
      intHelpers =
        if dt == I64
          then
            [ "static inline int64_t htensor_imax64(int64_t a, int64_t b) { return a > b ? a : b; }",
              "static inline int64_t htensor_imin64(int64_t a, int64_t b) { return a < b ? a : b; }",
              ""
            ]
          else []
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
          ++ intHelpers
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

lastNode :: [IRNode] -> NodeId -> IRNode
lastNode nodes nid =
  case filter (\n -> nodeId n == nid) nodes of
    (n : _) -> n
    [] -> error ("emitCGraph: missing output node " ++ show nid)

emitScalarC :: DType -> (Int -> String) -> ScalarOp -> String
emitScalarC dt argExpr = go
  where
    ty = cTypeName dt
    fn = cMathFn dt
    go s = case s of
      SLit x -> cLiteral dt x
      SArg i -> argExpr i
      SLocal k -> "t" ++ show k
      SNeg a -> "(-(" ++ go a ++ "))"
      SAbs a -> case dt of
        I64 -> "llabs(" ++ go a ++ ")"
        _ -> fn "fabs" ++ "(" ++ go a ++ ")"
      SSignum a ->
        "((" ++ ty ++ ")(((" ++ go a ++ ") > " ++ cZeroLit dt ++ ") - ((" ++ go a ++ ") < " ++ cZeroLit dt ++ ")))"
      SAdd a b -> "(" ++ go a ++ " + " ++ go b ++ ")"
      SSub a b -> "(" ++ go a ++ " - " ++ go b ++ ")"
      SMul a b -> "(" ++ go a ++ " * " ++ go b ++ ")"
      SDiv a b -> "(" ++ go a ++ " / " ++ go b ++ ")"
      SExp a -> fn "exp" ++ "(" ++ go a ++ ")"
      SLog a -> fn "log" ++ "(" ++ go a ++ ")"
      SSqrt a -> fn "sqrt" ++ "(" ++ go a ++ ")"
      SSin a -> fn "sin" ++ "(" ++ go a ++ ")"
      SCos a -> fn "cos" ++ "(" ++ go a ++ ")"
      STanh a -> fn "tanh" ++ "(" ++ go a ++ ")"
      SPow a b -> fn "pow" ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMax a b -> case dt of
        I64 -> "htensor_imax64(" ++ go a ++ ", " ++ go b ++ ")"
        _ -> fn "fmax" ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMin a b -> case dt of
        I64 -> "htensor_imin64(" ++ go a ++ ", " ++ go b ++ ")"
        _ -> fn "fmin" ++ "(" ++ go a ++ ", " ++ go b ++ ")"

emitBlockBodyC :: DType -> String -> String -> (Int -> String) -> String -> ScalarBlock -> [String]
emitBlockBodyC dt ty indent argExpr dstElem (ScalarBlock bs res) =
  [ indent ++ "const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarC dt argExpr e ++ ";"
  | (k, e) <- zip [0 :: Int ..] bs
  ]
    ++ [indent ++ dstElem ++ " = " ++ emitScalarC dt argExpr res ++ ";"]

has2DBroadcast :: [(NodeId, AccessMode)] -> Bool
has2DBroadcast = any (\(_, m) -> case m of AccessBroadcastRow _ -> True; AccessBroadcastCol _ -> True; _ -> False)

emitNodeC :: DType -> String -> (NodeId -> String) -> (NodeId -> BufferLoc) -> IRNode -> [String]
emitNodeC dt ty nodePtr _locOf n =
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
                          innerBody = emitBlockBodyC dt ty "        " argExpr2D "dst_col[i]" blk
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
                      loopBody = emitBlockBodyC dt ty "      " argExpr1D "dst[i]" blk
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
              flops = (fromIntegral m :: Int) * p * n'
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
                    "        " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                    "        #pragma omp simd reduction(+:acc)",
                    "        for (size_t k = 0; k < (size_t)" ++ show p ++ "ULL; ++k) {",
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
          let pragma =
                if len >= 65536
                  then "    #pragma omp parallel for reduction(+:acc) schedule(static)"
                  else "    #pragma omp simd reduction(+:acc)"
           in [ "  { /* %" ++ nidStr ++ " sum_all */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                pragma,
                "    for (size_t i = 0; i < (size_t)" ++ show len ++ "ULL; ++i) {",
                "      acc += src[i];",
                "    }",
                "    (" ++ dst ++ ")[0] = acc;",
                "  }"
              ]

-- Compilation API
compileRaw :: forall ins sh e. (TensorScalar e, Shape sh) => Tensor E sh e -> IO (CompiledPlan ins sh e)
compileRaw arr = do
  let rawG = lowerTensor arr
      (optG, plan, stats) = optimizeGraph rawG
      srcC = emitCGraph optG plan
      outSz = nodeSize (lastNode (gNodes optG) (gOutput optG))
  fn <- compileAndLoadC srcC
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

compile0 :: (TensorScalar e, Shape sh) => Tensor E sh e -> IO (CompiledPlan '[] sh e)
compile0 = compileRaw

compile1 ::
  (TensorScalar e, Shape s1, Shape sh) =>
  (Tensor E s1 e -> Tensor E sh e) ->
  IO (CompiledPlan '[s1] sh e)
compile1 f = compileRaw (f input0)

compile2 ::
  (TensorScalar e, Shape s1, Shape s2, Shape sh) =>
  (Tensor E s1 e -> Tensor E s2 e -> Tensor E sh e) ->
  IO (CompiledPlan '[s1, s2] sh e)
compile2 f = compileRaw (f input0 input1)

compile3 ::
  (TensorScalar e, Shape s1, Shape s2, Shape s3, Shape sh) =>
  (Tensor E s1 e -> Tensor E s2 e -> Tensor E s3 e -> Tensor E sh e) ->
  IO (CompiledPlan '[s1, s2, s3] sh e)
compile3 f = compileRaw (f input0 input1 input2)

compile4 ::
  (TensorScalar e, Shape s1, Shape s2, Shape s3, Shape s4, Shape sh) =>
  (Tensor E s1 e -> Tensor E s2 e -> Tensor E s3 e -> Tensor E s4 e -> Tensor E sh e) ->
  IO (CompiledPlan '[s1, s2, s3, s4] sh e)
compile4 f = compileRaw (f input0 input1 input2 input3)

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

run0 :: (Shape sh, Storable e) => CompiledPlan '[] sh e -> IO (Tensor S sh e)
run0 plan = runN plan []

run1 ::
  (Shape sh, Shape s1, Storable e) =>
  CompiledPlan '[s1] sh e ->
  Tensor S s1 e ->
  IO (Tensor S sh e)
run1 plan a = runN plan [SomeTensorS a]

run2 ::
  (Shape sh, Shape s1, Shape s2, Storable e) =>
  CompiledPlan '[s1, s2] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  IO (Tensor S sh e)
run2 plan a b = runN plan [SomeTensorS a, SomeTensorS b]

run3 ::
  (Shape sh, Shape s1, Shape s2, Shape s3, Storable e) =>
  CompiledPlan '[s1, s2, s3] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  Tensor S s3 e ->
  IO (Tensor S sh e)
run3 plan a b c = runN plan [SomeTensorS a, SomeTensorS b, SomeTensorS c]

run4 ::
  (Shape sh, Shape s1, Shape s2, Shape s3, Shape s4, Storable e) =>
  CompiledPlan '[s1, s2, s3, s4] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  Tensor S s3 e ->
  Tensor S s4 e ->
  IO (Tensor S sh e)
run4 plan a b c d = runN plan [SomeTensorS a, SomeTensorS b, SomeTensorS c, SomeTensorS d]

runNInto :: (Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> MTensor sh e -> IO ()
runNInto plan inputs (MTensor mv) =
  VSM.unsafeWith mv $ \outPtr ->
    runNIntoPtr plan inputs outPtr

run0Into :: (Storable e) => CompiledPlan '[] sh e -> MTensor sh e -> IO ()
run0Into plan = runNInto plan []

run1Into ::
  (Shape s1, Storable e) =>
  CompiledPlan '[s1] sh e ->
  Tensor S s1 e ->
  MTensor sh e ->
  IO ()
run1Into plan a = runNInto plan [SomeTensorS a]

run2Into ::
  (Shape s1, Shape s2, Storable e) =>
  CompiledPlan '[s1, s2] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  MTensor sh e ->
  IO ()
run2Into plan a b = runNInto plan [SomeTensorS a, SomeTensorS b]

run3Into ::
  (Shape s1, Shape s2, Shape s3, Storable e) =>
  CompiledPlan '[s1, s2, s3] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  Tensor S s3 e ->
  MTensor sh e ->
  IO ()
run3Into plan a b c = runNInto plan [SomeTensorS a, SomeTensorS b, SomeTensorS c]

run4Into ::
  (Shape s1, Shape s2, Shape s3, Shape s4, Storable e) =>
  CompiledPlan '[s1, s2, s3, s4] sh e ->
  Tensor S s1 e ->
  Tensor S s2 e ->
  Tensor S s3 e ->
  Tensor S s4 e ->
  MTensor sh e ->
  IO ()
run4Into plan a b c d = runNInto plan [SomeTensorS a, SomeTensorS b, SomeTensorS c, SomeTensorS d]

compute :: (TensorScalar e, Shape sh) => Tensor E sh e -> IO (Tensor S sh e)
compute arr = do
  plan <- compile0 arr
  run0 plan
