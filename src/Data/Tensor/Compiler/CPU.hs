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
import Control.Exception (onException)
import Control.Monad (forM_, unless)
import Data.Bits (xor)
import Data.Char (isAlphaNum, ord)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.List (foldl')
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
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
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr)
import Foreign.Storable (Storable)
import Numeric (showHex)
import System.Directory
  ( XdgDirectory (..),
    createDirectoryIfMissing,
    doesFileExist,
    getXdgDirectory,
    removeFile,
    renameFile,
  )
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

someTensorSize :: SomeTensorS e -> Int
someTensorSize (SomeTensorS (_ :: Tensor S sh e)) = size (Proxy @sh)

data CompiledPlan (ins :: [Type]) sh e = CompiledPlan
  { cpGraph :: !Graph,
    cpMemoryPlan :: !MemoryPlan,
    cpOptStats :: !OptStats,
    cpSourceC :: !String,
    cpKernel :: !RawKernelFn,
    cpScratch :: !(MVar [VSM.IOVector e]),
    cpConsts :: ![ConstVec]
  }

data CachedLib = CachedLib
  { _clDL :: !DL,
    clFn :: !RawKernelFn
  }

{-# NOINLINE jitCache #-}
jitCache :: MVar (Map Word64 CachedLib)
jitCache = unsafePerformIO (newMVar Map.empty)

compilerFlags :: [String]
compilerFlags =
  [ "-O3",
    "-march=native",
    "-ffast-math",
    "-fopenmp",
    "-shared",
    "-fPIC"
  ]

linkerFlags :: [String]
linkerFlags = ["-lopenblas", "-lm"]

fnv1a64 :: String -> Word64
fnv1a64 = foldl' step 0xcbf29ce484222325
  where
    step !h !c = (h `xor` fromIntegral (ord c)) * 0x100000001b3

sanitizeTag :: String -> String
sanitizeTag = filter isAlphaNum

removeIfExists :: FilePath -> IO ()
removeIfExists p = do
  ex <- doesFileExist p
  if ex then removeFile p else return ()

compileAndLoadC :: String -> IO RawKernelFn
compileAndLoadC src = do
  let cacheKey = unlines (compilerFlags ++ linkerFlags) ++ "\n" ++ src
      h = fnv1a64 cacheKey
  modifyMVar jitCache $ \cache ->
    case Map.lookup h cache of
      Just lib -> return (cache, clFn lib)
      Nothing -> do
        cacheDir <- getXdgDirectory XdgCache "htensor-jit"
        createDirectoryIfMissing True cacheDir
        let tag = showHex h ""
            soPath = cacheDir </> ("htensor_" ++ tag ++ ".so")
        exists <- doesFileExist soPath
        unless exists $ do
          pid <- getProcessID
          tid <- myThreadId
          let uniq = show pid ++ "_" ++ sanitizeTag (show tid)
              tmpC = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ ".c")
              tmpSo = cacheDir </> ("htensor_" ++ tag ++ "_" ++ uniq ++ ".so.tmp")
              args = compilerFlags ++ [tmpC, "-o", tmpSo] ++ linkerFlags
          writeFile tmpC src
          let cleanup = removeIfExists tmpC >> removeIfExists tmpSo
          (ec, _out, err) <- readProcessWithExitCode "gcc" args "" `onException` cleanup
          case ec of
            ExitSuccess -> do
              renameFile tmpSo soPath `onException` cleanup
              removeIfExists tmpC
            ExitFailure code -> do
              cleanup
              error $
                "CPU JIT compilation failed (gcc exit "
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
        if mpOutputNeedsCopy mp
          then
            [ "  memcpy(output, "
                ++ nodePtr (gOutput g)
                ++ ", (size_t)"
                ++ show (nodeSize outNode)
                ++ " * sizeof("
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

emitScalarC :: DType -> ScalarOp -> String
emitScalarC dt = go
  where
    ty = cTypeName dt
    fn = cMathFn dt
    go s = case s of
      SLit x -> cLiteral dt x
      SArg i -> "a" ++ show i ++ "[i]"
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

emitNodeC :: DType -> String -> (NodeId -> String) -> (NodeId -> BufferLoc) -> IRNode -> [String]
emitNodeC dt ty nodePtr _locOf n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpReshape _ -> []
        OpElementwise xs sop ->
          let argDecls =
                [ "    const " ++ ty ++ "* restrict a" ++ show i ++ " = " ++ nodePtr dep ++ ";"
                | (i, dep) <- zip [0 :: Int ..] xs
                ]
              pragma =
                if sz >= 16384
                  then "    #pragma omp parallel for simd schedule(static)"
                  else "    #pragma omp simd"
              exprC = emitScalarC dt sop
           in [ "  { /* %" ++ nidStr ++ " elementwise */" ]
                ++ argDecls
                ++ [ "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                     pragma,
                     "    for (int i = 0; i < " ++ show sz ++ "; ++i) {",
                     "      dst[i] = " ++ exprC ++ ";",
                     "    }",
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
              aElem = if ta then "A[k + " ++ show p ++ " * i]" else "A[i + " ++ show m ++ " * k]"
              bElem = if tb then "B[j + " ++ show n' ++ " * k]" else "B[k + " ++ show p ++ " * j]"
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
                    "    for (int j = 0; j < " ++ show n' ++ "; ++j) {",
                    "      for (int i = 0; i < " ++ show m ++ "; ++i) {",
                    "        " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                    "        #pragma omp simd reduction(+:acc)",
                    "        for (int k = 0; k < " ++ show p ++ "; ++k) {",
                    "          acc += " ++ aElem ++ " * " ++ bElem ++ ";",
                    "        }",
                    "        C[i + " ++ show m ++ " * j] = acc;",
                    "      }",
                    "    }",
                    "  }"
                  ]
        OpBroadcastRow x m n' ->
          let ompB =
                if m * n' >= 16384
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " broadcast_row */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                ompB,
                "    for (int j = 0; j < " ++ show n' ++ "; ++j) {",
                "      const " ++ ty ++ " val = src[j];",
                "      " ++ ty ++ "* restrict col = dst + (size_t)j * " ++ show m ++ ";",
                "      #pragma omp simd",
                "      for (int i = 0; i < " ++ show m ++ "; ++i) {",
                "        col[i] = val;",
                "      }",
                "    }",
                "  }"
              ]
        OpBroadcastCol x m n' ->
          let ompB =
                if m * n' >= 16384
                  then "    #pragma omp parallel for schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " broadcast_col */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                ompB,
                "    for (int j = 0; j < " ++ show n' ++ "; ++j) {",
                "      memcpy(dst + (size_t)j * " ++ show m ++ ", src, (size_t)" ++ show m ++ " * sizeof(" ++ ty ++ "));",
                "    }",
                "  }"
              ]
        OpTranspose x m n' ->
          let srcPtr = nodePtr x
              ompLine =
                if m * n' >= 16384
                  then "    #pragma omp parallel for collapse(2) schedule(static)"
                  else ""
           in [ "  { /* %" ++ nidStr ++ " transpose */",
                "    const " ++ ty ++ "* restrict src = " ++ srcPtr ++ ";",
                "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
                "    const int BLK = 32;",
                ompLine,
                "    for (int jb = 0; jb < " ++ show n' ++ "; jb += BLK) {",
                "      for (int ib = 0; ib < " ++ show m ++ "; ib += BLK) {",
                "        int jend = jb + BLK < " ++ show n' ++ " ? jb + BLK : " ++ show n' ++ ";",
                "        int iend = ib + BLK < " ++ show m ++ " ? ib + BLK : " ++ show m ++ ";",
                "        for (int j = jb; j < jend; ++j) {",
                "          for (int i = ib; i < iend; ++i) {",
                "            dst[j + " ++ show n' ++ " * i] = src[i + " ++ show m ++ " * j];",
                "          }",
                "        }",
                "      }",
                "    }",
                "  }"
              ]
        OpRow x rowIdx m n' ->
          [ "  { /* %" ++ nidStr ++ " row */",
            "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
            "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
            "    #pragma omp simd",
            "    for (int j = 0; j < " ++ show n' ++ "; ++j) {",
            "      dst[j] = src[" ++ show rowIdx ++ " + " ++ show m ++ " * j];",
            "    }",
            "  }"
          ]
        OpCol x colIdx m _n' ->
          [ "  { /* %" ++ nidStr ++ " col */",
            "    memcpy("
              ++ dst
              ++ ", "
              ++ nodePtr x
              ++ " + "
              ++ show (m * colIdx)
              ++ ", (size_t)"
              ++ show m
              ++ " * sizeof("
              ++ ty
              ++ "));",
            "  }"
          ]
        OpDiag x n' ->
          [ "  { /* %" ++ nidStr ++ " diag */",
            "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
            "    " ++ ty ++ "* restrict dst = " ++ dst ++ ";",
            "    #pragma omp simd",
            "    for (int i = 0; i < " ++ show n' ++ "; ++i) {",
            "      dst[i] = src[i + " ++ show n' ++ " * i];",
            "    }",
            "  }"
          ]
        OpSumAll x len ->
          let pragma =
                if len >= 16384
                  then "    #pragma omp parallel for reduction(+:acc) schedule(static)"
                  else "    #pragma omp simd reduction(+:acc)"
           in [ "  { /* %" ++ nidStr ++ " sum_all */",
                "    const " ++ ty ++ "* restrict src = " ++ nodePtr x ++ ";",
                "    " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
                pragma,
                "    for (int i = 0; i < " ++ show len ++ "; ++i) {",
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
        cpConsts = gConsts optG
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

validateInputs :: Graph -> [SomeTensorS e] -> IO ()
validateInputs g inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      "Data.Tensor.Compiler.CPU.runNIntoPtr: expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  forM_ (IM.toList (gInputSizes g)) $ \(slot, reqSz) ->
    let actualSz = someTensorSize (inputs !! slot)
     in unless (actualSz == reqSz) $
          error $
            "Data.Tensor.Compiler.CPU.runNIntoPtr: input slot "
              ++ show slot
              ++ " size mismatch (expected "
              ++ show reqSz
              ++ ", got "
              ++ show actualSz
              ++ ")"

runNIntoPtr :: (Storable e) => CompiledPlan ins sh e -> [SomeTensorS e] -> Ptr e -> IO ()
runNIntoPtr plan inputs outPtr = do
  validateInputs (cpGraph plan) inputs
  withMVar (cpScratch plan) $ \scratches ->
    withInputPtrs inputs $ \inPtrs ->
      withConstPtrs (cpConsts plan) $ \cPtrs ->
        withScratchPtrs scratches $ \sPtrs ->
          withPtrArrayOrNull inPtrs $ \inArr ->
            withPtrArrayOrNull cPtrs $ \cArr ->
              withPtrArrayOrNull sPtrs $ \sArr ->
                cpKernel plan inArr cArr sArr (castPtr outPtr)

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
