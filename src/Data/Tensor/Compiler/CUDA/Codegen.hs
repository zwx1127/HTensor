{-# LANGUAGE MultilineStrings #-}
{-# LANGUAGE OrPatterns #-}

module Data.Tensor.Compiler.CUDA.Codegen
  ( cudaExportMacro,
    cudaCheckMacros,
    emitCUDAGraphWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate)
import Data.Tensor.Compiler.Common (isFullFastMath, renderTemplate)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Compiler.SymDim

cudaExportMacro :: [String]
cudaExportMacro =
  lines
    """
    #ifdef _WIN32
    #define HTENSOR_CUDA_EXPORT __declspec(dllexport)
    #else
    #define HTENSOR_CUDA_EXPORT __attribute__((visibility("default")))
    #endif
    """

cudaCheckMacros :: [String]
cudaCheckMacros =
  lines
    """
    #define HTENSOR_CUDA_CHECK(call) do { \\
      cudaError_t _err = (call); \\
      if (_err != cudaSuccess) return (int)_err; \\
    } while (0)
    #define HTENSOR_CUBLAS_CHECK(call) do { \\
      cublasStatus_t _st = (call); \\
      if (_st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)_st; \\
    } while (0)
    """

cSz :: SymDim -> String
cSz = emitSymDimDefaultC

cCastSz :: SymDim -> String
cCastSz s = "(size_t)" ++ cSz s

cBlasInt :: SymDim -> String
cBlasInt s = case sdAsConst s of
  Just c -> show c
  Nothing -> "(int)(" ++ cSz s ++ ")"

cLongLong :: SymDim -> String
cLongLong s = case sdAsConst s of
  Just c -> "(long long)" ++ show c ++ "LL"
  Nothing -> "(long long)(" ++ cSz s ++ ")"

cudaDynGridHelpers :: [String]
cudaDynGridHelpers =
  lines
    """
    static inline unsigned int htensor_grid1d(size_t n) {
      size_t b = (n + 255ULL) / 256ULL;
      return b < 1ULL ? 1U : (b > 65535ULL ? 65535U : (unsigned int)b);
    }
    static inline unsigned int htensor_warp_grid1d(size_t n) {
      size_t b = (n + 7ULL) / 8ULL;
      return b < 1ULL ? 1U : (b > 65535ULL ? 65535U : (unsigned int)b);
    }
    static inline unsigned int htensor_block_out_grid1d(size_t n) {
      return n < 1ULL ? 1U : (n > 65535ULL ? 65535U : (unsigned int)n);
    }
    """
    ++ [""]

emitCUDAGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String
emitCUDAGraphWith cfg g mp =
  let mf = mathFlags cfg
      hints = graphHintMap cfg g
      dt = gDType g
      ty = cTypeName dt
      dimParams = gDimParams g
      hasDynDims = not (null dimParams)
      locOf nid = mpNodeLoc mp IM.! nid
      ptrExpr loc = case loc of
        LocInput k -> "d_inputs[" ++ show k ++ "]"
        LocConst k -> "d_consts[" ++ show k ++ "]"
        LocScratch s -> "d_scratch[" ++ show s ++ "]"
        LocOutput k -> "d_outputs[" ++ show k ++ "]"
      nodePtr nid = ptrExpr (locOf nid)
      outNodes = findOutputNodes g
      nodes = gNodes g
      kernels = concatMap (emitDeviceKernel hints dimParams mf dt ty nodePtr) nodes
      needsTransposeHelper = any isStandaloneTranspose nodes
      needsStrictSumHelper = dt /= I64 && not (allowReassoc mf) && any isDirectContigSumAll nodes
      needsDetSumHelper =
        (dt == I64 || allowReassoc mf)
          && any needsStage2Sum nodes
      needsDetMaxHelper = any (needsStage2Extremum RedMax) nodes
      needsDetMinHelper = any (needsStage2Extremum RedMin) nodes
      needsIntGemmHelper = dt == I64 && any isNonEmptyContract nodes
      hasFloatContract = dt /= I64 && any isNonEmptyContract nodes
      typeHelpers = cMathHelpers "__device__ " mf dt (graphScalarFeatures g)
      helperKernels =
        (if hasDynDims then cudaDynGridHelpers else [])
          ++ typeHelpers
          ++ (if needsTransposeHelper then tiledTransposeKernel ty else [])
          ++ (if needsStrictSumHelper then sumAllStrictKernel dt ty else [])
          ++ (if needsDetSumHelper then sumAllDetKernel dt ty else [])
          ++ (if needsDetMaxHelper then extremumAllDetKernel mf dt ty RedMax "htensor_max_all_det" else [])
          ++ (if needsDetMinHelper then extremumAllDetKernel mf dt ty RedMin "htensor_min_all_det" else [])
          ++ (if needsIntGemmHelper then intGemmKernel ty else [])
      dimUnpacks =
        [ "  const size_t d"
            ++ show (unDimId (dpId dp))
            ++ " = raw_dims["
            ++ show (unDimId (dpId dp))
            ++ "]; (void)d"
            ++ show (unDimId (dpId dp))
            ++ ";"
        | dp <- dimParams
        ]
      hostDispatches = concatMap (emitHostLaunch hints dimParams mf dt ty nodePtr) nodes
      copyOut =
        concat
          [ if needsCopy && not (sdIsZero (nodeSize outNode))
              then
                let cpy =
                      "HTENSOR_CUDA_CHECK(cudaMemcpyAsync(d_outputs["
                        ++ show outIdx
                        ++ "], "
                        ++ nodePtr (nodeId outNode)
                        ++ ", "
                        ++ cCastSz (nodeSize outNode)
                        ++ " * sizeof("
                        ++ ty
                        ++ "), cudaMemcpyDeviceToDevice, stream));"
                 in if sdIsPos (nodeSize outNode)
                      then ["  " ++ cpy]
                      else ["  if (" ++ cSz (nodeSize outNode) ++ " > 0ULL) { " ++ cpy ++ " }"]
              else []
          | (outIdx, outNode, needsCopy) <- zip3 [0 :: Int ..] outNodes (mpOutputsNeedsCopy mp)
          ]
      cublasMathMode =
        if not (allowFMA mf)
          then "CUBLAS_PEDANTIC_MATH"
          else
            if allowTF32 cfg && dt == F32
              then "CUBLAS_TF32_TENSOR_OP_MATH"
              else "CUBLAS_DEFAULT_MATH"
      cublasSetup =
        if hasFloatContract
          then
            [ "  HTENSOR_CUBLAS_CHECK(cublasSetStream(handle, stream));",
              "  HTENSOR_CUBLAS_CHECK(cublasSetMathMode(handle, " ++ cublasMathMode ++ "));"
            ]
          else ["  (void)handle;"]
      nvccHint =
        "/* HTensor CUDA backend: "
          ++ mathFlagsLabel mf
          ++ ( if isFullFastMath mf || allowApproxMath mf
                 then " (nvcc: --use_fast_math)"
                 else
                   if allowFMA mf
                     then " (nvcc: --fmad=true)"
                     else " (nvcc: --fmad=false)"
             )
          ++ " */"
   in unlines $
        [ nvccHint,
          "#include <cuda_runtime.h>",
          "#include <cublas_v2.h>",
          "#include <math.h>",
          "#include <stddef.h>",
          "#include <stdint.h>",
          "#include <stdlib.h>",
          ""
        ]
          ++ cudaExportMacro
          ++ [""]
          ++ cudaCheckMacros
          ++ [""]
          ++ helperKernels
          ++ kernels
          ++ [ "static int htensor_cuda_run_impl(",
               "    cublasHandle_t handle,",
               "    cudaStream_t stream,",
               "    const size_t* raw_dims,",
               "    const " ++ ty ++ "* const* d_inputs,",
               "    const " ++ ty ++ "* const* d_consts,",
               "    " ++ ty ++ "* const* d_scratch,",
               "    " ++ ty ++ "* const* d_outputs,",
               "    " ++ ty ++ "* d_reduce_ws) {"
             ]
          ++ cublasSetup
          ++ [ "  (void)stream; (void)raw_dims; (void)d_inputs; (void)d_consts; (void)d_scratch; (void)d_outputs; (void)d_reduce_ws;"
             ]
          ++ dimUnpacks
          ++ hostDispatches
          ++ copyOut
          ++ [ "  return 0;",
               "}",
               "",
               "extern \"C\" HTENSOR_CUDA_EXPORT int htensor_cuda_run(",
               "    cublasHandle_t handle,",
               "    cudaStream_t stream,",
               "    const " ++ ty ++ "* const* d_inputs,",
               "    const " ++ ty ++ "* const* d_consts,",
               "    " ++ ty ++ "* const* d_scratch,",
               "    " ++ ty ++ "* d_output) {",
               "  " ++ ty ++ "* outs[1] = { d_output };",
               "  return htensor_cuda_run_impl(handle, stream, NULL, d_inputs, d_consts, d_scratch, outs, NULL);",
               "}",
               "",
               "extern \"C\" HTENSOR_CUDA_EXPORT int htensor_cuda_entry(",
               "    void* raw_handle,",
               "    void* raw_stream,",
               "    const size_t* raw_dims,",
               "    const void* const* raw_inputs,",
               "    const void* const* raw_consts,",
               "    void* const* raw_scratch,",
               "    void* const* raw_outputs,",
               "    void* raw_reduce_ws) {",
               "  return htensor_cuda_run_impl(",
               "      (cublasHandle_t)raw_handle,",
               "      (cudaStream_t)raw_stream,",
               "      raw_dims,",
               "      (const " ++ ty ++ "* const*)raw_inputs,",
               "      (const " ++ ty ++ "* const*)raw_consts,",
               "      (" ++ ty ++ "* const*)raw_scratch,",
               "      (" ++ ty ++ "* const*)raw_outputs,",
               "      (" ++ ty ++ "*)raw_reduce_ws);",
               "}"
             ]

isStandaloneTranspose :: IRNode -> Bool
isStandaloneTranspose n = case (nodeDims n, nodeOp n) of
  ([r, c], OpView (ViewRef _ lay))
    | not (sdIsZero (nodeSize n)) -> matchTransposeLayout r c lay /= Nothing
  _ -> False

isDirectContigSumAll :: IRNode -> Bool
isDirectContigSumAll n = case nodeOp n of
  OpMapReduce [ViewRef _ lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
    | sdIsOne (nodeSize n) && sdIsPos len && isIdentityLayout len lay -> True
  _ -> False

needsStage2Sum :: IRNode -> Bool
needsStage2Sum n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec RedSum len))
    | sdIsOne (nodeSize n) && not (sdIsZero len) ->
        isDirectContigSumAll n
          || case sdAsConst len of
            Just c -> min 256 ((c + 1023) `div` 1024) > 1
            Nothing -> True
  _ -> False

needsStage2Extremum :: ReduceOp -> IRNode -> Bool
needsStage2Extremum rop n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec op len))
    | op == rop && sdIsOne (nodeSize n) && not (sdIsZero len) ->
        case sdAsConst len of
          Just c -> min 256 ((c + 1023) `div` 1024) > 1
          Nothing -> True
  _ -> False

isNonEmptyContract :: IRNode -> Bool
isNonEmptyContract n = case nodeOp n of
  OpContract cs ->
    not (sdIsZero (ctBatch cs))
      && not (sdIsZero (ctM cs))
      && not (sdIsZero (ctK cs))
      && not (sdIsZero (ctN cs))
  _ -> False

emitReduceCombineCUDA :: MathFlags -> DType -> ReduceOp -> String -> String -> String
emitReduceCombineCUDA mf dt rop a b =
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

-- | 16x16 shared-memory tiled exact 64-bit integer GEMM supporting all 4 transpose combinations,
-- strided leading dimensions, batched execution (blockIdx.z), and alpha/beta epilogue.
intGemmKernel :: String -> [String]
intGemmKernel ty =
  renderTemplate
    [("ty", ty)]
    """
    __global__ void htensor_int_gemm(const {{ty}}* __restrict__ A, int transA, size_t lda, size_t strideA, const {{ty}}* __restrict__ B, int transB, size_t ldb, size_t strideB, {{ty}}* __restrict__ C, size_t strideC, size_t m, size_t p, size_t n, {{ty}} alpha, {{ty}} beta, int hasBeta) {
      __shared__ {{ty}} As[16][16];
      __shared__ {{ty}} Bs[16][16];
      size_t b_idx = (size_t)blockIdx.z;
      const {{ty}}* Ab = A + b_idx * strideA;
      const {{ty}}* Bb = B + b_idx * strideB;
      {{ty}}* Cb = C + b_idx * strideC;
      size_t tx = (size_t)threadIdx.x;
      size_t ty_idx = (size_t)threadIdx.y;
      size_t row = (size_t)blockIdx.x * 16ULL + tx;
      size_t col = (size_t)blockIdx.y * 16ULL + ty_idx;
      {{ty}} acc = 0LL;
      for (size_t kt = 0ULL; kt < p; kt += 16ULL) {
        size_t a_k = kt + ty_idx;
        As[tx][ty_idx] = (row < m && a_k < p) ? (transA ? Ab[a_k + lda * row] : Ab[row + lda * a_k]) : 0LL;
        size_t b_k = kt + tx;
        Bs[tx][ty_idx] = (b_k < p && col < n) ? (transB ? Bb[col + ldb * b_k] : Bb[b_k + ldb * col]) : 0LL;
        __syncthreads();
        for (size_t k = 0ULL; k < 16ULL; ++k) {
          acc += As[tx][k] * Bs[k][ty_idx];
        }
        __syncthreads();
      }
      if (row < m && col < n) {
        size_t c_off = row + m * col;
        Cb[c_off] = hasBeta ? (alpha * acc + beta * Cb[c_off]) : (alpha * acc);
      }
    }
    """
    ++ [""]

tiledTransposeKernel :: String -> [String]
tiledTransposeKernel ty =
  renderTemplate
    [("ty", ty)]
    """
    __global__ void htensor_tiled_transpose(const {{ty}}* __restrict__ src, {{ty}}* __restrict__ dst, size_t m, size_t n) {
      __shared__ {{ty}} tile[32][33];
      size_t x = (size_t)blockIdx.x * 32ULL + (size_t)threadIdx.x;
      size_t y = (size_t)blockIdx.y * 32ULL + (size_t)threadIdx.y;
      if (x < m && y < n) tile[threadIdx.y][threadIdx.x] = src[x + m * y];
      __syncthreads();
      size_t ox = (size_t)blockIdx.y * 32ULL + (size_t)threadIdx.x;
      size_t oy = (size_t)blockIdx.x * 32ULL + (size_t)threadIdx.y;
      if (ox < n && oy < m) dst[ox + n * oy] = tile[threadIdx.x][threadIdx.y];
    }
    """
    ++ [""]

sumAllStrictKernel :: DType -> String -> [String]
sumAllStrictKernel dt ty =
  renderTemplate
    [("ty", ty), ("zero", cZeroLit dt)]
    """
    __global__ void htensor_sum_all_strict(const {{ty}}* __restrict__ src, {{ty}}* __restrict__ dst, size_t n) {
      {{ty}} acc = {{zero}};
      for (size_t i = 0ULL; i < n; ++i) acc += src[i];
      dst[0] = acc;
    }
    """
    ++ [""]

sumAllDetKernel :: DType -> String -> [String]
sumAllDetKernel dt ty =
  renderTemplate
    [("ty", ty), ("zero", cZeroLit dt)]
    """
    __global__ void htensor_sum_all_det(const {{ty}}* __restrict__ src, {{ty}}* __restrict__ dst, size_t n) {
      __shared__ {{ty}} warp_sums[8];
      size_t tid = (size_t)threadIdx.x;
      size_t bid = (size_t)blockIdx.x;
      size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
      {{ty}} acc = {{zero}};
      for (size_t i = bid * (size_t)blockDim.x + tid; i < n; i += stride) acc += src[i];
      acc += __shfl_down_sync(0xffffffffu, acc, 16);
      acc += __shfl_down_sync(0xffffffffu, acc, 8);
      acc += __shfl_down_sync(0xffffffffu, acc, 4);
      acc += __shfl_down_sync(0xffffffffu, acc, 2);
      acc += __shfl_down_sync(0xffffffffu, acc, 1);
      if ((tid & 31ULL) == 0ULL) warp_sums[tid >> 5] = acc;
      __syncthreads();
      if (tid < 32ULL) {
        {{ty}} w = (tid < 8ULL) ? warp_sums[tid] : {{zero}};
        w += __shfl_down_sync(0xffffffffu, w, 4);
        w += __shfl_down_sync(0xffffffffu, w, 2);
        w += __shfl_down_sync(0xffffffffu, w, 1);
        if (tid == 0ULL) dst[bid] = w;
      }
    }
    """
    ++ [""]

extremumAllDetKernel :: MathFlags -> DType -> String -> ReduceOp -> String -> [String]
extremumAllDetKernel mf dt ty rop kName =
  let comb = emitReduceCombineCUDA mf dt rop
   in renderTemplate
        [ ("kName", kName),
          ("ty", ty),
          ("zero", cZeroLit dt),
          ("combAccV", comb "acc" "v"),
          ("combShared", comb "sdata[tid]" "sdata[tid + s]")
        ]
        """
        __global__ void {{kName}}(const {{ty}}* __restrict__ src, {{ty}}* __restrict__ dst, size_t n) {
          __shared__ {{ty}} sdata[256];
          __shared__ int svalid[256];
          size_t tid = (size_t)threadIdx.x;
          size_t bid = (size_t)blockIdx.x;
          size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;
          int valid = 0;
          {{ty}} acc = {{zero}};
          for (size_t i = bid * (size_t)blockDim.x + tid; i < n; i += stride) {
            {{ty}} v = src[i];
            acc = valid ? {{combAccV}} : v;
            valid = 1;
          }
          sdata[tid] = acc;
          svalid[tid] = valid;
          __syncthreads();
          for (size_t s = 128ULL; s > 0ULL; s >>= 1) {
            if (tid < s && svalid[tid + s]) {
              sdata[tid] = svalid[tid] ? {{combShared}} : sdata[tid + s];
              svalid[tid] = 1;
            }
            __syncthreads();
          }
          if (tid == 0ULL) dst[bid] = sdata[0];
        }
        """
        ++ [""]

cappedGrid1D :: Int -> Int
cappedGrid1D len = max 1 (min 65535 ((len + 255) `div` 256))

grid1DExpr :: SymDim -> String
grid1DExpr s = case sdAsConst s of
  Just c -> show (cappedGrid1D c)
  Nothing -> "htensor_grid1d(" ++ cCastSz s ++ ")"

warpGrid1DExpr :: SymDim -> String
warpGrid1DExpr s = case sdAsConst s of
  Just c -> show (max 1 (min 65535 ((c + 7) `div` 8)))
  Nothing -> "htensor_warp_grid1d(" ++ cCastSz s ++ ")"

blockOutGrid1DExpr :: SymDim -> String
blockOutGrid1DExpr s = case sdAsConst s of
  Just c -> show (max 1 (min 65535 c))
  Nothing -> "htensor_block_out_grid1d(" ++ cCastSz s ++ ")"

ptrWithOffset :: String -> SymDim -> String
ptrWithOffset base off
  | sdIsZero off = base
  | otherwise = "(" ++ base ++ " + " ++ cCastSz off ++ ")"

emitDeviceKernel :: IM.IntMap Int -> [DimParam] -> MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitDeviceKernel hints dimParams mf dt ty nodePtr n =
  let sz = nodeSize n
      szHint = evalSymDimHint hints defaultDimHint sz
      nidStr = show (nodeId n)
      dstPtr = nodePtr (nodeId n)
      dimDecls = ["size_t d" ++ show (unDimId (dpId dp)) | dp <- dimParams]
      dimVoidLines =
        if null dimParams
          then []
          else ["  " ++ unwords ["(void)d" ++ show (unDimId (dpId dp)) ++ ";" | dp <- dimParams]]
      withDimParams baseParams = intercalate ", " (baseParams ++ dimDecls)
   in case nodeOp n of
        OpView (ViewRef _ lay)
          | sdIsZero sz || isContiguousLayout sz lay -> []
          | isStandaloneTranspose n -> []
          | isScalarLayout lay ->
              let kName = "htensor_view_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ ty ++ "* __restrict__ src", ty ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  if (" ++ cSz sz ++ " == 0ULL) return;",
                         "  const " ++ ty ++ " val = src[" ++ cSz (layOffset lay) ++ "];",
                         "  for (size_t i = idx; i < " ++ cCastSz sz ++ "; i += stride) {",
                         "    dst[i] = val;",
                         "  }",
                         "}",
                         ""
                       ]
          | otherwise ->
              let kName = "htensor_view_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ ty ++ "* __restrict__ src", ty ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  for (size_t i = idx; i < " ++ cCastSz sz ++ "; i += stride) {",
                         "    dst[i] = src[" ++ emitLayoutIndexC "i" lay ++ "];",
                         "  }",
                         "}",
                         ""
                       ]
        OpMapReduce _ _ Nothing | sdIsZero sz -> []
        OpMapReduce xs (ScalarBlock bs res) Nothing ->
          let hasAlias = any (\vr -> nodePtr (vrNode vr) == dstPtr) xs
              rQual = if hasAlias then "" else " __restrict__"
              params =
                [ "const " ++ ty ++ "*" ++ rQual ++ " a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [ty ++ "*" ++ rQual ++ " dst", "size_t n"]
                  ++ dimDecls
              kName = "htensor_fused_ew_" ++ nidStr
              scalarHoists =
                [ "  const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "];"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
              zeroGuard = ["  if (n == 0ULL) return;" | not (null scalarHoists) && not (sdIsPos sz)]
              argExpr i =
                let lay = vrLayout (xs !! i)
                 in if isScalarLayout lay
                      then "s" ++ show i
                      else "a" ++ show i ++ "[" ++ emitLayoutIndexC "i" lay ++ "]"
              bindLines =
                [ "    const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
                | (k, e) <- zip [0 :: Int ..] bs
                ]
              resLine = "    dst[i] = " ++ emitScalarCExpr mf dt argExpr res ++ ";"
              allContigOrScalar =
                all (\vr -> isIdentityLayout sz (vrLayout vr) || isScalarLayout (vrLayout vr)) xs
              vecInfo =
                if szHint >= 1024 && allContigOrScalar && not (null xs)
                  then case dt of
                    F32 -> Just (4 :: Int, "float4", "make_float4", ["x", "y", "z", "w"])
                    F64 -> Just (2 :: Int, "double2", "make_double2", ["x", "y"])
                    I64 -> Nothing
                  else Nothing
           in case vecInfo of
                Just (vw, vTy, vMake, fields) ->
                  let nonScalarIdxs = [i | (i, vr) <- zip [0 :: Int ..] xs, not (isScalarLayout (vrLayout vr))]
                      alignTerms =
                        "(uintptr_t)dst"
                          : ["(uintptr_t)a" ++ show i | i <- nonScalarIdxs]
                      alignCheck = "((" ++ intercalate " | " alignTerms ++ ") & 15ULL) == 0ULL"
                      vecLoads =
                        [ "      const " ++ vTy ++ " va" ++ show i ++ " = ((const " ++ vTy ++ "*)a" ++ show i ++ ")[vi];"
                        | i <- nonScalarIdxs
                        ]
                      emitLane (lIdx, fld) =
                        let laneArg i =
                              if isScalarLayout (vrLayout (xs !! i))
                                then "s" ++ show i
                                else "va" ++ show i ++ "." ++ fld
                            lBinds =
                              [ "        const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt laneArg e ++ ";"
                              | (k, e) <- zip [0 :: Int ..] bs
                              ]
                            lRes = "        r" ++ show lIdx ++ " = " ++ emitScalarCExpr mf dt laneArg res ++ ";"
                         in ["      {"] ++ lBinds ++ [lRes, "      }"]
                      laneResDecls =
                        "      " ++ ty ++ " " ++ intercalate ", " ["r" ++ show l | l <- [0 .. vw - 1]] ++ ";"
                      laneBlocks = concatMap emitLane (zip [0 :: Int ..] fields)
                      vecStore =
                        "      ((" ++ vTy ++ "*)dst)[vi] = " ++ vMake ++ "(" ++ intercalate ", " ["r" ++ show l | l <- [0 .. vw - 1]] ++ ");"
                   in [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {" ]
                        ++ dimVoidLines
                        ++ zeroGuard
                        ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                             "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                           ]
                        ++ scalarHoists
                        ++ [ "  if (" ++ alignCheck ++ ") {",
                             "    size_t vec_n = n / " ++ show vw ++ "ULL;",
                             "    for (size_t vi = idx; vi < vec_n; vi += stride) {"
                           ]
                        ++ vecLoads
                        ++ [laneResDecls]
                        ++ laneBlocks
                        ++ [ vecStore,
                             "    }",
                             "    for (size_t i = vec_n * " ++ show vw ++ "ULL + idx; i < n; i += stride) {"
                           ]
                        ++ map ("  " ++) bindLines
                        ++ [ "  " ++ resLine,
                             "    }",
                             "    return;",
                             "  }",
                             "  for (size_t i = idx; i < n; i += stride) {"
                           ]
                        ++ bindLines
                        ++ [ resLine,
                             "  }",
                             "}",
                             ""
                           ]
                Nothing ->
                  [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {" ]
                    ++ dimVoidLines
                    ++ zeroGuard
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                       ]
                    ++ scalarHoists
                    ++ ["  for (size_t i = idx; i < n; i += stride) {"]
                    ++ bindLines
                    ++ [ resLine,
                         "  }",
                         "}",
                         ""
                       ]
        OpMapReduce _ _ (Just _) | sdIsZero sz -> []
        OpMapReduce _ _ (Just (ReduceSpec _ rlen)) | sdIsZero rlen -> []
        OpMapReduce _ _ (Just (ReduceSpec RedSum _)) | isDirectContigSumAll n -> []
        OpMapReduce xs blk@(ScalarBlock bs res) (Just (ReduceSpec rop rlen)) ->
          let params =
                [ "const " ++ ty ++ "* __restrict__ a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [ty ++ "* __restrict__ dst"]
                  ++ dimDecls
              scalarHoists =
                [ "  const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "];"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
              zeroRlenGuard =
                if sdIsPos rlen || null scalarHoists
                  then []
                  else ["  if (" ++ cSz rlen ++ " == 0ULL) return;"]
              argAt idxVar i =
                let lay = vrLayout (xs !! i)
                 in if isScalarLayout lay
                      then "s" ++ show i
                      else "a" ++ show i ++ "[" ++ emitLayoutIndexC idxVar lay ++ "]"
              evalVal indent idxVar valName =
                [ indent ++ "const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt (argAt idxVar) e ++ ";"
                | (k, e) <- zip [0 :: Int ..] bs
                ]
                  ++ [indent ++ "const " ++ ty ++ " " ++ valName ++ " = " ++ emitScalarCExpr mf dt (argAt idxVar) res ++ ";"]
              comb = emitReduceCombineCUDA mf dt rop
              zero = cZeroLit dt
              rlenHint = evalSymDimHint hints defaultDimHint rlen
              rlenE = cCastSz rlen
              _ = blk
           in if sdIsOne sz
                then
                  if rop == RedSum && dt /= I64 && not (allowReassoc mf)
                    then
                      [ "__global__ void htensor_reduce_strict_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {"
                      ]
                        ++ dimVoidLines
                        ++ [ "  " ++ ty ++ " acc = " ++ zero ++ ";",
                             "  if (" ++ cSz rlen ++ " == 0ULL) { dst[0] = acc; return; }"
                           ]
                        ++ scalarHoists
                        ++ [ "  for (size_t i = 0ULL; i < " ++ rlenE ++ "; ++i) {"
                           ]
                        ++ evalVal "    " "i" "v"
                        ++ [ "    acc += v;",
                             "  }",
                             "  dst[0] = acc;",
                             "}",
                             ""
                           ]
                    else case rop of
                      RedSum ->
                        [ "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                          ++ dimVoidLines
                          ++ [ "  __shared__ " ++ ty ++ " warp_sums[8];",
                               "  size_t tid = (size_t)threadIdx.x;",
                               "  size_t bid = (size_t)blockIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                               "  if (" ++ cSz rlen ++ " == 0ULL) { if (tid == 0ULL && bid == 0ULL) dst[0] = " ++ zero ++ "; return; }"
                             ]
                          ++ scalarHoists
                          ++ [ "  " ++ ty ++ " acc = " ++ zero ++ ";",
                               "  for (size_t i = bid * (size_t)blockDim.x + tid; i < " ++ rlenE ++ "; i += stride) {"
                             ]
                          ++ evalVal "    " "i" "v"
                          ++ [ "    acc += v;",
                               "  }",
                               "  acc += __shfl_down_sync(0xffffffffu, acc, 16);",
                               "  acc += __shfl_down_sync(0xffffffffu, acc, 8);",
                               "  acc += __shfl_down_sync(0xffffffffu, acc, 4);",
                               "  acc += __shfl_down_sync(0xffffffffu, acc, 2);",
                               "  acc += __shfl_down_sync(0xffffffffu, acc, 1);",
                               "  if ((tid & 31ULL) == 0ULL) warp_sums[tid >> 5] = acc;",
                               "  __syncthreads();",
                               "  if (tid < 32ULL) {",
                               "    " ++ ty ++ " w = (tid < 8ULL) ? warp_sums[tid] : " ++ zero ++ ";",
                               "    w += __shfl_down_sync(0xffffffffu, w, 4);",
                               "    w += __shfl_down_sync(0xffffffffu, w, 2);",
                               "    w += __shfl_down_sync(0xffffffffu, w, 1);",
                               "    if (tid == 0ULL) dst[bid] = w;",
                               "  }",
                               "}",
                               ""
                             ]
                      _ ->
                        [ "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                          ++ dimVoidLines
                          ++ zeroRlenGuard
                          ++ [ "  __shared__ " ++ ty ++ " sdata[256];",
                               "  __shared__ int svalid[256];",
                               "  size_t tid = (size_t)threadIdx.x;",
                               "  size_t bid = (size_t)blockIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                             ]
                          ++ scalarHoists
                          ++ [ "  int valid = 0;",
                               "  " ++ ty ++ " acc = " ++ zero ++ ";",
                               "  for (size_t i = bid * (size_t)blockDim.x + tid; i < " ++ rlenE ++ "; i += stride) {"
                             ]
                          ++ evalVal "    " "i" "v"
                          ++ [ "    acc = valid ? " ++ comb "acc" "v" ++ " : v;",
                               "    valid = 1;",
                               "  }",
                               "  sdata[tid] = acc;",
                               "  svalid[tid] = valid;",
                               "  __syncthreads();",
                               "  for (size_t s = 128ULL; s > 0ULL; s >>= 1) {",
                               "    if (tid < s && svalid[tid + s]) {",
                               "      sdata[tid] = svalid[tid] ? " ++ comb "sdata[tid]" "sdata[tid + s]" ++ " : sdata[tid + s];",
                               "      svalid[tid] = 1;",
                               "    }",
                               "    __syncthreads();",
                               "  }",
                               "  if (tid == 0ULL) dst[bid] = sdata[0];",
                               "}",
                               ""
                             ]
                else
                  -- Axis reduction (sz != 1)
                  let useSeqThread = (rop == RedSum && dt /= I64 && not (allowReassoc mf)) || rlenHint <= 32
                      useWarpPerOut = rop == RedSum && not useSeqThread && rlenHint <= 256
                   in if useSeqThread
                        then
                          [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                            ++ dimVoidLines
                            ++ zeroRlenGuard
                            ++ [ "  size_t idx0 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                                 "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                               ]
                            ++ scalarHoists
                            ++ [ "  for (size_t o = idx0; o < " ++ cCastSz sz ++ "; o += stride) {",
                                 "    const size_t base = o * " ++ rlenE ++ ";"
                               ]
                            ++ ( case rop of
                                   RedSum ->
                                     [ "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                       "    for (size_t r = 0ULL; r < " ++ rlenE ++ "; ++r) {",
                                       "      const size_t idx = base + r;"
                                     ]
                                       ++ evalVal "      " "idx" "v"
                                       ++ [ "      acc += v;",
                                            "    }",
                                            "    dst[o] = acc;"
                                          ]
                                   _ ->
                                     evalVal "    " "base" "v0"
                                       ++ [ "    " ++ ty ++ " acc = v0;",
                                            "    for (size_t r = 1ULL; r < " ++ rlenE ++ "; ++r) {",
                                            "      const size_t idx = base + r;"
                                          ]
                                       ++ evalVal "      " "idx" "v"
                                       ++ [ "      acc = " ++ comb "acc" "v" ++ ";",
                                            "    }",
                                            "    dst[o] = acc;"
                                          ]
                               )
                            ++ [ "  }",
                                 "}",
                                 ""
                               ]
                        else
                          if useWarpPerOut
                            then
                              [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                                ++ dimVoidLines
                                ++ zeroRlenGuard
                                ++ [ "  size_t warp_id = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;",
                                     "  size_t lane = (size_t)threadIdx.x & 31ULL;",
                                     "  size_t warp_stride = ((size_t)blockDim.x * (size_t)gridDim.x) >> 5;"
                                   ]
                                ++ scalarHoists
                                ++ [ "  for (size_t o = warp_id; o < " ++ cCastSz sz ++ "; o += warp_stride) {",
                                     "    const size_t base = o * " ++ rlenE ++ ";",
                                     "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                     "    for (size_t r = lane; r < " ++ rlenE ++ "; r += 32ULL) {",
                                     "      const size_t idx = base + r;"
                                   ]
                                ++ evalVal "      " "idx" "v"
                                ++ [ "      acc += v;",
                                     "    }",
                                     "    acc += __shfl_down_sync(0xffffffffu, acc, 16);",
                                     "    acc += __shfl_down_sync(0xffffffffu, acc, 8);",
                                     "    acc += __shfl_down_sync(0xffffffffu, acc, 4);",
                                     "    acc += __shfl_down_sync(0xffffffffu, acc, 2);",
                                     "    acc += __shfl_down_sync(0xffffffffu, acc, 1);",
                                     "    if (lane == 0ULL) dst[o] = acc;",
                                     "  }",
                                     "}",
                                     ""
                                   ]
                            else
                              if rop == RedSum
                                then
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                                    ++ dimVoidLines
                                    ++ zeroRlenGuard
                                    ++ [ "  __shared__ " ++ ty ++ " warp_sums[8];",
                                         "  size_t tid = (size_t)threadIdx.x;"
                                       ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < " ++ cCastSz sz ++ "; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * " ++ rlenE ++ ";",
                                         "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                         "    for (size_t r = tid; r < " ++ rlenE ++ "; r += 256ULL) {",
                                         "      const size_t idx = base + r;"
                                       ]
                                    ++ evalVal "      " "idx" "v"
                                    ++ [ "      acc += v;",
                                         "    }",
                                         "    acc += __shfl_down_sync(0xffffffffu, acc, 16);",
                                         "    acc += __shfl_down_sync(0xffffffffu, acc, 8);",
                                         "    acc += __shfl_down_sync(0xffffffffu, acc, 4);",
                                         "    acc += __shfl_down_sync(0xffffffffu, acc, 2);",
                                         "    acc += __shfl_down_sync(0xffffffffu, acc, 1);",
                                         "    if ((tid & 31ULL) == 0ULL) warp_sums[tid >> 5] = acc;",
                                         "    __syncthreads();",
                                         "    if (tid < 32ULL) {",
                                         "      " ++ ty ++ " w = (tid < 8ULL) ? warp_sums[tid] : " ++ zero ++ ";",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 4);",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 2);",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 1);",
                                         "      if (tid == 0ULL) dst[o] = w;",
                                         "    }",
                                         "    __syncthreads();",
                                         "  }",
                                         "}",
                                         ""
                                       ]
                                else
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {" ]
                                    ++ dimVoidLines
                                    ++ zeroRlenGuard
                                    ++ [ "  __shared__ " ++ ty ++ " sdata[256];",
                                         "  __shared__ int svalid[256];",
                                         "  size_t tid = (size_t)threadIdx.x;"
                                       ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < " ++ cCastSz sz ++ "; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * " ++ rlenE ++ ";",
                                         "    int valid = 0;",
                                         "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                         "    for (size_t r = tid; r < " ++ rlenE ++ "; r += 256ULL) {",
                                         "      const size_t idx = base + r;"
                                       ]
                                    ++ evalVal "      " "idx" "v"
                                    ++ [ "      acc = valid ? " ++ comb "acc" "v" ++ " : v;",
                                         "      valid = 1;",
                                         "    }",
                                         "    sdata[tid] = acc;",
                                         "    svalid[tid] = valid;",
                                         "    __syncthreads();",
                                         "    for (size_t s = 128ULL; s > 0ULL; s >>= 1) {",
                                         "      if (tid < s && svalid[tid + s]) {",
                                         "        sdata[tid] = svalid[tid] ? " ++ comb "sdata[tid]" "sdata[tid + s]" ++ " : sdata[tid + s];",
                                         "        svalid[tid] = 1;",
                                         "      }",
                                         "      __syncthreads();",
                                         "    }",
                                         "    if (tid == 0ULL) dst[o] = sdata[0];",
                                         "    __syncthreads();",
                                         "  }",
                                         "}",
                                         ""
                                       ]
        OpContract cs
          | not (sdIsZero (ctBatch cs))
              && not (sdIsZero (ctM cs))
              && not (sdIsZero (ctN cs))
              && not (sdIsPos (ctK cs)),
            Just _ <- ctC cs ->
              let kName = "htensor_scale_c_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ ty ++ "* __restrict__ src", ty ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  for (size_t i = idx; i < " ++ cCastSz (ctBatch cs * ctM cs * ctN cs) ++ "; i += stride) {",
                         "    dst[i] = " ++ cLiteral dt (ctBeta cs) ++ " * src[i];",
                         "  }",
                         "}",
                         ""
                       ]
        OpScatter bg ps
          | sdIsZero sz -> []
          | otherwise ->
              let covered = sum [symLayoutSize (spDstLayout p) | p <- ps]
                  needsFillKernel =
                    not (sdGe covered sz) && not (isPosZeroLit bg || (dt == I64 && isAnyZeroLit bg))
                  fillKernel =
                    if needsFillKernel
                      then
                        [ "__global__ void htensor_scatter_fill_" ++ nidStr ++ "(" ++ withDimParams [ty ++ "* __restrict__ dst"] ++ ") {" ]
                          ++ dimVoidLines
                          ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                               "  const " ++ ty ++ " bg_val = " ++ cLiteral dt bg ++ ";",
                               "  for (size_t i = idx; i < " ++ cCastSz sz ++ "; i += stride) {",
                               "    dst[i] = bg_val;",
                               "  }",
                               "}",
                               ""
                             ]
                      else []
                  pieceKernels = concatMap emitPieceKernel (zip [0 :: Int ..] ps)
                  emitPieceKernel (pIdx, ScatterPiece (ViewRef _ srcLay) dstLay) =
                    let pSz = symLayoutSize dstLay
                     in if sdIsZero pSz || (isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay)
                          then []
                          else
                            let kName = "htensor_scatter_" ++ nidStr ++ "_" ++ show pIdx
                                srcElem =
                                  if isScalarLayout srcLay
                                    then "src[" ++ cSz (layOffset srcLay) ++ "]"
                                    else "src[" ++ emitLayoutIndexC "i" srcLay ++ "]"
                             in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ ty ++ "* __restrict__ src", ty ++ "* __restrict__ dst"] ++ ") {" ]
                                  ++ dimVoidLines
                                  ++ (if sdIsPos pSz || not (isScalarLayout srcLay) then [] else ["  if (" ++ cSz pSz ++ " == 0ULL) return;"])
                                  ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                                       "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                                       "  for (size_t i = idx; i < " ++ cCastSz pSz ++ "; i += stride) {",
                                       "    dst[" ++ emitLayoutIndexC "i" dstLay ++ "] = " ++ srcElem ++ ";",
                                       "  }",
                                       "}",
                                       ""
                                     ]
               in fillKernel ++ pieceKernels
        _ -> []

emitHostLaunch :: IM.IntMap Int -> [DimParam] -> MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitHostLaunch hints dimParams mf dt ty nodePtr n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
      checkLaunch = "  HTENSOR_CUDA_CHECK(cudaGetLastError());"
      dimCallArgs = ["d" ++ show (unDimId (dpId dp)) | dp <- dimParams]
      withDimCall baseArgs = intercalate ", " (baseArgs ++ dimCallArgs)
      guardPos cond stmts =
        if sdIsPos cond
          then stmts
          else ["  if (" ++ cSz cond ++ " > 0ULL) {"] ++ map ("  " ++) stmts ++ ["  }"]
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpView (ViewRef src lay)
          | sdIsZero sz || dst == nodePtr src -> []
          | isContiguousLayout sz lay ->
              guardPos
                sz
                [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                    ++ dst
                    ++ ", "
                    ++ ptrWithOffset (nodePtr src) (layOffset lay)
                    ++ ", "
                    ++ cCastSz sz
                    ++ " * sizeof("
                    ++ ty
                    ++ "), cudaMemcpyDeviceToDevice, stream));"
                ]
          | [outR, outC] <- nodeDims n,
            Just (origM, origN) <- matchTransposeLayout outR outC lay ->
              let gx = case sdAsConst origM of
                    Just cm -> show ((cm + 31) `div` 32)
                    Nothing -> "(unsigned int)((" ++ cCastSz origM ++ " + 31ULL) / 32ULL)"
                  gy = case sdAsConst origN of
                    Just cn -> show ((cn + 31) `div` 32)
                    Nothing -> "(unsigned int)((" ++ cCastSz origN ++ " + 31ULL) / 32ULL)"
               in guardPos
                    (origM * origN)
                    [ "  htensor_tiled_transpose<<<dim3("
                        ++ gx
                        ++ ", "
                        ++ gy
                        ++ "), dim3(32, 32), 0, stream>>>("
                        ++ nodePtr src
                        ++ ", "
                        ++ dst
                        ++ ", "
                        ++ cCastSz origM
                        ++ ", "
                        ++ cCastSz origN
                        ++ ");",
                      checkLaunch
                    ]
          | otherwise ->
              guardPos
                sz
                [ "  htensor_view_"
                    ++ nidStr
                    ++ "<<<"
                    ++ grid1DExpr sz
                    ++ ", 256, 0, stream>>>("
                    ++ withDimCall [nodePtr src, dst]
                    ++ ");",
                  checkLaunch
                ]
        OpMapReduce _ _ Nothing | sdIsZero sz -> []
        OpMapReduce xs _ Nothing ->
          let args = map (nodePtr . vrNode) xs ++ [dst, cCastSz sz]
           in guardPos
                sz
                [ "  htensor_fused_ew_"
                    ++ nidStr
                    ++ "<<<"
                    ++ grid1DExpr sz
                    ++ ", 256, 0, stream>>>("
                    ++ withDimCall args
                    ++ ");",
                  checkLaunch
                ]
        OpMapReduce _ _ (Just _) | sdIsZero sz -> []
        OpMapReduce _ _ (Just (ReduceSpec _ rlen)) | sdIsZero rlen ->
          guardPos
            sz
            [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                ++ dst
                ++ ", 0, "
                ++ cCastSz sz
                ++ " * sizeof("
                ++ ty
                ++ "), stream));"
            ]
        OpMapReduce xs _ (Just (ReduceSpec rop rlen))
          | sdIsOne sz,
            isDirectContigSumAll n,
            [ViewRef dep _] <- xs ->
              if dt /= I64 && not (allowReassoc mf)
                then
                  [ "  htensor_sum_all_strict<<<1, 1, 0, stream>>>("
                      ++ nodePtr dep
                      ++ ", "
                      ++ dst
                      ++ ", "
                      ++ cCastSz rlen
                      ++ ");",
                    checkLaunch
                  ]
                else case sdAsConst rlen of
                  Just rlenC ->
                    let nblocks = min 256 ((rlenC + 1023) `div` 1024)
                     in if nblocks <= 1
                          then
                            [ "  htensor_sum_all_det<<<1, 256, 0, stream>>>("
                                ++ nodePtr dep
                                ++ ", "
                                ++ dst
                                ++ ", "
                                ++ cCastSz rlen
                                ++ ");",
                              checkLaunch
                            ]
                          else
                            [ "  if (d_reduce_ws != NULL) {",
                              "    htensor_sum_all_det<<<"
                                ++ show nblocks
                                ++ ", 256, 0, stream>>>("
                                ++ nodePtr dep
                                ++ ", d_reduce_ws, "
                                ++ cCastSz rlen
                                ++ ");",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "    htensor_sum_all_det<<<1, 256, 0, stream>>>(d_reduce_ws, "
                                ++ dst
                                ++ ", (size_t)"
                                ++ show nblocks
                                ++ "ULL);",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "  } else {",
                              "    htensor_sum_all_det<<<1, 256, 0, stream>>>("
                                ++ nodePtr dep
                                ++ ", "
                                ++ dst
                                ++ ", "
                                ++ cCastSz rlen
                                ++ ");",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "  }"
                            ]
                  Nothing ->
                    [ "  {",
                      "    size_t _rlen = " ++ cCastSz rlen ++ ";",
                      "    size_t _nb = (_rlen + 1023ULL) / 1024ULL;",
                      "    if (_nb > 256ULL) _nb = 256ULL;",
                      "    if (_nb <= 1ULL || d_reduce_ws == NULL) {",
                      "      htensor_sum_all_det<<<1, 256, 0, stream>>>(" ++ nodePtr dep ++ ", " ++ dst ++ ", _rlen);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "    } else {",
                      "      htensor_sum_all_det<<<(unsigned int)_nb, 256, 0, stream>>>(" ++ nodePtr dep ++ ", d_reduce_ws, _rlen);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "      htensor_sum_all_det<<<1, 256, 0, stream>>>(d_reduce_ws, " ++ dst ++ ", _nb);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "    }",
                      "  }"
                    ]
          | sdIsOne sz ->
              let inArgs = map (nodePtr . vrNode) xs
               in if rop == RedSum && dt /= I64 && not (allowReassoc mf)
                    then
                      [ "  htensor_reduce_strict_"
                          ++ nidStr
                          ++ "<<<1, 1, 0, stream>>>("
                          ++ withDimCall (inArgs ++ [dst])
                          ++ ");",
                        checkLaunch
                      ]
                    else
                      let stage2Fn = case rop of
                            RedSum -> "htensor_sum_all_det"
                            RedMax -> "htensor_max_all_det"
                            RedMin -> "htensor_min_all_det"
                       in case sdAsConst rlen of
                            Just rlenC ->
                              let nblocks = min 256 ((rlenC + 1023) `div` 1024)
                               in if nblocks <= 1
                                    then
                                      [ "  htensor_reduce_det_"
                                          ++ nidStr
                                          ++ "<<<1, 256, 0, stream>>>("
                                          ++ withDimCall (inArgs ++ [dst])
                                          ++ ");",
                                        checkLaunch
                                      ]
                                    else
                                      [ "  if (d_reduce_ws != NULL) {",
                                        "    htensor_reduce_det_"
                                          ++ nidStr
                                          ++ "<<<"
                                          ++ show nblocks
                                          ++ ", 256, 0, stream>>>("
                                          ++ withDimCall (inArgs ++ ["d_reduce_ws"])
                                          ++ ");",
                                        "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                        "    "
                                          ++ stage2Fn
                                          ++ "<<<1, 256, 0, stream>>>(d_reduce_ws, "
                                          ++ dst
                                          ++ ", (size_t)"
                                          ++ show nblocks
                                          ++ "ULL);",
                                        "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                        "  } else {",
                                        "    htensor_reduce_det_"
                                          ++ nidStr
                                          ++ "<<<1, 256, 0, stream>>>("
                                          ++ withDimCall (inArgs ++ [dst])
                                          ++ ");",
                                        "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                        "  }"
                                      ]
                            Nothing ->
                              [ "  {",
                                "    size_t _rlen = " ++ cCastSz rlen ++ ";",
                                "    size_t _nb = (_rlen + 1023ULL) / 1024ULL;",
                                "    if (_nb > 256ULL) _nb = 256ULL;",
                                "    if (_nb <= 1ULL || d_reduce_ws == NULL) {",
                                "      htensor_reduce_det_" ++ nidStr ++ "<<<1, 256, 0, stream>>>(" ++ withDimCall (inArgs ++ [dst]) ++ ");",
                                "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "    } else {",
                                "      htensor_reduce_det_" ++ nidStr ++ "<<<(unsigned int)_nb, 256, 0, stream>>>(" ++ withDimCall (inArgs ++ ["d_reduce_ws"]) ++ ");",
                                "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "      " ++ stage2Fn ++ "<<<1, 256, 0, stream>>>(d_reduce_ws, " ++ dst ++ ", _nb);",
                                "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "    }",
                                "  }"
                              ]
          | otherwise ->
              let inArgs = map (nodePtr . vrNode) xs ++ [dst]
                  rlenHint = evalSymDimHint hints defaultDimHint rlen
                  useSeqThread = (rop == RedSum && dt /= I64 && not (allowReassoc mf)) || rlenHint <= 32
                  useWarpPerOut = rop == RedSum && not useSeqThread && rlenHint <= 256
                  blocksExpr =
                    if useSeqThread
                      then grid1DExpr sz
                      else
                        if useWarpPerOut
                          then warpGrid1DExpr sz
                          else blockOutGrid1DExpr sz
                  launchLines =
                    if sdIsPos rlen
                      then
                        [ "  htensor_reduce_axis_"
                            ++ nidStr
                            ++ "<<<"
                            ++ blocksExpr
                            ++ ", 256, 0, stream>>>("
                            ++ withDimCall inArgs
                            ++ ");",
                          checkLaunch
                        ]
                      else
                        [ "  if (" ++ cSz rlen ++ " == 0ULL) {",
                          "    HTENSOR_CUDA_CHECK(cudaMemsetAsync(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ ty ++ "), stream));",
                          "  } else {",
                          "    htensor_reduce_axis_"
                            ++ nidStr
                            ++ "<<<"
                            ++ blocksExpr
                            ++ ", 256, 0, stream>>>("
                            ++ withDimCall inArgs
                            ++ ");",
                          "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                          "  }"
                        ]
               in guardPos sz launchLines
        OpContract cs ->
          emitContractCUDA dimCallArgs dt ty nodePtr dst nidStr cs
        OpScatter bg ps
          | sdIsZero sz -> []
          | otherwise ->
              let covered = sum [symLayoutSize (spDstLayout p) | p <- ps]
                  bgLaunch
                    | sdGe covered sz = []
                    | isPosZeroLit bg || (dt == I64 && isAnyZeroLit bg) =
                        guardPos
                          sz
                          [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                              ++ dst
                              ++ ", 0, "
                              ++ cCastSz sz
                              ++ " * sizeof("
                              ++ ty
                              ++ "), stream));"
                          ]
                    | otherwise =
                        guardPos
                          sz
                          [ "  htensor_scatter_fill_"
                              ++ nidStr
                              ++ "<<<"
                              ++ grid1DExpr sz
                              ++ ", 256, 0, stream>>>("
                              ++ withDimCall [dst]
                              ++ ");",
                            checkLaunch
                          ]
                  pieceLaunches = concatMap emitPieceLaunch (zip [0 :: Int ..] ps)
                  emitPieceLaunch (pIdx, ScatterPiece (ViewRef srcId srcLay) dstLay) =
                    let pSz = symLayoutSize dstLay
                     in if sdIsZero pSz
                          then []
                          else
                            if isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay
                              then
                                guardPos
                                  pSz
                                  [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                                      ++ ptrWithOffset dst (layOffset dstLay)
                                      ++ ", "
                                      ++ ptrWithOffset (nodePtr srcId) (layOffset srcLay)
                                      ++ ", "
                                      ++ cCastSz pSz
                                      ++ " * sizeof("
                                      ++ ty
                                      ++ "), cudaMemcpyDeviceToDevice, stream));"
                                  ]
                              else
                                guardPos
                                  pSz
                                  [ "  htensor_scatter_"
                                      ++ nidStr
                                      ++ "_"
                                      ++ show pIdx
                                      ++ "<<<"
                                      ++ grid1DExpr pSz
                                      ++ ", 256, 0, stream>>>("
                                      ++ withDimCall [nodePtr srcId, dst]
                                      ++ ");",
                                    checkLaunch
                                  ]
               in bgLaunch ++ pieceLaunches

emitContractCUDA ::
  [String] ->
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  ContractSpec ->
  [String]
emitContractCUDA dimCallArgs dt ty nodePtr dst nidStr cs
  | sdIsZero batch || sdIsZero m || sdIsZero n' = []
  | sdIsZero k = emitZeroK
  | otherwise =
      let BatchedMatrixLayout offA ta lda strideA =
            case matchBatchedMatrixLayout m k batch (vrLayout (ctA cs)) of
              Just ml -> ml
              Nothing -> error ("Data.Tensor.Compiler.CUDA: non-BLAS layout on ctA of %" ++ nidStr)
          BatchedMatrixLayout offB tb ldb strideB =
            case matchBatchedMatrixLayout k n' batch (vrLayout (ctB cs)) of
              Just ml -> ml
              Nothing -> error ("Data.Tensor.Compiler.CUDA: non-BLAS layout on ctB of %" ++ nidStr)
          aBase = ptrWithOffset (nodePtr (vrNode (ctA cs))) offA
          bBase = ptrWithOffset (nodePtr (vrNode (ctB cs))) offB
          totalElems = batch * m * n'
          prepC = case ctC cs of
            Nothing -> []
            Just (ViewRef cId cLay)
              | nodePtr cId == dst && sdIsZero (layOffset cLay) -> []
              | otherwise ->
                  [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (nodePtr cId) (layOffset cLay)
                      ++ ", "
                      ++ cCastSz totalElems
                      ++ " * sizeof("
                      ++ ty
                      ++ "), cudaMemcpyDeviceToDevice, stream));"
                  ]
          alphaStr = cLiteral dt (ctAlpha cs)
          betaStr = case ctC cs of
            Nothing -> cZeroLit dt
            Just _ -> cLiteral dt (ctBeta cs)
          hasBetaInt = case ctC cs of
            Nothing -> "0"
            Just _ -> "1"
          coreBody =
            prepC
              ++ case dt of
                I64 ->
                  let gx = case sdAsConst m of
                        Just cm -> show ((cm + 15) `div` 16)
                        Nothing -> "(unsigned int)((" ++ cCastSz m ++ " + 15ULL) / 16ULL)"
                      gy = case sdAsConst n' of
                        Just cn -> show ((cn + 15) `div` 16)
                        Nothing -> "(unsigned int)((" ++ cCastSz n' ++ " + 15ULL) / 16ULL)"
                      gz = case sdAsConst batch of
                        Just cb -> show cb
                        Nothing -> "(unsigned int)(" ++ cCastSz batch ++ ")"
                      taInt = if ta then "1" else "0"
                      tbInt = if tb then "1" else "0"
                   in [ "  htensor_int_gemm<<<dim3("
                          ++ gx
                          ++ ", "
                          ++ gy
                          ++ ", "
                          ++ gz
                          ++ "), dim3(16, 16), 0, stream>>>("
                          ++ aBase
                          ++ ", "
                          ++ taInt
                          ++ ", "
                          ++ cCastSz lda
                          ++ ", "
                          ++ cCastSz strideA
                          ++ ", "
                          ++ bBase
                          ++ ", "
                          ++ tbInt
                          ++ ", "
                          ++ cCastSz ldb
                          ++ ", "
                          ++ cCastSz strideB
                          ++ ", "
                          ++ dst
                          ++ ", "
                          ++ cCastSz (m * n')
                          ++ ", "
                          ++ cCastSz m
                          ++ ", "
                          ++ cCastSz k
                          ++ ", "
                          ++ cCastSz n'
                          ++ ", "
                          ++ alphaStr
                          ++ ", "
                          ++ betaStr
                          ++ ", "
                          ++ hasBetaInt
                          ++ ");",
                        "  HTENSOR_CUDA_CHECK(cudaGetLastError());"
                      ]
                _ ->
                  let cTa = if ta then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      cTb = if tb then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      ldc = sdMax1 m
                   in if sdIsOne batch
                        then
                          let gemmFn = case dt of
                                F32 -> "cublasSgemm"
                                _ -> "cublasDgemm"
                           in [ "  {",
                                "    const " ++ ty ++ " alpha = " ++ alphaStr ++ ";",
                                "    const " ++ ty ++ " beta = " ++ betaStr ++ ";",
                                "    HTENSOR_CUBLAS_CHECK("
                                  ++ gemmFn
                                  ++ "(handle, "
                                  ++ cTa
                                  ++ ", "
                                  ++ cTb
                                  ++ ", "
                                  ++ cBlasInt m
                                  ++ ", "
                                  ++ cBlasInt n'
                                  ++ ", "
                                  ++ cBlasInt k
                                  ++ ", &alpha, "
                                  ++ aBase
                                  ++ ", "
                                  ++ cBlasInt lda
                                  ++ ", "
                                  ++ bBase
                                  ++ ", "
                                  ++ cBlasInt ldb
                                  ++ ", &beta, "
                                  ++ dst
                                  ++ ", "
                                  ++ cBlasInt ldc
                                  ++ "));",
                                "  }"
                              ]
                        else
                          let gemmFn = case dt of
                                F32 -> "cublasSgemmStridedBatched"
                                _ -> "cublasDgemmStridedBatched"
                           in [ "  {",
                                "    const " ++ ty ++ " alpha = " ++ alphaStr ++ ";",
                                "    const " ++ ty ++ " beta = " ++ betaStr ++ ";",
                                "    HTENSOR_CUBLAS_CHECK("
                                  ++ gemmFn
                                  ++ "(handle, "
                                  ++ cTa
                                  ++ ", "
                                  ++ cTb
                                  ++ ", "
                                  ++ cBlasInt m
                                  ++ ", "
                                  ++ cBlasInt n'
                                  ++ ", "
                                  ++ cBlasInt k
                                  ++ ", &alpha, "
                                  ++ aBase
                                  ++ ", "
                                  ++ cBlasInt lda
                                  ++ ", "
                                  ++ cLongLong strideA
                                  ++ ", "
                                  ++ bBase
                                  ++ ", "
                                  ++ cBlasInt ldb
                                  ++ ", "
                                  ++ cLongLong strideB
                                  ++ ", &beta, "
                                  ++ dst
                                  ++ ", "
                                  ++ cBlasInt ldc
                                  ++ ", "
                                  ++ cLongLong (m * n')
                                  ++ ", "
                                  ++ cBlasInt batch
                                  ++ "));",
                                "  }"
                              ]
          guardedK =
            if sdIsPos k
              then coreBody
              else
                ["  if (" ++ cSz k ++ " == 0ULL) {"]
                  ++ map ("  " ++) emitZeroK
                  ++ ["  } else {"]
                  ++ map ("  " ++) coreBody
                  ++ ["  }"]
       in if sdIsPos totalElems
            then guardedK
            else ["  if (" ++ cSz totalElems ++ " > 0ULL) {"] ++ map ("  " ++) guardedK ++ ["  }"]
  where
    batch = ctBatch cs
    m = ctM cs
    k = ctK cs
    n' = ctN cs
    withDimCall baseArgs = intercalate ", " (baseArgs ++ dimCallArgs)
    emitZeroK = case ctC cs of
      Nothing ->
        [ "  if (" ++ cSz (batch * m * n') ++ " > 0ULL) HTENSOR_CUDA_CHECK(cudaMemsetAsync("
            ++ dst
            ++ ", 0, "
            ++ cCastSz (batch * m * n')
            ++ " * sizeof("
            ++ ty
            ++ "), stream));"
        ]
      Just (ViewRef cId cLay) ->
        [ "  if (" ++ cSz (batch * m * n') ++ " > 0ULL) {",
          "    htensor_scale_c_"
            ++ nidStr
            ++ "<<<"
            ++ grid1DExpr (batch * m * n')
            ++ ", 256, 0, stream>>>("
            ++ withDimCall [ptrWithOffset (nodePtr cId) (layOffset cLay), dst]
            ++ ");",
          "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
          "  }"
        ]
