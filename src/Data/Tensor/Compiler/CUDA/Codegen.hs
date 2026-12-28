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

emitCUDAGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String
emitCUDAGraphWith cfg g mp =
  let mf = mathFlags cfg
      dt = gDType g
      ty = cTypeName dt
      locOf nid = mpNodeLoc mp IM.! nid
      ptrExpr loc = case loc of
        LocInput k -> "d_inputs[" ++ show k ++ "]"
        LocConst k -> "d_consts[" ++ show k ++ "]"
        LocScratch s -> "d_scratch[" ++ show s ++ "]"
        LocOutput k -> "d_outputs[" ++ show k ++ "]"
      nodePtr nid = ptrExpr (locOf nid)
      outNodes = findOutputNodes g
      nodes = gNodes g
      kernels = concatMap (emitDeviceKernel mf dt ty nodePtr) nodes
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
        typeHelpers
          ++ (if needsTransposeHelper then tiledTransposeKernel ty else [])
          ++ (if needsStrictSumHelper then sumAllStrictKernel dt ty else [])
          ++ (if needsDetSumHelper then sumAllDetKernel dt ty else [])
          ++ (if needsDetMaxHelper then extremumAllDetKernel mf dt ty RedMax "htensor_max_all_det" else [])
          ++ (if needsDetMinHelper then extremumAllDetKernel mf dt ty RedMin "htensor_min_all_det" else [])
          ++ (if needsIntGemmHelper then intGemmKernel ty else [])
      hostDispatches = concatMap (emitHostLaunch mf dt ty nodePtr) nodes
      copyOut =
        concat
          [ if needsCopy && nodeSize outNode > 0
              then
                [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync(d_outputs["
                    ++ show outIdx
                    ++ "], "
                    ++ nodePtr (nodeId outNode)
                    ++ ", (size_t)"
                    ++ show (nodeSize outNode)
                    ++ "ULL * sizeof("
                    ++ ty
                    ++ "), cudaMemcpyDeviceToDevice, stream));"
                ]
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
               "    const " ++ ty ++ "* const* d_inputs,",
               "    const " ++ ty ++ "* const* d_consts,",
               "    " ++ ty ++ "* const* d_scratch,",
               "    " ++ ty ++ "* const* d_outputs,",
               "    " ++ ty ++ "* d_reduce_ws) {"
             ]
          ++ cublasSetup
          ++ [ "  (void)stream; (void)d_inputs; (void)d_consts; (void)d_scratch; (void)d_outputs; (void)d_reduce_ws;"
             ]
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
               "  return htensor_cuda_run_impl(handle, stream, d_inputs, d_consts, d_scratch, outs, NULL);",
               "}",
               "",
               "extern \"C\" HTENSOR_CUDA_EXPORT int htensor_cuda_entry(",
               "    void* raw_handle,",
               "    void* raw_stream,",
               "    const void* const* raw_inputs,",
               "    const void* const* raw_consts,",
               "    void* const* raw_scratch,",
               "    void* const* raw_outputs,",
               "    void* raw_reduce_ws) {",
               "  return htensor_cuda_run_impl(",
               "      (cublasHandle_t)raw_handle,",
               "      (cudaStream_t)raw_stream,",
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
    | nodeSize n > 0 -> matchTransposeLayout r c lay /= Nothing
  _ -> False

isDirectContigSumAll :: IRNode -> Bool
isDirectContigSumAll n = case nodeOp n of
  OpMapReduce [ViewRef _ lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
    | nodeSize n == 1 && len > 0 && isIdentityLayout len lay -> True
  _ -> False

needsStage2Sum :: IRNode -> Bool
needsStage2Sum n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec RedSum len))
    | nodeSize n == 1 && len > 0 ->
        isDirectContigSumAll n || min 256 ((len + 1023) `div` 1024) > 1
  _ -> False

needsStage2Extremum :: ReduceOp -> IRNode -> Bool
needsStage2Extremum rop n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec op len))
    | op == rop && nodeSize n == 1 && min 256 ((len + 1023) `div` 1024) > 1 -> True
  _ -> False

isNonEmptyContract :: IRNode -> Bool
isNonEmptyContract n = case nodeOp n of
  OpContract cs -> ctBatch cs > 0 && ctM cs > 0 && ctK cs > 0 && ctN cs > 0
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

ptrWithOffset :: String -> Int -> String
ptrWithOffset base 0 = base
ptrWithOffset base off = "(" ++ base ++ " + (size_t)" ++ show off ++ "ULL)"

emitDeviceKernel :: MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitDeviceKernel mf dt ty nodePtr n =
  let sz = nodeSize n
      nidStr = show (nodeId n)
      dstPtr = nodePtr (nodeId n)
   in case nodeOp n of
        OpView (ViewRef _ lay)
          | sz == 0 || isContiguousLayout sz lay -> []
          | isStandaloneTranspose n -> []
          | isScalarLayout lay ->
              let kName = "htensor_view_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
                    "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                    "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                    "  const " ++ ty ++ " val = src[" ++ show (layOffset lay) ++ "ULL];",
                    "  for (size_t i = idx; i < (size_t)" ++ show sz ++ "ULL; i += stride) {",
                    "    dst[i] = val;",
                    "  }",
                    "}",
                    ""
                  ]
          | otherwise ->
              let kName = "htensor_view_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
                    "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                    "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                    "  for (size_t i = idx; i < (size_t)" ++ show sz ++ "ULL; i += stride) {",
                    "    dst[i] = src[" ++ emitLayoutIndexC "i" lay ++ "];",
                    "  }",
                    "}",
                    ""
                  ]
        OpMapReduce _ _ Nothing | sz == 0 -> []
        OpMapReduce xs (ScalarBlock bs res) Nothing ->
          let hasAlias = any (\vr -> nodePtr (vrNode vr) == dstPtr) xs
              rQual = if hasAlias then "" else " __restrict__"
              params =
                [ "const " ++ ty ++ "*" ++ rQual ++ " a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [ty ++ "*" ++ rQual ++ " dst", "size_t n"]
              kName = "htensor_fused_ew_" ++ nidStr
              scalarHoists =
                [ "  const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ show (layOffset (vrLayout vr)) ++ "ULL];"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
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
                if sz >= 1024 && allContigOrScalar && not (null xs)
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
                   in [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {",
                        "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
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
                  [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {",
                    "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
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
        OpMapReduce _ _ (Just _) | sz == 0 -> []
        OpMapReduce _ _ (Just (ReduceSpec _ 0)) -> []
        OpMapReduce _ _ (Just (ReduceSpec RedSum _)) | isDirectContigSumAll n -> []
        OpMapReduce xs blk@(ScalarBlock bs res) (Just (ReduceSpec rop rlen)) ->
          let params =
                [ "const " ++ ty ++ "* __restrict__ a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [ty ++ "* __restrict__ dst"]
              scalarHoists =
                [ "  const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[" ++ show (layOffset (vrLayout vr)) ++ "ULL];"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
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
              _ = blk
           in if sz == 1
                then
                  if rop == RedSum && dt /= I64 && not (allowReassoc mf)
                    then
                      [ "__global__ void htensor_reduce_strict_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {"
                      ]
                        ++ scalarHoists
                        ++ [ "  " ++ ty ++ " acc = " ++ zero ++ ";",
                             "  for (size_t i = 0ULL; i < (size_t)" ++ show rlen ++ "ULL; ++i) {"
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
                        [ "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                          "  __shared__ " ++ ty ++ " warp_sums[8];",
                          "  size_t tid = (size_t)threadIdx.x;",
                          "  size_t bid = (size_t)blockIdx.x;",
                          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                        ]
                          ++ scalarHoists
                          ++ [ "  " ++ ty ++ " acc = " ++ zero ++ ";",
                               "  for (size_t i = bid * (size_t)blockDim.x + tid; i < (size_t)" ++ show rlen ++ "ULL; i += stride) {"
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
                        [ "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                          "  __shared__ " ++ ty ++ " sdata[256];",
                          "  __shared__ int svalid[256];",
                          "  size_t tid = (size_t)threadIdx.x;",
                          "  size_t bid = (size_t)blockIdx.x;",
                          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                        ]
                          ++ scalarHoists
                          ++ [ "  int valid = 0;",
                               "  " ++ ty ++ " acc = " ++ zero ++ ";",
                               "  for (size_t i = bid * (size_t)blockDim.x + tid; i < (size_t)" ++ show rlen ++ "ULL; i += stride) {"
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
                  -- Axis reduction (sz > 1)
                  let useSeqThread = (rop == RedSum && dt /= I64 && not (allowReassoc mf)) || rlen <= 32
                      useWarpPerOut = rop == RedSum && not useSeqThread && rlen <= 256
                   in if useSeqThread
                        then
                          [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                            "  size_t idx0 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                            "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                          ]
                            ++ scalarHoists
                            ++ [ "  for (size_t o = idx0; o < (size_t)" ++ show sz ++ "ULL; o += stride) {",
                                 "    const size_t base = o * (size_t)" ++ show rlen ++ "ULL;"
                               ]
                            ++ ( case rop of
                                   RedSum ->
                                     [ "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                       "    for (size_t r = 0ULL; r < (size_t)" ++ show rlen ++ "ULL; ++r) {",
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
                                            "    for (size_t r = 1ULL; r < (size_t)" ++ show rlen ++ "ULL; ++r) {",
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
                              -- Warp-per-output (8 warps/block): zero shared memory, zero __syncthreads()!
                              [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                                "  size_t warp_id = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;",
                                "  size_t lane = (size_t)threadIdx.x & 31ULL;",
                                "  size_t warp_stride = ((size_t)blockDim.x * (size_t)gridDim.x) >> 5;"
                              ]
                                ++ scalarHoists
                                ++ [ "  for (size_t o = warp_id; o < (size_t)" ++ show sz ++ "ULL; o += warp_stride) {",
                                     "    const size_t base = o * (size_t)" ++ show rlen ++ "ULL;",
                                     "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                     "    for (size_t r = lane; r < (size_t)" ++ show rlen ++ "ULL; r += 32ULL) {",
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
                                  -- Block-per-output 1-barrier warp-shuffle reduction
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                                    "  __shared__ " ++ ty ++ " warp_sums[8];",
                                    "  size_t tid = (size_t)threadIdx.x;"
                                  ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < (size_t)" ++ show sz ++ "ULL; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * (size_t)" ++ show rlen ++ "ULL;",
                                         "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                         "    for (size_t r = tid; r < (size_t)" ++ show rlen ++ "ULL; r += 256ULL) {",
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
                                  -- Block-per-output deterministic extremum tree reduction
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " params ++ ") {",
                                    "  __shared__ " ++ ty ++ " sdata[256];",
                                    "  __shared__ int svalid[256];",
                                    "  size_t tid = (size_t)threadIdx.x;"
                                  ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < (size_t)" ++ show sz ++ "ULL; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * (size_t)" ++ show rlen ++ "ULL;",
                                         "    int valid = 0;",
                                         "    " ++ ty ++ " acc = " ++ zero ++ ";",
                                         "    for (size_t r = tid; r < (size_t)" ++ show rlen ++ "ULL; r += 256ULL) {",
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
          | ctBatch cs > 0 && ctM cs > 0 && ctN cs > 0 && ctK cs == 0,
            Just _ <- ctC cs ->
              let kName = "htensor_scale_c_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
                    "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                    "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                    "  for (size_t i = idx; i < (size_t)" ++ show (ctBatch cs * ctM cs * ctN cs) ++ "ULL; i += stride) {",
                    "    dst[i] = " ++ cLiteral dt (ctBeta cs) ++ " * src[i];",
                    "  }",
                    "}",
                    ""
                  ]
        OpScatter bg ps
          | sz == 0 -> []
          | otherwise ->
              let covered = sum [layoutSize (spDstLayout p) | p <- ps]
                  needsFillKernel =
                    covered < sz && not (isPosZeroLit bg || (dt == I64 && isAnyZeroLit bg))
                  fillKernel =
                    if needsFillKernel
                      then
                        [ "__global__ void htensor_scatter_fill_" ++ nidStr ++ "(" ++ ty ++ "* __restrict__ dst) {",
                          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                          "  const " ++ ty ++ " bg_val = " ++ cLiteral dt bg ++ ";",
                          "  for (size_t i = idx; i < (size_t)" ++ show sz ++ "ULL; i += stride) {",
                          "    dst[i] = bg_val;",
                          "  }",
                          "}",
                          ""
                        ]
                      else []
                  pieceKernels = concatMap emitPieceKernel (zip [0 :: Int ..] ps)
                  emitPieceKernel (pIdx, ScatterPiece (ViewRef _ srcLay) dstLay) =
                    let pSz = layoutSize dstLay
                     in if pSz == 0 || (isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay)
                          then []
                          else
                            let kName = "htensor_scatter_" ++ nidStr ++ "_" ++ show pIdx
                                srcElem =
                                  if isScalarLayout srcLay
                                    then "src[" ++ show (layOffset srcLay) ++ "ULL]"
                                    else "src[" ++ emitLayoutIndexC "i" srcLay ++ "]"
                             in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
                                  "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                                  "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                                  "  for (size_t i = idx; i < (size_t)" ++ show pSz ++ "ULL; i += stride) {",
                                  "    dst[" ++ emitLayoutIndexC "i" dstLay ++ "] = " ++ srcElem ++ ";",
                                  "  }",
                                  "}",
                                  ""
                                ]
               in fillKernel ++ pieceKernels
        _ -> []

emitHostLaunch :: MathFlags -> DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitHostLaunch mf dt ty nodePtr n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
      checkLaunch = "  HTENSOR_CUDA_CHECK(cudaGetLastError());"
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpView (ViewRef src lay)
          | sz == 0 || dst == nodePtr src -> []
          | isContiguousLayout sz lay ->
              [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                  ++ dst
                  ++ ", "
                  ++ ptrWithOffset (nodePtr src) (layOffset lay)
                  ++ ", (size_t)"
                  ++ show sz
                  ++ "ULL * sizeof("
                  ++ ty
                  ++ "), cudaMemcpyDeviceToDevice, stream));"
              ]
          | [outR, outC] <- nodeDims n,
            Just (origM, origN) <- matchTransposeLayout outR outC lay ->
              let gx = (origM + 31) `div` 32
                  gy = (origN + 31) `div` 32
               in [ "  htensor_tiled_transpose<<<dim3("
                      ++ show gx
                      ++ ", "
                      ++ show gy
                      ++ "), dim3(32, 32), 0, stream>>>("
                      ++ nodePtr src
                      ++ ", "
                      ++ dst
                      ++ ", (size_t)"
                      ++ show origM
                      ++ "ULL, (size_t)"
                      ++ show origN
                      ++ "ULL);",
                    checkLaunch
                  ]
          | otherwise ->
              let blocks = cappedGrid1D sz
               in [ "  htensor_view_"
                      ++ nidStr
                      ++ "<<<"
                      ++ show blocks
                      ++ ", 256, 0, stream>>>("
                      ++ nodePtr src
                      ++ ", "
                      ++ dst
                      ++ ");",
                    checkLaunch
                  ]
        OpMapReduce _ _ Nothing | sz == 0 -> []
        OpMapReduce xs _ Nothing ->
          let args = map (nodePtr . vrNode) xs ++ [dst, "(size_t)" ++ show sz ++ "ULL"]
              blocks = cappedGrid1D sz
           in [ "  htensor_fused_ew_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ intercalate ", " args
                  ++ ");",
                checkLaunch
              ]
        OpMapReduce _ _ (Just _) | sz == 0 -> []
        OpMapReduce _ _ (Just (ReduceSpec _ 0)) ->
          [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
              ++ dst
              ++ ", 0, (size_t)"
              ++ show sz
              ++ "ULL * sizeof("
              ++ ty
              ++ "), stream));"
          ]
        OpMapReduce xs _ (Just (ReduceSpec rop rlen))
          | sz == 1,
            isDirectContigSumAll n,
            [ViewRef dep _] <- xs ->
              if dt /= I64 && not (allowReassoc mf)
                then
                  [ "  htensor_sum_all_strict<<<1, 1, 0, stream>>>("
                      ++ nodePtr dep
                      ++ ", "
                      ++ dst
                      ++ ", (size_t)"
                      ++ show rlen
                      ++ "ULL);",
                    checkLaunch
                  ]
                else
                  let nblocks = min 256 ((rlen + 1023) `div` 1024)
                   in if nblocks <= 1
                        then
                          [ "  htensor_sum_all_det<<<1, 256, 0, stream>>>("
                              ++ nodePtr dep
                              ++ ", "
                              ++ dst
                              ++ ", (size_t)"
                              ++ show rlen
                              ++ "ULL);",
                            checkLaunch
                          ]
                        else
                          [ "  if (d_reduce_ws != NULL) {",
                            "    htensor_sum_all_det<<<"
                              ++ show nblocks
                              ++ ", 256, 0, stream>>>("
                              ++ nodePtr dep
                              ++ ", d_reduce_ws, (size_t)"
                              ++ show rlen
                              ++ "ULL);",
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
                              ++ ", (size_t)"
                              ++ show rlen
                              ++ "ULL);",
                            "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                            "  }"
                          ]
          | sz == 1 ->
              let inArgs = map (nodePtr . vrNode) xs
               in if rop == RedSum && dt /= I64 && not (allowReassoc mf)
                    then
                      [ "  htensor_reduce_strict_"
                          ++ nidStr
                          ++ "<<<1, 1, 0, stream>>>("
                          ++ intercalate ", " (inArgs ++ [dst])
                          ++ ");",
                        checkLaunch
                      ]
                    else
                      let nblocks = min 256 ((rlen + 1023) `div` 1024)
                          stage2Fn = case rop of
                            RedSum -> "htensor_sum_all_det"
                            RedMax -> "htensor_max_all_det"
                            RedMin -> "htensor_min_all_det"
                       in if nblocks <= 1
                            then
                              [ "  htensor_reduce_det_"
                                  ++ nidStr
                                  ++ "<<<1, 256, 0, stream>>>("
                                  ++ intercalate ", " (inArgs ++ [dst])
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
                                  ++ intercalate ", " (inArgs ++ ["d_reduce_ws"])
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
                                  ++ intercalate ", " (inArgs ++ [dst])
                                  ++ ");",
                                "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "  }"
                              ]
          | otherwise ->
              let inArgs = map (nodePtr . vrNode) xs ++ [dst]
                  useSeqThread = (rop == RedSum && dt /= I64 && not (allowReassoc mf)) || rlen <= 32
                  useWarpPerOut = rop == RedSum && not useSeqThread && rlen <= 256
                  blocks =
                    if useSeqThread
                      then cappedGrid1D sz
                      else
                        if useWarpPerOut
                          then max 1 (min 65535 ((sz + 7) `div` 8))
                          else min 65535 sz
               in [ "  htensor_reduce_axis_"
                      ++ nidStr
                      ++ "<<<"
                      ++ show blocks
                      ++ ", 256, 0, stream>>>("
                      ++ intercalate ", " inArgs
                      ++ ");",
                    checkLaunch
                  ]
        OpContract cs ->
          emitContractCUDA dt ty nodePtr dst nidStr cs
        OpScatter bg ps
          | sz == 0 -> []
          | otherwise ->
              let covered = sum [layoutSize (spDstLayout p) | p <- ps]
                  bgLaunch
                    | covered >= sz = []
                    | isPosZeroLit bg || (dt == I64 && isAnyZeroLit bg) =
                        [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                            ++ dst
                            ++ ", 0, (size_t)"
                            ++ show sz
                            ++ "ULL * sizeof("
                            ++ ty
                            ++ "), stream));"
                        ]
                    | otherwise =
                        [ "  htensor_scatter_fill_"
                            ++ nidStr
                            ++ "<<<"
                            ++ show (cappedGrid1D sz)
                            ++ ", 256, 0, stream>>>("
                            ++ dst
                            ++ ");",
                          checkLaunch
                        ]
                  pieceLaunches = concatMap emitPieceLaunch (zip [0 :: Int ..] ps)
                  emitPieceLaunch (pIdx, ScatterPiece (ViewRef srcId srcLay) dstLay) =
                    let pSz = layoutSize dstLay
                     in if pSz == 0
                          then []
                          else
                            if isContiguousLayout pSz srcLay && isContiguousLayout pSz dstLay
                              then
                                [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                                    ++ ptrWithOffset dst (layOffset dstLay)
                                    ++ ", "
                                    ++ ptrWithOffset (nodePtr srcId) (layOffset srcLay)
                                    ++ ", (size_t)"
                                    ++ show pSz
                                    ++ "ULL * sizeof("
                                    ++ ty
                                    ++ "), cudaMemcpyDeviceToDevice, stream));"
                                ]
                              else
                                [ "  htensor_scatter_"
                                    ++ nidStr
                                    ++ "_"
                                    ++ show pIdx
                                    ++ "<<<"
                                    ++ show (cappedGrid1D pSz)
                                    ++ ", 256, 0, stream>>>("
                                    ++ nodePtr srcId
                                    ++ ", "
                                    ++ dst
                                    ++ ");",
                                  checkLaunch
                                ]
               in bgLaunch ++ pieceLaunches

emitContractCUDA ::
  DType ->
  String ->
  (NodeId -> String) ->
  String ->
  String ->
  ContractSpec ->
  [String]
emitContractCUDA dt ty nodePtr dst nidStr cs
  | batch == 0 || m == 0 || n' == 0 = []
  | k == 0 = case ctC cs of
      Nothing ->
        [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
            ++ dst
            ++ ", 0, (size_t)"
            ++ show (batch * m * n')
            ++ "ULL * sizeof("
            ++ ty
            ++ "), stream));"
        ]
      Just (ViewRef cId cLay) ->
        let blocks = cappedGrid1D (batch * m * n')
         in [ "  htensor_scale_c_"
                ++ nidStr
                ++ "<<<"
                ++ show blocks
                ++ ", 256, 0, stream>>>("
                ++ ptrWithOffset (nodePtr cId) (layOffset cLay)
                ++ ", "
                ++ dst
                ++ ");",
              "  HTENSOR_CUDA_CHECK(cudaGetLastError());"
            ]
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
              | nodePtr cId == dst && layOffset cLay == 0 -> []
              | otherwise ->
                  [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (nodePtr cId) (layOffset cLay)
                      ++ ", (size_t)"
                      ++ show totalElems
                      ++ "ULL * sizeof("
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
       in prepC
            ++ case dt of
              I64 ->
                let gx = (m + 15) `div` 16
                    gy = (n' + 15) `div` 16
                    taInt = if ta then "1" else "0"
                    tbInt = if tb then "1" else "0"
                 in [ "  htensor_int_gemm<<<dim3("
                        ++ show gx
                        ++ ", "
                        ++ show gy
                        ++ ", "
                        ++ show batch
                        ++ "), dim3(16, 16), 0, stream>>>("
                        ++ aBase
                        ++ ", "
                        ++ taInt
                        ++ ", (size_t)"
                        ++ show lda
                        ++ "ULL, (size_t)"
                        ++ show strideA
                        ++ "ULL, "
                        ++ bBase
                        ++ ", "
                        ++ tbInt
                        ++ ", (size_t)"
                        ++ show ldb
                        ++ "ULL, (size_t)"
                        ++ show strideB
                        ++ "ULL, "
                        ++ dst
                        ++ ", (size_t)"
                        ++ show (m * n')
                        ++ "ULL, (size_t)"
                        ++ show m
                        ++ "ULL, (size_t)"
                        ++ show k
                        ++ "ULL, (size_t)"
                        ++ show n'
                        ++ "ULL, "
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
                    ldc = m
                 in if batch == 1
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
                                ++ show m
                                ++ ", "
                                ++ show n'
                                ++ ", "
                                ++ show k
                                ++ ", &alpha, "
                                ++ aBase
                                ++ ", "
                                ++ show lda
                                ++ ", "
                                ++ bBase
                                ++ ", "
                                ++ show ldb
                                ++ ", &beta, "
                                ++ dst
                                ++ ", "
                                ++ show ldc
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
                                ++ show m
                                ++ ", "
                                ++ show n'
                                ++ ", "
                                ++ show k
                                ++ ", &alpha, "
                                ++ aBase
                                ++ ", "
                                ++ show lda
                                ++ ", (long long)"
                                ++ show strideA
                                ++ "LL, "
                                ++ bBase
                                ++ ", "
                                ++ show ldb
                                ++ ", (long long)"
                                ++ show strideB
                                ++ "LL, &beta, "
                                ++ dst
                                ++ ", "
                                ++ show ldc
                                ++ ", (long long)"
                                ++ show (m * n')
                                ++ "LL, "
                                ++ show batch
                                ++ "));",
                              "  }"
                            ]
  where
    batch = ctBatch cs
    m = ctM cs
    k = ctK cs
    n' = ctN cs
