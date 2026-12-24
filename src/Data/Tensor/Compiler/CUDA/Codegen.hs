module Data.Tensor.Compiler.CUDA.Codegen
  ( cudaExportMacro,
    cudaCheckMacros,
    emitCUDAGraphWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate)
import Data.Tensor.Compiler.Common (isFullFastMath)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize

cudaExportMacro :: [String]
cudaExportMacro =
  [ "#ifdef _WIN32",
    "#define HTENSOR_CUDA_EXPORT __declspec(dllexport)",
    "#else",
    "#define HTENSOR_CUDA_EXPORT __attribute__((visibility(\"default\")))",
    "#endif"
  ]

cudaCheckMacros :: [String]
cudaCheckMacros =
  [ "#define HTENSOR_CUDA_CHECK(call) do { \\",
    "  cudaError_t _err = (call); \\",
    "  if (_err != cudaSuccess) return (int)_err; \\",
    "} while (0)",
    "#define HTENSOR_CUBLAS_CHECK(call) do { \\",
    "  cublasStatus_t _st = (call); \\",
    "  if (_st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)_st; \\",
    "} while (0)"
  ]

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
        LocOutput -> "d_output"
      nodePtr nid = ptrExpr (locOf nid)
      outNode = findOutputNode g
      kernels = concatMap (emitDeviceKernel mf dt ty) (gNodes g)
      needsTransposeHelper = any isNonEmptyTranspose (gNodes g)
      needsStrictReduce = dt /= I64 && not (allowReassoc mf) && any isNonEmptySumAll (gNodes g)
      needsDetReduce = (dt == I64 || allowReassoc mf) && any isNonEmptySumAll (gNodes g)
      needsIntGemmHelper = dt == I64 && any isNonEmptyMatMul (gNodes g)
      typeHelpers = cMathHelpers "__device__ " mf dt (graphScalarFeatures g)
      helperKernels =
        typeHelpers
          ++ (if needsTransposeHelper then tiledTransposeKernel ty else [])
          ++ (if needsStrictReduce then sumAllStrictKernel dt ty else [])
          ++ (if needsDetReduce then sumAllDetKernel dt ty else [])
          ++ (if needsIntGemmHelper then intGemmKernel ty else [])
      hostDispatches = concatMap (emitHostLaunch mf dt ty nodePtr) (gNodes g)
      copyOut =
        if mpOutputNeedsCopy mp && nodeSize outNode > 0
          then
            [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync(d_output, "
                ++ nodePtr (gOutput g)
                ++ ", (size_t)"
                ++ show (nodeSize outNode)
                ++ "ULL * sizeof("
                ++ ty
                ++ "), cudaMemcpyDeviceToDevice, stream));"
            ]
          else []
      cublasMathMode =
        if allowFMA mf
          then "CUBLAS_DEFAULT_MATH"
          else "CUBLAS_PEDANTIC_MATH"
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
               "    " ++ ty ++ "* d_output,",
               "    " ++ ty ++ "* d_reduce_ws) {",
               "  HTENSOR_CUBLAS_CHECK(cublasSetStream(handle, stream));",
               "  HTENSOR_CUBLAS_CHECK(cublasSetMathMode(handle, " ++ cublasMathMode ++ "));",
               "  (void)d_inputs; (void)d_consts; (void)d_scratch; (void)d_output; (void)d_reduce_ws;"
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
               "  return htensor_cuda_run_impl(handle, stream, d_inputs, d_consts, d_scratch, d_output, NULL);",
               "}",
               "",
               "extern \"C\" HTENSOR_CUDA_EXPORT int htensor_cuda_entry(",
               "    void* raw_handle,",
               "    void* raw_stream,",
               "    const void* const* raw_inputs,",
               "    const void* const* raw_consts,",
               "    void* const* raw_scratch,",
               "    void* raw_output,",
               "    void* raw_reduce_ws) {",
               "  return htensor_cuda_run_impl(",
               "      (cublasHandle_t)raw_handle,",
               "      (cudaStream_t)raw_stream,",
               "      (const " ++ ty ++ "* const*)raw_inputs,",
               "      (const " ++ ty ++ "* const*)raw_consts,",
               "      (" ++ ty ++ "* const*)raw_scratch,",
               "      (" ++ ty ++ "*)raw_output,",
               "      (" ++ ty ++ "*)raw_reduce_ws);",
               "}"
             ]

isNonEmptyTranspose :: IRNode -> Bool
isNonEmptyTranspose n = case nodeOp n of
  OpTranspose _ m n' -> m > 0 && n' > 0
  _ -> False

isNonEmptySumAll :: IRNode -> Bool
isNonEmptySumAll n = case nodeOp n of
  OpSumAll _ len -> len > 0
  _ -> False

isNonEmptyMatMul :: IRNode -> Bool
isNonEmptyMatMul n = case nodeOp n of
  OpMatMul _ _ _ _ m p n' -> m > 0 && p > 0 && n' > 0
  _ -> False

-- | 16x16 shared-memory tiled exact 64-bit integer GEMM supporting all 4 transpose combinations.
intGemmKernel :: String -> [String]
intGemmKernel ty =
  [ "__global__ void htensor_int_gemm(const " ++ ty ++ "* __restrict__ A, int transA, const " ++ ty ++ "* __restrict__ B, int transB, " ++ ty ++ "* __restrict__ C, size_t m, size_t p, size_t n) {",
    "  __shared__ " ++ ty ++ " As[16][16];",
    "  __shared__ " ++ ty ++ " Bs[16][16];",
    "  size_t tx = (size_t)threadIdx.x;",
    "  size_t ty_idx = (size_t)threadIdx.y;",
    "  size_t row = (size_t)blockIdx.x * 16ULL + tx;",
    "  size_t col = (size_t)blockIdx.y * 16ULL + ty_idx;",
    "  " ++ ty ++ " acc = 0LL;",
    "  for (size_t kt = 0ULL; kt < p; kt += 16ULL) {",
    "    size_t a_k = kt + ty_idx;",
    "    As[tx][ty_idx] = (row < m && a_k < p) ? (transA ? A[a_k + p * row] : A[row + m * a_k]) : 0LL;",
    "    size_t b_k = kt + tx;",
    "    Bs[tx][ty_idx] = (b_k < p && col < n) ? (transB ? B[col + n * b_k] : B[b_k + p * col]) : 0LL;",
    "    __syncthreads();",
    "    for (size_t k = 0ULL; k < 16ULL; ++k) {",
    "      acc += As[tx][k] * Bs[k][ty_idx];",
    "    }",
    "    __syncthreads();",
    "  }",
    "  if (row < m && col < n) {",
    "    C[row + m * col] = acc;",
    "  }",
    "}",
    ""
  ]

tiledTransposeKernel :: String -> [String]
tiledTransposeKernel ty =
  [ "__global__ void htensor_tiled_transpose(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, size_t m, size_t n) {",
    "  __shared__ " ++ ty ++ " tile[32][33];",
    "  size_t x = (size_t)blockIdx.x * 32ULL + (size_t)threadIdx.x;",
    "  size_t y = (size_t)blockIdx.y * 32ULL + (size_t)threadIdx.y;",
    "  if (x < m && y < n) tile[threadIdx.y][threadIdx.x] = src[x + m * y];",
    "  __syncthreads();",
    "  size_t ox = (size_t)blockIdx.y * 32ULL + (size_t)threadIdx.x;",
    "  size_t oy = (size_t)blockIdx.x * 32ULL + (size_t)threadIdx.y;",
    "  if (ox < n && oy < m) dst[ox + n * oy] = tile[threadIdx.x][threadIdx.y];",
    "}",
    ""
  ]

-- | Strict IEEE-754 left-to-right sequential reduction (preserves exact sequential rounding order).
sumAllStrictKernel :: DType -> String -> [String]
sumAllStrictKernel dt ty =
  [ "__global__ void htensor_sum_all_strict(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, size_t n) {",
    "  " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
    "  for (size_t i = 0ULL; i < n; ++i) acc += src[i];",
    "  dst[0] = acc;",
    "}",
    ""
  ]

-- | Deterministic multi-block pairwise tree reduction (100% bit-reproducible, zero atomicAdd).
sumAllDetKernel :: DType -> String -> [String]
sumAllDetKernel dt ty =
  [ "__global__ void htensor_sum_all_det(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, size_t n) {",
    "  __shared__ " ++ ty ++ " sdata[256];",
    "  size_t tid = (size_t)threadIdx.x;",
    "  size_t bid = (size_t)blockIdx.x;",
    "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
    "  " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
    "  for (size_t i = bid * (size_t)blockDim.x + tid; i < n; i += stride) acc += src[i];",
    "  sdata[tid] = acc;",
    "  __syncthreads();",
    "  for (size_t s = 128ULL; s > 0ULL; s >>= 1) {",
    "    if (tid < s) sdata[tid] += sdata[tid + s];",
    "    __syncthreads();",
    "  }",
    "  if (tid == 0ULL) dst[bid] = sdata[0];",
    "}",
    ""
  ]

cappedGrid1D :: Int -> Int
cappedGrid1D len = max 1 (min 65535 ((len + 255) `div` 256))

emitDeviceKernel :: MathFlags -> DType -> String -> IRNode -> [String]
emitDeviceKernel mf dt ty n = case nodeOp n of
  OpElementwise _ _ | nodeSize n == 0 -> []
  OpElementwise xs (ScalarBlock bs res) ->
    let params =
          [ "const " ++ ty ++ "* __restrict__ a" ++ show i
          | (i, _) <- zip [0 :: Int ..] xs
          ]
            ++ [ty ++ "* __restrict__ dst", "size_t n"]
        kName = "htensor_fused_ew_" ++ show (nodeId n)
        scalarHoists =
          [ "  const " ++ ty ++ " s" ++ show i ++ " = a" ++ show i ++ "[0];"
          | (i, (_, AccessScalar)) <- zip [0 :: Int ..] xs
          ]
        argExpr i = case snd (xs !! i) of
          AccessLinear -> "a" ++ show i ++ "[i]"
          AccessScalar -> "s" ++ show i
          AccessBroadcastRow m -> "a" ++ show i ++ "[i / " ++ show m ++ "ULL]"
          AccessBroadcastCol m -> "a" ++ show i ++ "[i % " ++ show m ++ "ULL]"
        bindLines =
          [ "    const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
          | (k, e) <- zip [0 :: Int ..] bs
          ]
        resLine = "    dst[i] = " ++ emitScalarCExpr mf dt argExpr res ++ ";"
     in [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {",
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
  OpBroadcastRow _ m n' | m == 0 || n' == 0 -> []
  OpBroadcastRow _ m n' ->
    let kName = "htensor_bcast_row_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  for (size_t i = idx; i < (size_t)" ++ show (m * n') ++ "ULL; i += stride) {",
          "    dst[i] = src[i / (size_t)" ++ show m ++ "ULL];",
          "  }",
          "}",
          ""
        ]
  OpBroadcastCol _ m n' | m == 0 || n' == 0 -> []
  OpBroadcastCol _ m n' ->
    let kName = "htensor_bcast_col_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  for (size_t i = idx; i < (size_t)" ++ show (m * n') ++ "ULL; i += stride) {",
          "    dst[i] = src[i % (size_t)" ++ show m ++ "ULL];",
          "  }",
          "}",
          ""
        ]
  OpBroadcastScalar _ len | len == 0 -> []
  OpBroadcastScalar _ len ->
    let kName = "htensor_bcast_scalar_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  const " ++ ty ++ " val = src[0];",
          "  for (size_t i = idx; i < (size_t)" ++ show len ++ "ULL; i += stride) {",
          "    dst[i] = val;",
          "  }",
          "}",
          ""
        ]
  OpRow _ _ _ n' | n' == 0 -> []
  OpRow _ rowIdx m n' ->
    let kName = "htensor_row_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  for (size_t j = idx; j < (size_t)" ++ show n' ++ "ULL; j += stride) {",
          "    dst[j] = src[(size_t)" ++ show rowIdx ++ "ULL + (size_t)" ++ show m ++ "ULL * j];",
          "  }",
          "}",
          ""
        ]
  OpDiag _ n' | n' == 0 -> []
  OpDiag _ n' ->
    let kName = "htensor_diag_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  for (size_t i = idx; i < (size_t)" ++ show n' ++ "ULL; i += stride) {",
          "    dst[i] = src[i + (size_t)" ++ show n' ++ "ULL * i];",
          "  }",
          "}",
          ""
        ]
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
        OpReshape _ -> []
        OpElementwise _ _ | sz == 0 -> []
        OpElementwise xs _ ->
          let args = map (nodePtr . fst) xs ++ [dst, "(size_t)" ++ show sz ++ "ULL"]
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
        OpMatMul _ _ _ _ m p n'
          | m == 0 || n' == 0 -> []
          | p == 0 ->
              [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                  ++ dst
                  ++ ", 0, (size_t)"
                  ++ show m
                  ++ "ULL * (size_t)"
                  ++ show n'
                  ++ "ULL * sizeof("
                  ++ ty
                  ++ "), stream));"
              ]
        OpMatMul a ta b tb m p n' ->
          case dt of
            I64 ->
              let gx = (m + 15) `div` 16
                  gy = (n' + 15) `div` 16
                  taInt = if ta then "1" else "0"
                  tbInt = if tb then "1" else "0"
               in [ "  htensor_int_gemm<<<dim3("
                      ++ show gx
                      ++ ", "
                      ++ show gy
                      ++ "), dim3(16, 16), 0, stream>>>("
                      ++ nodePtr a
                      ++ ", "
                      ++ taInt
                      ++ ", "
                      ++ nodePtr b
                      ++ ", "
                      ++ tbInt
                      ++ ", "
                      ++ dst
                      ++ ", (size_t)"
                      ++ show m
                      ++ "ULL, (size_t)"
                      ++ show p
                      ++ "ULL, (size_t)"
                      ++ show n'
                      ++ "ULL);",
                    checkLaunch
                  ]
            _ ->
              let gemmFn = case dt of
                    F32 -> "cublasSgemm"
                    _ -> "cublasDgemm"
                  cTa = if ta then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                  cTb = if tb then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                  lda = if ta then p else m
                  ldb = if tb then n' else p
                  ldc = m
               in [ "  {",
                    "    const " ++ ty ++ " alpha = " ++ cOneLit dt ++ ";",
                    "    const " ++ ty ++ " beta = " ++ cZeroLit dt ++ ";",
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
                      ++ show p
                      ++ ", &alpha, "
                      ++ nodePtr a
                      ++ ", "
                      ++ show lda
                      ++ ", "
                      ++ nodePtr b
                      ++ ", "
                      ++ show ldb
                      ++ ", &beta, "
                      ++ dst
                      ++ ", "
                      ++ show ldc
                      ++ "));",
                    "  }"
                  ]
        OpBroadcastRow _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastRow x m n' ->
          let blocks = cappedGrid1D (m * n')
           in [ "  htensor_bcast_row_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");",
                checkLaunch
              ]
        OpBroadcastCol _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastCol x m n' ->
          let blocks = cappedGrid1D (m * n')
           in [ "  htensor_bcast_col_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");",
                checkLaunch
              ]
        OpBroadcastScalar _ len | len == 0 -> []
        OpBroadcastScalar x len ->
          let blocks = cappedGrid1D len
           in [ "  htensor_bcast_scalar_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");",
                checkLaunch
              ]
        OpTranspose _ m n' | m == 0 || n' == 0 -> []
        OpTranspose x m n' ->
          let gx = (m + 31) `div` 32
              gy = (n' + 31) `div` 32
           in [ "  htensor_tiled_transpose<<<dim3("
                  ++ show gx
                  ++ ", "
                  ++ show gy
                  ++ "), dim3(32, 32), 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ", (size_t)"
                  ++ show m
                  ++ "ULL, (size_t)"
                  ++ show n'
                  ++ "ULL);",
                checkLaunch
              ]
        OpRow _ _ _ n' | n' == 0 -> []
        OpRow x _ _ n' ->
          let blocks = cappedGrid1D n'
           in [ "  htensor_row_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");",
                checkLaunch
              ]
        OpCol _ _ m _ | m == 0 -> []
        OpCol x colIdx m _ ->
          [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
              ++ dst
              ++ ", "
              ++ nodePtr x
              ++ " + (size_t)"
              ++ show (m * colIdx)
              ++ "ULL, (size_t)"
              ++ show m
              ++ "ULL * sizeof("
              ++ ty
              ++ "), cudaMemcpyDeviceToDevice, stream));"
          ]
        OpDiag _ n' | n' == 0 -> []
        OpDiag x n' ->
          let blocks = cappedGrid1D n'
           in [ "  htensor_diag_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");",
                checkLaunch
              ]
        OpSumAll _ 0 ->
          [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
              ++ dst
              ++ ", 0, sizeof("
              ++ ty
              ++ "), stream));"
          ]
        OpSumAll x len ->
          if dt /= I64 && not (allowReassoc mf)
            then
              [ "  htensor_sum_all_strict<<<1, 1, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ", (size_t)"
                  ++ show len
                  ++ "ULL);",
                checkLaunch
              ]
            else
              let nblocks = min 256 ((len + 1023) `div` 1024)
               in if nblocks <= 1
                    then
                      [ "  htensor_sum_all_det<<<1, 256, 0, stream>>>("
                          ++ nodePtr x
                          ++ ", "
                          ++ dst
                          ++ ", (size_t)"
                          ++ show len
                          ++ "ULL);",
                        checkLaunch
                      ]
                    else
                      [ "  if (d_reduce_ws != NULL) {",
                        "    htensor_sum_all_det<<<"
                          ++ show nblocks
                          ++ ", 256, 0, stream>>>("
                          ++ nodePtr x
                          ++ ", d_reduce_ws, (size_t)"
                          ++ show len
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
                          ++ nodePtr x
                          ++ ", "
                          ++ dst
                          ++ ", (size_t)"
                          ++ show len
                          ++ "ULL);",
                        "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                        "  }"
                      ]
