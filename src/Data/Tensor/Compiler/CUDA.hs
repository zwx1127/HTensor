module Data.Tensor.Compiler.CUDA
  ( emitCUDA,
    emitCUDAWith,
    emitCUDAGraph,
    emitCUDAGraphWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape (Shape)
import Data.Tensor.Source (Tensor)
import Data.Tensor.Symbolic (E)

emitCUDA :: (TensorScalar e, Shape sh) => Tensor E sh e -> String
emitCUDA = emitCUDAWith defaultConfig

emitCUDAWith :: (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
emitCUDAWith cfg arr =
  let (optG, plan, _stats) = optimizeGraphWith cfg (lowerTensor arr)
   in emitCUDAGraphWith cfg optG plan

emitCUDAGraph :: Graph -> MemoryPlan -> String
emitCUDAGraph = emitCUDAGraphWith defaultConfig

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
      needsReduceHelper = any isSumAll (gNodes g)
      needsIntGemmHelper = dt == I64 && any isNonEmptyMatMul (gNodes g)
      typeHelpers = cMathHelpers "__device__ " mf dt (graphScalarFeatures g)
      helperKernels =
        typeHelpers
          ++ (if needsTransposeHelper then tiledTransposeKernel ty else [])
          ++ (if needsReduceHelper then sumAllKernel dt ty else [])
          ++ (if needsIntGemmHelper then intGemmKernel ty else [])
      hostDispatches = concatMap (emitHostLaunch dt ty nodePtr) (gNodes g)
      copyOut =
        if mpOutputNeedsCopy mp && nodeSize outNode > 0
          then
            [ "  cudaMemcpyAsync(d_output, "
                ++ nodePtr (gOutput g)
                ++ ", (size_t)"
                ++ show (nodeSize outNode)
                ++ "ULL * sizeof("
                ++ ty
                ++ "), cudaMemcpyDeviceToDevice, stream);"
            ]
          else []
      nvccHint =
        "/* HTensor CUDA backend: "
          ++ mathFlagsLabel mf
          ++ ( if allowApproxMath mf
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
          ""
        ]
          ++ helperKernels
          ++ kernels
          ++ [ "extern \"C\" void htensor_cuda_run(",
               "    cublasHandle_t handle,",
               "    cudaStream_t stream,",
               "    const " ++ ty ++ "* const* d_inputs,",
               "    const " ++ ty ++ "* const* d_consts,",
               "    " ++ ty ++ "* const* d_scratch,",
               "    " ++ ty ++ "* d_output) {",
               "  cublasSetStream(handle, stream);",
               "  (void)d_inputs; (void)d_consts; (void)d_scratch; (void)d_output;"
             ]
          ++ hostDispatches
          ++ copyOut
          ++ ["}"]

isNonEmptyTranspose :: IRNode -> Bool
isNonEmptyTranspose n = case nodeOp n of
  OpTranspose _ m n' -> m > 0 && n' > 0
  _ -> False

isSumAll :: IRNode -> Bool
isSumAll n = case nodeOp n of
  OpSumAll {} -> True
  _ -> False

isNonEmptyMatMul :: IRNode -> Bool
isNonEmptyMatMul n = case nodeOp n of
  OpMatMul _ _ _ _ m p n' -> m > 0 && p > 0 && n' > 0
  _ -> False

intGemmKernel :: String -> [String]
intGemmKernel ty =
  [ "__global__ void htensor_int_gemm(const " ++ ty ++ "* __restrict__ A, int transA, const " ++ ty ++ "* __restrict__ B, int transB, " ++ ty ++ "* __restrict__ C, size_t m, size_t p, size_t n) {",
    "  size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
    "  size_t j = (size_t)blockIdx.y * (size_t)blockDim.y + (size_t)threadIdx.y;",
    "  if (i < m && j < n) {",
    "    " ++ ty ++ " acc = 0;",
    "    for (size_t k = 0; k < p; ++k) {",
    "      " ++ ty ++ " av = transA ? A[k + p * i] : A[i + m * k];",
    "      " ++ ty ++ " bv = transB ? B[j + n * k] : B[k + p * j];",
    "      acc += av * bv;",
    "    }",
    "    C[i + m * j] = acc;",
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

sumAllKernel :: DType -> String -> [String]
sumAllKernel dt ty =
  [ "__global__ void htensor_sum_all(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, size_t n) {",
    "  __shared__ " ++ ty ++ " sdata[256];",
    "  size_t tid = (size_t)threadIdx.x;",
    "  " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
    "  for (size_t i = tid; i < n; i += (size_t)blockDim.x) acc += src[i];",
    "  sdata[tid] = acc;",
    "  __syncthreads();",
    "  for (size_t stride = (size_t)blockDim.x / 2ULL; stride > 0ULL; stride >>= 1) {",
    "    if (tid < stride) sdata[tid] += sdata[tid + stride];",
    "    __syncthreads();",
    "  }",
    "  if (tid == 0ULL) dst[0] = sdata[0];",
    "}",
    ""
  ]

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
        argExpr i = case snd (xs !! i) of
          AccessLinear -> "a" ++ show i ++ "[i]"
          AccessScalar -> "a" ++ show i ++ "[0]"
          AccessBroadcastRow m -> "a" ++ show i ++ "[i / " ++ show m ++ "ULL]"
          AccessBroadcastCol m -> "a" ++ show i ++ "[i % " ++ show m ++ "ULL]"
        bindLines =
          [ "    const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCExpr mf dt argExpr e ++ ";"
          | (k, e) <- zip [0 :: Int ..] bs
          ]
        resLine = "    dst[i] = " ++ emitScalarCExpr mf dt argExpr res ++ ";"
     in [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
          "  for (size_t i = idx; i < n; i += stride) {"
        ]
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
          "  if (idx < (size_t)" ++ show (m * n') ++ "ULL) dst[idx] = src[idx / (size_t)" ++ show m ++ "ULL];",
          "}",
          ""
        ]
  OpBroadcastCol _ m n' | m == 0 || n' == 0 -> []
  OpBroadcastCol _ m n' ->
    let kName = "htensor_bcast_col_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  if (idx < (size_t)" ++ show (m * n') ++ "ULL) dst[idx] = src[idx % (size_t)" ++ show m ++ "ULL];",
          "}",
          ""
        ]
  OpBroadcastScalar _ len | len == 0 -> []
  OpBroadcastScalar _ len ->
    let kName = "htensor_bcast_scalar_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  if (idx < (size_t)" ++ show len ++ "ULL) dst[idx] = src[0];",
          "}",
          ""
        ]
  OpRow _ _ _ n' | n' == 0 -> []
  OpRow _ rowIdx m n' ->
    let kName = "htensor_row_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t j = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  if (j < (size_t)" ++ show n' ++ "ULL) dst[j] = src[(size_t)" ++ show rowIdx ++ "ULL + (size_t)" ++ show m ++ "ULL * j];",
          "}",
          ""
        ]
  OpDiag _ n' | n' == 0 -> []
  OpDiag _ n' ->
    let kName = "htensor_diag_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
          "  if (i < (size_t)" ++ show n' ++ "ULL) dst[i] = src[i + (size_t)" ++ show n' ++ "ULL * i];",
          "}",
          ""
        ]
  _ -> []

emitHostLaunch :: DType -> String -> (NodeId -> String) -> IRNode -> [String]
emitHostLaunch dt ty nodePtr n =
  let dst = nodePtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpReshape _ -> []
        OpElementwise _ _ | sz == 0 -> []
        OpElementwise xs _ ->
          let args = map (nodePtr . fst) xs ++ [dst, "(size_t)" ++ show sz ++ "ULL"]
              blocks = max 1 (min 65535 ((sz + 255) `div` 256))
           in [ "  htensor_fused_ew_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ intercalate ", " args
                  ++ ");"
              ]
        OpMatMul _ _ _ _ m p n'
          | m == 0 || n' == 0 -> []
          | p == 0 ->
              [ "  cudaMemsetAsync("
                  ++ dst
                  ++ ", 0, (size_t)"
                  ++ show m
                  ++ "ULL * (size_t)"
                  ++ show n'
                  ++ "ULL * sizeof("
                  ++ ty
                  ++ "), stream);"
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
                      ++ "ULL);"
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
                    "    "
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
                      ++ ");",
                    "  }"
                  ]
        OpBroadcastRow _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastRow x m n' ->
          let blocks = max 1 ((m * n' + 255) `div` 256)
           in [ "  htensor_bcast_row_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");"
              ]
        OpBroadcastCol _ m n' | m == 0 || n' == 0 -> []
        OpBroadcastCol x m n' ->
          let blocks = max 1 ((m * n' + 255) `div` 256)
           in [ "  htensor_bcast_col_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");"
              ]
        OpBroadcastScalar _ len | len == 0 -> []
        OpBroadcastScalar x len ->
          let blocks = max 1 ((len + 255) `div` 256)
           in [ "  htensor_bcast_scalar_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");"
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
                  ++ "ULL);"
              ]
        OpRow _ _ _ n' | n' == 0 -> []
        OpRow x _ _ n' ->
          let blocks = max 1 ((n' + 255) `div` 256)
           in [ "  htensor_row_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");"
              ]
        OpCol _ _ m _ | m == 0 -> []
        OpCol x colIdx m _ ->
          [ "  cudaMemcpyAsync("
              ++ dst
              ++ ", "
              ++ nodePtr x
              ++ " + (size_t)"
              ++ show (m * colIdx)
              ++ "ULL, (size_t)"
              ++ show m
              ++ "ULL * sizeof("
              ++ ty
              ++ "), cudaMemcpyDeviceToDevice, stream);"
          ]
        OpDiag _ n' | n' == 0 -> []
        OpDiag x n' ->
          let blocks = max 1 ((n' + 255) `div` 256)
           in [ "  htensor_diag_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ nodePtr x
                  ++ ", "
                  ++ dst
                  ++ ");"
              ]
        OpSumAll x len ->
          [ "  htensor_sum_all<<<1, 256, 0, stream>>>("
              ++ nodePtr x
              ++ ", "
              ++ dst
              ++ ", (size_t)"
              ++ show len
              ++ "ULL);"
          ]
