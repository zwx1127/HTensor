module Data.Tensor.Compiler.CUDA
  ( emitCUDA,
    emitCUDAGraph,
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
emitCUDA arr =
  let (optG, plan, _stats) = optimizeGraph (lowerTensor arr)
   in emitCUDAGraph optG plan

emitCUDAGraph :: Graph -> MemoryPlan -> String
emitCUDAGraph g mp =
  let dt = gDType g
      ty = cTypeName dt
      locOf nid = mpNodeLoc mp IM.! nid
      ptrExpr loc = case loc of
        LocInput k -> "d_inputs[" ++ show k ++ "]"
        LocConst k -> "d_consts[" ++ show k ++ "]"
        LocScratch s -> "d_scratch[" ++ show s ++ "]"
        LocOutput -> "d_output"
      nodePtr nid = ptrExpr (locOf nid)
      outNode = findOut (gNodes g) (gOutput g)
      kernels = concatMap (emitDeviceKernel dt ty) (gNodes g)
      needsTransposeHelper = any isTranspose (gNodes g)
      needsReduceHelper = any isSumAll (gNodes g)
      needsIntGemmHelper = dt == I64 && any isMatMul (gNodes g)
      intMinMaxHelpers =
        if dt == I64
          then
            [ "__device__ static inline int64_t htensor_imax64(int64_t a, int64_t b) { return a > b ? a : b; }",
              "__device__ static inline int64_t htensor_imin64(int64_t a, int64_t b) { return a < b ? a : b; }",
              ""
            ]
          else []
      helperKernels =
        intMinMaxHelpers
          ++ (if needsTransposeHelper then tiledTransposeKernel ty else [])
          ++ (if needsReduceHelper then sumAllKernel dt ty else [])
          ++ (if needsIntGemmHelper then intGemmKernel ty else [])
      hostDispatches = concatMap (emitHostLaunch dt ty nodePtr) (gNodes g)
      copyOut =
        if mpOutputNeedsCopy mp
          then
            [ "  cudaMemcpyAsync(d_output, "
                ++ nodePtr (gOutput g)
                ++ ", (size_t)"
                ++ show (nodeSize outNode)
                ++ " * sizeof("
                ++ ty
                ++ "), cudaMemcpyDeviceToDevice, stream);"
            ]
          else []
   in unlines $
        [ "#include <cuda_runtime.h>",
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

findOut :: [IRNode] -> NodeId -> IRNode
findOut nodes nid =
  case filter (\n -> nodeId n == nid) nodes of
    (n : _) -> n
    [] -> error ("emitCUDAGraph: missing output node " ++ show nid)

isTranspose :: IRNode -> Bool
isTranspose n = case nodeOp n of
  OpTranspose {} -> True
  _ -> False

isSumAll :: IRNode -> Bool
isSumAll n = case nodeOp n of
  OpSumAll {} -> True
  _ -> False

isMatMul :: IRNode -> Bool
isMatMul n = case nodeOp n of
  OpMatMul {} -> True
  _ -> False

intGemmKernel :: String -> [String]
intGemmKernel ty =
  [ "__global__ void htensor_int_gemm(const " ++ ty ++ "* __restrict__ A, int transA, const " ++ ty ++ "* __restrict__ B, int transB, " ++ ty ++ "* __restrict__ C, int m, int p, int n) {",
    "  int i = blockIdx.x * blockDim.x + threadIdx.x;",
    "  int j = blockIdx.y * blockDim.y + threadIdx.y;",
    "  if (i < m && j < n) {",
    "    " ++ ty ++ " acc = 0;",
    "    for (int k = 0; k < p; ++k) {",
    "      " ++ ty ++ " av = transA ? A[k + p * i] : A[i + m * k];",
    "      " ++ ty ++ " bv = transB ? B[j + n * k] : B[k + p * j];",
    "      acc += av * bv;",
    "    }",
    "    C[i + m * j] = acc;",
    "  }",
    "}",
    ""
  ]

emitScalarCUDA :: DType -> (Int -> String) -> ScalarOp -> String
emitScalarCUDA dt argExpr = go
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

tiledTransposeKernel :: String -> [String]
tiledTransposeKernel ty =
  [ "__global__ void htensor_tiled_transpose(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, int m, int n) {",
    "  __shared__ " ++ ty ++ " tile[32][33];",
    "  int x = blockIdx.x * 32 + threadIdx.x;",
    "  int y = blockIdx.y * 32 + threadIdx.y;",
    "  if (x < m && y < n) tile[threadIdx.y][threadIdx.x] = src[x + m * y];",
    "  __syncthreads();",
    "  int ox = blockIdx.y * 32 + threadIdx.x;",
    "  int oy = blockIdx.x * 32 + threadIdx.y;",
    "  if (ox < n && oy < m) dst[ox + n * oy] = tile[threadIdx.x][threadIdx.y];",
    "}",
    ""
  ]

sumAllKernel :: DType -> String -> [String]
sumAllKernel dt ty =
  [ "__global__ void htensor_sum_all(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst, int n) {",
    "  __shared__ " ++ ty ++ " sdata[256];",
    "  int tid = threadIdx.x;",
    "  " ++ ty ++ " acc = " ++ cZeroLit dt ++ ";",
    "  for (int i = tid; i < n; i += blockDim.x) acc += src[i];",
    "  sdata[tid] = acc;",
    "  __syncthreads();",
    "  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {",
    "    if (tid < stride) sdata[tid] += sdata[tid + stride];",
    "    __syncthreads();",
    "  }",
    "  if (tid == 0) dst[0] = sdata[0];",
    "}",
    ""
  ]

emitDeviceKernel :: DType -> String -> IRNode -> [String]
emitDeviceKernel dt ty n = case nodeOp n of
  OpElementwise xs (ScalarBlock bs res) ->
    let params =
          [ "const " ++ ty ++ "* __restrict__ a" ++ show i
          | (i, _) <- zip [0 :: Int ..] xs
          ]
            ++ [ty ++ "* __restrict__ dst", "int n"]
        kName = "htensor_fused_ew_" ++ show (nodeId n)
        argExpr i = case snd (xs !! i) of
          AccessLinear -> "a" ++ show i ++ "[i]"
          AccessScalar -> "a" ++ show i ++ "[0]"
          AccessBroadcastRow m -> "a" ++ show i ++ "[i / " ++ show m ++ "]"
          AccessBroadcastCol m -> "a" ++ show i ++ "[i % " ++ show m ++ "]"
        bindLines =
          [ "    const " ++ ty ++ " t" ++ show k ++ " = " ++ emitScalarCUDA dt argExpr e ++ ";"
          | (k, e) <- zip [0 :: Int ..] bs
          ]
        resLine = "    dst[i] = " ++ emitScalarCUDA dt argExpr res ++ ";"
     in [ "__global__ void " ++ kName ++ "(" ++ intercalate ", " params ++ ") {",
          "  int idx = blockIdx.x * blockDim.x + threadIdx.x;",
          "  int stride = blockDim.x * gridDim.x;",
          "  for (int i = idx; i < n; i += stride) {"
        ]
          ++ bindLines
          ++ [ resLine,
               "  }",
               "}",
               ""
             ]
  OpBroadcastRow _ m n' ->
    let kName = "htensor_bcast_row_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  int idx = blockIdx.x * blockDim.x + threadIdx.x;",
          "  if (idx < " ++ show (m * n') ++ ") dst[idx] = src[idx / " ++ show m ++ "];",
          "}",
          ""
        ]
  OpBroadcastCol _ m n' ->
    let kName = "htensor_bcast_col_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  int idx = blockIdx.x * blockDim.x + threadIdx.x;",
          "  if (idx < " ++ show (m * n') ++ ") dst[idx] = src[idx % " ++ show m ++ "];",
          "}",
          ""
        ]
  OpBroadcastScalar _ len ->
    let kName = "htensor_bcast_scalar_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  int idx = blockIdx.x * blockDim.x + threadIdx.x;",
          "  if (idx < " ++ show len ++ ") dst[idx] = src[0];",
          "}",
          ""
        ]
  OpRow _ rowIdx m n' ->
    let kName = "htensor_row_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  int j = blockIdx.x * blockDim.x + threadIdx.x;",
          "  if (j < " ++ show n' ++ ") dst[j] = src[" ++ show rowIdx ++ " + " ++ show m ++ " * j];",
          "}",
          ""
        ]
  OpDiag _ n' ->
    let kName = "htensor_diag_" ++ show (nodeId n)
     in [ "__global__ void " ++ kName ++ "(const " ++ ty ++ "* __restrict__ src, " ++ ty ++ "* __restrict__ dst) {",
          "  int i = blockIdx.x * blockDim.x + threadIdx.x;",
          "  if (i < " ++ show n' ++ ") dst[i] = src[i + " ++ show n' ++ " * i];",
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
        OpElementwise xs _ ->
          let args = map (nodePtr . fst) xs ++ [dst, show sz]
              blocks = max 1 (min 65535 ((sz + 255) `div` 256))
           in [ "  htensor_fused_ew_"
                  ++ nidStr
                  ++ "<<<"
                  ++ show blocks
                  ++ ", 256, 0, stream>>>("
                  ++ intercalate ", " args
                  ++ ");"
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
                      ++ ", "
                      ++ show m
                      ++ ", "
                      ++ show p
                      ++ ", "
                      ++ show n'
                      ++ ");"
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
                  ++ ", "
                  ++ show m
                  ++ ", "
                  ++ show n'
                  ++ ");"
              ]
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
        OpCol x colIdx m _ ->
          [ "  cudaMemcpyAsync("
              ++ dst
              ++ ", "
              ++ nodePtr x
              ++ " + "
              ++ show (m * colIdx)
              ++ ", (size_t)"
              ++ show m
              ++ " * sizeof("
              ++ ty
              ++ "), cudaMemcpyDeviceToDevice, stream);"
          ]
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
              ++ ", "
              ++ show len
              ++ ");"
          ]
