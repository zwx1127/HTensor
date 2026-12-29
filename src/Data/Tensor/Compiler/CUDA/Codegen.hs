{-# LANGUAGE MultilineStrings #-}
{-# LANGUAGE OrPatterns #-}

module Data.Tensor.Compiler.CUDA.Codegen
  ( cudaExportMacro,
    cudaCheckMacros,
    emitCUDAGraphWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate, nub)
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

cudaStoreOverloads :: Bool -> Bool -> [String]
cudaStoreOverloads usesF16 usesBF16 =
  [ "__device__ static inline void htensor_store(float* p, float v) { *p = v; }",
    "__device__ static inline void htensor_store(double* p, double v) { *p = v; }",
    "__device__ static inline void htensor_store(int64_t* p, int64_t v) { *p = v; }"
  ]
    ++ ["__device__ static inline void htensor_store(__half* p, float v) { *p = __float2half(v); }" | usesF16]
    ++ ["__device__ static inline void htensor_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }" | usesBF16]
    ++ [""]

cudaAtomicAddHelpers :: Bool -> Bool -> [String]
cudaAtomicAddHelpers usesF16 usesBF16 =
  [ "__device__ static inline void htensor_atomic_add(float* addr, float val) { atomicAdd(addr, val); }",
    "__device__ static inline void htensor_atomic_add(double* addr, double val) {",
    "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600",
    "  atomicAdd(addr, val);",
    "#else",
    "  unsigned long long* addr_ull = (unsigned long long*)addr;",
    "  unsigned long long old = *addr_ull, assumed;",
    "  do {",
    "    assumed = old;",
    "    old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double((long long)assumed)));",
    "  } while (assumed != old);",
    "#endif",
    "}",
    "__device__ static inline void htensor_atomic_add(int64_t* addr, int64_t val) {",
    "  atomicAdd((unsigned long long*)addr, (unsigned long long)val);",
    "}"
  ]
    ++ ( if usesF16
           then
             [ "__device__ static inline void htensor_atomic_add(__half* addr, __half val) {",
               "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700",
               "  atomicAdd(addr, val);",
               "#else",
               "  unsigned int* aligned = (unsigned int*)((uintptr_t)addr & ~3ULL);",
               "  bool is_hi = ((uintptr_t)addr & 2ULL) != 0ULL;",
               "  unsigned int old = *aligned, assumed;",
               "  do {",
               "    assumed = old;",
               "    unsigned short hbits = (unsigned short)(is_hi ? (assumed >> 16) : (assumed & 0xffffU));",
               "    __half cur = htensor_bits_to_f16(hbits);",
               "    __half sum = __float2half(__half2float(cur) + __half2float(val));",
               "    unsigned short sbits; memcpy(&sbits, &sum, sizeof(unsigned short));",
               "    unsigned int next = is_hi ? ((assumed & 0x0000ffffU) | ((unsigned int)sbits << 16)) : ((assumed & 0xffff0000U) | (unsigned int)sbits);",
               "    old = atomicCAS(aligned, assumed, next);",
               "  } while (assumed != old);",
               "#endif",
               "}"
             ]
           else []
       )
    ++ ( if usesBF16
           then
             [ "__device__ static inline void htensor_atomic_add(__nv_bfloat16* addr, __nv_bfloat16 val) {",
               "#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800",
               "  atomicAdd(addr, val);",
               "#else",
               "  unsigned int* aligned = (unsigned int*)((uintptr_t)addr & ~3ULL);",
               "  bool is_hi = ((uintptr_t)addr & 2ULL) != 0ULL;",
               "  unsigned int old = *aligned, assumed;",
               "  do {",
               "    assumed = old;",
               "    unsigned short bbits = (unsigned short)(is_hi ? (assumed >> 16) : (assumed & 0xffffU));",
               "    __nv_bfloat16 cur = htensor_bits_to_bf16(bbits);",
               "    __nv_bfloat16 sum = __float2bfloat16(__bfloat162float(cur) + __bfloat162float(val));",
               "    unsigned short sbits; memcpy(&sbits, &sum, sizeof(unsigned short));",
               "    unsigned int next = is_hi ? ((assumed & 0x0000ffffU) | ((unsigned int)sbits << 16)) : ((assumed & 0xffff0000U) | (unsigned int)sbits);",
               "    old = atomicCAS(aligned, assumed, next);",
               "  } while (assumed != old);",
               "#endif",
               "}"
             ]
           else []
       )
    ++ [""]

emitCUDAGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String
emitCUDAGraphWith cfg g mp =
  let mf = mathFlags cfg
      hints = graphHintMap cfg g
      primaryStTy = cStorageTypeCUDA (gDType g)
      usesF16 = graphUsesDType F16 g
      usesBF16 = graphUsesDType BF16 g
      dimParams = gDimParams g
      hasDynDims = not (null dimParams)
      nodes = gNodes g
      dtMap = IM.fromList [(nodeId n, nodeDType n) | n <- nodes]
      dtOf nid = dtMap IM.! nid
      locOf nid = mpNodeLoc mp IM.! nid
      rawPtr loc = case loc of
        LocInput k -> "d_inputs[" ++ show k ++ "]"
        LocConst k -> "d_consts[" ++ show k ++ "]"
        LocScratch s -> "d_scratch[" ++ show s ++ "]"
        LocOutput k -> "d_outputs[" ++ show k ++ "]"
      srcPtr nid = "((const " ++ cStorageTypeCUDA (dtOf nid) ++ "*)" ++ rawPtr (locOf nid) ++ ")"
      dstPtr nid = "((" ++ cStorageTypeCUDA (dtOf nid) ++ "*)" ++ rawPtr (locOf nid) ++ ")"
      outNodes = findOutputNodes g
      kernels = concatMap (emitDeviceKernel hints dimParams mf dtOf locOf kernelsHelper) nodes
      kernelsHelper = ()
      needsTransposeHelper = any isStandaloneTranspose nodes
      strictSumCompDts =
        nub
          [ computeDType (nodeDType n)
          | n <- nodes,
            nodeDType n /= I64,
            not (allowReassoc mf),
            isDirectContigSumAll dtMap n
          ]
      detSumCompDts =
        nub
          [ computeDType (nodeDType n)
          | n <- nodes,
            (nodeDType n == I64 || allowReassoc mf),
            needsStage2Sum dtMap n
          ]
      detMaxCompDts =
        nub
          [ computeDType (nodeDType n)
          | n <- nodes,
            needsStage2Extremum RedMax n
          ]
      detMinCompDts =
        nub
          [ computeDType (nodeDType n)
          | n <- nodes,
            needsStage2Extremum RedMin n
          ]
      anyTemplatedRed =
        not (null strictSumCompDts && null detSumCompDts && null detMaxCompDts && null detMinCompDts)
          || any isNonTrivialScalarReduce nodes
      needsIntGemmHelper = any (\n -> nodeDType n == I64 && isNonEmptyContract n) nodes
      needsAtomicAddHelper = any isAtomicScatterAddNode nodes
      hasFloatContract = any (\n -> nodeDType n /= I64 && isNonEmptyContract n) nodes
      hasF32Contract = any (\n -> nodeDType n == F32 && isNonEmptyContract n) nodes
      typeHelpers = cGraphHelpers True mf g
      helperKernels =
        (if hasDynDims then cudaDynGridHelpers else [])
          ++ typeHelpers
          ++ (if anyTemplatedRed then cudaStoreOverloads usesF16 usesBF16 else [])
          ++ (if needsAtomicAddHelper then cudaAtomicAddHelpers usesF16 usesBF16 else [])
          ++ (if needsTransposeHelper then tiledTransposeKernel else [])
          ++ concat [sumAllStrictKernel cdt (cTypeName cdt) | cdt <- strictSumCompDts]
          ++ concat [sumAllDetKernel cdt (cTypeName cdt) | cdt <- detSumCompDts]
          ++ concat [extremumAllDetKernel mf cdt (cTypeName cdt) RedMax "htensor_max_all_det" | cdt <- detMaxCompDts]
          ++ concat [extremumAllDetKernel mf cdt (cTypeName cdt) RedMin "htensor_min_all_det" | cdt <- detMinCompDts]
          ++ (if needsIntGemmHelper then intGemmKernel "int64_t" else [])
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
      hostDispatches = concatMap (emitHostLaunch hints dimParams mf dtMap locOf srcPtr dstPtr) nodes
      copyOut =
        concat
          [ if needsCopy && not (sdIsZero (nodeSize outNode))
              then
                let outStTy = cStorageTypeCUDA (nodeDType outNode)
                    cpy =
                      "HTENSOR_CUDA_CHECK(cudaMemcpyAsync(d_outputs["
                        ++ show outIdx
                        ++ "], "
                        ++ rawPtr (locOf (nodeId outNode))
                        ++ ", "
                        ++ cCastSz (nodeSize outNode)
                        ++ " * sizeof("
                        ++ outStTy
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
            if allowTF32 cfg && hasF32Contract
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
      halfIncludes =
        ["#include <cuda_fp16.h>" | usesF16]
          ++ ["#include <cuda_bf16.h>" | usesBF16]
   in unlines $
        [ nvccHint,
          "#include <cuda_runtime.h>",
          "#include <cublas_v2.h>"
        ]
          ++ halfIncludes
          ++ [ "#include <math.h>",
               "#include <stddef.h>",
               "#include <stdint.h>",
               "#include <stdlib.h>",
               "#include <string.h>",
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
               "    const void* const* d_inputs,",
               "    const void* const* d_consts,",
               "    void* const* d_scratch,",
               "    void* const* d_outputs,",
               "    void* d_reduce_ws) {"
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
               "    const " ++ primaryStTy ++ "* const* d_inputs,",
               "    const " ++ primaryStTy ++ "* const* d_consts,",
               "    " ++ primaryStTy ++ "* const* d_scratch,",
               "    " ++ primaryStTy ++ "* d_output) {",
               "  void* outs[1] = { (void*)d_output };",
               "  return htensor_cuda_run_impl(handle, stream, NULL, (const void* const*)d_inputs, (const void* const*)d_consts, (void* const*)d_scratch, outs, NULL);",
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
               "      raw_inputs,",
               "      raw_consts,",
               "      raw_scratch,",
               "      raw_outputs,",
               "      raw_reduce_ws);",
               "}"
             ]

isStandaloneTranspose :: IRNode -> Bool
isStandaloneTranspose n = case (nodeDims n, nodeOp n) of
  ([r, c], OpView (ViewRef _ lay))
    | not (sdIsZero (nodeSize n)) -> matchTransposeLayout r c lay /= Nothing
  _ -> False

isDirectContigSumAll :: IM.IntMap DType -> IRNode -> Bool
isDirectContigSumAll dtMap n = case nodeOp n of
  OpMapReduce [ViewRef dep lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
    | not (isHalfDType (nodeDType n))
        && (dtMap IM.! dep) == nodeDType n
        && sdIsOne (nodeSize n)
        && sdIsPos len
        && isIdentityLayout len lay ->
        True
  _ -> False

isNonTrivialScalarReduce :: IRNode -> Bool
isNonTrivialScalarReduce n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec _ len)) -> sdIsOne (nodeSize n) && not (sdIsZero len)
  _ -> False

needsStage2Sum :: IM.IntMap DType -> IRNode -> Bool
needsStage2Sum dtMap n = case nodeOp n of
  OpMapReduce _ _ (Just (ReduceSpec RedSum len))
    | sdIsOne (nodeSize n) && not (sdIsZero len) ->
        isDirectContigSumAll dtMap n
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

isAtomicScatterAddNode :: IRNode -> Bool
isAtomicScatterAddNode n = case nodeOp n of
  OpScatterAdd gs ->
    not (sdIsZero (nodeSize n))
      && not (sdIsZero (gsInner gs * gsIdxLen gs * gsOuter gs))
      && not (sdIsOne (gsIdxLen gs))
  _ -> False

emitReduceCombineCUDA :: MathFlags -> DType -> ReduceOp -> String -> String -> String
emitReduceCombineCUDA mf dt rop a b =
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

tiledTransposeKernel :: [String]
tiledTransposeKernel =
  lines
    """
    template <typename T>
    __global__ void htensor_tiled_transpose(const T* __restrict__ src, T* __restrict__ dst, size_t m, size_t n) {
      __shared__ T tile[32][33];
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
    template <typename DstT>
    __global__ void htensor_sum_all_strict(const {{ty}}* __restrict__ src, DstT* __restrict__ dst, size_t n) {
      {{ty}} acc = {{zero}};
      for (size_t i = 0ULL; i < n; ++i) acc += src[i];
      htensor_store(&dst[0], acc);
    }
    """
    ++ [""]

sumAllDetKernel :: DType -> String -> [String]
sumAllDetKernel dt ty =
  renderTemplate
    [("ty", ty), ("zero", cZeroLit dt)]
    """
    template <typename DstT>
    __global__ void htensor_sum_all_det(const {{ty}}* __restrict__ src, DstT* __restrict__ dst, size_t n) {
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
        if (tid == 0ULL) htensor_store(&dst[bid], w);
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
        template <typename DstT>
        __global__ void {{kName}}(const {{ty}}* __restrict__ src, DstT* __restrict__ dst, size_t n) {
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
          if (tid == 0ULL) htensor_store(&dst[bid], sdata[0]);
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

emitDeviceKernel ::
  IM.IntMap Int ->
  [DimParam] ->
  MathFlags ->
  (NodeId -> DType) ->
  (NodeId -> BufferLoc) ->
  () ->
  IRNode ->
  [String]
emitDeviceKernel hints dimParams mf dtOf locOf _ n =
  let outDt = nodeDType n
      outStTy = cStorageTypeCUDA outDt
      compDt = computeDType outDt
      compTy = cTypeName compDt
      sz = nodeSize n
      szHint = evalSymDimHint hints defaultDimHint sz
      nidStr = show (nodeId n)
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
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* __restrict__ src", outStTy ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  if (" ++ cSz sz ++ " == 0ULL) return;",
                         "  const " ++ outStTy ++ " val = src[" ++ cSz (layOffset lay) ++ "];",
                         "  for (size_t i = idx; i < " ++ cCastSz sz ++ "; i += stride) {",
                         "    dst[i] = val;",
                         "  }",
                         "}",
                         ""
                       ]
          | otherwise ->
              let kName = "htensor_view_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* __restrict__ src", outStTy ++ "* __restrict__ dst"] ++ ") {" ]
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
          let hasAlias = any (\vr -> locOf (vrNode vr) == locOf (nodeId n)) xs
              rQual = if hasAlias then "" else " __restrict__"
              argDt i = dtOf (vrNode (xs !! i))
              argStTy i = cStorageTypeCUDA (argDt i)
              loadArg i expr = cLoadToComputeCUDA (argDt i) compDt expr
              storeRes expr = cStoreFromComputeCUDA outDt compDt expr
              params =
                [ "const " ++ argStTy i ++ "*" ++ rQual ++ " a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [outStTy ++ "*" ++ rQual ++ " dst", "size_t n"]
                  ++ dimDecls
              kName = "htensor_fused_ew_" ++ nidStr
              scalarHoists =
                [ "  const " ++ compTy ++ " s" ++ show i ++ " = " ++ loadArg i ("a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "]") ++ ";"
                | (i, vr) <- zip [0 :: Int ..] xs,
                  isScalarLayout (vrLayout vr)
                ]
              zeroGuard = ["  if (n == 0ULL) return;" | not (null scalarHoists) && not (sdIsPos sz)]
              argExpr i =
                let lay = vrLayout (xs !! i)
                 in if isScalarLayout lay
                      then "s" ++ show i
                      else loadArg i ("a" ++ show i ++ "[" ++ emitLayoutIndexC "i" lay ++ "]")
              bindLines =
                [ "    const " ++ compTy ++ " t" ++ show k ++ " = " ++ emitScalarCExprFull True mf compDt "i" argExpr e ++ ";"
                | (k, e) <- zip [0 :: Int ..] bs
                ]
              resLine = "    dst[i] = " ++ storeRes (emitScalarCExprFull True mf compDt "i" argExpr res) ++ ";"
              allContigOrScalar =
                all (\vr -> isIdentityLayout sz (vrLayout vr) || isScalarLayout (vrLayout vr)) xs
              allSameDType = all (\vr -> dtOf (vrNode vr) == outDt) xs
              vecInfo =
                if szHint >= 1024 && allContigOrScalar && allSameDType && not (null xs)
                  then case outDt of
                    F16 -> Just (8 :: Int, "htensor_f16x8", "make_htensor_f16x8", ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7"])
                    BF16 -> Just (8 :: Int, "htensor_bf16x8", "make_htensor_bf16x8", ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7"])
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
                        let laneIdxExpr = "(vi * " ++ show vw ++ "ULL + " ++ show lIdx ++ "ULL)"
                            laneArg i =
                              if isScalarLayout (vrLayout (xs !! i))
                                then "s" ++ show i
                                else loadArg i ("va" ++ show i ++ "." ++ fld)
                            lBinds =
                              [ "        const " ++ compTy ++ " t" ++ show k ++ " = " ++ emitScalarCExprFull True mf compDt laneIdxExpr laneArg e ++ ";"
                              | (k, e) <- zip [0 :: Int ..] bs
                              ]
                            lRes = "        r" ++ show lIdx ++ " = " ++ emitScalarCExprFull True mf compDt laneIdxExpr laneArg res ++ ";"
                         in ["      {"] ++ lBinds ++ [lRes, "      }"]
                      laneResDecls =
                        "      " ++ compTy ++ " " ++ intercalate ", " ["r" ++ show l | l <- [0 .. vw - 1]] ++ ";"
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
        OpMapReduce [ViewRef dep lay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum len))
          | not (isHalfDType outDt) && dtOf dep == outDt && sdIsOne sz && sdIsPos len && isIdentityLayout len lay ->
              []
        OpMapReduce xs blk@(ScalarBlock bs res) (Just (ReduceSpec rop rlen)) ->
          let argDt i = dtOf (vrNode (xs !! i))
              argStTy i = cStorageTypeCUDA (argDt i)
              loadArg i expr = cLoadToComputeCUDA (argDt i) compDt expr
              storeRes expr = cStoreFromComputeCUDA outDt compDt expr
              paramsAxis =
                [ "const " ++ argStTy i ++ "* __restrict__ a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ [outStTy ++ "* __restrict__ dst"]
                  ++ dimDecls
              paramsTempl =
                [ "const " ++ argStTy i ++ "* __restrict__ a" ++ show i
                | (i, _) <- zip [0 :: Int ..] xs
                ]
                  ++ ["DstT* __restrict__ dst"]
                  ++ dimDecls
              scalarHoists =
                [ "  const " ++ compTy ++ " s" ++ show i ++ " = " ++ loadArg i ("a" ++ show i ++ "[" ++ cSz (layOffset (vrLayout vr)) ++ "]") ++ ";"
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
                      else loadArg i ("a" ++ show i ++ "[" ++ emitLayoutIndexC idxVar lay ++ "]")
              evalVal indent idxVar valName =
                [ indent ++ "const " ++ compTy ++ " t" ++ show k ++ " = " ++ emitScalarCExprFull True mf compDt idxVar (argAt idxVar) e ++ ";"
                | (k, e) <- zip [0 :: Int ..] bs
                ]
                  ++ [indent ++ "const " ++ compTy ++ " " ++ valName ++ " = " ++ emitScalarCExprFull True mf compDt idxVar (argAt idxVar) res ++ ";"]
              comb = emitReduceCombineCUDA mf compDt rop
              zero = cZeroLit compDt
              rlenHint = evalSymDimHint hints defaultDimHint rlen
              rlenE = cCastSz rlen
              _ = blk
           in if sdIsOne sz
                then
                  if rop == RedSum && outDt /= I64 && not (allowReassoc mf)
                    then
                      [ "__global__ void htensor_reduce_strict_" ++ nidStr ++ "(" ++ intercalate ", " paramsAxis ++ ") {"
                      ]
                        ++ dimVoidLines
                        ++ [ "  " ++ compTy ++ " acc = " ++ zero ++ ";",
                             "  if (" ++ cSz rlen ++ " == 0ULL) { dst[0] = " ++ storeRes "acc" ++ "; return; }"
                           ]
                        ++ scalarHoists
                        ++ [ "  for (size_t i = 0ULL; i < " ++ rlenE ++ "; ++i) {"
                           ]
                        ++ evalVal "    " "i" "v"
                        ++ [ "    acc += v;",
                             "  }",
                             "  dst[0] = " ++ storeRes "acc" ++ ";",
                             "}",
                             ""
                           ]
                    else case rop of
                      RedSum ->
                        [ "template <typename DstT>",
                          "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " paramsTempl ++ ") {"
                        ]
                          ++ dimVoidLines
                          ++ [ "  __shared__ " ++ compTy ++ " warp_sums[8];",
                               "  size_t tid = (size_t)threadIdx.x;",
                               "  size_t bid = (size_t)blockIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                               "  if (" ++ cSz rlen ++ " == 0ULL) { if (tid == 0ULL && bid == 0ULL) htensor_store(&dst[0], " ++ zero ++ "); return; }"
                             ]
                          ++ scalarHoists
                          ++ [ "  " ++ compTy ++ " acc = " ++ zero ++ ";",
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
                               "    " ++ compTy ++ " w = (tid < 8ULL) ? warp_sums[tid] : " ++ zero ++ ";",
                               "    w += __shfl_down_sync(0xffffffffu, w, 4);",
                               "    w += __shfl_down_sync(0xffffffffu, w, 2);",
                               "    w += __shfl_down_sync(0xffffffffu, w, 1);",
                               "    if (tid == 0ULL) htensor_store(&dst[bid], w);",
                               "  }",
                               "}",
                               ""
                             ]
                      _ ->
                        [ "template <typename DstT>",
                          "__global__ void htensor_reduce_det_" ++ nidStr ++ "(" ++ intercalate ", " paramsTempl ++ ") {"
                        ]
                          ++ dimVoidLines
                          ++ zeroRlenGuard
                          ++ [ "  __shared__ " ++ compTy ++ " sdata[256];",
                               "  __shared__ int svalid[256];",
                               "  size_t tid = (size_t)threadIdx.x;",
                               "  size_t bid = (size_t)blockIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;"
                             ]
                          ++ scalarHoists
                          ++ [ "  int valid = 0;",
                               "  " ++ compTy ++ " acc = " ++ zero ++ ";",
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
                               "  if (tid == 0ULL) htensor_store(&dst[bid], sdata[0]);",
                               "}",
                               ""
                             ]
                else
                  -- Axis reduction (sz != 1)
                  let useSeqThread = (rop == RedSum && outDt /= I64 && not (allowReassoc mf)) || rlenHint <= 32
                      useWarpPerOut = rop == RedSum && not useSeqThread && rlenHint <= 256
                   in if useSeqThread
                        then
                          [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " paramsAxis ++ ") {" ]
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
                                     [ "    " ++ compTy ++ " acc = " ++ zero ++ ";",
                                       "    for (size_t r = 0ULL; r < " ++ rlenE ++ "; ++r) {",
                                       "      const size_t idx = base + r;"
                                     ]
                                       ++ evalVal "      " "idx" "v"
                                       ++ [ "      acc += v;",
                                            "    }",
                                            "    dst[o] = " ++ storeRes "acc" ++ ";"
                                          ]
                                   _ ->
                                     evalVal "    " "base" "v0"
                                       ++ [ "    " ++ compTy ++ " acc = v0;",
                                            "    for (size_t r = 1ULL; r < " ++ rlenE ++ "; ++r) {",
                                            "      const size_t idx = base + r;"
                                          ]
                                       ++ evalVal "      " "idx" "v"
                                       ++ [ "      acc = " ++ comb "acc" "v" ++ ";",
                                            "    }",
                                            "    dst[o] = " ++ storeRes "acc" ++ ";"
                                          ]
                               )
                            ++ [ "  }",
                                 "}",
                                 ""
                               ]
                        else
                          if useWarpPerOut
                            then
                              [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " paramsAxis ++ ") {" ]
                                ++ dimVoidLines
                                ++ zeroRlenGuard
                                ++ [ "  size_t warp_id = ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x) >> 5;",
                                     "  size_t lane = (size_t)threadIdx.x & 31ULL;",
                                     "  size_t warp_stride = ((size_t)blockDim.x * (size_t)gridDim.x) >> 5;"
                                   ]
                                ++ scalarHoists
                                ++ [ "  for (size_t o = warp_id; o < " ++ cCastSz sz ++ "; o += warp_stride) {",
                                     "    const size_t base = o * " ++ rlenE ++ ";",
                                     "    " ++ compTy ++ " acc = " ++ zero ++ ";",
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
                                     "    if (lane == 0ULL) dst[o] = " ++ storeRes "acc" ++ ";",
                                     "  }",
                                     "}",
                                     ""
                                   ]
                            else
                              if rop == RedSum
                                then
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " paramsAxis ++ ") {" ]
                                    ++ dimVoidLines
                                    ++ zeroRlenGuard
                                    ++ [ "  __shared__ " ++ compTy ++ " warp_sums[8];",
                                         "  size_t tid = (size_t)threadIdx.x;"
                                       ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < " ++ cCastSz sz ++ "; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * " ++ rlenE ++ ";",
                                         "    " ++ compTy ++ " acc = " ++ zero ++ ";",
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
                                         "      " ++ compTy ++ " w = (tid < 8ULL) ? warp_sums[tid] : " ++ zero ++ ";",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 4);",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 2);",
                                         "      w += __shfl_down_sync(0xffffffffu, w, 1);",
                                         "      if (tid == 0ULL) dst[o] = " ++ storeRes "w" ++ ";",
                                         "    }",
                                         "    __syncthreads();",
                                         "  }",
                                         "}",
                                         ""
                                       ]
                                else
                                  [ "__global__ void htensor_reduce_axis_" ++ nidStr ++ "(" ++ intercalate ", " paramsAxis ++ ") {" ]
                                    ++ dimVoidLines
                                    ++ zeroRlenGuard
                                    ++ [ "  __shared__ " ++ compTy ++ " sdata[256];",
                                         "  __shared__ int svalid[256];",
                                         "  size_t tid = (size_t)threadIdx.x;"
                                       ]
                                    ++ scalarHoists
                                    ++ [ "  for (size_t o = (size_t)blockIdx.x; o < " ++ cCastSz sz ++ "; o += (size_t)gridDim.x) {",
                                         "    const size_t base = o * " ++ rlenE ++ ";",
                                         "    int valid = 0;",
                                         "    " ++ compTy ++ " acc = " ++ zero ++ ";",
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
                                         "    if (tid == 0ULL) dst[o] = " ++ storeRes "sdata[0]" ++ ";",
                                         "    __syncthreads();",
                                         "  }",
                                         "}",
                                         ""
                                       ]
        OpArgExtremum isMax (ViewRef srcId lay) rlen
          | sdIsZero sz || sdIsZero rlen -> []
          | otherwise ->
              let srcDt = dtOf srcId
                  srcStTy = cStorageTypeCUDA srcDt
                  vCompDt = computeDType srcDt
                  vCompTy = cTypeName vCompDt
                  cmpOp = if isMax then ">" else "<"
                  rlenHint = evalSymDimHint hints defaultDimHint rlen
                  rlenE = cCastSz rlen
                  loadAt idxVar =
                    let raw =
                          if isScalarLayout lay
                            then "src[" ++ cSz (layOffset lay) ++ "]"
                            else "src[" ++ emitLayoutIndexC idxVar lay ++ "]"
                     in cLoadToComputeCUDA srcDt vCompDt raw
                  kName = "htensor_argext_" ++ nidStr
               in if rlenHint <= 64
                    then
                      [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ srcStTy ++ "* __restrict__ src", "int64_t* __restrict__ dst"] ++ ") {" ]
                        ++ dimVoidLines
                        ++ [ "  size_t idx0 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                             "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                             "  const size_t rlen = " ++ rlenE ++ ";",
                             "  if (rlen == 0ULL) return;",
                             "  for (size_t o = idx0; o < " ++ cCastSz sz ++ "; o += stride) {",
                             "    const size_t base = o * rlen;",
                             "    " ++ vCompTy ++ " best_val = " ++ loadAt "base" ++ ";",
                             "    int64_t best_idx = 0LL;",
                             "    for (size_t r = 1ULL; r < rlen; ++r) {",
                             "      const size_t idx = base + r;",
                             "      const " ++ vCompTy ++ " v = " ++ loadAt "idx" ++ ";",
                             "      if (v " ++ cmpOp ++ " best_val) { best_val = v; best_idx = (int64_t)r; }",
                             "    }",
                             "    dst[o] = best_idx;",
                             "  }",
                             "}",
                             ""
                           ]
                    else
                      [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ srcStTy ++ "* __restrict__ src", "int64_t* __restrict__ dst"] ++ ") {" ]
                        ++ dimVoidLines
                        ++ [ "  __shared__ " ++ vCompTy ++ " s_val[256];",
                             "  __shared__ int64_t s_idx[256];",
                             "  size_t tid = (size_t)threadIdx.x;",
                             "  const size_t rlen = " ++ rlenE ++ ";",
                             "  if (rlen == 0ULL) return;",
                             "  for (size_t o = (size_t)blockIdx.x; o < " ++ cCastSz sz ++ "; o += (size_t)gridDim.x) {",
                             "    const size_t base = o * rlen;",
                             "    int64_t best_idx = -1LL;",
                             "    " ++ vCompTy ++ " best_val = " ++ cZeroLit vCompDt ++ ";",
                             "    for (size_t r = tid; r < rlen; r += 256ULL) {",
                             "      const size_t idx = base + r;",
                             "      const " ++ vCompTy ++ " v = " ++ loadAt "idx" ++ ";",
                             "      if (best_idx < 0LL || v " ++ cmpOp ++ " best_val) { best_val = v; best_idx = (int64_t)r; }",
                             "    }",
                             "    s_val[tid] = best_val;",
                             "    s_idx[tid] = best_idx;",
                             "    __syncthreads();",
                             "    for (size_t s = 128ULL; s > 0ULL; s >>= 1) {",
                             "      if (tid < s && s_idx[tid + s] >= 0LL) {",
                             "        if (s_idx[tid] < 0LL || s_val[tid + s] " ++ cmpOp ++ " s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {",
                             "          s_val[tid] = s_val[tid + s];",
                             "          s_idx[tid] = s_idx[tid + s];",
                             "        }",
                             "      }",
                             "      __syncthreads();",
                             "    }",
                             "    if (tid == 0ULL) dst[o] = s_idx[0];",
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
                  cLoad = cLoadToComputeCUDA outDt compDt "src[i]"
                  cExpr = cLiteral compDt (ctBeta cs) ++ " * " ++ cLoad
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* src", outStTy ++ "* dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  for (size_t i = idx; i < " ++ cCastSz (ctBatch cs * ctM cs * ctN cs) ++ "; i += stride) {",
                         "    dst[i] = " ++ cStoreFromComputeCUDA outDt compDt cExpr ++ ";",
                         "  }",
                         "}",
                         ""
                       ]
        OpScatter bg ps
          | sdIsZero sz -> []
          | otherwise ->
              let covered = sum [symLayoutSize (spDstLayout p) | p <- ps]
                  needsFillKernel =
                    not (sdGe covered sz) && not (isPosZeroLit bg || (outDt == I64 && isAnyZeroLit bg))
                  fillKernel =
                    if needsFillKernel
                      then
                        [ "__global__ void htensor_scatter_fill_" ++ nidStr ++ "(" ++ withDimParams [outStTy ++ "* __restrict__ dst"] ++ ") {" ]
                          ++ dimVoidLines
                          ++ [ "  size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                               "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                               "  const " ++ outStTy ++ " bg_val = " ++ cStorageLitCUDA outDt bg ++ ";",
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
                             in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* __restrict__ src", outStTy ++ "* __restrict__ dst"] ++ ") {" ]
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
        OpGather gs
          | sdIsZero sz || sdIsZero (gsAxisLen gs) -> []
          | otherwise ->
              let ViewRef _ dataLay = gsData gs
                  ViewRef _ idxLay = gsIndices gs
                  inner = gsInner gs
                  axisLen = gsAxisLen gs
                  idxLen = gsIdxLen gs
                  outer = gsOuter gs
                  innerE = cCastSz inner
                  axisLenE = cCastSz axisLen
                  idxLenE = cCastSz idxLen
                  zeroSt = cStorageLitCUDA outDt (litZero outDt)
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
                  kName = "htensor_gather_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* __restrict__ data_ptr", "const int64_t* __restrict__ idx_ptr", outStTy ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx0 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  const size_t axis_len = " ++ axisLenE ++ ";",
                         "  for (size_t u = idx0; u < " ++ cCastSz sz ++ "; u += stride) {",
                         "    const int64_t k = " ++ idxElem ++ ";",
                         "    if (k >= 0LL && (size_t)k < axis_len) {",
                         "      const size_t data_lin = " ++ dataLinExpr ++ ";",
                         "      dst[u] = " ++ dataElem ++ ";",
                         "    } else {",
                         "      dst[u] = " ++ zeroSt ++ ";",
                         "    }",
                         "  }",
                         "}",
                         ""
                       ]
        OpScatterAdd gs
          | sdIsZero sz || sdIsZero (gsInner gs * gsIdxLen gs * gsOuter gs) -> []
          | otherwise ->
              let ViewRef _ srcLay = gsData gs
                  ViewRef _ idxLay = gsIndices gs
                  inner = gsInner gs
                  axisLen = gsAxisLen gs
                  idxLen = gsIdxLen gs
                  outer = gsOuter gs
                  srcSz = inner * idxLen * outer
                  innerE = cCastSz inner
                  axisLenE = cCastSz axisLen
                  idxLenE = cCastSz idxLen
                  dstLinExpr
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
                  srcElem =
                    if isScalarLayout srcLay
                      then "src_ptr[" ++ cSz (layOffset srcLay) ++ "]"
                      else "src_ptr[" ++ emitLayoutIndexC "u" srcLay ++ "]"
                  writeLine
                    | sdIsOne idxLen = "      dst[dst_lin] = " ++ srcElem ++ ";"
                    | otherwise = "      htensor_atomic_add(&dst[dst_lin], " ++ srcElem ++ ");"
                  kName = "htensor_scatter_add_" ++ nidStr
               in [ "__global__ void " ++ kName ++ "(" ++ withDimParams ["const " ++ outStTy ++ "* __restrict__ src_ptr", "const int64_t* __restrict__ idx_ptr", outStTy ++ "* __restrict__ dst"] ++ ") {" ]
                    ++ dimVoidLines
                    ++ [ "  size_t idx0 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;",
                         "  size_t stride = (size_t)blockDim.x * (size_t)gridDim.x;",
                         "  const size_t axis_len = " ++ axisLenE ++ ";",
                         "  for (size_t u = idx0; u < " ++ cCastSz srcSz ++ "; u += stride) {",
                         "    const int64_t k = " ++ idxElem ++ ";",
                         "    if (k >= 0LL && (size_t)k < axis_len) {",
                         "      const size_t dst_lin = " ++ dstLinExpr ++ ";",
                         writeLine,
                         "    }",
                         "  }",
                         "}",
                         ""
                       ]
        _ -> []

emitHostLaunch ::
  IM.IntMap Int ->
  [DimParam] ->
  MathFlags ->
  IM.IntMap DType ->
  (NodeId -> BufferLoc) ->
  (NodeId -> String) ->
  (NodeId -> String) ->
  IRNode ->
  [String]
emitHostLaunch hints dimParams mf dtMap locOf srcPtr dstPtr n =
  let outDt = nodeDType n
      outStTy = cStorageTypeCUDA outDt
      compDt = computeDType outDt
      compTy = cTypeName compDt
      dst = dstPtr (nodeId n)
      sz = nodeSize n
      nidStr = show (nodeId n)
      checkLaunch = "  HTENSOR_CUDA_CHECK(cudaGetLastError());"
      dimCallArgs = ["d" ++ show (unDimId (dpId dp)) | dp <- dimParams]
      withDimCall baseArgs = intercalate ", " (baseArgs ++ dimCallArgs)
      guardPos cond stmts =
        if sdIsPos cond
          then stmts
          else ["  if (" ++ cSz cond ++ " > 0ULL) {"] ++ map ("  " ++) stmts ++ ["  }"]
      wsMut = "((" ++ compTy ++ "*)d_reduce_ws)"
      wsConst = "((const " ++ compTy ++ "*)d_reduce_ws)"
   in case nodeOp n of
        OpInput _ -> []
        OpConst _ -> []
        OpView (ViewRef src lay)
          | sdIsZero sz || locOf (nodeId n) == locOf src -> []
          | isContiguousLayout sz lay ->
              guardPos
                sz
                [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                    ++ dst
                    ++ ", "
                    ++ ptrWithOffset (srcPtr src) (layOffset lay)
                    ++ ", "
                    ++ cCastSz sz
                    ++ " * sizeof("
                    ++ outStTy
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
                        ++ srcPtr src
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
                    ++ withDimCall [srcPtr src, dst]
                    ++ ");",
                  checkLaunch
                ]
        OpMapReduce _ _ Nothing | sdIsZero sz -> []
        OpMapReduce xs _ Nothing ->
          let args = map (srcPtr . vrNode) xs ++ [dst, cCastSz sz]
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
                ++ outStTy
                ++ "), stream));"
            ]
        OpMapReduce xs _ (Just (ReduceSpec rop rlen))
          | sdIsOne sz,
            isDirectContigSumAll dtMap n,
            [ViewRef dep _] <- xs ->
              if outDt /= I64 && not (allowReassoc mf)
                then
                  [ "  htensor_sum_all_strict<<<1, 1, 0, stream>>>("
                      ++ srcPtr dep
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
                                ++ srcPtr dep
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
                                ++ srcPtr dep
                                ++ ", "
                                ++ wsMut
                                ++ ", "
                                ++ cCastSz rlen
                                ++ ");",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "    htensor_sum_all_det<<<1, 256, 0, stream>>>("
                                ++ wsConst
                                ++ ", "
                                ++ dst
                                ++ ", (size_t)"
                                ++ show nblocks
                                ++ "ULL);",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "  } else {",
                              "    htensor_sum_all_det<<<1, 256, 0, stream>>>("
                                ++ srcPtr dep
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
                      "      htensor_sum_all_det<<<1, 256, 0, stream>>>(" ++ srcPtr dep ++ ", " ++ dst ++ ", _rlen);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "    } else {",
                      "      htensor_sum_all_det<<<(unsigned int)_nb, 256, 0, stream>>>(" ++ srcPtr dep ++ ", " ++ wsMut ++ ", _rlen);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "      htensor_sum_all_det<<<1, 256, 0, stream>>>(" ++ wsConst ++ ", " ++ dst ++ ", _nb);",
                      "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "    }",
                      "  }"
                    ]
          | sdIsOne sz ->
              let inArgs = map (srcPtr . vrNode) xs
               in if rop == RedSum && outDt /= I64 && not (allowReassoc mf)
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
                                          ++ withDimCall (inArgs ++ [wsMut])
                                          ++ ");",
                                        "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                        "    "
                                          ++ stage2Fn
                                          ++ "<<<1, 256, 0, stream>>>("
                                          ++ wsConst
                                          ++ ", "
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
                                "      htensor_reduce_det_" ++ nidStr ++ "<<<(unsigned int)_nb, 256, 0, stream>>>(" ++ withDimCall (inArgs ++ [wsMut]) ++ ");",
                                "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "      " ++ stage2Fn ++ "<<<1, 256, 0, stream>>>(" ++ wsConst ++ ", " ++ dst ++ ", _nb);",
                                "      HTENSOR_CUDA_CHECK(cudaGetLastError());",
                                "    }",
                                "  }"
                              ]
          | otherwise ->
              let inArgs = map (srcPtr . vrNode) xs ++ [dst]
                  rlenHint = evalSymDimHint hints defaultDimHint rlen
                  useSeqThread = (rop == RedSum && outDt /= I64 && not (allowReassoc mf)) || rlenHint <= 32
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
                          "    HTENSOR_CUDA_CHECK(cudaMemsetAsync(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "), stream));",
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
        OpArgExtremum _ (ViewRef srcId _) rlen
          | sdIsZero sz || sdIsZero rlen -> []
          | otherwise ->
              let rlenHint = evalSymDimHint hints defaultDimHint rlen
                  blocksExpr = if rlenHint <= 64 then grid1DExpr sz else blockOutGrid1DExpr sz
               in guardPos
                    (sz * rlen)
                    [ "  htensor_argext_"
                        ++ nidStr
                        ++ "<<<"
                        ++ blocksExpr
                        ++ ", 256, 0, stream>>>("
                        ++ withDimCall [srcPtr srcId, dst]
                        ++ ");",
                      checkLaunch
                    ]
        OpContract cs ->
          emitContractCUDA mf dimCallArgs outDt outStTy compDt locOf srcPtr dst nidStr cs
        OpScatter bg ps
          | sdIsZero sz -> []
          | otherwise ->
              let covered = sum [symLayoutSize (spDstLayout p) | p <- ps]
                  bgLaunch
                    | sdGe covered sz = []
                    | isPosZeroLit bg || (outDt == I64 && isAnyZeroLit bg) =
                        guardPos
                          sz
                          [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                              ++ dst
                              ++ ", 0, "
                              ++ cCastSz sz
                              ++ " * sizeof("
                              ++ outStTy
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
                                      ++ ptrWithOffset (srcPtr srcId) (layOffset srcLay)
                                      ++ ", "
                                      ++ cCastSz pSz
                                      ++ " * sizeof("
                                      ++ outStTy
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
                                      ++ withDimCall [srcPtr srcId, dst]
                                      ++ ");",
                                    checkLaunch
                                  ]
               in bgLaunch ++ pieceLaunches
        OpGather gs
          | sdIsZero sz -> []
          | sdIsZero (gsAxisLen gs) ->
              guardPos
                sz
                [ "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                    ++ dst
                    ++ ", 0, "
                    ++ cCastSz sz
                    ++ " * sizeof("
                    ++ outStTy
                    ++ "), stream));"
                ]
          | otherwise ->
              let ViewRef dataId _ = gsData gs
                  ViewRef idxId _ = gsIndices gs
               in guardPos
                    sz
                    [ "  if (" ++ cSz (gsAxisLen gs) ++ " == 0ULL) {",
                      "    HTENSOR_CUDA_CHECK(cudaMemsetAsync(" ++ dst ++ ", 0, " ++ cCastSz sz ++ " * sizeof(" ++ outStTy ++ "), stream));",
                      "  } else {",
                      "    htensor_gather_"
                        ++ nidStr
                        ++ "<<<"
                        ++ grid1DExpr sz
                        ++ ", 256, 0, stream>>>("
                        ++ withDimCall [srcPtr dataId, srcPtr idxId, dst]
                        ++ ");",
                      "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                      "  }"
                    ]
        OpScatterAdd gs
          | sdIsZero sz -> []
          | otherwise ->
              let ViewRef srcId _ = gsData gs
                  ViewRef idxId _ = gsIndices gs
                  srcSz = gsInner gs * gsIdxLen gs * gsOuter gs
                  zeroDst =
                    "  HTENSOR_CUDA_CHECK(cudaMemsetAsync("
                      ++ dst
                      ++ ", 0, "
                      ++ cCastSz sz
                      ++ " * sizeof("
                      ++ outStTy
                      ++ "), stream));"
                  scatterCall =
                    if sdIsZero srcSz
                      then []
                      else
                        if sdIsPos srcSz
                          then
                            [ "  htensor_scatter_add_"
                                ++ nidStr
                                ++ "<<<"
                                ++ grid1DExpr srcSz
                                ++ ", 256, 0, stream>>>("
                                ++ withDimCall [srcPtr srcId, srcPtr idxId, dst]
                                ++ ");",
                              checkLaunch
                            ]
                          else
                            [ "  if (" ++ cSz srcSz ++ " > 0ULL) {",
                              "    htensor_scatter_add_"
                                ++ nidStr
                                ++ "<<<"
                                ++ grid1DExpr srcSz
                                ++ ", 256, 0, stream>>>("
                                ++ withDimCall [srcPtr srcId, srcPtr idxId, dst]
                                ++ ");",
                              "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
                              "  }"
                            ]
               in guardPos sz (zeroDst : scatterCall)

emitContractCUDA ::
  MathFlags ->
  [String] ->
  DType ->
  String ->
  DType ->
  (NodeId -> BufferLoc) ->
  (NodeId -> String) ->
  String ->
  String ->
  ContractSpec ->
  [String]
emitContractCUDA mf dimCallArgs outDt outStTy compDt locOf srcPtr dst nidStr cs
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
          aBase = ptrWithOffset (srcPtr (vrNode (ctA cs))) offA
          bBase = ptrWithOffset (srcPtr (vrNode (ctB cs))) offB
          totalElems = batch * m * n'
          selfNid = read nidStr :: NodeId
          prepC = case ctC cs of
            Nothing -> []
            Just (ViewRef cId cLay)
              | locOf cId == locOf selfNid && sdIsZero (layOffset cLay) -> []
              | otherwise ->
                  [ "  HTENSOR_CUDA_CHECK(cudaMemcpyAsync("
                      ++ dst
                      ++ ", "
                      ++ ptrWithOffset (srcPtr cId) (layOffset cLay)
                      ++ ", "
                      ++ cCastSz totalElems
                      ++ " * sizeof("
                      ++ outStTy
                      ++ "), cudaMemcpyDeviceToDevice, stream));"
                  ]
          alphaStr = cLiteral compDt (ctAlpha cs)
          betaStr = case ctC cs of
            Nothing -> cZeroLit compDt
            Just _ -> cLiteral compDt (ctBeta cs)
          hasBetaInt = case ctC cs of
            Nothing -> "0"
            Just _ -> "1"
          coreBody =
            prepC
              ++ case outDt of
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
                (F16; BF16) ->
                  let cTa = if ta then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      cTb = if tb then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      ldc = sdMax1 m
                      cudaDt = if outDt == F16 then "CUDA_R_16F" else "CUDA_R_16BF"
                      compMode =
                        if not (allowFMA mf)
                          then "CUBLAS_COMPUTE_32F_PEDANTIC"
                          else "CUBLAS_COMPUTE_32F"
                   in if sdIsOne batch
                        then
                          [ "  {",
                            "    const float alpha = " ++ alphaStr ++ ";",
                            "    const float beta = " ++ betaStr ++ ";",
                            "    HTENSOR_CUBLAS_CHECK(cublasGemmEx(handle, "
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
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt lda
                              ++ ", "
                              ++ bBase
                              ++ ", "
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt ldb
                              ++ ", &beta, "
                              ++ dst
                              ++ ", "
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt ldc
                              ++ ", "
                              ++ compMode
                              ++ ", CUBLAS_GEMM_DEFAULT));",
                            "  }"
                          ]
                        else
                          [ "  {",
                            "    const float alpha = " ++ alphaStr ++ ";",
                            "    const float beta = " ++ betaStr ++ ";",
                            "    HTENSOR_CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, "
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
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt lda
                              ++ ", "
                              ++ cLongLong strideA
                              ++ ", "
                              ++ bBase
                              ++ ", "
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt ldb
                              ++ ", "
                              ++ cLongLong strideB
                              ++ ", &beta, "
                              ++ dst
                              ++ ", "
                              ++ cudaDt
                              ++ ", "
                              ++ cBlasInt ldc
                              ++ ", "
                              ++ cLongLong (m * n')
                              ++ ", "
                              ++ cBlasInt batch
                              ++ ", "
                              ++ compMode
                              ++ ", CUBLAS_GEMM_DEFAULT));",
                            "  }"
                          ]
                _ ->
                  let cTa = if ta then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      cTb = if tb then "CUBLAS_OP_T" else "CUBLAS_OP_N"
                      ldc = sdMax1 m
                      compTy = cTypeName compDt
                   in if sdIsOne batch
                        then
                          let gemmFn = case outDt of
                                F32 -> "cublasSgemm"
                                _ -> "cublasDgemm"
                           in [ "  {",
                                "    const " ++ compTy ++ " alpha = " ++ alphaStr ++ ";",
                                "    const " ++ compTy ++ " beta = " ++ betaStr ++ ";",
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
                          let gemmFn = case outDt of
                                F32 -> "cublasSgemmStridedBatched"
                                _ -> "cublasDgemmStridedBatched"
                           in [ "  {",
                                "    const " ++ compTy ++ " alpha = " ++ alphaStr ++ ";",
                                "    const " ++ compTy ++ " beta = " ++ betaStr ++ ";",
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
            ++ outStTy
            ++ "), stream));"
        ]
      Just (ViewRef cId cLay) ->
        [ "  if (" ++ cSz (batch * m * n') ++ " > 0ULL) {",
          "    htensor_scale_c_"
            ++ nidStr
            ++ "<<<"
            ++ grid1DExpr (batch * m * n')
            ++ ", 256, 0, stream>>>("
            ++ withDimCall [ptrWithOffset (srcPtr cId) (layOffset cLay), dst]
            ++ ");",
          "    HTENSOR_CUDA_CHECK(cudaGetLastError());",
          "  }"
        ]
