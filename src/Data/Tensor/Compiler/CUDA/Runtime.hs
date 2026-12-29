{-# LANGUAGE CPP #-}
{-# LANGUAGE MultilineStrings #-}

module Data.Tensor.Compiler.CUDA.Runtime
  ( RawCUDAEntryFn,
    RawCUDAGraphCaptureFn,
    CUDARuntime (..),
    CUDAJitConfig (..),
    DeviceBuf (..),
    resolveCUDAConfig,
    loadCUDAJitConfig,
    loadCUDARuntime,
    compileAndLoadCUDA,
    compileAndLoadCUDAWithPtr,
    checkCUDA,
    cudaDeviceCount,
    cudaAvailable,
    allocDeviceBuf,
    sliceDeviceBuf,
    cloneDeviceBuf,
    withDeviceBuf,
    withDeviceBufList,
    freeDeviceBuf,
    assertDeviceBufAlive,
  )
where

import Control.Concurrent (myThreadId)
import Control.Concurrent.MVar
import Control.Exception (SomeException, catch, onException)
import Control.Monad (unless, when)
import Data.Char (isDigit, isSpace)
import Data.IORef (IORef, atomicModifyIORef', newIORef, readIORef)
import Data.List (dropWhileEnd, isInfixOf)
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Maybe (fromMaybe)
import Data.Tensor.Compiler.CUDA.Codegen (cudaExportMacro)
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.IR
import Data.Word (Word64)
import Foreign.C.String (CString, peekCString)
import Foreign.C.Types (CInt (..), CSize (..))
import Foreign.ForeignPtr
  ( FinalizerPtr,
    ForeignPtr,
    finalizeForeignPtr,
    newForeignPtr,
    newForeignPtr_,
    withForeignPtr,
  )
import Foreign.Marshal.Alloc (alloca)
import Foreign.Ptr (FunPtr, Ptr, nullPtr, plusPtr)
import Foreign.Storable (peek)
import System.Directory
  ( createDirectoryIfMissing,
    doesFileExist,
    renameFile,
  )
import System.Environment (lookupEnv)
import System.Exit (ExitCode (..))
import System.FilePath ((</>))
import System.IO (IOMode (..), hGetContents, openFile, withFile)
import System.IO.Unsafe (unsafePerformIO)
import System.Process (CreateProcess (..), StdStream (..), createProcess, proc, readCreateProcessWithExitCode, waitForProcess)
#ifdef mingw32_HOST_OS
import Data.Char (toUpper)
import Data.List (isPrefixOf)
import System.Process (shell)
#endif

type RawCUDADeviceCountFn = Ptr CInt -> IO CInt

type RawCUDAMallocFn = CSize -> Ptr (Ptr ()) -> IO CInt

type RawCUDAMemcpyFn = Ptr () -> Ptr () -> CSize -> IO CInt

type RawCUDAMemcpyAsyncFn = Ptr () -> Ptr () -> CSize -> Ptr () -> IO CInt

type RawCUDACtxCreateFn = Ptr (Ptr ()) -> IO CInt

type RawCUDACtxPtrFn = Ptr () -> IO (Ptr ())

type RawCUDACtxSyncFn = Ptr () -> IO CInt

type RawCUDAGraphCaptureFn =
  Ptr () ->
  FunPtr RawCUDAEntryFn ->
  Ptr CSize ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  IO CInt

type RawCUDAGraphLaunchFn = Ptr () -> Ptr () -> IO CInt

type RawCUDAErrStrFn = CInt -> IO CString

type RawCUDAEntryFn =
  Ptr () ->
  Ptr () ->
  Ptr CSize ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr (Ptr ()) ->
  Ptr () ->
  IO CInt

foreign import ccall safe "dynamic"
  mkCUDADeviceCountFn :: FunPtr RawCUDADeviceCountFn -> RawCUDADeviceCountFn

foreign import ccall safe "dynamic"
  mkCUDAMallocFn :: FunPtr RawCUDAMallocFn -> RawCUDAMallocFn

foreign import ccall safe "dynamic"
  mkCUDAMemcpyFn :: FunPtr RawCUDAMemcpyFn -> RawCUDAMemcpyFn

foreign import ccall safe "dynamic"
  mkCUDAMemcpyAsyncFn :: FunPtr RawCUDAMemcpyAsyncFn -> RawCUDAMemcpyAsyncFn

foreign import ccall safe "dynamic"
  mkCUDACtxCreateFn :: FunPtr RawCUDACtxCreateFn -> RawCUDACtxCreateFn

foreign import ccall unsafe "dynamic"
  mkCUDACtxPtrFn :: FunPtr RawCUDACtxPtrFn -> RawCUDACtxPtrFn

foreign import ccall safe "dynamic"
  mkCUDACtxSyncFn :: FunPtr RawCUDACtxSyncFn -> RawCUDACtxSyncFn

foreign import ccall safe "dynamic"
  mkCUDAGraphCaptureFn :: FunPtr RawCUDAGraphCaptureFn -> RawCUDAGraphCaptureFn

foreign import ccall safe "dynamic"
  mkCUDAGraphLaunchFn :: FunPtr RawCUDAGraphLaunchFn -> RawCUDAGraphLaunchFn

foreign import ccall unsafe "dynamic"
  mkCUDAErrStrFn :: FunPtr RawCUDAErrStrFn -> RawCUDAErrStrFn

foreign import ccall safe "dynamic"
  mkCUDAEntryFn :: FunPtr RawCUDAEntryFn -> RawCUDAEntryFn

data CUDARuntime = CUDARuntime
  { _rtDL :: !DynLib,
    rtDeviceCount :: !RawCUDADeviceCountFn,
    rtMalloc :: !RawCUDAMallocFn,
    rtFreeFinalizer :: !(FinalizerPtr ()),
    rtMemcpyH2D :: !RawCUDAMemcpyFn,
    rtMemcpyD2H :: !RawCUDAMemcpyFn,
    rtMemcpyD2D :: !RawCUDAMemcpyFn,
    rtMemcpyH2DAsync :: !RawCUDAMemcpyAsyncFn,
    rtMemcpyD2HAsync :: !RawCUDAMemcpyAsyncFn,
    rtCtxCreate :: !RawCUDACtxCreateFn,
    rtCtxDestroyFinalizer :: !(FinalizerPtr ()),
    rtCtxHandle :: !RawCUDACtxPtrFn,
    rtCtxStream :: !RawCUDACtxPtrFn,
    rtCtxReduceWs :: !RawCUDACtxPtrFn,
    rtCtxSync :: !RawCUDACtxSyncFn,
    rtGraphCapture :: !RawCUDAGraphCaptureFn,
    rtGraphLaunch :: !RawCUDAGraphLaunchFn,
    rtGraphDestroyFinalizer :: !(FinalizerPtr ()),
    rtErrorString :: !RawCUDAErrStrFn
  }

data CachedCUDALib = CachedCUDALib
  { _cclDL :: !DynLib,
    cclEntryPtr :: !(FunPtr RawCUDAEntryFn),
    cclEntry :: !RawCUDAEntryFn
  }

data CUDAJitConfig = CUDAJitConfig
  { cjcNvcc :: !String,
    cjcCompile :: !CompileConfig,
    cjcNvccFlags :: ![String],
    cjcLDFlags :: ![String],
    cjcCacheDir :: !FilePath,
    cjcArchFingerprint :: !String
  }

{-# NOINLINE cudaRuntimeCache #-}
cudaRuntimeCache :: MVar (Map (Word64, Word64) CUDARuntime)
cudaRuntimeCache = unsafePerformIO (newMVar Map.empty)

{-# NOINLINE cudaKernelCache #-}
cudaKernelCache :: MVar (Map (Word64, Word64) CachedCUDALib)
cudaKernelCache = unsafePerformIO (newMVar Map.empty)

{-# NOINLINE cudaProbeCache #-}
cudaProbeCache :: MVar (Map String (String, [String]))
cudaProbeCache = unsafePerformIO (newMVar Map.empty)

{-# NOINLINE msvcEnvCache #-}
msvcEnvCache :: MVar (Maybe (Maybe [(String, String)]))
msvcEnvCache = unsafePerformIO (newMVar Nothing)

-- | On Windows, if @cl.exe@ is not already on @PATH@, automatically probe Visual Studio
-- via @vswhere.exe@ + @vcvars64.bat@ once and return the MSVC environment for @nvcc@.
getNvccProcessEnv :: IO (Maybe [(String, String)])
#ifdef mingw32_HOST_OS
getNvccProcessEnv =
  modifyMVar msvcEnvCache $ \mCached ->
    case mCached of
      Just res -> return (mCached, res)
      Nothing -> do
        clWhere <- probeCommand "where.exe" ["cl.exe"]
        if not (null (trimStr clWhere))
          then return (Just Nothing, Nothing)
          else do
            res <- probeMsvcEnv
            return (Just res, res)
  where
    probeMsvcEnv =
      ( do
          pf86 <- fromMaybe "C:\\Program Files (x86)" <$> lookupEnv "ProgramFiles(x86)"
          let vswhere = pf86 </> "Microsoft Visual Studio" </> "Installer" </> "vswhere.exe"
          hasVswhere <- doesFileExist vswhere
          if not hasVswhere
            then return Nothing
            else do
              vsPathRaw <-
                probeCommand
                  vswhere
                  [ "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath"
                  ]
              let vsPath = trimStr vsPathRaw
                  vcvars = vsPath </> "VC" </> "Auxiliary" </> "Build" </> "vcvars64.bat"
              hasVcVars <- doesFileExist vcvars
              if null vsPath || not hasVcVars
                then return Nothing
                else do
                  let cmdStr = "call \"" ++ vcvars ++ "\" >nul && set"
                  (ec, out, _) <- readCreateProcessWithExitCode (shell cmdStr) ""
                  case ec of
                    ExitSuccess ->
                      let parsed = ("VSCMD_SKIP_SENDTELEMETRY", "1") : parseEnvLines (lines out)
                       in if any (\(k, _) -> map toUpper k == "INCLUDE") parsed
                            then return (Just parsed)
                            else return Nothing
                    ExitFailure _ -> return Nothing
      )
        `catch` (\(_ :: SomeException) -> return Nothing)

    parseEnvLines [] = []
    parseEnvLines (l : ls) =
      let cleaned = filter (/= '\r') l
       in case break (== '=') cleaned of
            (k, '=' : v) | not (null k) && not ("=" `isPrefixOf` k) -> (k, v) : parseEnvLines ls
            _ -> parseEnvLines ls
#else
getNvccProcessEnv = return Nothing
#endif

{-# NOINLINE nextDeviceBufId #-}
nextDeviceBufId :: IORef Word64
nextDeviceBufId = unsafePerformIO (newIORef 1)

cudaRuntimeSource :: String
cudaRuntimeSource =
  unlines
    ( [ "/* HTensor CUDA runtime helper library */",
        "#include <cuda_runtime.h>",
        "#include <cublas_v2.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        ""
      ]
        ++ cudaExportMacro
        ++ [ "",
             """
             typedef struct {
               cudaStream_t stream;
               cublasHandle_t handle;
               void* reduce_ws;
             } HTensorCudaCtx;

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_device_count(int* out_count) {
               if (!out_count) return (int)cudaErrorInvalidValue;
               cudaError_t err = cudaGetDeviceCount(out_count);
               if (err == cudaErrorNoDevice) {
                 *out_count = 0;
                 return 0;
               }
               return (int)err;
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_malloc(size_t bytes, void** out_ptr) {
               if (!out_ptr) return (int)cudaErrorInvalidValue;
               if (bytes == 0ULL) {
                 *out_ptr = NULL;
                 return 0;
               }
               return (int)cudaMalloc(out_ptr, bytes);
             }

             extern "C" HTENSOR_CUDA_EXPORT void htensor_cuda_free_finalizer(void* ptr) {
               if (ptr) {
                 (void)cudaFree(ptr);
               }
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
               if (bytes == 0ULL) return 0;
               return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
               if (bytes == 0ULL) return 0;
               return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
               if (bytes == 0ULL) return 0;
               return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
               if (bytes == 0ULL) return 0;
               return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream);
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
               if (bytes == 0ULL) return 0;
               return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream);
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_ctx_create(void** out_ctx) {
               if (!out_ctx) return (int)cudaErrorInvalidValue;
               HTensorCudaCtx* ctx = (HTensorCudaCtx*)calloc(1, sizeof(HTensorCudaCtx));
               if (!ctx) return (int)cudaErrorMemoryAllocation;
               cudaError_t err = cudaStreamCreate(&ctx->stream);
               if (err != cudaSuccess) {
                 free(ctx);
                 return (int)err;
               }
               cublasStatus_t st = cublasCreate(&ctx->handle);
               if (st != CUBLAS_STATUS_SUCCESS) {
                 (void)cudaStreamDestroy(ctx->stream);
                 free(ctx);
                 return 10000 + (int)st;
               }
               st = cublasSetStream(ctx->handle, ctx->stream);
               if (st != CUBLAS_STATUS_SUCCESS) {
                 (void)cublasDestroy(ctx->handle);
                 (void)cudaStreamDestroy(ctx->stream);
                 free(ctx);
                 return 10000 + (int)st;
               }
               err = cudaMalloc(&ctx->reduce_ws, 256ULL * sizeof(double));
               if (err != cudaSuccess) {
                 (void)cublasDestroy(ctx->handle);
                 (void)cudaStreamDestroy(ctx->stream);
                 free(ctx);
                 return (int)err;
               }
               *out_ctx = (void*)ctx;
               return 0;
             }

             extern "C" HTENSOR_CUDA_EXPORT void htensor_cuda_ctx_destroy_finalizer(void* raw_ctx) {
               if (!raw_ctx) return;
               HTensorCudaCtx* ctx = (HTensorCudaCtx*)raw_ctx;
               if (ctx->reduce_ws) (void)cudaFree(ctx->reduce_ws);
               if (ctx->handle) (void)cublasDestroy(ctx->handle);
               if (ctx->stream) (void)cudaStreamDestroy(ctx->stream);
               free(ctx);
             }

             extern "C" HTENSOR_CUDA_EXPORT void* htensor_cuda_ctx_handle(void* raw_ctx) {
               return raw_ctx ? (void*)(((HTensorCudaCtx*)raw_ctx)->handle) : NULL;
             }

             extern "C" HTENSOR_CUDA_EXPORT void* htensor_cuda_ctx_stream(void* raw_ctx) {
               return raw_ctx ? (void*)(((HTensorCudaCtx*)raw_ctx)->stream) : NULL;
             }

             extern "C" HTENSOR_CUDA_EXPORT void* htensor_cuda_ctx_reduce_ws(void* raw_ctx) {
               return raw_ctx ? ((HTensorCudaCtx*)raw_ctx)->reduce_ws : NULL;
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_ctx_sync(void* raw_ctx) {
               if (!raw_ctx) return (int)cudaErrorInvalidValue;
               return (int)cudaStreamSynchronize(((HTensorCudaCtx*)raw_ctx)->stream);
             }

             typedef int (*HTensorCudaEntryFn)(
                 void*,
                 void*,
                 const size_t*,
                 const void* const*,
                 const void* const*,
                 void* const*,
                 void* const*,
                 void*);

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_graph_capture(
                 void* raw_ctx,
                 HTensorCudaEntryFn entry_fn,
                 const size_t* raw_dims,
                 const void* const* raw_inputs,
                 const void* const* raw_consts,
                 void* const* raw_scratch,
                 void* const* raw_outputs,
                 void** out_exec) {
               if (!raw_ctx || !entry_fn || !out_exec) return (int)cudaErrorInvalidValue;
               HTensorCudaCtx* ctx = (HTensorCudaCtx*)raw_ctx;
               (void)cudaStreamSynchronize(ctx->stream);
               cudaError_t err = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeRelaxed);
               if (err != cudaSuccess) return (int)err;
               int rc = entry_fn(
                   (void*)ctx->handle,
                   (void*)ctx->stream,
                   raw_dims,
                   raw_inputs,
                   raw_consts,
                   raw_scratch,
                   raw_outputs,
                   ctx->reduce_ws);
               cudaGraph_t graph = NULL;
               cudaError_t end_err = cudaStreamEndCapture(ctx->stream, &graph);
               if (rc != 0) {
                 if (graph) (void)cudaGraphDestroy(graph);
                 return rc;
               }
               if (end_err != cudaSuccess) return (int)end_err;
               cudaGraphExec_t exec = NULL;
               err = cudaGraphInstantiateWithFlags(&exec, graph, 0ULL);
               (void)cudaGraphDestroy(graph);
               if (err != cudaSuccess) return (int)err;
               *out_exec = (void*)exec;
               return 0;
             }

             extern "C" HTENSOR_CUDA_EXPORT int htensor_cuda_graph_launch(void* raw_ctx, void* raw_exec) {
               if (!raw_ctx || !raw_exec) return (int)cudaErrorInvalidValue;
               return (int)cudaGraphLaunch((cudaGraphExec_t)raw_exec, ((HTensorCudaCtx*)raw_ctx)->stream);
             }

             extern "C" HTENSOR_CUDA_EXPORT void htensor_cuda_graph_destroy_finalizer(void* raw_exec) {
               if (raw_exec) {
                 (void)cudaGraphExecDestroy((cudaGraphExec_t)raw_exec);
               }
             }

             extern "C" HTENSOR_CUDA_EXPORT const char* htensor_cuda_error_string(int code) {
               if (code == 0) return "success";
               if (code >= 10000) {
                 switch ((cublasStatus_t)(code - 10000)) {
                   case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
                   case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
                   case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
                   case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
                   case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
                   case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
                   case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
                   case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
                   default: return "CUBLAS_STATUS_UNKNOWN";
                 }
               }
               return cudaGetErrorString((cudaError_t)code);
             }
             """
           ]
    )

mathFlagsToNvccFlags :: MathFlags -> [String]
mathFlagsToNvccFlags mf
  | isFullFastMath mf = ["--use_fast_math"]
  | otherwise =
      [ if allowFMA mf then "--fmad=true" else "--fmad=false",
        if allowApproxMath mf then "--prec-div=false" else "--prec-div=true",
        if allowApproxMath mf then "--prec-sqrt=false" else "--prec-sqrt=true"
      ]

platformNvccSharedFlags :: [String]
#ifdef mingw32_HOST_OS
platformNvccSharedFlags = ["-O3", "-cudart", "shared", "--shared"]
#else
platformNvccSharedFlags = ["-O3", "-cudart", "shared", "--shared", "-Xcompiler", "-fPIC"]
#endif

defaultCUDALDFlags :: [String]
#ifdef mingw32_HOST_OS
defaultCUDALDFlags = ["-lcublas"]
#else
defaultCUDALDFlags = ["-lcudart", "-lcublas"]
#endif

trimStr :: String -> String
trimStr = dropWhile isSpace . dropWhileEnd isSpace

parseComputeCapArch :: String -> Maybe String
parseComputeCapArch raw =
  case lines raw of
    [] -> Nothing
    (firstLine : _) ->
      let cleaned = trimStr firstLine
          (maj, rest) = span isDigit cleaned
       in case rest of
            ('.' : minPart)
              | not (null maj) && not (null minPart) && all isDigit minPart ->
                  Just ("sm_" ++ maj ++ minPart)
            _ -> Nothing

probeCUDAEnv :: String -> IO (String, [String])
probeCUDAEnv nvcc =
  modifyMVar cudaProbeCache $ \cache ->
    case Map.lookup nvcc cache of
      Just res -> return (cache, res)
      Nothing -> do
        ver <- probeCommand nvcc ["--version"]
        helpOut <- probeCommand nvcc ["--help"]
        gpuInfo <- probeCommand "nvidia-smi" ["--query-gpu=name,compute_cap", "--format=csv,noheader"]
        capOut <- probeCommand "nvidia-smi" ["--query-gpu=compute_cap", "--format=csv,noheader"]
        let archFlag
              | "native" `isInfixOf` helpOut = ["-arch=native"]
              | Just sm <- parseComputeCapArch capOut = ["-arch=" ++ sm]
              | otherwise = []
            fp = unlines [take 256 ver, take 256 gpuInfo]
            res = (fp, archFlag)
        return (Map.insert nvcc res cache, res)

resolveCUDAConfig :: Maybe CompileConfig -> IO CompileConfig
resolveCUDAConfig (Just cfg) = return cfg
resolveCUDAConfig Nothing = do
  mNvccFlags <- lookupEnv "HTENSOR_NVCC_FLAGS"
  envConfigWithExtraFlags (maybe [] words mNvccFlags)

loadCUDAJitConfig :: CompileConfig -> IO CUDAJitConfig
loadCUDAJitConfig compileCfg = do
  mNvcc <- lookupEnv "HTENSOR_NVCC"
  let nvcc = fromMaybe "nvcc" (nonEmptyEnv mNvcc)
  (fp, detectedArch) <- probeCUDAEnv nvcc
  mArch <- lookupEnv "HTENSOR_CUDA_ARCH"
  let archFlags = case nonEmptyEnv mArch of
        Just a -> ["-arch=" ++ a]
        Nothing -> detectedArch
  mNvccFlags <- lookupEnv "HTENSOR_NVCC_FLAGS"
  let nvccFlags = case nonEmptyEnv mNvccFlags of
        Just s -> words s
        Nothing -> platformNvccSharedFlags ++ archFlags ++ mathFlagsToNvccFlags (mathFlags compileCfg)
  mLDFlags <- lookupEnv "HTENSOR_CUDA_LDFLAGS"
  let ldflags = case nonEmptyEnv mLDFlags of
        Just s -> words s
        Nothing -> defaultCUDALDFlags
  cacheDir <- defaultCacheDir
  return
    CUDAJitConfig
      { cjcNvcc = nvcc,
        cjcCompile = compileCfg,
        cjcNvccFlags = nvccFlags,
        cjcLDFlags = ldflags,
        cjcCacheDir = cacheDir,
        cjcArchFingerprint = fp
      }

compileCUDAShared :: CUDAJitConfig -> String -> String -> IO (FilePath, (Word64, Word64))
compileCUDAShared cfg prefix src = do
  let cacheKey =
        unlines
          ( [cjcNvcc cfg, show (cjcCompile cfg), cjcArchFingerprint cfg]
              ++ cjcNvccFlags cfg
              ++ ["--"]
              ++ cjcLDFlags cfg
          )
          ++ "\n"
          ++ src
      h@(h1, h2) = hash128 cacheKey
      cacheDir = cjcCacheDir cfg
      tag = padHex16 h1 ++ padHex16 h2
      libPath = cacheDir </> (prefix ++ "_" ++ tag ++ sharedLibExt)
  createDirectoryIfMissing True cacheDir
  exists <- doesFileExist libPath
  unless exists $ do
    pid <- currentProcessIdStr
    tid <- myThreadId
    let uniq = pid ++ "_" ++ sanitizeTag (show tid)
        tmpBase = cacheDir </> (prefix ++ "_" ++ tag ++ "_" ++ uniq)
        tmpCu = tmpBase ++ ".cu"
        tmpLib = tmpBase ++ sharedLibExt
        tmpLog = tmpBase ++ ".log"
        args = cjcNvccFlags cfg ++ [tmpCu, "-o", tmpLib] ++ cjcLDFlags cfg
    writeFile tmpCu src
    let removeQuiet p = removeIfExists p `catch` (\(_ :: SomeException) -> return ())
        cleanupSidecars =
          removeQuiet (tmpBase ++ ".lib")
            >> removeQuiet (tmpBase ++ ".exp")
            >> removeQuiet tmpLog
        cleanup = removeQuiet tmpCu >> removeQuiet tmpLib >> cleanupSidecars
    (ec, out) <-
      do
        nvccEnv <- getNvccProcessEnv
        ec0 <- withFile tmpLog WriteMode $ \hLog -> do
          let cp =
                (proc (cjcNvcc cfg) args)
                  { env = nvccEnv,
                    std_in = NoStream,
                    std_out = UseHandle hLog,
                    std_err = UseHandle hLog,
                    close_fds = True
                  }
          (_, _, _, ph) <- createProcess cp
          waitForProcess ph
        logTxt <-
          if ec0 == ExitSuccess
            then return ""
            else
              ( do
                  hIn <- openFile tmpLog ReadMode
                  txt <- hGetContents hIn
                  length txt `seq` return txt
              )
                `catch` (\(_ :: SomeException) -> return "")
        return (ec0, logTxt)
        `onException` cleanup
    case ec of
      ExitSuccess -> do
        renameFile tmpLib libPath
          `catch` ( \(e :: SomeException) -> do
                      alreadyThere <- doesFileExist libPath
                      if alreadyThere
                        then removeQuiet tmpLib
                        else cleanup >> error ("CUDA JIT cache install failed: " ++ show e)
                  )
        removeQuiet tmpCu
        cleanupSidecars
      ExitFailure code -> do
        cleanup
        error $
          "CUDA JIT compilation failed ("
            ++ cjcNvcc cfg
            ++ " exit "
            ++ show code
            ++ "):\n"
            ++ out
            ++ "\n--- Generated CUDA ---\n"
            ++ src
  return (libPath, h)

loadCUDARuntime :: IO CUDARuntime
loadCUDARuntime = do
  rtCfg <- loadCUDAJitConfig defaultConfig
  let rtKey =
        hash128 $
          unlines
            ( [cjcNvcc rtCfg, cjcArchFingerprint rtCfg]
                ++ cjcNvccFlags rtCfg
                ++ ["--"]
                ++ cjcLDFlags rtCfg
            )
            ++ "\n"
            ++ cudaRuntimeSource
  cached <- Map.lookup rtKey <$> readMVar cudaRuntimeCache
  case cached of
    Just rt -> return rt
    Nothing -> do
      (libPath, _) <- compileCUDAShared rtCfg "htensor_cuda_rt" cudaRuntimeSource
      modifyMVar cudaRuntimeCache $ \cache ->
        case Map.lookup rtKey cache of
          Just rt -> return (cache, rt)
          Nothing -> do
            dl <- dynOpen libPath
            fDevCnt <- mkCUDADeviceCountFn <$> dynSym dl "htensor_cuda_device_count"
            fMalloc <- mkCUDAMallocFn <$> dynSym dl "htensor_cuda_malloc"
            fFreeFin <- dynSym dl "htensor_cuda_free_finalizer"
            fH2D <- mkCUDAMemcpyFn <$> dynSym dl "htensor_cuda_memcpy_h2d"
            fD2H <- mkCUDAMemcpyFn <$> dynSym dl "htensor_cuda_memcpy_d2h"
            fD2D <- mkCUDAMemcpyFn <$> dynSym dl "htensor_cuda_memcpy_d2d"
            fH2DA <- mkCUDAMemcpyAsyncFn <$> dynSym dl "htensor_cuda_memcpy_h2d_async"
            fD2HA <- mkCUDAMemcpyAsyncFn <$> dynSym dl "htensor_cuda_memcpy_d2h_async"
            fCtxCreate <- mkCUDACtxCreateFn <$> dynSym dl "htensor_cuda_ctx_create"
            fCtxDestroyFin <- dynSym dl "htensor_cuda_ctx_destroy_finalizer"
            fCtxHandle <- mkCUDACtxPtrFn <$> dynSym dl "htensor_cuda_ctx_handle"
            fCtxStream <- mkCUDACtxPtrFn <$> dynSym dl "htensor_cuda_ctx_stream"
            fCtxReduceWs <- mkCUDACtxPtrFn <$> dynSym dl "htensor_cuda_ctx_reduce_ws"
            fCtxSync <- mkCUDACtxSyncFn <$> dynSym dl "htensor_cuda_ctx_sync"
            fGraphCap <- mkCUDAGraphCaptureFn <$> dynSym dl "htensor_cuda_graph_capture"
            fGraphLaunch <- mkCUDAGraphLaunchFn <$> dynSym dl "htensor_cuda_graph_launch"
            fGraphDestroyFin <- dynSym dl "htensor_cuda_graph_destroy_finalizer"
            fErrStr <- mkCUDAErrStrFn <$> dynSym dl "htensor_cuda_error_string"
            let rt =
                  CUDARuntime
                    { _rtDL = dl,
                      rtDeviceCount = fDevCnt,
                      rtMalloc = fMalloc,
                      rtFreeFinalizer = fFreeFin,
                      rtMemcpyH2D = fH2D,
                      rtMemcpyD2H = fD2H,
                      rtMemcpyD2D = fD2D,
                      rtMemcpyH2DAsync = fH2DA,
                      rtMemcpyD2HAsync = fD2HA,
                      rtCtxCreate = fCtxCreate,
                      rtCtxDestroyFinalizer = fCtxDestroyFin,
                      rtCtxHandle = fCtxHandle,
                      rtCtxStream = fCtxStream,
                      rtCtxReduceWs = fCtxReduceWs,
                      rtCtxSync = fCtxSync,
                      rtGraphCapture = fGraphCap,
                      rtGraphLaunch = fGraphLaunch,
                      rtGraphDestroyFinalizer = fGraphDestroyFin,
                      rtErrorString = fErrStr
                    }
            return (Map.insert rtKey rt cache, rt)

compileAndLoadCUDA :: CUDAJitConfig -> String -> IO RawCUDAEntryFn
compileAndLoadCUDA cfg src = snd <$> compileAndLoadCUDAWithPtr cfg src

compileAndLoadCUDAWithPtr :: CUDAJitConfig -> String -> IO (FunPtr RawCUDAEntryFn, RawCUDAEntryFn)
compileAndLoadCUDAWithPtr cfg src = do
  let cacheKey =
        unlines
          ( [cjcNvcc cfg, show (cjcCompile cfg), cjcArchFingerprint cfg]
              ++ cjcNvccFlags cfg
              ++ ["--"]
              ++ cjcLDFlags cfg
          )
          ++ "\n"
          ++ src
      h = hash128 cacheKey
  cached <- Map.lookup h <$> readMVar cudaKernelCache
  case cached of
    Just lib -> return (cclEntryPtr lib, cclEntry lib)
    Nothing -> do
      (libPath, _) <- compileCUDAShared cfg "htensor_cuda" src
      modifyMVar cudaKernelCache $ \cache ->
        case Map.lookup h cache of
          Just lib -> return (cache, (cclEntryPtr lib, cclEntry lib))
          Nothing -> do
            dl <- dynOpen libPath
            fp <- dynSym dl "htensor_cuda_entry"
            let fn = mkCUDAEntryFn fp
                lib = CachedCUDALib dl fp fn
            return (Map.insert h lib cache, (fp, fn))

checkCUDA :: CUDARuntime -> String -> CInt -> IO ()
checkCUDA _ _ 0 = return ()
checkCUDA rt ctx code = do
  cstr <- rtErrorString rt code
  msg <- if cstr == nullPtr then return "unknown CUDA error" else peekCString cstr
  error $
    "Data.Tensor.Compiler.CUDA."
      ++ ctx
      ++ " failed (code "
      ++ show code
      ++ "): "
      ++ msg

-- | Query the number of visible CUDA devices. Returns @0@ if CUDA or @nvcc@ is unavailable.
cudaDeviceCount :: IO Int
cudaDeviceCount =
  ( do
      mNvcc <- lookupEnv "HTENSOR_NVCC"
      let nvcc = fromMaybe "nvcc" (nonEmptyEnv mNvcc)
      ver <- probeCommand nvcc ["--version"]
      if null ver
        then return 0
        else do
          rt <- loadCUDARuntime
          alloca $ \pCount -> do
            rc <- rtDeviceCount rt pCount
            if rc /= 0
              then return 0
              else fromIntegral <$> peek pCount
  )
    `catch` (\(_ :: SomeException) -> return 0)

-- | Check whether CUDA JIT compilation and at least one CUDA device are available at runtime.
cudaAvailable :: IO Bool
cudaAvailable = (> 0) <$> cudaDeviceCount

data DeviceBuf = DeviceBuf
  { dbId :: !Word64,
    dbForeignPtr :: !(ForeignPtr ()),
    dbByteOffset :: !Int,
    dbElemCount :: !Int,
    dbBytes :: !Int,
    dbFreed :: !(IORef Bool),
    dbIsSlice :: !Bool
  }

allocDeviceBuf :: CUDARuntime -> Int -> Int -> IO DeviceBuf
allocDeviceBuf rt elemCount elemBytes = do
  let totalBytes = elemCount * elemBytes
  bufId <- atomicModifyIORef' nextDeviceBufId (\i -> (i + 1, i))
  freedRef <- newIORef False
  if totalBytes <= 0
    then do
      fp <- newForeignPtr_ nullPtr
      return (DeviceBuf bufId fp 0 elemCount 0 freedRef False)
    else alloca $ \pDev -> do
      rc <- rtMalloc rt (fromIntegral totalBytes) pDev
      checkCUDA rt "allocDeviceBuf" rc
      devPtr <- peek pDev
      fp <- newForeignPtr (rtFreeFinalizer rt) devPtr
      return (DeviceBuf bufId fp 0 elemCount totalBytes freedRef False)

-- | O(1) zero-copy sub-range view sharing the parent 'DeviceBuf' lifetime and 'dbFreed' flag.
sliceDeviceBuf :: String -> DeviceBuf -> Int -> Int -> Int -> IO DeviceBuf
sliceDeviceBuf caller parent elemOff sliceElems elemBytes = do
  assertDeviceBufAlive caller parent
  let byteOff = elemOff * elemBytes
      sliceBytes = sliceElems * elemBytes
  unless (elemOff >= 0 && sliceElems >= 0 && elemOff + sliceElems <= dbElemCount parent && byteOff + sliceBytes <= dbBytes parent) $
    error $
      caller
        ++ ": device slice [offset="
        ++ show elemOff
        ++ ", len="
        ++ show sliceElems
        ++ "] exceeds parent buffer of "
        ++ show (dbElemCount parent)
        ++ " elements"
  return
    DeviceBuf
      { dbId = dbId parent,
        dbForeignPtr = dbForeignPtr parent,
        dbByteOffset = dbByteOffset parent + byteOff,
        dbElemCount = sliceElems,
        dbBytes = sliceBytes,
        dbFreed = dbFreed parent,
        dbIsSlice = True
      }

assertDeviceBufAlive :: String -> DeviceBuf -> IO ()
assertDeviceBufAlive caller buf = do
  freed <- readIORef (dbFreed buf)
  when freed $
    error (caller ++ ": attempted to use a device tensor after explicit free")

withDeviceBuf :: String -> DeviceBuf -> (Ptr () -> IO a) -> IO a
withDeviceBuf caller buf cont = do
  assertDeviceBufAlive caller buf
  withForeignPtr (dbForeignPtr buf) $ \basePtr ->
    let p = if basePtr == nullPtr then nullPtr else basePtr `plusPtr` dbByteOffset buf
     in cont p

withDeviceBufList :: String -> [DeviceBuf] -> ([Ptr ()] -> IO a) -> IO a
withDeviceBufList _ [] cont = cont []
withDeviceBufList caller (b : bs) cont =
  withDeviceBuf caller b $ \p ->
    withDeviceBufList caller bs (\ps -> cont (p : ps))

cloneDeviceBuf :: String -> CUDARuntime -> DeviceBuf -> IO DeviceBuf
cloneDeviceBuf caller rt srcBuf = do
  assertDeviceBufAlive caller srcBuf
  let n = dbElemCount srcBuf
      nBytes = dbBytes srcBuf
      elemBytes = if n > 0 then nBytes `div` n else 0
  dstBuf <- allocDeviceBuf rt n elemBytes
  when (nBytes > 0) $
    withDeviceBuf caller srcBuf $ \srcPtr ->
      withDeviceBuf caller dstBuf $ \dstPtr -> do
        rc <- rtMemcpyD2D rt dstPtr srcPtr (fromIntegral nBytes)
        checkCUDA rt (caller ++ ".D2D") rc
  return dstBuf

freeDeviceBuf :: DeviceBuf -> IO ()
freeDeviceBuf buf
  | dbIsSlice buf = return ()
  | otherwise = do
      already <- atomicModifyIORef' (dbFreed buf) (\f -> (True, f))
      unless already $
        finalizeForeignPtr (dbForeignPtr buf)
