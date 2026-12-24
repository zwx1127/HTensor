{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Compiler.CUDA
  ( -- * CUDA Backend Tag & Queries
    CUDA,
    cudaAvailable,
    cudaDeviceCount,

    -- * CUDA Code Generation
    emitCUDA,
    emitCUDAWith,
    emitCUDAGraph,
    emitCUDAGraphWith,

    -- * GPU-Resident Tensors (Symmetric with Tensor S / MTensor)
    D,
    Tensor (..),
    MDTensor,
    MDMatrix,
    MDVector,
    SomeDeviceTensor (..),
    newDeviceTensor,
    freezeDevice,
    unsafeFreezeDevice,
    toDevice,
    fromDevice,
    copyToDevice,
    copyFromDevice,
    freeDevice,
    freeMDevice,

    -- * Zero-Copy GPU-Resident Execution
    DeviceRunnable (..),
    DeviceRunFn,
    DeviceRunIntoFn,
    runDevice,
    runDeviceInto,
    runDeviceIntoAsync,
    runDeviceN,
    runDeviceNInto,
    runDeviceNIntoAsync,
    syncPlan,
  )
where

import Control.Concurrent.MVar
import Control.Monad (forM, forM_, unless, when)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Backend
import Data.Tensor.Compiler.CUDA.Codegen (emitCUDAGraphWith)
import Data.Tensor.Compiler.CUDA.Runtime
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic (E)
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Foreign.ForeignPtr (ForeignPtr, newForeignPtr, withForeignPtr)
import Foreign.Marshal.Alloc (alloca)
import Foreign.Ptr (Ptr, castPtr, nullPtr)
import Foreign.Storable (Storable, peek, sizeOf)

-- | Backend tag for CUDA JIT + cuBLAS execution (use with @compileOn \@CUDA@ / @computeOn \@CUDA@).
data CUDA

-- ============================================================================
-- GPU-Resident Tensor Representation: Tensor D (Immutable) & MDTensor (Mutable)
-- ============================================================================

-- | Immutable GPU-resident tensor representation tag.
-- Implements 'TensorRepr' (giving 'Matrix D', 'Vector D', 'Scalar D', 'extent', and zero-copy 'reshape')
-- while intentionally omitting 'Source' so accidental CPU per-element indexing is rejected at compile time.
data D

instance TensorRepr D where
  data Tensor D sh e where
    TDevice :: (Shape sh) => !CUDARuntime -> !DeviceBuf -> Tensor D sh e

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor D sh1 e -> Tensor D sh2 e
  reshape (TDevice rt buf) = TDevice rt buf

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2) => Tensor D sh1 e -> Tensor D sh2 e
  unsafeReshape (TDevice rt buf) = TDevice rt buf

-- | Mutable GPU-resident output buffer (GPU counterpart of 'MTensor').
data MDTensor sh e where
  MDTensor :: (Shape sh) => !CUDARuntime -> !DeviceBuf -> MDTensor sh e

type MDMatrix m n e = MDTensor (m >< n >< Z) e

type MDVector m e = MDTensor (m >< Z) e

data SomeDeviceTensor e where
  SomeDeviceTensor :: (Shape sh) => !(Tensor D sh e) -> SomeDeviceTensor e

someDeviceTensorDeclaredSize :: SomeDeviceTensor e -> Int
someDeviceTensorDeclaredSize (SomeDeviceTensor (_ :: Tensor D sh e)) = size (Proxy @sh)

someDeviceTensorBuf :: SomeDeviceTensor e -> DeviceBuf
someDeviceTensorBuf (SomeDeviceTensor (TDevice _ buf)) = buf

-- | Allocate an uninitialized mutable GPU buffer of shape @sh@.
newDeviceTensor :: forall sh e. (Shape sh, TensorScalar e) => IO (MDTensor sh e)
newDeviceTensor = do
  rt <- loadCUDARuntime
  let n = size (Proxy @sh)
      elemBytes = sizeOf (undefined :: e)
  buf <- allocDeviceBuf rt n elemBytes
  return (MDTensor rt buf)

-- | Safely freeze a mutable 'MDTensor' into an independent immutable 'Tensor D' via GPU D2D copy.
freezeDevice :: MDTensor sh e -> IO (Tensor D sh e)
freezeDevice (MDTensor rt buf) = do
  bufCopy <- cloneDeviceBuf "Data.Tensor.Compiler.CUDA.freezeDevice" rt buf
  return (TDevice rt bufCopy)

-- | Zero-copy freeze of a mutable 'MDTensor' into an immutable 'Tensor D' (caller must not mutate concurrently).
unsafeFreezeDevice :: MDTensor sh e -> IO (Tensor D sh e)
unsafeFreezeDevice (MDTensor rt buf) = do
  assertDeviceBufAlive "Data.Tensor.Compiler.CUDA.unsafeFreezeDevice" buf
  return (TDevice rt buf)

-- | Copy a host 'Tensor S' into an existing mutable 'MDTensor' (in-place H2D transfer, zero GPU allocation).
copyToDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor S sh e -> MDTensor sh e -> IO ()
copyToDevice t (MDTensor rt buf) = do
  let n = size (Proxy @sh)
      vec = toStorableVector t
  unless (VS.length vec == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyToDevice: host tensor length mismatch (expected "
        ++ show n
        ++ ", got "
        ++ show (VS.length vec)
        ++ ")"
  when (dbBytes buf > 0) $
    withDeviceBuf "Data.Tensor.Compiler.CUDA.copyToDevice" buf $ \dPtr ->
      unsafeWithTensor t $ \hPtr -> do
        rc <- rtMemcpyH2D rt dPtr (castPtr hPtr) (fromIntegral (dbBytes buf))
        checkCUDA rt "copyToDevice" rc

-- | Upload a host 'Tensor S' to a newly allocated immutable GPU 'Tensor D'.
toDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor S sh e -> IO (Tensor D sh e)
toDevice t = do
  md <- newDeviceTensor @sh @e
  copyToDevice t md
  unsafeFreezeDevice md

-- | Copy an immutable GPU 'Tensor D' into an existing host 'MTensor' (in-place D2H transfer, zero host allocation).
copyFromDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor D sh e -> MTensor sh e -> IO ()
copyFromDevice (TDevice rt buf) (MTensor mv) = do
  let n = size (Proxy @sh)
  unless (VSM.length mv == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyFromDevice: output MTensor length mismatch (expected "
        ++ show n
        ++ ", got "
        ++ show (VSM.length mv)
        ++ ")"
  unless (dbElemCount buf == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyFromDevice: device tensor length mismatch (expected "
        ++ show n
        ++ ", got "
        ++ show (dbElemCount buf)
        ++ ")"
  when (dbBytes buf > 0) $
    withDeviceBuf "Data.Tensor.Compiler.CUDA.copyFromDevice" buf $ \dPtr ->
      VSM.unsafeWith mv $ \hPtr -> do
        rc <- rtMemcpyD2H rt (castPtr hPtr) dPtr (fromIntegral (dbBytes buf))
        checkCUDA rt "copyFromDevice" rc

-- | Download an immutable GPU 'Tensor D' back to a host 'Tensor S'.
fromDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor D sh e -> IO (Tensor S sh e)
fromDevice dt = do
  mv <- newTensor @sh @e
  copyFromDevice dt mv
  unsafeFreeze mv

-- | Deterministically release the GPU memory backing an immutable 'Tensor D'. Idempotent.
freeDevice :: Tensor D sh e -> IO ()
freeDevice (TDevice _ buf) = freeDeviceBuf buf

-- | Deterministically release the GPU memory backing a mutable 'MDTensor'. Idempotent.
freeMDevice :: MDTensor sh e -> IO ()
freeMDevice (MDTensor _ buf) = freeDeviceBuf buf

-- ============================================================================
-- CUDA Code Generation Facade
-- ============================================================================

emitCUDA :: (TensorScalar e, Shape sh) => Tensor E sh e -> String
emitCUDA = emitOn @CUDA

emitCUDAWith :: (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
emitCUDAWith = emitOnWith @CUDA

emitCUDAGraph :: Graph -> MemoryPlan -> String
emitCUDAGraph = emitCUDAGraphWith defaultConfig

-- ============================================================================
-- Backend CUDA Instance
-- ============================================================================

data CUDAExecState = CUDAExecState
  { cesCtx :: !(ForeignPtr ()),
    cesInputBufs :: !(IM.IntMap DeviceBuf),
    cesScratchBufs :: ![DeviceBuf],
    cesOutputBuf :: !DeviceBuf
  }

allocExecState :: CUDARuntime -> Graph -> MemoryPlan -> Int -> Int -> IO CUDAExecState
allocExecState rt g mp outSz elemBytes = do
  ctxFp <- alloca $ \pCtx -> do
    rc <- rtCtxCreate rt pCtx
    checkCUDA rt "allocExecState.ctxCreate" rc
    ctxPtr <- peek pCtx
    newForeignPtr (rtCtxDestroyFinalizer rt) ctxPtr
  inPairs <- forM (IM.toList (gInputShapes g)) $ \(slot, dims) -> do
    buf <- allocDeviceBuf rt (product dims) elemBytes
    return (slot, buf)
  scratches <- mapM (\sz -> allocDeviceBuf rt sz elemBytes) (mpSlotSizes mp)
  outBuf <- allocDeviceBuf rt outSz elemBytes
  return
    CUDAExecState
      { cesCtx = ctxFp,
        cesInputBufs = IM.fromList inPairs,
        cesScratchBufs = scratches,
        cesOutputBuf = outBuf
      }

uploadConstVec :: CUDARuntime -> ConstVec -> IO DeviceBuf
uploadConstVec rt cv = case cv of
  ConstF32 v -> uploadVec v
  ConstF64 v -> uploadVec v
  ConstI64 v -> uploadVec v
  where
    uploadVec :: forall a. (Storable a) => VS.Vector a -> IO DeviceBuf
    uploadVec v = do
      let n = VS.length v
          eb = sizeOf (undefined :: a)
      buf <- allocDeviceBuf rt n eb
      when (dbBytes buf > 0) $
        withDeviceBuf "Data.Tensor.Compiler.CUDA.uploadConstVec" buf $ \dPtr ->
          VS.unsafeWith v $ \hPtr -> do
            rc <- rtMemcpyH2D rt dPtr (castPtr hPtr) (fromIntegral (dbBytes buf))
            checkCUDA rt "uploadConstVec" rc
      return buf

instance Backend CUDA where
  data BackendState CUDA e = CUDABackendState
    { cbsEntry :: !RawCUDAEntryFn,
      cbsRuntime :: !CUDARuntime,
      cbsState :: !(MVar CUDAExecState),
      cbsConstBufs :: ![DeviceBuf],
      cbsElemBytes :: !Int
    }

  backendEmitGraphWith _ = emitCUDAGraphWith

  backendResolveConfig _ = resolveCUDAConfig

  backendBuildState ::
    forall e.
    (TensorScalar e) =>
    Proxy CUDA ->
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    Int ->
    IO (String, BackendState CUDA e)
  backendBuildState _ compileCfg optG mp outSz = do
    jitCfg <- loadCUDAJitConfig compileCfg
    let srcCu = emitCUDAGraphWith compileCfg optG mp
        elemBytes = sizeOf (undefined :: e)
    rt <- loadCUDARuntime
    entryFn <- compileAndLoadCUDA jitCfg srcCu
    constBufs <- mapM (uploadConstVec rt) (gConsts optG)
    execSt <- allocExecState rt optG mp outSz elemBytes
    stVar <- newMVar execSt
    return
      ( srcCu,
        CUDABackendState
          { cbsEntry = entryFn,
            cbsRuntime = rt,
            cbsState = stVar,
            cbsConstBufs = constBufs,
            cbsElemBytes = elemBytes
          }
      )

  backendCloneState _ g mp outSz st = do
    execSt <- allocExecState (cbsRuntime st) g mp outSz (cbsElemBytes st)
    stVar <- newMVar execSt
    return st {cbsState = stVar}

  backendRunNIntoPtr _ g outSz cbs inputs outPtr = do
    let rt = cbsRuntime cbs
        elemBytes = cbsElemBytes cbs
        outBytes = outSz * elemBytes
        outRaw = castPtr outPtr
    validateHostInputs "Data.Tensor.Compiler.CUDA.runNIntoPtr" g inputs
    withMVar (cbsState cbs) $ \execSt ->
      withInputPtrs inputs $ \hostInPtrs -> do
        forM_ (zip [0 :: Int ..] (zip hostInPtrs inputs)) $ \(slot, (inPtr, inp)) ->
          let inBytes = someTensorActualSize inp * elemBytes
           in when (rangesOverlap outRaw outBytes inPtr inBytes) $
                error $
                  "Data.Tensor.Compiler.CUDA.runNIntoPtr: output buffer overlaps input slot "
                    ++ show slot
                    ++ " (in-place aliasing is disallowed; use a separate MTensor buffer)"
        withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
          streamPtr <- rtCtxStream rt ctxPtr
          withSlotDevicePtrs "CUDAPlan.inputs" (gNumInputs g) (cesInputBufs execSt) $ \inDevPtrs -> do
            forM_ (IM.toList (gInputShapes g)) $ \(slot, dims) -> do
              let nBytes = product dims * elemBytes
              when (nBytes > 0) $ do
                rc <- rtMemcpyH2DAsync rt (inDevPtrs !! slot) (hostInPtrs !! slot) (fromIntegral nBytes) streamPtr
                checkCUDA rt "runNIntoPtr.H2D" rc
            withDeviceBuf "CUDAPlan.output" (cesOutputBuf execSt) $ \outDevPtr -> do
              launchWithDevicePtrs cbs execSt inDevPtrs outDevPtr False
              when (outBytes > 0) $ do
                rcD2H <- rtMemcpyD2HAsync rt outRaw outDevPtr (fromIntegral outBytes) streamPtr
                checkCUDA rt "runNIntoPtr.D2H" rcD2H
              rcSync <- rtCtxSync rt ctxPtr
              checkCUDA rt "runNIntoPtr.sync" rcSync

-- ============================================================================
-- Zero-Copy GPU-Resident Execution
-- ============================================================================

withSlotDevicePtrs :: String -> Int -> IM.IntMap DeviceBuf -> ([Ptr ()] -> IO a) -> IO a
withSlotDevicePtrs caller numSlots slotMap cont = go 0 []
  where
    go idx acc
      | idx >= numSlots = cont (reverse acc)
      | otherwise = case IM.lookup idx slotMap of
          Nothing -> go (idx + 1) (nullPtr : acc)
          Just buf ->
            withDeviceBuf caller buf $ \p ->
              go (idx + 1) (p : acc)

validateDeviceInputs :: String -> Graph -> [SomeDeviceTensor e] -> IO ()
validateDeviceInputs caller g inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      caller
        ++ ": expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  forM_ (IM.toList (gInputShapes g)) $ \(slot, reqDims) ->
    let reqSz = product reqDims
        inp = inputs !! slot
        declaredSz = someDeviceTensorDeclaredSize inp
        actualSz = dbElemCount (someDeviceTensorBuf inp)
     in unless (declaredSz == reqSz && actualSz == reqSz) $
          error $
            caller
              ++ ": input slot "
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

launchWithDevicePtrs ::
  BackendState CUDA e ->
  CUDAExecState ->
  [Ptr ()] ->
  Ptr () ->
  Bool ->
  IO ()
launchWithDevicePtrs cbs execSt inDevPtrs outDevPtr doSync = do
  let rt = cbsRuntime cbs
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    handlePtr <- rtCtxHandle rt ctxPtr
    streamPtr <- rtCtxStream rt ctxPtr
    reduceWsPtr <- rtCtxReduceWs rt ctxPtr
    withDeviceBufList "CUDAPlan.consts" (cbsConstBufs cbs) $ \constPtrs ->
      withDeviceBufList "CUDAPlan.scratch" (cesScratchBufs execSt) $ \scratchPtrs ->
        withPtrArrayOrNull inDevPtrs $ \inArr ->
          withPtrArrayOrNull constPtrs $ \cArr ->
            withPtrArrayOrNull scratchPtrs $ \sArr -> do
              rc <- cbsEntry cbs handlePtr streamPtr inArr cArr sArr outDevPtr reduceWsPtr
              checkCUDA rt "launch" rc
              when doSync $ do
                rcSync <- rtCtxSync rt ctxPtr
                checkCUDA rt "streamSynchronize" rcSync

runDeviceNIntoWithSync ::
  Bool ->
  Plan CUDA ins sh e ->
  [SomeDeviceTensor e] ->
  MDTensor sh e ->
  IO ()
runDeviceNIntoWithSync doSync plan inputs (MDTensor _ outBuf) = do
  let g = planGraph plan
      expected = planOutputSize plan
      actual = dbElemCount outBuf
      cbs = planBackendState plan
  validateDeviceInputs "Data.Tensor.Compiler.CUDA.runDeviceNInto" g inputs
  unless (actual == expected) $
    error $
      "Data.Tensor.Compiler.CUDA.runDeviceNInto: output MDTensor length mismatch (expected "
        ++ show expected
        ++ ", got "
        ++ show actual
        ++ ")"
  let inBufs = map someDeviceTensorBuf inputs
  withMVar (cbsState cbs) $ \execSt ->
    withDeviceBufList "Data.Tensor.Compiler.CUDA.runDeviceNInto.input" inBufs $ \inDevPtrs ->
      withDeviceBuf "Data.Tensor.Compiler.CUDA.runDeviceNInto.output" outBuf $ \outDevPtr -> do
        forM_ (zip [0 :: Int ..] (zip inDevPtrs inBufs)) $ \(slot, (inPtr, inBuf)) ->
          when (rangesOverlap outDevPtr (dbBytes outBuf) inPtr (dbBytes inBuf)) $
            error $
              "Data.Tensor.Compiler.CUDA.runDeviceNInto: output MDTensor aliases input slot "
                ++ show slot
                ++ " (in-place aliasing is disallowed; use a separate output MDTensor)"
        launchWithDevicePtrs cbs execSt inDevPtrs outDevPtr doSync

runDeviceNInto :: Plan CUDA ins sh e -> [SomeDeviceTensor e] -> MDTensor sh e -> IO ()
runDeviceNInto = runDeviceNIntoWithSync True

runDeviceNIntoAsync :: Plan CUDA ins sh e -> [SomeDeviceTensor e] -> MDTensor sh e -> IO ()
runDeviceNIntoAsync = runDeviceNIntoWithSync False

runDeviceN ::
  forall ins sh e.
  (Shape sh, TensorScalar e) =>
  Plan CUDA ins sh e ->
  [SomeDeviceTensor e] ->
  IO (Tensor D sh e)
runDeviceN plan inputs = do
  outMut <- newDeviceTensor @sh @e
  runDeviceNInto plan inputs outMut
  unsafeFreezeDevice outMut

-- | Synchronize the CUDA stream owned by this 'Plan CUDA' (used after 'runDeviceIntoAsync').
syncPlan :: Plan CUDA ins sh e -> IO ()
syncPlan plan = do
  let cbs = planBackendState plan
  withMVar (cbsState cbs) $ \execSt ->
    withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
      rc <- rtCtxSync (cbsRuntime cbs) ctxPtr
      checkCUDA (cbsRuntime cbs) "syncPlan" rc

type family DeviceRunFn (ins :: [Type]) sh e :: Type where
  DeviceRunFn '[] sh e = IO (Tensor D sh e)
  DeviceRunFn (s ': ss) sh e = Tensor D s e -> DeviceRunFn ss sh e

type family DeviceRunIntoFn (ins :: [Type]) sh e :: Type where
  DeviceRunIntoFn '[] sh e = MDTensor sh e -> IO ()
  DeviceRunIntoFn (s ': ss) sh e = Tensor D s e -> DeviceRunIntoFn ss sh e

class DeviceRunnable (ins :: [Type]) where
  runDeviceGo :: (Shape sh, TensorScalar e) => Proxy ins -> Plan CUDA anyIns sh e -> [SomeDeviceTensor e] -> DeviceRunFn ins sh e
  runDeviceIntoGo :: Bool -> Proxy ins -> Plan CUDA anyIns sh e -> [SomeDeviceTensor e] -> DeviceRunIntoFn ins sh e

instance DeviceRunnable '[] where
  runDeviceGo _ p acc = runDeviceN p (reverse acc)
  runDeviceIntoGo doSync _ p acc = runDeviceNIntoWithSync doSync p (reverse acc)

instance (Shape s, DeviceRunnable ss) => DeviceRunnable (s ': ss) where
  runDeviceGo _ p acc x = runDeviceGo (Proxy @ss) p (SomeDeviceTensor x : acc)
  runDeviceIntoGo doSync _ p acc x = runDeviceIntoGo doSync (Proxy @ss) p (SomeDeviceTensor x : acc)

runDevice :: forall ins sh e. (DeviceRunnable ins, Shape sh, TensorScalar e) => Plan CUDA ins sh e -> DeviceRunFn ins sh e
runDevice p = runDeviceGo (Proxy @ins) p []

runDeviceInto :: forall ins sh e. (DeviceRunnable ins) => Plan CUDA ins sh e -> DeviceRunIntoFn ins sh e
runDeviceInto p = runDeviceIntoGo True (Proxy @ins) p []

runDeviceIntoAsync :: forall ins sh e. (DeviceRunnable ins) => Plan CUDA ins sh e -> DeviceRunIntoFn ins sh e
runDeviceIntoAsync p = runDeviceIntoGo False (Proxy @ins) p []
