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
    DeviceOutputs (..),
    DeviceRunnable (..),
    DeviceRunFn,
    DeviceRunIntoFn,
    runDevice,
    runDeviceInto,
    runDeviceIntoAsync,
    runDeviceN,
    runDeviceNInto,
    runDeviceNIntoAsync,
    runDeviceNMulti,
    runDeviceNMultiInto,
    runDeviceNMultiIntoAsync,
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
import Data.Tensor.Compiler.EGraph (cudaCostModel)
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
import GHC.TypeLits (KnownNat)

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
    cesOutputBufs :: ![DeviceBuf]
  }

allocExecState :: CUDARuntime -> Graph -> MemoryPlan -> [Int] -> Int -> IO CUDAExecState
allocExecState rt g mp outSzs elemBytes = do
  ctxFp <- alloca $ \pCtx -> do
    rc <- rtCtxCreate rt pCtx
    checkCUDA rt "allocExecState.ctxCreate" rc
    ctxPtr <- peek pCtx
    newForeignPtr (rtCtxDestroyFinalizer rt) ctxPtr
  inPairs <- forM (IM.toList (gInputShapes g)) $ \(slot, dims) -> do
    buf <- allocDeviceBuf rt (product dims) elemBytes
    return (slot, buf)
  scratches <- mapM (\sz -> allocDeviceBuf rt sz elemBytes) (mpSlotSizes mp)
  outBufs <- mapM (\sz -> allocDeviceBuf rt sz elemBytes) outSzs
  return
    CUDAExecState
      { cesCtx = ctxFp,
        cesInputBufs = IM.fromList inPairs,
        cesScratchBufs = scratches,
        cesOutputBufs = outBufs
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

  backendCostModel _ = cudaCostModel

  backendEmitGraphWith _ = emitCUDAGraphWith

  backendResolveConfig _ = resolveCUDAConfig

  backendBuildState ::
    forall e.
    (TensorScalar e) =>
    Proxy CUDA ->
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    [Int] ->
    IO (String, BackendState CUDA e)
  backendBuildState _ compileCfg optG mp outSzs = do
    jitCfg <- loadCUDAJitConfig compileCfg
    let srcCu = emitCUDAGraphWith compileCfg optG mp
        elemBytes = sizeOf (undefined :: e)
    rt <- loadCUDARuntime
    entryFn <- compileAndLoadCUDA jitCfg srcCu
    constBufs <- mapM (uploadConstVec rt) (gConsts optG)
    execSt <- allocExecState rt optG mp outSzs elemBytes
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

  backendCloneState _ g mp outSzs st = do
    execSt <- allocExecState (cbsRuntime st) g mp outSzs (cbsElemBytes st)
    stVar <- newMVar execSt
    return st {cbsState = stVar}

  backendRunNIntoPtrs _ g outSzs cbs inputs outPtrs = do
    let rt = cbsRuntime cbs
        elemBytes = cbsElemBytes cbs
        outBytesList = map (* elemBytes) outSzs
        outRaws = map castPtr outPtrs
    validateHostInputs "Data.Tensor.Compiler.CUDA.runNIntoPtrs" g inputs
    unless (length outPtrs == length outSzs) $
      error $
        "Data.Tensor.Compiler.CUDA.runNIntoPtrs: output pointer count mismatch (expected "
          ++ show (length outSzs)
          ++ ", got "
          ++ show (length outPtrs)
          ++ ")"
    withMVar (cbsState cbs) $ \execSt ->
      withInputPtrs inputs $ \hostInPtrs -> do
        forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(outIdx, outRaw, outBytes) -> do
          forM_ (zip [0 :: Int ..] (zip hostInPtrs inputs)) $ \(slot, (inPtr, inp)) ->
            let inBytes = someTensorActualSize inp * elemBytes
             in when (rangesOverlap outRaw outBytes inPtr inBytes) $
                  error $
                    "Data.Tensor.Compiler.CUDA.runNIntoPtrs: output buffer "
                      ++ show outIdx
                      ++ " overlaps input slot "
                      ++ show slot
                      ++ " (in-place aliasing is disallowed; use a separate MTensor buffer)"
          forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(otherIdx, otherRaw, otherBytes) ->
            when (outIdx < otherIdx && rangesOverlap outRaw outBytes otherRaw otherBytes) $
              error $
                "Data.Tensor.Compiler.CUDA.runNIntoPtrs: output buffer "
                  ++ show outIdx
                  ++ " overlaps output buffer "
                  ++ show otherIdx
                  ++ " (aliasing between distinct outputs is disallowed)"
        withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
          streamPtr <- rtCtxStream rt ctxPtr
          withSlotDevicePtrs "CUDAPlan.inputs" (gNumInputs g) (cesInputBufs execSt) $ \inDevPtrs -> do
            forM_ (IM.toList (gInputShapes g)) $ \(slot, dims) -> do
              let nBytes = product dims * elemBytes
              when (nBytes > 0) $ do
                rc <- rtMemcpyH2DAsync rt (inDevPtrs !! slot) (hostInPtrs !! slot) (fromIntegral nBytes) streamPtr
                checkCUDA rt "runNIntoPtrs.H2D" rc
            withDeviceBufList "CUDAPlan.outputs" (cesOutputBufs execSt) $ \outDevPtrs -> do
              launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs False
              forM_ (zip3 outRaws outDevPtrs outBytesList) $ \(outRaw, outDevPtr, outBytes) ->
                when (outBytes > 0) $ do
                  rcD2H <- rtMemcpyD2HAsync rt outRaw outDevPtr (fromIntegral outBytes) streamPtr
                  checkCUDA rt "runNIntoPtrs.D2H" rcD2H
              rcSync <- rtCtxSync rt ctxPtr
              checkCUDA rt "runNIntoPtrs.sync" rcSync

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
  [Ptr ()] ->
  Bool ->
  IO ()
launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync = do
  let rt = cbsRuntime cbs
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    handlePtr <- rtCtxHandle rt ctxPtr
    streamPtr <- rtCtxStream rt ctxPtr
    reduceWsPtr <- rtCtxReduceWs rt ctxPtr
    withDeviceBufList "CUDAPlan.consts" (cbsConstBufs cbs) $ \constPtrs ->
      withDeviceBufList "CUDAPlan.scratch" (cesScratchBufs execSt) $ \scratchPtrs ->
        withPtrArrayOrNull inDevPtrs $ \inArr ->
          withPtrArrayOrNull constPtrs $ \cArr ->
            withPtrArrayOrNull scratchPtrs $ \sArr ->
              withPtrArrayOrNull outDevPtrs $ \outArr -> do
                rc <- cbsEntry cbs handlePtr streamPtr inArr cArr sArr outArr reduceWsPtr
                checkCUDA rt "launch" rc
                when doSync $ do
                  rcSync <- rtCtxSync rt ctxPtr
                  checkCUDA rt "streamSynchronize" rcSync

runDeviceNIntoBufsWithSync ::
  Bool ->
  Plan CUDA ins out e ->
  [SomeDeviceTensor e] ->
  [DeviceBuf] ->
  IO ()
runDeviceNIntoBufsWithSync doSync plan inputs outBufs = do
  let g = planGraph plan
      expectedSzs = planOutputSizes plan
      cbs = planBackendState plan
  validateDeviceInputs "Data.Tensor.Compiler.CUDA.runDeviceNInto" g inputs
  unless (length outBufs == length expectedSzs) $
    error $
      "Data.Tensor.Compiler.CUDA.runDeviceNInto: output buffer count mismatch (expected "
        ++ show (length expectedSzs)
        ++ ", got "
        ++ show (length outBufs)
        ++ ")"
  forM_ (zip3 [0 :: Int ..] expectedSzs outBufs) $ \(outIdx, expected, outBuf) ->
    unless (dbElemCount outBuf == expected) $
      error $
        "Data.Tensor.Compiler.CUDA.runDeviceNInto: output "
          ++ show outIdx
          ++ " MDTensor length mismatch (expected "
          ++ show expected
          ++ ", got "
          ++ show (dbElemCount outBuf)
          ++ ")"
  let inBufs = map someDeviceTensorBuf inputs
  withMVar (cbsState cbs) $ \execSt ->
    withDeviceBufList "Data.Tensor.Compiler.CUDA.runDeviceNInto.input" inBufs $ \inDevPtrs ->
      withDeviceBufList "Data.Tensor.Compiler.CUDA.runDeviceNInto.output" outBufs $ \outDevPtrs -> do
        forM_ (zip3 [0 :: Int ..] outDevPtrs outBufs) $ \(outIdx, outDevPtr, outBuf) -> do
          forM_ (zip [0 :: Int ..] (zip inDevPtrs inBufs)) $ \(slot, (inPtr, inBuf)) ->
            when (rangesOverlap outDevPtr (dbBytes outBuf) inPtr (dbBytes inBuf)) $
              error $
                "Data.Tensor.Compiler.CUDA.runDeviceNInto: output MDTensor "
                  ++ show outIdx
                  ++ " aliases input slot "
                  ++ show slot
                  ++ " (in-place aliasing is disallowed; use a separate output MDTensor)"
          forM_ (zip3 [0 :: Int ..] outDevPtrs outBufs) $ \(otherIdx, otherPtr, otherBuf) ->
            when (outIdx < otherIdx && rangesOverlap outDevPtr (dbBytes outBuf) otherPtr (dbBytes otherBuf)) $
              error $
                "Data.Tensor.Compiler.CUDA.runDeviceNInto: output MDTensor "
                  ++ show outIdx
                  ++ " aliases output MDTensor "
                  ++ show otherIdx
                  ++ " (aliasing between distinct outputs is disallowed)"
        launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync

runDeviceNInto :: Plan CUDA ins sh e -> [SomeDeviceTensor e] -> MDTensor sh e -> IO ()
runDeviceNInto plan inputs (MDTensor _ outBuf) = runDeviceNIntoBufsWithSync True plan inputs [outBuf]

runDeviceNIntoAsync :: Plan CUDA ins sh e -> [SomeDeviceTensor e] -> MDTensor sh e -> IO ()
runDeviceNIntoAsync plan inputs (MDTensor _ outBuf) = runDeviceNIntoBufsWithSync False plan inputs [outBuf]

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

-- | GPU-resident output tree marshalling for single shapes and nested tuples.
class DeviceOutputs out where
  type DeviceOut out e :: Type
  type MDeviceOut out e :: Type
  allocDeviceOutputs :: (TensorScalar e) => Proxy out -> Proxy e -> IO (MDeviceOut out e)
  freezeDeviceOutputsUnsafe :: Proxy out -> Proxy e -> MDeviceOut out e -> IO (DeviceOut out e)
  mDeviceOutputBufs :: Proxy out -> Proxy e -> MDeviceOut out e -> [DeviceBuf]

instance DeviceOutputs Z where
  type DeviceOut Z e = Tensor D Z e
  type MDeviceOut Z e = MDTensor Z e
  allocDeviceOutputs _ _ = newDeviceTensor @Z
  freezeDeviceOutputsUnsafe _ _ = unsafeFreezeDevice
  mDeviceOutputBufs _ _ (MDTensor _ buf) = [buf]

instance (KnownNat d, Shape sh) => DeviceOutputs (d >< sh) where
  type DeviceOut (d >< sh) e = Tensor D (d >< sh) e
  type MDeviceOut (d >< sh) e = MDTensor (d >< sh) e
  allocDeviceOutputs _ _ = newDeviceTensor @(d >< sh)
  freezeDeviceOutputsUnsafe _ _ = unsafeFreezeDevice
  mDeviceOutputBufs _ _ (MDTensor _ buf) = [buf]

instance (DeviceOutputs a, DeviceOutputs b) => DeviceOutputs (a, b) where
  type DeviceOut (a, b) e = (DeviceOut a e, DeviceOut b e)
  type MDeviceOut (a, b) e = (MDeviceOut a e, MDeviceOut b e)
  allocDeviceOutputs _ pe = (,) <$> allocDeviceOutputs (Proxy @a) pe <*> allocDeviceOutputs (Proxy @b) pe
  freezeDeviceOutputsUnsafe _ pe (ma, mb) =
    (,) <$> freezeDeviceOutputsUnsafe (Proxy @a) pe ma <*> freezeDeviceOutputsUnsafe (Proxy @b) pe mb
  mDeviceOutputBufs _ pe (ma, mb) =
    mDeviceOutputBufs (Proxy @a) pe ma ++ mDeviceOutputBufs (Proxy @b) pe mb

instance (DeviceOutputs a, DeviceOutputs b, DeviceOutputs c) => DeviceOutputs (a, b, c) where
  type DeviceOut (a, b, c) e = (DeviceOut a e, DeviceOut b e, DeviceOut c e)
  type MDeviceOut (a, b, c) e = (MDeviceOut a e, MDeviceOut b e, MDeviceOut c e)
  allocDeviceOutputs _ pe =
    (,,) <$> allocDeviceOutputs (Proxy @a) pe <*> allocDeviceOutputs (Proxy @b) pe <*> allocDeviceOutputs (Proxy @c) pe
  freezeDeviceOutputsUnsafe _ pe (ma, mb, mc) =
    (,,)
      <$> freezeDeviceOutputsUnsafe (Proxy @a) pe ma
      <*> freezeDeviceOutputsUnsafe (Proxy @b) pe mb
      <*> freezeDeviceOutputsUnsafe (Proxy @c) pe mc
  mDeviceOutputBufs _ pe (ma, mb, mc) =
    mDeviceOutputBufs (Proxy @a) pe ma ++ mDeviceOutputBufs (Proxy @b) pe mb ++ mDeviceOutputBufs (Proxy @c) pe mc

instance (DeviceOutputs a, DeviceOutputs b, DeviceOutputs c, DeviceOutputs d) => DeviceOutputs (a, b, c, d) where
  type DeviceOut (a, b, c, d) e = (DeviceOut a e, DeviceOut b e, DeviceOut c e, DeviceOut d e)
  type MDeviceOut (a, b, c, d) e = (MDeviceOut a e, MDeviceOut b e, MDeviceOut c e, MDeviceOut d e)
  allocDeviceOutputs _ pe =
    (,,,)
      <$> allocDeviceOutputs (Proxy @a) pe
      <*> allocDeviceOutputs (Proxy @b) pe
      <*> allocDeviceOutputs (Proxy @c) pe
      <*> allocDeviceOutputs (Proxy @d) pe
  freezeDeviceOutputsUnsafe _ pe (ma, mb, mc, md) =
    (,,,)
      <$> freezeDeviceOutputsUnsafe (Proxy @a) pe ma
      <*> freezeDeviceOutputsUnsafe (Proxy @b) pe mb
      <*> freezeDeviceOutputsUnsafe (Proxy @c) pe mc
      <*> freezeDeviceOutputsUnsafe (Proxy @d) pe md
  mDeviceOutputBufs _ pe (ma, mb, mc, md) =
    mDeviceOutputBufs (Proxy @a) pe ma
      ++ mDeviceOutputBufs (Proxy @b) pe mb
      ++ mDeviceOutputBufs (Proxy @c) pe mc
      ++ mDeviceOutputBufs (Proxy @d) pe md

instance (DeviceOutputs a, DeviceOutputs b, DeviceOutputs c, DeviceOutputs d, DeviceOutputs g) => DeviceOutputs (a, b, c, d, g) where
  type DeviceOut (a, b, c, d, g) e = (DeviceOut a e, DeviceOut b e, DeviceOut c e, DeviceOut d e, DeviceOut g e)
  type MDeviceOut (a, b, c, d, g) e = (MDeviceOut a e, MDeviceOut b e, MDeviceOut c e, MDeviceOut d e, MDeviceOut g e)
  allocDeviceOutputs _ pe =
    (,,,,)
      <$> allocDeviceOutputs (Proxy @a) pe
      <*> allocDeviceOutputs (Proxy @b) pe
      <*> allocDeviceOutputs (Proxy @c) pe
      <*> allocDeviceOutputs (Proxy @d) pe
      <*> allocDeviceOutputs (Proxy @g) pe
  freezeDeviceOutputsUnsafe _ pe (ma, mb, mc, md, mg) =
    (,,,,)
      <$> freezeDeviceOutputsUnsafe (Proxy @a) pe ma
      <*> freezeDeviceOutputsUnsafe (Proxy @b) pe mb
      <*> freezeDeviceOutputsUnsafe (Proxy @c) pe mc
      <*> freezeDeviceOutputsUnsafe (Proxy @d) pe md
      <*> freezeDeviceOutputsUnsafe (Proxy @g) pe mg
  mDeviceOutputBufs _ pe (ma, mb, mc, md, mg) =
    mDeviceOutputBufs (Proxy @a) pe ma
      ++ mDeviceOutputBufs (Proxy @b) pe mb
      ++ mDeviceOutputBufs (Proxy @c) pe mc
      ++ mDeviceOutputBufs (Proxy @d) pe md
      ++ mDeviceOutputBufs (Proxy @g) pe mg

runDeviceNMulti ::
  forall ins out e.
  (DeviceOutputs out, TensorScalar e) =>
  Plan CUDA ins out e ->
  [SomeDeviceTensor e] ->
  IO (DeviceOut out e)
runDeviceNMulti plan inputs = do
  outMut <- allocDeviceOutputs (Proxy @out) (Proxy @e)
  runDeviceNIntoBufsWithSync True plan inputs (mDeviceOutputBufs (Proxy @out) (Proxy @e) outMut)
  freezeDeviceOutputsUnsafe (Proxy @out) (Proxy @e) outMut

runDeviceNMultiInto ::
  forall ins out e.
  (DeviceOutputs out) =>
  Plan CUDA ins out e ->
  [SomeDeviceTensor e] ->
  MDeviceOut out e ->
  IO ()
runDeviceNMultiInto plan inputs outMut =
  runDeviceNIntoBufsWithSync True plan inputs (mDeviceOutputBufs (Proxy @out) (Proxy @e) outMut)

runDeviceNMultiIntoAsync ::
  forall ins out e.
  (DeviceOutputs out) =>
  Plan CUDA ins out e ->
  [SomeDeviceTensor e] ->
  MDeviceOut out e ->
  IO ()
runDeviceNMultiIntoAsync plan inputs outMut =
  runDeviceNIntoBufsWithSync False plan inputs (mDeviceOutputBufs (Proxy @out) (Proxy @e) outMut)

-- | Synchronize the CUDA stream owned by this 'Plan CUDA' (used after 'runDeviceIntoAsync').
syncPlan :: Plan CUDA ins out e -> IO ()
syncPlan plan = do
  let cbs = planBackendState plan
  withMVar (cbsState cbs) $ \execSt ->
    withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
      rc <- rtCtxSync (cbsRuntime cbs) ctxPtr
      checkCUDA (cbsRuntime cbs) "syncPlan" rc

type family DeviceRunFn (ins :: [Type]) out e :: Type where
  DeviceRunFn '[] out e = IO (DeviceOut out e)
  DeviceRunFn (s ': ss) out e = Tensor D s e -> DeviceRunFn ss out e

type family DeviceRunIntoFn (ins :: [Type]) out e :: Type where
  DeviceRunIntoFn '[] out e = MDeviceOut out e -> IO ()
  DeviceRunIntoFn (s ': ss) out e = Tensor D s e -> DeviceRunIntoFn ss out e

class DeviceRunnable (ins :: [Type]) where
  runDeviceGo :: (DeviceOutputs out, TensorScalar e) => Proxy ins -> Plan CUDA anyIns out e -> [SomeDeviceTensor e] -> DeviceRunFn ins out e
  runDeviceIntoGo :: (DeviceOutputs out) => Bool -> Proxy ins -> Plan CUDA anyIns out e -> [SomeDeviceTensor e] -> DeviceRunIntoFn ins out e

instance DeviceRunnable '[] where
  runDeviceGo _ p acc = runDeviceNMulti p (reverse acc)
  runDeviceIntoGo True _ p acc = runDeviceNMultiInto p (reverse acc)
  runDeviceIntoGo False _ p acc = runDeviceNMultiIntoAsync p (reverse acc)

instance (Shape s, DeviceRunnable ss) => DeviceRunnable (s ': ss) where
  runDeviceGo _ p acc x = runDeviceGo (Proxy @ss) p (SomeDeviceTensor x : acc)
  runDeviceIntoGo doSync _ p acc x = runDeviceIntoGo doSync (Proxy @ss) p (SomeDeviceTensor x : acc)

runDevice :: forall ins out e. (DeviceRunnable ins, DeviceOutputs out, TensorScalar e) => Plan CUDA ins out e -> DeviceRunFn ins out e
runDevice p = runDeviceGo (Proxy @ins) p []

runDeviceInto :: forall ins out e. (DeviceRunnable ins, DeviceOutputs out) => Plan CUDA ins out e -> DeviceRunIntoFn ins out e
runDeviceInto p = runDeviceIntoGo True (Proxy @ins) p []

runDeviceIntoAsync :: forall ins out e. (DeviceRunnable ins, DeviceOutputs out) => Plan CUDA ins out e -> DeviceRunIntoFn ins out e
runDeviceIntoAsync p = runDeviceIntoGo False (Proxy @ins) p []
