{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE InstanceSigs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}
{-# LANGUAGE UndecidableInstances #-}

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

    -- * GPU-Resident Tensors ('D' & 'Mut D' via 'MutableRepr')
    D,
    Tensor (..),
    toDevice,
    fromDevice,
    copyToDevice,
    copyFromDevice,
    toDeviceRecord,
    fromDeviceRecord,
    freeDeviceRecord,

    -- * Stream Synchronization
    syncPlan,
  )
where

import Control.Concurrent.MVar
import Control.Monad (forM, forM_, unless, when)
import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import qualified Data.IntMap.Strict as IM
import qualified Data.Map.Strict as Map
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
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word64)
import Foreign.ForeignPtr (ForeignPtr, newForeignPtr, withForeignPtr)
import Foreign.Marshal.Alloc (alloca)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr)
import Foreign.Storable (Storable, peek, sizeOf)

-- | Backend tag for CUDA JIT + cuBLAS execution.
-- With @NativeRepr CUDA = D@, 'run', 'runInto', and 'runIntoAsync' execute directly
-- on VRAM-resident 'Tensor D' and @Tensor (Mut D)@ buffers with zero implicit PCIe copies;
-- use 'runHost' / 'runHostInto' when executing a @Plan CUDA@ directly from host 'Tensor S' data.
data CUDA

-- ============================================================================
-- GPU-Resident Tensor Representation: Tensor D (Immutable) & Tensor (Mut D)
-- ============================================================================

-- | Immutable GPU-resident tensor representation tag.
-- Implements 'TensorRepr' and 'MutableRepr' (giving @Matrix D@, @Matrix (Mut D)@,
-- @Vector D@, 'extent', zero-copy 'reshape', 'newMut', 'freeze', 'unsafeFreeze',
-- 'withMut', 'create', and 'iterateMut') while intentionally omitting 'Source'
-- so accidental CPU per-element indexing is rejected at compile time.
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

instance TensorRepr (Mut D) where
  data Tensor (Mut D) sh e where
    TMDevice :: (Shape sh) => !CUDARuntime -> !DeviceBuf -> Tensor (Mut D) sh e

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2, Size sh1 ~ Size sh2) => Tensor (Mut D) sh1 e -> Tensor (Mut D) sh2 e
  reshape (TMDevice rt buf) = TMDevice rt buf

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (Shape sh1, Shape sh2) => Tensor (Mut D) sh1 e -> Tensor (Mut D) sh2 e
  unsafeReshape (TMDevice rt buf) = TMDevice rt buf

instance (TensorScalar e) => MutableRepr D e where
  newMut :: forall sh. (Shape sh) => IO (Tensor (Mut D) sh e)
  newMut = do
    rt <- loadCUDARuntime
    let n = size (Proxy @sh)
        elemBytes = sizeOf (undefined :: e)
    buf <- allocDeviceBuf rt n elemBytes
    return (TMDevice rt buf)

  freeze :: forall sh. (Shape sh) => Tensor (Mut D) sh e -> IO (Tensor D sh e)
  freeze (TMDevice rt buf) = do
    bufCopy <- cloneDeviceBuf "Data.Tensor.Compiler.CUDA.freeze" rt buf
    return (TDevice rt bufCopy)

  unsafeFreeze :: forall sh. (Shape sh) => Tensor (Mut D) sh e -> IO (Tensor D sh e)
  unsafeFreeze (TMDevice rt buf) = do
    assertDeviceBufAlive "Data.Tensor.Compiler.CUDA.unsafeFreeze" buf
    return (TDevice rt buf)

  thaw :: forall sh. (Shape sh) => Tensor D sh e -> IO (Tensor (Mut D) sh e)
  thaw (TDevice rt buf) = do
    bufCopy <- cloneDeviceBuf "Data.Tensor.Compiler.CUDA.thaw" rt buf
    return (TMDevice rt bufCopy)

  freeMut :: Tensor (Mut D) sh e -> IO ()
  freeMut (TMDevice _ buf) = freeDeviceBuf buf

  freeImm :: Tensor D sh e -> IO ()
  freeImm (TDevice _ buf) = freeDeviceBuf buf

instance TensorTree (Tensor D sh e) where
  type AsTree (Tensor D sh e) = Tensor D sh e
  toTree = id
  fromTree = id

instance TensorTree (Tensor (Mut D) sh e) where
  type AsTree (Tensor (Mut D) sh e) = Tensor (Mut D) sh e
  toTree = id
  fromTree = id

someDeviceTensorBuf :: SomeTensor D e -> DeviceBuf
someDeviceTensorBuf (SomeTensor (TDevice _ buf)) = buf

someMutDeviceTensorBuf :: SomeMutTensor D e -> DeviceBuf
someMutDeviceTensorBuf (SomeMutTensor (TMDevice _ buf)) = buf

-- | Copy a host 'Tensor S' into an existing mutable GPU @Tensor (Mut D)@ (in-place H2D transfer, zero GPU allocation).
copyToDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor S sh e -> Tensor (Mut D) sh e -> IO ()
copyToDevice t (TMDevice rt buf) = do
  let n = size (Proxy @sh)
      vec = toStorableVector t
  unless (VS.length vec == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyToDevice: host tensor length mismatch (expected "
        ++ show n
        ++ ", got "
        ++ show (VS.length vec)
        ++ ")"
  unless (dbElemCount buf == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyToDevice: mutable device tensor length mismatch (expected "
        ++ show n
        ++ ", got "
        ++ show (dbElemCount buf)
        ++ ")"
  when (dbBytes buf > 0) $
    withDeviceBuf "Data.Tensor.Compiler.CUDA.copyToDevice" buf $ \dPtr ->
      unsafeWithTensor t $ \hPtr -> do
        rc <- rtMemcpyH2D rt dPtr (castPtr hPtr) (fromIntegral (dbBytes buf))
        checkCUDA rt "copyToDevice" rc

-- | Copy an immutable GPU 'Tensor D' into an existing mutable host @Tensor (Mut S)@ (in-place D2H transfer, zero host allocation).
copyFromDevice :: forall sh e. (Shape sh, TensorScalar e) => Tensor D sh e -> Tensor (Mut S) sh e -> IO ()
copyFromDevice (TDevice rt buf) mt = do
  let n = size (Proxy @sh)
      mv = toMStorableVector mt
  unless (VSM.length mv == n) $
    error $
      "Data.Tensor.Compiler.CUDA.copyFromDevice: output Tensor (Mut S) length mismatch (expected "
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
      unsafeWithMutTensor mt $ \hPtr -> do
        rc <- rtMemcpyD2H rt (castPtr hPtr) dPtr (fromIntegral (dbBytes buf))
        checkCUDA rt "copyFromDevice" rc

uploadSingleTensor :: forall sh e. (Shape sh, TensorScalar e) => Tensor S sh e -> IO (Tensor D sh e)
uploadSingleTensor t = create (copyToDevice t)

downloadSingleTensor :: forall sh e. (Shape sh, TensorScalar e) => Tensor D sh e -> IO (Tensor S sh e)
downloadSingleTensor dt = create (copyFromDevice dt)

-- | Upload a host tensor or heterogeneous tensor tree ('Tensor S', tuple, or @(:&)@ tree)
-- to newly allocated GPU 'Tensor D' buffers.
toDevice ::
  forall tree e.
  (ShapeTree tree, TensorScalar e) =>
  TreeVal S tree e ->
  IO (TreeVal D tree e)
toDevice = mapShapeTreeIO uploadSingleTensor (Proxy @tree)

-- | Download a GPU-resident tensor or heterogeneous tensor tree ('Tensor D', tuple, or @(:&)@ tree)
-- back to host 'Tensor S' buffers.
fromDevice ::
  forall tree e.
  (ShapeTree tree, TensorScalar e) =>
  TreeVal D tree e ->
  IO (TreeVal S tree e)
fromDevice = mapShapeTreeIO downloadSingleTensor (Proxy @tree)

-- | Upload a host HKD tensor record (@S@) to GPU device memory, returning the matching @D@ record.
toDeviceRecord ::
  ( TensorTree recS,
    TensorTree recD,
    ShapeTree tree,
    AsTree recS ~ TreeVal S tree e,
    AsTree recD ~ TreeVal D tree e,
    TensorScalar e
  ) =>
  recS ->
  IO recD
toDeviceRecord = fmap fromTree . toDevice . toTree

-- | Download a GPU-resident HKD tensor record (@D@) back to host memory, returning the matching @S@ record.
fromDeviceRecord ::
  ( TensorTree recD,
    TensorTree recS,
    ShapeTree tree,
    AsTree recD ~ TreeVal D tree e,
    AsTree recS ~ TreeVal S tree e,
    TensorScalar e
  ) =>
  recD ->
  IO recS
fromDeviceRecord = fmap fromTree . fromDevice . toTree

-- | Deterministically release all GPU buffers in a device HKD tensor record (@D@).
freeDeviceRecord ::
  (TensorTree recD, ShapeTree tree, AsTree recD ~ TreeVal D tree e, TensorScalar e) =>
  recD ->
  IO ()
freeDeviceRecord = freeTree . toTree

-- ============================================================================
-- CUDA Code Generation Facade
-- ============================================================================

emitCUDA :: (Compilable f, TensorScalar (CompiledElem f)) => f -> String
emitCUDA = emitOn @CUDA

emitCUDAWith :: (Compilable f, TensorScalar (CompiledElem f)) => CompileConfig -> f -> String
emitCUDAWith = emitOnWith @CUDA

emitCUDAGraph :: Graph -> MemoryPlan -> String
emitCUDAGraph = emitCUDAGraphWith defaultConfig

-- ============================================================================
-- Backend CUDA Instance
-- ============================================================================

data GraphCacheEntry
  = GraphWarming
  | GraphCaptured !(ForeignPtr ())
  | GraphDisabled

data CUDAExecState = CUDAExecState
  { cesCtx :: !(ForeignPtr ()),
    cesInputBufs :: !(IM.IntMap DeviceBuf),
    cesScratchBufs :: ![DeviceBuf],
    cesOutputBufs :: ![DeviceBuf],
    cesGraphEligible :: !Bool,
    cesGraphCache :: !(IORef (Map.Map ([Word64], [Word64]) GraphCacheEntry))
  }

isComputeNode :: IRNode -> Bool
isComputeNode n = case nodeOp n of
  OpInput _ -> False
  OpConst _ -> False
  _ -> nodeSize n > 0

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
  gCache <- newIORef Map.empty
  let nCompute = length (filter isComputeNode (gNodes g))
  return
    CUDAExecState
      { cesCtx = ctxFp,
        cesInputBufs = IM.fromList inPairs,
        cesScratchBufs = scratches,
        cesOutputBufs = outBufs,
        cesGraphEligible = nCompute >= 4,
        cesGraphCache = gCache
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
  type NativeRepr CUDA = D
  data BackendState CUDA e = CUDABackendState
    { cbsEntryPtr :: !(FunPtr RawCUDAEntryFn),
      cbsEntry :: !RawCUDAEntryFn,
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
    (entryPtr, entryFn) <- compileAndLoadCUDAWithPtr jitCfg srcCu
    constBufs <- mapM (uploadConstVec rt) (gConsts optG)
    execSt <- allocExecState rt optG mp outSzs elemBytes
    stVar <- newMVar execSt
    return
      ( srcCu,
        CUDABackendState
          { cbsEntryPtr = entryPtr,
            cbsEntry = entryFn,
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

  backendCreateNative _ = create

  backendRunNativeInto _ doSync plan inputs mutOuts =
    runDeviceNIntoBufsWithSync doSync plan inputs (map someMutDeviceTensorBuf mutOuts)

  backendRunHostIntoPtrs _ g outSzs cbs inputs outPtrs = do
    let rt = cbsRuntime cbs
        elemBytes = cbsElemBytes cbs
        outBytesList = map (* elemBytes) outSzs
        outRaws = map castPtr outPtrs
    validateHostInputs "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs" g inputs
    unless (length outPtrs == length outSzs) $
      error $
        "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs: output pointer count mismatch (expected "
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
                    "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs: output buffer "
                      ++ show outIdx
                      ++ " overlaps input slot "
                      ++ show slot
                      ++ " (in-place aliasing is disallowed; use a separate mutable output buffer)"
          forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(otherIdx, otherRaw, otherBytes) ->
            when (outIdx < otherIdx && rangesOverlap outRaw outBytes otherRaw otherBytes) $
              error $
                "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs: output buffer "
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
                checkCUDA rt "runHostNIntoPtrs.H2D" rc
            withDeviceBufList "CUDAPlan.outputs" (cesOutputBufs execSt) $ \outDevPtrs -> do
              launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs False
              forM_ (zip3 outRaws outDevPtrs outBytesList) $ \(outRaw, outDevPtr, outBytes) ->
                when (outBytes > 0) $ do
                  rcD2H <- rtMemcpyD2HAsync rt outRaw outDevPtr (fromIntegral outBytes) streamPtr
                  checkCUDA rt "runHostNIntoPtrs.D2H" rcD2H
              rcSync <- rtCtxSync rt ctxPtr
              checkCUDA rt "runHostNIntoPtrs.sync" rcSync

  backendSync plan = do
    let cbs = planBackendState plan
    withMVar (cbsState cbs) $ \execSt ->
      withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
        rc <- rtCtxSync (cbsRuntime cbs) ctxPtr
        checkCUDA (cbsRuntime cbs) "syncPlan" rc

-- ============================================================================
-- Zero-Copy GPU-Resident Execution & CUDA Graph Capture Cache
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

validateDeviceInputs :: String -> Graph -> [SomeTensor D e] -> IO ()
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
        declaredSz = someTensorDeclaredSize inp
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

-- | Execute GPU-resident plan using cached CUDA Graph replay when eligible
-- (call #1 warms up cuBLAS workspaces; call #2 captures & launches; calls #3+ replay in 1 API call).
launchDeviceWithGraphCache ::
  BackendState CUDA e ->
  CUDAExecState ->
  ([Word64], [Word64]) ->
  [Ptr ()] ->
  [Ptr ()] ->
  Bool ->
  IO ()
launchDeviceWithGraphCache cbs execSt key inDevPtrs outDevPtrs doSync
  | not (cesGraphEligible execSt) =
      launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync
  | otherwise = do
      let rt = cbsRuntime cbs
      cache <- readIORef (cesGraphCache execSt)
      case Map.lookup key cache of
        Just (GraphCaptured graphFp) ->
          withForeignPtr (cesCtx execSt) $ \ctxPtr ->
            withForeignPtr graphFp $ \gPtr -> do
              rc <- rtGraphLaunch rt ctxPtr gPtr
              checkCUDA rt "graphLaunch" rc
              when doSync $ do
                rcSync <- rtCtxSync rt ctxPtr
                checkCUDA rt "streamSynchronize" rcSync
        Just GraphDisabled ->
          launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync
        Just GraphWarming ->
          -- cuBLAS/runtime warmed on previous call; capture & instantiate atomically in one C FFI frame
          withForeignPtr (cesCtx execSt) $ \ctxPtr ->
            alloca $ \pExec -> do
              rcCap <-
                withDeviceBufList "CUDAPlan.consts" (cbsConstBufs cbs) $ \constPtrs ->
                  withDeviceBufList "CUDAPlan.scratch" (cesScratchBufs execSt) $ \scratchPtrs ->
                    withPtrArrayOrNull inDevPtrs $ \inArr ->
                      withPtrArrayOrNull constPtrs $ \cArr ->
                        withPtrArrayOrNull scratchPtrs $ \sArr ->
                          withPtrArrayOrNull outDevPtrs $ \outArr ->
                            rtGraphCapture rt ctxPtr (cbsEntryPtr cbs) inArr cArr sArr outArr pExec
              if rcCap == 0
                then do
                  execPtr <- peek pExec
                  graphFp <- newForeignPtr (rtGraphDestroyFinalizer rt) execPtr
                  writeIORef (cesGraphCache execSt) (Map.insert key (GraphCaptured graphFp) (trimGraphCache cache))
                  withForeignPtr graphFp $ \gPtr -> do
                    rcLaunch <- rtGraphLaunch rt ctxPtr gPtr
                    checkCUDA rt "graphLaunch" rcLaunch
                  when doSync $ do
                    rcSync <- rtCtxSync rt ctxPtr
                    checkCUDA rt "streamSynchronize" rcSync
                else do
                  writeIORef (cesGraphCache execSt) (Map.insert key GraphDisabled (trimGraphCache cache))
                  launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync
        Nothing -> do
          -- First invocation for this buffer binding: run directly to warm cuBLAS workspaces
          launchWithDevicePtrs cbs execSt inDevPtrs outDevPtrs doSync
          writeIORef (cesGraphCache execSt) (Map.insert key GraphWarming (trimGraphCache cache))
  where
    trimGraphCache m = if Map.size m >= 8 then Map.deleteMin m else m

runDeviceNIntoBufsWithSync ::
  Bool ->
  Plan CUDA ins out e ->
  [SomeTensor D e] ->
  [DeviceBuf] ->
  IO ()
runDeviceNIntoBufsWithSync doSync plan inputs outBufs = do
  let g = planGraph plan
      expectedSzs = planOutputSizes plan
      cbs = planBackendState plan
  validateDeviceInputs "Data.Tensor.Compiler.CUDA.runInto" g inputs
  unless (length outBufs == length expectedSzs) $
    error $
      "Data.Tensor.Compiler.CUDA.runInto: output buffer count mismatch (expected "
        ++ show (length expectedSzs)
        ++ ", got "
        ++ show (length outBufs)
        ++ ")"
  forM_ (zip3 [0 :: Int ..] expectedSzs outBufs) $ \(outIdx, expected, outBuf) ->
    unless (dbElemCount outBuf == expected) $
      error $
        "Data.Tensor.Compiler.CUDA.runInto: output "
          ++ show outIdx
          ++ " Tensor (Mut D) length mismatch (expected "
          ++ show expected
          ++ ", got "
          ++ show (dbElemCount outBuf)
          ++ ")"
  let inBufs = map someDeviceTensorBuf inputs
  withMVar (cbsState cbs) $ \execSt ->
    withDeviceBufList "Data.Tensor.Compiler.CUDA.runInto.input" inBufs $ \inDevPtrs ->
      withDeviceBufList "Data.Tensor.Compiler.CUDA.runInto.output" outBufs $ \outDevPtrs -> do
        forM_ (zip3 [0 :: Int ..] outDevPtrs outBufs) $ \(outIdx, outDevPtr, outBuf) -> do
          forM_ (zip [0 :: Int ..] (zip inDevPtrs inBufs)) $ \(slot, (inPtr, inBuf)) ->
            when (rangesOverlap outDevPtr (dbBytes outBuf) inPtr (dbBytes inBuf)) $
              error $
                "Data.Tensor.Compiler.CUDA.runInto: output Tensor (Mut D) "
                  ++ show outIdx
                  ++ " aliases input slot "
                  ++ show slot
                  ++ " (in-place aliasing is disallowed; use a separate mutable output buffer)"
          forM_ (zip3 [0 :: Int ..] outDevPtrs outBufs) $ \(otherIdx, otherPtr, otherBuf) ->
            when (outIdx < otherIdx && rangesOverlap outDevPtr (dbBytes outBuf) otherPtr (dbBytes otherBuf)) $
              error $
                "Data.Tensor.Compiler.CUDA.runInto: output Tensor (Mut D) "
                  ++ show outIdx
                  ++ " aliases output Tensor (Mut D) "
                  ++ show otherIdx
                  ++ " (aliasing between distinct outputs is disallowed)"
        let key = (map dbId inBufs, map dbId outBufs)
        launchDeviceWithGraphCache cbs execSt key inDevPtrs outDevPtrs doSync
