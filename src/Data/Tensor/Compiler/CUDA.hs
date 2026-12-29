{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE OrPatterns #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}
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
    unsafeWithDeviceTensor,
    unsafeWithMutDeviceTensor,

    -- * Stream & cuBLAS FFI Interop
    syncPlan,
    withPlanStream,
    withPlanCuBLAS,
  )
where

import Control.Concurrent.MVar
import Control.Monad (forM, forM_, unless, when, zipWithM)
import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import qualified Data.IntMap.Strict as IM
import qualified Data.Map.Strict as Map
import Data.Tensor.Compiler.Backend
import Data.Tensor.Compiler.CUDA.Codegen (emitCUDAGraphWith)
import Data.Tensor.Compiler.CUDA.Runtime
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph (cudaCostModel)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Compiler.SymDim
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import qualified Data.Vector.Unboxed as U
import Data.Word (Word64)
import Foreign.ForeignPtr (ForeignPtr, newForeignPtr, withForeignPtr)
import Foreign.Marshal.Alloc (alloca)
import Foreign.Ptr (FunPtr, Ptr, castPtr, nullPtr)
import Foreign.Storable (Storable, peek)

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
-- @Vector D@, 'tensorDims', zero-copy 'reshape', 'newMut', 'freeze', 'unsafeFreeze',
-- 'withMut', 'create', and 'iterateMut') while intentionally omitting 'Source'
-- so accidental CPU per-element indexing is rejected at compile time.
data D

checkValidDeviceDims :: forall sh. (TensorShape sh) => String -> [Int] -> U.Vector Int
checkValidDeviceDims caller dims =
  case validateRuntimeDims (shapeSpecs @sh) dims of
    Right valid -> U.fromList valid
    Left err ->
      error $
        caller
          ++ ": invalid runtime dimensions "
          ++ show dims
          ++ " for shape "
          ++ formatSpecs (shapeSpecs @sh)
          ++ " ("
          ++ show err
          ++ ")"

instance TensorRepr D where
  data Tensor D sh e where
    TDevice :: (TensorShape sh) => !(U.Vector Int) -> !CUDARuntime -> !DeviceBuf -> Tensor D sh e

  {-# INLINE tensorDims #-}
  tensorDims (TDevice dimsU _ _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor D sh1 e -> Tensor D sh2 e
  reshape (TDevice d1 rt buf) =
    let d2 = resolveReshapeDims "Data.Tensor.Compiler.CUDA.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TDevice (U.fromList d2) rt buf

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor D sh1 e -> Tensor D sh2 e
  unsafeReshape (TDevice d1 rt buf) =
    let d2 = resolveReshapeDims "Data.Tensor.Compiler.CUDA.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TDevice (U.fromList d2) rt buf

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor D sh1 e -> Tensor D sh2 e
  unsafeCoerceShape dims (TDevice _ rt buf) =
    TDevice (checkValidDeviceDims @sh2 "Data.Tensor.Compiler.CUDA.generalizeShape" dims) rt buf

instance TensorRepr (Mut D) where
  data Tensor (Mut D) sh e where
    TMDevice :: (TensorShape sh) => !(U.Vector Int) -> !CUDARuntime -> !DeviceBuf -> Tensor (Mut D) sh e

  {-# INLINE tensorDims #-}
  tensorDims (TMDevice dimsU _ _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor (Mut D) sh1 e -> Tensor (Mut D) sh2 e
  reshape (TMDevice d1 rt buf) =
    let d2 = resolveReshapeDims "Data.Tensor.Compiler.CUDA.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TMDevice (U.fromList d2) rt buf

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor (Mut D) sh1 e -> Tensor (Mut D) sh2 e
  unsafeReshape (TMDevice d1 rt buf) =
    let d2 = resolveReshapeDims "Data.Tensor.Compiler.CUDA.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TMDevice (U.fromList d2) rt buf

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor (Mut D) sh1 e -> Tensor (Mut D) sh2 e
  unsafeCoerceShape dims (TMDevice _ rt buf) =
    TMDevice (checkValidDeviceDims @sh2 "Data.Tensor.Compiler.CUDA.generalizeShape" dims) rt buf

instance (TensorScalar e) => MutableRepr D e where
  newMut :: forall sh. (Shape sh) => IO (Tensor (Mut D) sh e)
  newMut = do
    rt <- loadCUDARuntime
    let n = shapeSize sh
        elemBytes = dtypeBytes (dtypeOf @e)
    buf <- allocDeviceBuf rt n elemBytes
    return (TMDevice (staticDimsU @sh) rt buf)

  newMutWithDims :: forall sh. (TensorShape sh) => [Int] -> IO (Tensor (Mut D) sh e)
  newMutWithDims dims = do
    let dimsU = checkValidDeviceDims @sh "Data.Tensor.Compiler.CUDA.newMutWithDims" dims
        n = U.product dimsU
        elemBytes = dtypeBytes (dtypeOf @e)
    rt <- loadCUDARuntime
    buf <- allocDeviceBuf rt n elemBytes
    return (TMDevice dimsU rt buf)

  freeze :: forall sh. (TensorShape sh) => Tensor (Mut D) sh e -> IO (Tensor D sh e)
  freeze (TMDevice dimsU rt buf) = do
    bufCopy <- cloneDeviceBuf "Data.Tensor.Compiler.CUDA.freeze" rt buf
    return (TDevice dimsU rt bufCopy)

  unsafeFreeze :: forall sh. (TensorShape sh) => Tensor (Mut D) sh e -> IO (Tensor D sh e)
  unsafeFreeze (TMDevice dimsU rt buf) = do
    assertDeviceBufAlive "Data.Tensor.Compiler.CUDA.unsafeFreeze" buf
    return (TDevice dimsU rt buf)

  thaw :: forall sh. (TensorShape sh) => Tensor D sh e -> IO (Tensor (Mut D) sh e)
  thaw (TDevice dimsU rt buf) = do
    bufCopy <- cloneDeviceBuf "Data.Tensor.Compiler.CUDA.thaw" rt buf
    return (TMDevice dimsU rt bufCopy)

  freeMut :: Tensor (Mut D) sh e -> IO ()
  freeMut (TMDevice _ _ buf) = freeDeviceBuf buf

  freeImm :: Tensor D sh e -> IO ()
  freeImm (TDevice _ _ buf) = freeDeviceBuf buf

  unsafeSliceMutLinear ::
    forall sh shOut.
    (TensorShape sh, TensorShape shOut) =>
    [Int] ->
    Int ->
    Int ->
    Tensor (Mut D) sh e ->
    IO (Tensor (Mut D) shOut e)
  unsafeSliceMutLinear outDims elemOff elemLen (TMDevice _ rt buf) = do
    let dimsU = checkValidDeviceDims @shOut "Data.Tensor.Compiler.CUDA.sliceMut" outDims
        elemBytes = dtypeBytes (dtypeOf @e)
    subBuf <- sliceDeviceBuf "Data.Tensor.Compiler.CUDA.sliceMut" buf elemOff elemLen elemBytes
    return (TMDevice dimsU rt subBuf)

  unsafeSliceImmLinear ::
    forall sh shOut.
    (TensorShape sh, TensorShape shOut) =>
    [Int] ->
    Int ->
    Int ->
    Tensor D sh e ->
    IO (Tensor D shOut e)
  unsafeSliceImmLinear outDims elemOff elemLen (TDevice _ rt buf) = do
    let dimsU = checkValidDeviceDims @shOut "Data.Tensor.Compiler.CUDA.sliceContig" outDims
        elemBytes = dtypeBytes (dtypeOf @e)
    subBuf <- sliceDeviceBuf "Data.Tensor.Compiler.CUDA.sliceContig" buf elemOff elemLen elemBytes
    return (TDevice dimsU rt subBuf)

  copyToMut :: forall sh. (TensorShape sh) => Tensor D sh e -> Tensor (Mut D) sh e -> IO ()
  copyToMut (TDevice srcDimsU rt srcBuf) (TMDevice dstDimsU _ dstBuf) = do
    unless (srcDimsU == dstDimsU) $
      error $
        "Data.Tensor.Compiler.CUDA.copyToMut: shape mismatch (src="
          ++ show (U.toList srcDimsU)
          ++ ", dst="
          ++ show (U.toList dstDimsU)
          ++ ")"
    assertDeviceBufAlive "Data.Tensor.Compiler.CUDA.copyToMut.src" srcBuf
    assertDeviceBufAlive "Data.Tensor.Compiler.CUDA.copyToMut.dst" dstBuf
    when (dbBytes srcBuf > 0) $
      withDeviceBuf "Data.Tensor.Compiler.CUDA.copyToMut.src" srcBuf $ \srcPtr ->
        withDeviceBuf "Data.Tensor.Compiler.CUDA.copyToMut.dst" dstBuf $ \dstPtr -> do
          unless (not (rangesOverlap srcPtr (dbBytes srcBuf) dstPtr (dbBytes dstBuf)) || srcPtr == dstPtr) $
            error "Data.Tensor.Compiler.CUDA.copyToMut: overlapping device slices are disallowed"
          when (srcPtr /= dstPtr) $ do
            rc <- rtMemcpyD2D rt dstPtr srcPtr (fromIntegral (dbBytes srcBuf))
            checkCUDA rt "copyToMut.D2D" rc

instance TensorTree (Tensor D sh e) where
  type AsTree (Tensor D sh e) = Tensor D sh e
  toTree = id
  fromTree = id

instance TensorTree (Tensor (Mut D) sh e) where
  type AsTree (Tensor (Mut D) sh e) = Tensor (Mut D) sh e
  toTree = id
  fromTree = id

instance TensorTreeRepr D

instance TensorTreeRepr (Mut D)

someDeviceTensorBuf :: SomeTensor D e -> DeviceBuf
someDeviceTensorBuf (SomeTensor (TDevice _ _ buf)) = buf
someDeviceTensorBuf (SomeTypedTensor (TDevice _ _ buf)) = buf

someMutDeviceTensorBuf :: SomeMutTensor D e -> DeviceBuf
someMutDeviceTensorBuf (SomeMutTensor (TMDevice _ _ buf)) = buf

-- | Copy a host 'Tensor S' into an existing mutable GPU @Tensor (Mut D)@ (in-place H2D transfer, zero GPU allocation).
copyToDevice :: forall sh e. (TensorShape sh, TensorScalar e) => Tensor S sh e -> Tensor (Mut D) sh e -> IO ()
copyToDevice t (TMDevice dstDimsU rt buf) = do
  let srcDims = tensorDims t
      dstDims = U.toList dstDimsU
      n = product srcDims
      vec = toStorableVector t
  unless (srcDims == dstDims) $
    error $
      "Data.Tensor.Compiler.CUDA.copyToDevice: shape mismatch (host="
        ++ show srcDims
        ++ ", device="
        ++ show dstDims
        ++ ")"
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
copyFromDevice :: forall sh e. (TensorShape sh, TensorScalar e) => Tensor D sh e -> Tensor (Mut S) sh e -> IO ()
copyFromDevice (TDevice srcDimsU rt buf) mt = do
  let srcDims = U.toList srcDimsU
      dstDims = tensorDims mt
      n = product srcDims
      mv = toMStorableVector mt
  unless (srcDims == dstDims) $
    error $
      "Data.Tensor.Compiler.CUDA.copyFromDevice: shape mismatch (device="
        ++ show srcDims
        ++ ", host="
        ++ show dstDims
        ++ ")"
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

uploadSingleTensor :: forall sh e. (TensorShape sh, TensorScalar e) => Tensor S sh e -> IO (Tensor D sh e)
uploadSingleTensor t = createDyn [tensorDims t] (copyToDevice t)

downloadSingleTensor :: forall sh e. (TensorShape sh, TensorScalar e) => Tensor D sh e -> IO (Tensor S sh e)
downloadSingleTensor dt = createDyn [tensorDims dt] (copyFromDevice dt)

-- | Upload a host tensor or heterogeneous tensor tree ('Tensor S', tuple, or @(:&)@ tree)
-- to newly allocated GPU 'Tensor D' buffers.
toDevice ::
  forall tree e.
  (ShapeTree tree, TensorScalar e) =>
  TreeVal S tree e ->
  IO (TreeVal D tree e)
toDevice = mapShapeTreeIO uploadSingleTensor

-- | Download a GPU-resident tensor or heterogeneous tensor tree ('Tensor D', tuple, or @(:&)@ tree)
-- back to host 'Tensor S' buffers.
fromDevice ::
  forall tree e.
  (ShapeTree tree, TensorScalar e) =>
  TreeVal D tree e ->
  IO (TreeVal S tree e)
fromDevice = mapShapeTreeIO downloadSingleTensor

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

-- | Pass the raw GPU device virtual address (@void*@, including any zero-copy slice byte offset)
-- of an immutable 'Tensor D' to an external FFI action while keeping the backing buffer alive.
{-# INLINE unsafeWithDeviceTensor #-}
unsafeWithDeviceTensor :: Tensor D sh e -> (Ptr () -> IO a) -> IO a
unsafeWithDeviceTensor (TDevice _ _ buf) =
  withDeviceBuf "Data.Tensor.Compiler.CUDA.unsafeWithDeviceTensor" buf

-- | Pass the raw GPU device virtual address (@void*@, including any zero-copy slice byte offset)
-- of a mutable @Tensor (Mut D)@ to an external FFI action while keeping the backing buffer alive.
{-# INLINE unsafeWithMutDeviceTensor #-}
unsafeWithMutDeviceTensor :: Tensor (Mut D) sh e -> (Ptr () -> IO a) -> IO a
unsafeWithMutDeviceTensor (TMDevice _ _ buf) =
  withDeviceBuf "Data.Tensor.Compiler.CUDA.unsafeWithMutDeviceTensor" buf

-- | Execute an external CUDA FFI action on a compiled @Plan CUDA@'s exclusive @cudaStream_t@
-- while holding the plan's execution lock.
withPlanStream :: Plan CUDA ins out e -> (Ptr () -> IO a) -> IO a
withPlanStream plan act =
  let cbs = planBackendState plan
      rt = cbsRuntime cbs
   in withMVar (cbsState cbs) $ \execSt ->
        withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
          streamPtr <- rtCtxStream rt ctxPtr
          act streamPtr

-- | Execute an external cuBLAS / CUDA FFI action with @(cublasHandle_t, cudaStream_t)@
-- on a compiled @Plan CUDA@ while holding the plan's execution lock.
withPlanCuBLAS :: Plan CUDA ins out e -> (Ptr () -> Ptr () -> IO a) -> IO a
withPlanCuBLAS plan act =
  let cbs = planBackendState plan
      rt = cbsRuntime cbs
   in withMVar (cbsState cbs) $ \execSt ->
        withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
          handlePtr <- rtCtxHandle rt ctxPtr
          streamPtr <- rtCtxStream rt ctxPtr
          act handlePtr streamPtr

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

type GraphCacheKey = ([Int], Word64, [(Word64, Int)], [(Word64, Int)])

data GraphCacheEntry
  = GraphWarming
  | GraphCaptured !(ForeignPtr ())
  | GraphDisabled

data CUDAExecState = CUDAExecState
  { cesCtx :: !(ForeignPtr ()),
    cesInputBufs :: !(IORef (IM.IntMap DeviceBuf)),
    cesScratchBufs :: !(IORef [DeviceBuf]),
    cesOutputBufs :: !(IORef [DeviceBuf]),
    cesScratchGen :: !(IORef Word64),
    cesGraphEligible :: !Bool,
    cesMaxGraphs :: !Int,
    cesGraphCache :: !(IORef (Map.Map GraphCacheKey GraphCacheEntry))
  }

isComputeNode :: IRNode -> Bool
isComputeNode n = case nodeOp n of
  (OpInput _; OpConst _) -> False
  _ -> not (sdIsZero (nodeSize n))

allocExecState :: CompileConfig -> CUDARuntime -> Graph -> MemoryPlan -> [Int] -> IO CUDAExecState
allocExecState cfg rt g mp outSzs = do
  let hints = graphHintMap cfg g
      outElemBytesList = [dtypeBytes (nodeDType n) | n <- findOutputNodes g]
  ctxFp <- alloca $ \pCtx -> do
    rc <- rtCtxCreate rt pCtx
    checkCUDA rt "allocExecState.ctxCreate" rc
    ctxPtr <- peek pCtx
    newForeignPtr (rtCtxDestroyFinalizer rt) ctxPtr
  inPairs <- forM (IM.toList (gInputShapes g)) $ \(slot, dims) -> do
    let szHint = product (map (evalSymDimHint hints defaultDimHint) dims)
        slotEb = dtypeBytes (gInputDTypes g IM.! slot)
    buf <- allocDeviceBuf rt szHint slotEb
    return (slot, buf)
  scratches <- mapM (\bSz -> allocDeviceBuf rt bSz 1) (mpSlotBytes mp)
  outBufs <- zipWithM (\sz eb -> allocDeviceBuf rt sz eb) outSzs outElemBytesList
  inRef <- newIORef (IM.fromList inPairs)
  scRef <- newIORef scratches
  outRef <- newIORef outBufs
  genRef <- newIORef 0
  gCache <- newIORef Map.empty
  let nCompute = length (filter isComputeNode (gNodes g))
      maxG = maxCudaGraphs cfg
  return
    CUDAExecState
      { cesCtx = ctxFp,
        cesInputBufs = inRef,
        cesScratchBufs = scRef,
        cesOutputBufs = outRef,
        cesScratchGen = genRef,
        cesGraphEligible = nCompute >= 4 && maxG > 0,
        cesMaxGraphs = maxG,
        cesGraphCache = gCache
      }

ensureDeviceBuf :: CUDARuntime -> Ptr () -> Int -> Int -> DeviceBuf -> IO (DeviceBuf, Bool)
ensureDeviceBuf rt ctxPtr elemBytes reqElems curBuf
  | reqElems <= dbElemCount curBuf = return (curBuf, False)
  | otherwise = do
      rcSync <- rtCtxSync rt ctxPtr
      checkCUDA rt "ensureDeviceBuf.sync" rcSync
      let grownElems = max reqElems (dbElemCount curBuf + max 64 (dbElemCount curBuf `quot` 2))
      newBuf <- allocDeviceBuf rt grownElems elemBytes
      freeDeviceBuf curBuf
      return (newBuf, True)

ensureScratchArena :: CUDARuntime -> CUDAExecState -> [Int] -> IO [DeviceBuf]
ensureScratchArena rt execSt reqByteSzs =
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    curBufs <- readIORef (cesScratchBufs execSt)
    pairs <- forM (zip reqByteSzs curBufs) $ \(reqBytes, b) -> ensureDeviceBuf rt ctxPtr 1 reqBytes b
    let newBufs = map fst pairs
    when (any snd pairs) $ do
      writeIORef (cesScratchBufs execSt) newBufs
      gen0 <- readIORef (cesScratchGen execSt)
      writeIORef (cesScratchGen execSt) (gen0 + 1)
    return newBufs

ensureOutputStaging :: CUDARuntime -> CUDAExecState -> [(Int, Int)] -> IO [DeviceBuf]
ensureOutputStaging rt execSt reqSzEbs =
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    curBufs <- readIORef (cesOutputBufs execSt)
    pairs <- forM (zip reqSzEbs curBufs) $ \((req, eb), b) -> ensureDeviceBuf rt ctxPtr eb req b
    let newBufs = map fst pairs
    when (any snd pairs) (writeIORef (cesOutputBufs execSt) newBufs)
    return newBufs

ensureInputStaging :: CUDARuntime -> CUDAExecState -> [(Int, Int, Int)] -> IO (IM.IntMap DeviceBuf)
ensureInputStaging rt execSt slotReqSzEbs =
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    curMap <- readIORef (cesInputBufs execSt)
    let step (mpAcc, grewAcc) (slot, req, eb) =
          case IM.lookup slot mpAcc of
            Just curBuf -> do
              (b', g) <- ensureDeviceBuf rt ctxPtr eb req curBuf
              return (IM.insert slot b' mpAcc, grewAcc || g)
            Nothing -> do
              b' <- allocDeviceBuf rt req eb
              return (IM.insert slot b' mpAcc, True)
    (newMap, grew) <- foldl' (\ioAcc item -> ioAcc >>= (`step` item)) (return (curMap, False)) slotReqSzEbs
    when grew (writeIORef (cesInputBufs execSt) newMap)
    return newMap

uploadConstVec :: CUDARuntime -> ConstVec -> IO DeviceBuf
uploadConstVec rt cv = case cv of
  ConstF16 v -> uploadVec (dtypeBytes F16) v
  ConstBF16 v -> uploadVec (dtypeBytes BF16) v
  ConstF32 v -> uploadVec (dtypeBytes F32) v
  ConstF64 v -> uploadVec (dtypeBytes F64) v
  ConstI64 v -> uploadVec (dtypeBytes I64) v
  where
    uploadVec :: (Storable a) => Int -> VS.Vector a -> IO DeviceBuf
    uploadVec eb v = do
      let n = VS.length v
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
      cbsConfig :: !CompileConfig,
      cbsState :: !(MVar CUDAExecState),
      cbsConstBufs :: ![DeviceBuf]
    }

  backendCostModel = cudaCostModel

  backendEmitGraphWith = emitCUDAGraphWith

  backendResolveConfig = resolveCUDAConfig

  backendBuildState ::
    forall e.
    (TensorScalar e) =>
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    [Int] ->
    IO (String, BackendState CUDA e)
  backendBuildState compileCfg optG mp outSzs = do
    jitCfg <- loadCUDAJitConfig compileCfg
    let srcCu = emitCUDAGraphWith compileCfg optG mp
    rt <- loadCUDARuntime
    (entryPtr, entryFn) <- compileAndLoadCUDAWithPtr jitCfg srcCu
    constBufs <- mapM (uploadConstVec rt) (gConsts optG)
    execSt <- allocExecState compileCfg rt optG mp outSzs
    stVar <- newMVar execSt
    return
      ( srcCu,
        CUDABackendState
          { cbsEntryPtr = entryPtr,
            cbsEntry = entryFn,
            cbsRuntime = rt,
            cbsConfig = compileCfg,
            cbsState = stVar,
            cbsConstBufs = constBufs
          }
      )

  backendCloneState g mp outSzs st = do
    execSt <- allocExecState (cbsConfig st) (cbsRuntime st) g mp outSzs
    stVar <- newMVar execSt
    return st {cbsState = stVar}

  backendCreateNative = createDyn

  backendRunNativeInto doSync plan explicitDims inputs mutOuts =
    runDeviceNIntoBufsWithSync doSync plan explicitDims inputs (map someMutDeviceTensorBuf mutOuts)

  backendRunHostIntoPtrs g mp outShapeExprs cbs explicitDims inputs outPtrs = do
    let rt = cbsRuntime cbs
    (dimEnv, dimValues) <- resolveHostInputs "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs" g explicitDims inputs
    let outSzs = [product (map (evalSymDim dimEnv) sds) | sds <- outShapeExprs]
        outElemBytesList = [dtypeBytes (nodeDType n) | n <- findOutputNodes g]
        reqScratchBytes = evalMemoryPlanSlotBytes dimEnv mp
        slotReqSzEbs =
          [ (slot, product (map (evalSymDim dimEnv) sds), dtypeBytes (gInputDTypes g IM.! slot))
          | (slot, sds) <- IM.toList (gInputShapes g)
          ]
        outSzEbs = zip outSzs outElemBytesList
        outBytesList = zipWith (*) outSzs outElemBytesList
        outRaws = map castPtr outPtrs
    unless (length outPtrs == length outSzs) $
      error $
        "Data.Tensor.Compiler.CUDA.runHostNIntoPtrs: output pointer count mismatch (expected "
          ++ show (length outSzs)
          ++ ", got "
          ++ show (length outPtrs)
          ++ ")"
    withMVar (cbsState cbs) $ \execSt -> do
      inBufMap <- ensureInputStaging rt execSt slotReqSzEbs
      scratchBufs <- ensureScratchArena rt execSt reqScratchBytes
      outStagingBufs <- ensureOutputStaging rt execSt outSzEbs
      withInputPtrs inputs $ \hostInPtrs -> do
        forM_ (zip3 [0 :: Int ..] outRaws outBytesList) $ \(outIdx, outRaw, outBytes) -> do
          forM_ (zip [0 :: Int ..] (zip hostInPtrs inputs)) $ \(slot, (inPtr, inp)) ->
            let inBytes = someTensorActualSize inp * someTensorElemBytes inp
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
          withSlotDevicePtrs "CUDAPlan.inputs" (gNumInputs g) inBufMap $ \inDevPtrs -> do
            forM_ slotReqSzEbs $ \(slot, reqElems, slotEb) -> do
              let nBytes = reqElems * slotEb
              when (nBytes > 0) $ do
                rc <- rtMemcpyH2DAsync rt (inDevPtrs !! slot) (hostInPtrs !! slot) (fromIntegral nBytes) streamPtr
                checkCUDA rt "runHostNIntoPtrs.H2D" rc
            withDeviceBufList "CUDAPlan.outputs" outStagingBufs $ \outDevPtrs -> do
              launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs False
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

resolveDeviceInputs ::
  String ->
  Graph ->
  [(String, Int)] ->
  [SomeTensor D e] ->
  IO (IM.IntMap Int, [Int])
resolveDeviceInputs caller g explicitDims inputs = do
  let expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      caller
        ++ ": expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  let slotShapes =
        [ (slot, someTensorDeclaredDims (inputs !! slot))
        | slot <- IM.keys (gInputShapes g)
        ]
      (dimEnv, dimValues) = unifyGraphInputs caller g explicitDims slotShapes
  forM_ slotShapes $ \(slot, declDims) -> do
    let inp = inputs !! slot
        buf = someDeviceTensorBuf inp
        declSz = product declDims
        actualSz = dbElemCount buf
        expectedEb = dtypeBytes (gInputDTypes g IM.! slot)
    unless (actualSz == declSz) $
      error $
        caller
          ++ ": input slot "
          ++ show slot
          ++ " device buffer size mismatch (declared shape "
          ++ show declDims
          ++ " ["
          ++ show declSz
          ++ " elems], got actual="
          ++ show actualSz
          ++ ")"
    unless (declSz == 0 || dbBytes buf == declSz * expectedEb) $
      error $
        caller
          ++ ": input slot "
          ++ show slot
          ++ " device buffer byte-width mismatch (expected "
          ++ show (declSz * expectedEb)
          ++ " bytes for "
          ++ show (gInputDTypes g IM.! slot)
          ++ ", got "
          ++ show (dbBytes buf)
          ++ " bytes)"
  return (dimEnv, dimValues)

launchWithDevicePtrs ::
  BackendState CUDA e ->
  CUDAExecState ->
  [Int] ->
  [DeviceBuf] ->
  [Ptr ()] ->
  [Ptr ()] ->
  Bool ->
  IO ()
launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs doSync = do
  let rt = cbsRuntime cbs
  withForeignPtr (cesCtx execSt) $ \ctxPtr -> do
    handlePtr <- rtCtxHandle rt ctxPtr
    streamPtr <- rtCtxStream rt ctxPtr
    reduceWsPtr <- rtCtxReduceWs rt ctxPtr
    withDimArrayOrNull dimValues $ \dimArr ->
      withDeviceBufList "CUDAPlan.consts" (cbsConstBufs cbs) $ \constPtrs ->
        withDeviceBufList "CUDAPlan.scratch" scratchBufs $ \scratchPtrs ->
          withPtrArrayOrNull inDevPtrs $ \inArr ->
            withPtrArrayOrNull constPtrs $ \cArr ->
              withPtrArrayOrNull scratchPtrs $ \sArr ->
                withPtrArrayOrNull outDevPtrs $ \outArr -> do
                  rc <- cbsEntry cbs handlePtr streamPtr dimArr inArr cArr sArr outArr reduceWsPtr
                  checkCUDA rt "launch" rc
                  when doSync $ do
                    rcSync <- rtCtxSync rt ctxPtr
                    checkCUDA rt "streamSynchronize" rcSync

-- | Execute GPU-resident plan using shape-keyed cached CUDA Graph replay when eligible
-- (call #1 warms up cuBLAS workspaces; call #2 captures & launches; calls #3+ replay in 1 API call).
launchDeviceWithGraphCache ::
  BackendState CUDA e ->
  CUDAExecState ->
  GraphCacheKey ->
  [Int] ->
  [DeviceBuf] ->
  [Ptr ()] ->
  [Ptr ()] ->
  Bool ->
  IO ()
launchDeviceWithGraphCache cbs execSt key dimValues scratchBufs inDevPtrs outDevPtrs doSync
  | not (cesGraphEligible execSt) =
      launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs doSync
  | otherwise = do
      let rt = cbsRuntime cbs
          maxCap = cesMaxGraphs execSt
          trimGraphCache m = if Map.size m >= maxCap then Map.deleteMin m else m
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
          launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs doSync
        Just GraphWarming ->
          -- cuBLAS/runtime warmed on previous call; capture & instantiate atomically in one C FFI frame
          withForeignPtr (cesCtx execSt) $ \ctxPtr ->
            alloca $ \pExec -> do
              rcCap <-
                withDimArrayOrNull dimValues $ \dimArr ->
                  withDeviceBufList "CUDAPlan.consts" (cbsConstBufs cbs) $ \constPtrs ->
                    withDeviceBufList "CUDAPlan.scratch" scratchBufs $ \scratchPtrs ->
                      withPtrArrayOrNull inDevPtrs $ \inArr ->
                        withPtrArrayOrNull constPtrs $ \cArr ->
                          withPtrArrayOrNull scratchPtrs $ \sArr ->
                            withPtrArrayOrNull outDevPtrs $ \outArr ->
                              rtGraphCapture rt ctxPtr (cbsEntryPtr cbs) dimArr inArr cArr sArr outArr pExec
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
                  launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs doSync
        Nothing -> do
          -- First invocation for this shape+buffer binding: run directly to warm cuBLAS workspaces
          launchWithDevicePtrs cbs execSt dimValues scratchBufs inDevPtrs outDevPtrs doSync
          writeIORef (cesGraphCache execSt) (Map.insert key GraphWarming (trimGraphCache cache))

runDeviceNIntoBufsWithSync ::
  Bool ->
  Plan CUDA ins out e ->
  [(String, Int)] ->
  [SomeTensor D e] ->
  [DeviceBuf] ->
  IO ()
runDeviceNIntoBufsWithSync doSync plan explicitDims inputs outBufs = do
  let g = planGraph plan
      mp = planMemoryPlan plan
      cbs = planBackendState plan
      rt = cbsRuntime cbs
  (dimEnv, dimValues) <- resolveDeviceInputs "Data.Tensor.Compiler.CUDA.runInto" g explicitDims inputs
  let expectedSzs = [product (map (evalSymDim dimEnv) sds) | sds <- planOutputShapes plan]
      reqScratchBytes = evalMemoryPlanSlotBytes dimEnv mp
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
  withMVar (cbsState cbs) $ \execSt -> do
    scratchBufs <- ensureScratchArena rt execSt reqScratchBytes
    scratchGen <- readIORef (cesScratchGen execSt)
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
        let bufKey b = (dbId b, dbByteOffset b)
            key = (dimValues, scratchGen, map bufKey inBufs, map bufKey outBufs)
        launchDeviceWithGraphCache cbs execSt key dimValues scratchBufs inDevPtrs outDevPtrs doSync
