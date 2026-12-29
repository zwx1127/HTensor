{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE TypeFamilies #-}

-- | Modular function-level execution plan composition:
--
--   * __Compile-Once Layer Stacking & Activation Checkpointing__ ('CheckpointBlock',
--     'CheckpointBlockCtx'): compiles a single reusable forward 'Plan' and single-layer
--     reverse-mode 'vjp' 'Plan' in \(O(1)\) time independent of network depth \(L\),
--     checkpointing only compact layer-boundary activations while recomputing intra-block
--     intermediates on the fly with ping-pong double-buffered cotangent slots and
--     deterministic GPU memory cleanup.
--   * __Composable Custom VJP Stages__ ('CustomVjp', 'composeCustomVjp', '(>>>:)',
--     'mkCustomVjp', 'planCustomVjpOn'): Conal-Elliott-style pullback morphisms over
--     host ('S') or device ('Data.Tensor.Compiler.CUDA.D') tensors, seamlessly composing
--     compiled HTensor plans, activation-checkpointed stacks, and zero-copy external
--     C / CUDA / cuBLAS / FlashAttention FFI kernels without polluting the core SSA IR.
module Data.Tensor.Compose
  ( -- * Compile-Once Activation-Checkpointed Block Stacks
    CheckpointBlock (..),
    CheckpointBlockCtx (..),
    compileCheckpointBlock,
    compileCheckpointBlockWith,
    compileCheckpointBlockOn,
    compileCheckpointBlockOnWith,
    compileCheckpointBlockCtx,
    compileCheckpointBlockCtxWith,
    compileCheckpointBlockCtxOn,
    compileCheckpointBlockCtxOnWith,
    runStackedForward,
    runStackedForwardCtx,
    runStackedVjpCheckpointed,
    runStackedVjpCheckpointedCtx,

    -- * Zero-Allocation Reusable Checkpointing Workspace (CUDA Graph Eligible)
    CheckpointWorkspace,
    newCheckpointWorkspace,
    freeCheckpointWorkspace,
    withCheckpointWorkspace,
    runStackedVjpCheckpointedWith,
    runStackedVjpCheckpointedCtxWith,

    -- * Composable Function-Level Custom VJP / Pullback Stages
    CustomVjp (..),
    composeCustomVjp,
    (>>>:),
    mkCustomVjp,
    planCustomVjp,
    planCustomVjpOn,
    stackedCheckpointCustomVjp,
    stackedCheckpointCtxCustomVjp,
  )
where

import Control.Exception (bracket, finally, onException)
import Control.Monad (forM, forM_)
import Data.IORef (IORef, modifyIORef', newIORef, readIORef, writeIORef)
import Data.Tensor.AD (DiffTree, vjp)
import Data.Tensor.Compiler.Backend
import Data.Tensor.Compiler.CPU (CPU)
import Data.Tensor.Compiler.Common (someTensorDeclaredDims)
import Data.Tensor.Compiler.IR (CompileConfig (..), TensorScalar, setMaxCudaGraphs)
import Data.Tensor.Source (Mut, MutableRepr)
import Foreign.Storable (Storable)

-- ============================================================================
-- Compile-Once Activation-Checkpointed Block Stacks (O(1) Compile Time)
-- ============================================================================

-- | Reusable compiled forward + single-layer VJP plans with per-layer non-differentiable
-- context @cTree@ (e.g. a per-layer stateless Philox PRNG seed 'Data.Tensor.Linear.Base.Scalar'
-- for zero-mask-memory 'Data.Tensor.NN.dropout' recomputation!).
data CheckpointBlockCtx b cTree pTree aTree e = CheckpointBlockCtx
  { cbcFwdPlan :: !(Plan b '[] aTree e),
    cbcBwdPlan :: !(Plan b '[] (pTree, aTree) e)
  }

-- | Reusable compiled forward + single-layer VJP plans for a homogeneous layer stack
-- @(params, activation) -> activation@.
data CheckpointBlock b pTree aTree e = CheckpointBlock
  { cbFwdPlan :: !(Plan b '[] aTree e),
    cbBwdPlan :: !(Plan b '[] (pTree, aTree) e)
  }

-- | Compile a differentiable layer block @pSym -> aSym -> aSym@ once on 'CPU' using 'defaultConfig'.
compileCheckpointBlock ::
  forall pSym aSym pTree aTree e.
  ( SymbolicInputs pSym,
    SymbolicInputs aSym,
    DiffTree pSym,
    DiffTree aSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  (pSym -> aSym -> aSym) ->
  IO (CheckpointBlock CPU pTree aTree e)
compileCheckpointBlock = compileCheckpointBlockOn @CPU

-- | Compile a differentiable layer block on 'CPU' with an explicit 'CompileConfig'.
compileCheckpointBlockWith ::
  forall pSym aSym pTree aTree e.
  ( SymbolicInputs pSym,
    SymbolicInputs aSym,
    DiffTree pSym,
    DiffTree aSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  CompileConfig ->
  (pSym -> aSym -> aSym) ->
  IO (CheckpointBlock CPU pTree aTree e)
compileCheckpointBlockWith = compileCheckpointBlockOnWith @CPU

-- | Compile a differentiable layer block @pSym -> aSym -> aSym@ once for backend @b@ ('CPU' or 'Data.Tensor.Compiler.CUDA.CUDA').
compileCheckpointBlockOn ::
  forall b pSym aSym pTree aTree e.
  ( Backend b,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    DiffTree pSym,
    DiffTree aSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  (pSym -> aSym -> aSym) ->
  IO (CheckpointBlock b pTree aTree e)
compileCheckpointBlockOn stepFn = do
  cfg <- backendResolveConfig @b Nothing
  compileCheckpointBlockOnWith @b cfg stepFn

-- | Compile a differentiable layer block for backend @b@ with an explicit 'CompileConfig'.
compileCheckpointBlockOnWith ::
  forall b pSym aSym pTree aTree e.
  ( Backend b,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    DiffTree pSym,
    DiffTree aSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  CompileConfig ->
  (pSym -> aSym -> aSym) ->
  IO (CheckpointBlock b pTree aTree e)
compileCheckpointBlockOnWith cfg stepFn = do
  let cfg' =
        if maxCudaGraphs cfg > 0 && maxCudaGraphs cfg < 64
          then setMaxCudaGraphs 64 cfg
          else cfg
      (pSym, k1) = mkSymbolicInputs @pSym 0
      (aSym, k2) = mkSymbolicInputs @aSym k1
      (dOutSym, _) = mkSymbolicInputs @aSym k2
      fwdSym = stepFn pSym aSym
      (_, (dPSym, dASym)) = vjp (uncurry stepFn) (pSym, aSym) dOutSym
  fwdP <- compileRawOnWith @b @'[] cfg' fwdSym
  bwdP <- compileRawOnWith @b @'[] cfg' (dPSym, dASym)
  return CheckpointBlock {cbFwdPlan = fwdP, cbBwdPlan = bwdP}

-- | Compile a context-carrying differentiable block @cSym -> pSym -> aSym -> aSym@ on 'CPU'
-- (e.g. @cSym ~ Scalar E e@ for per-layer stateless Dropout seeds).
compileCheckpointBlockCtx ::
  forall cSym pSym aSym cTree pTree aTree e.
  ( SymbolicInputs cSym,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    SymbolicOutputs cSym,
    DiffTree pSym,
    DiffTree aSym,
    cTree ~ SymOutTree cSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  (cSym -> pSym -> aSym -> aSym) ->
  IO (CheckpointBlockCtx CPU cTree pTree aTree e)
compileCheckpointBlockCtx = compileCheckpointBlockCtxOn @CPU

-- | Compile a context-carrying differentiable block on 'CPU' with an explicit 'CompileConfig'.
compileCheckpointBlockCtxWith ::
  forall cSym pSym aSym cTree pTree aTree e.
  ( SymbolicInputs cSym,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    SymbolicOutputs cSym,
    DiffTree pSym,
    DiffTree aSym,
    cTree ~ SymOutTree cSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  CompileConfig ->
  (cSym -> pSym -> aSym -> aSym) ->
  IO (CheckpointBlockCtx CPU cTree pTree aTree e)
compileCheckpointBlockCtxWith = compileCheckpointBlockCtxOnWith @CPU

-- | Compile a context-carrying differentiable block once for backend @b@.
compileCheckpointBlockCtxOn ::
  forall b cSym pSym aSym cTree pTree aTree e.
  ( Backend b,
    SymbolicInputs cSym,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    SymbolicOutputs cSym,
    DiffTree pSym,
    DiffTree aSym,
    cTree ~ SymOutTree cSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  (cSym -> pSym -> aSym -> aSym) ->
  IO (CheckpointBlockCtx b cTree pTree aTree e)
compileCheckpointBlockCtxOn stepFn = do
  cfg <- backendResolveConfig @b Nothing
  compileCheckpointBlockCtxOnWith @b cfg stepFn

-- | Compile a context-carrying differentiable block for backend @b@ with an explicit 'CompileConfig'.
compileCheckpointBlockCtxOnWith ::
  forall b cSym pSym aSym cTree pTree aTree e.
  ( Backend b,
    SymbolicInputs cSym,
    SymbolicInputs pSym,
    SymbolicInputs aSym,
    SymbolicOutputs cSym,
    DiffTree pSym,
    DiffTree aSym,
    cTree ~ SymOutTree cSym,
    pTree ~ SymOutTree pSym,
    aTree ~ SymOutTree aSym,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    SymOutElem pSym ~ e,
    SymOutElem aSym ~ e,
    TensorScalar e,
    Floating e
  ) =>
  CompileConfig ->
  (cSym -> pSym -> aSym -> aSym) ->
  IO (CheckpointBlockCtx b cTree pTree aTree e)
compileCheckpointBlockCtxOnWith cfg stepFn = do
  let cfg' =
        if maxCudaGraphs cfg > 0 && maxCudaGraphs cfg < 64
          then setMaxCudaGraphs 64 cfg
          else cfg
      (cSym, k1) = mkSymbolicInputs @cSym 0
      (pSym, k2) = mkSymbolicInputs @pSym k1
      (aSym, k3) = mkSymbolicInputs @aSym k2
      (dOutSym, _) = mkSymbolicInputs @aSym k3
      fwdSym = stepFn cSym pSym aSym
      (_, (dPSym, dASym)) = vjp (uncurry (stepFn cSym)) (pSym, aSym) dOutSym
  fwdP <- compileRawOnWith @b @'[] cfg' fwdSym
  bwdP <- compileRawOnWith @b @'[] cfg' (dPSym, dASym)
  return CheckpointBlockCtx {cbcFwdPlan = fwdP, cbcBwdPlan = bwdP}

-- | Zero-allocation double-buffered inference across an \(L\)-layer stack using only 2 activation buffers.
runStackedForward ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlock b pTree aTree e ->
  [TreeVal (NativeRepr b) pTree e] ->
  TreeVal (NativeRepr b) aTree e ->
  IO (TreeVal (NativeRepr b) aTree e)
runStackedForward blk layerParams x0 =
  runStackedForwardList (cbFwdPlan blk) (map toTreeInputs layerParams) x0

-- | Zero-allocation double-buffered inference across an \(L\)-layer context-carrying stack.
runStackedForwardCtx ::
  forall b cTree pTree aTree e.
  ( Backend b,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlockCtx b cTree pTree aTree e ->
  [(TreeVal (NativeRepr b) cTree e, TreeVal (NativeRepr b) pTree e)] ->
  TreeVal (NativeRepr b) aTree e ->
  IO (TreeVal (NativeRepr b) aTree e)
runStackedForwardCtx blk layerCtxParams x0 =
  runStackedForwardList
    (cbcFwdPlan blk)
    [toTreeInputs c ++ toTreeInputs p | (c, p) <- layerCtxParams]
    x0

runStackedForwardList ::
  forall b aTree e.
  ( Backend b,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  Plan b '[] aTree e ->
  [[SomeTensor (NativeRepr b) e]] ->
  TreeVal (NativeRepr b) aTree e ->
  IO (TreeVal (NativeRepr b) aTree e)
runStackedForwardList _ [] x0 = thawTree x0 >>= unsafeFreezeTree
runStackedForwardList fwdPlan (p0 : psRest) x0 =
  let actShapes = map someTensorDeclaredDims (toTreeInputs x0)
   in withMutDyn @(NativeRepr b) @aTree @e actShapes $ \bufA ->
        withMutDyn @(NativeRepr b) @aTree @e actShapes $ \bufB -> do
          runNIntoAsync fwdPlan (p0 ++ toTreeInputs x0) bufA
          let loop [] curIsA = do
                syncPlan fwdPlan
                if curIsA then freezeTree bufA else freezeTree bufB
              loop (pNext : rest) curIsA = do
                curView <- if curIsA then unsafeFreezeTree bufA else unsafeFreezeTree bufB
                let dst = if curIsA then bufB else bufA
                runNIntoAsync fwdPlan (pNext ++ toTreeInputs curView) dst
                loop rest (not curIsA)
          loop psRest True

-- | Run an \(L\)-layer stack with Activation Checkpointing:
--
--   1. Forward pass saves only the \(L\) compact layer-boundary activations @[x_0 .. x_{L-1}]@
--      (reusing intra-block scratch memory across all layers).
--   2. Invokes @topHeadAndLossVjp x_L@ on the final output @x_L@ to obtain @(auxResult, dX_L)@
--      (for example @(lossAndHeadGrads, dX_L)@).
--   3. Backward pass traverses layers \(L-1 \dots 0\) using ping-pong double-buffered
--      cotangent slots, recomputing each layer's intra-block activations on the fly and
--      deterministically freeing all internal boundary checkpoints @[x_1 .. x_L]@ on exit.
--
-- Returns @(auxResult, [dParams_0 .. dParams_{L-1}], dX_0)@.
runStackedVjpCheckpointed ::
  forall b pTree aTree e res.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlock b pTree aTree e ->
  [TreeVal (NativeRepr b) pTree e] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpCheckpointed blk layerParams =
  runStackedVjpImpl
    (cbFwdPlan blk)
    (cbBwdPlan blk)
    [([] :: [SomeTensor (NativeRepr b) e], p) | p <- layerParams]

-- | Context-carrying variant of 'runStackedVjpCheckpointed' (e.g. passing per-layer Philox
-- Dropout seeds so backward recomputation regenerates the exact forward dropout mask with zero mask storage).
runStackedVjpCheckpointedCtx ::
  forall b cTree pTree aTree e res.
  ( Backend b,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlockCtx b cTree pTree aTree e ->
  [(TreeVal (NativeRepr b) cTree e, TreeVal (NativeRepr b) pTree e)] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpCheckpointedCtx blk layerCtxParams =
  runStackedVjpImpl
    (cbcFwdPlan blk)
    (cbcBwdPlan blk)
    [(toTreeInputs c, p) | (c, p) <- layerCtxParams]

runStackedVjpImpl ::
  forall b pTree aTree e res.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  Plan b '[] aTree e ->
  Plan b '[] (pTree, aTree) e ->
  [([SomeTensor (NativeRepr b) e], TreeVal (NativeRepr b) pTree e)] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpImpl _ _ [] x0 topFn = do
  (res, dX0) <- topFn x0
  return (res, [], dX0)
runStackedVjpImpl fwdPlan bwdPlan layers x0 topFn = do
  allocRef <- newIORef ([] :: [TreeVal (NativeRepr b) aTree e])
  let freeInternal = do
        xs <- readIORef allocRef
        forM_ xs freeTree
  ( do
      let fwdLoop [] curAct revSaved = return (curAct, reverse revSaved)
          fwdLoop ((cIns, pVal) : rest) curAct revSaved = do
            nextAct <- runN fwdPlan (cIns ++ toTreeInputs pVal ++ toTreeInputs curAct)
            modifyIORef' allocRef (nextAct :)
            fwdLoop rest nextAct ((cIns, pVal, curAct) : revSaved)
      (xL, savedFwd) <- fwdLoop layers x0 []
      (res, dXL) <- topFn xL
      let actShapes = map someTensorDeclaredDims (toTreeInputs x0)
      (paramGrads, dX0) <-
        withMutDyn @(NativeRepr b) @aTree @e actShapes $ \cotA ->
          withMutDyn @(NativeRepr b) @aTree @e actShapes $ \cotB -> do
            let bwdLoop [] _ _ _ =
                  error "Data.Tensor.Compose.runStackedVjpCheckpointed: unreachable empty backward stack"
                bwdLoop ((cIns, pVal, savedAct) : rest) curCot useA gradAcc = do
                  let pShapes = map someTensorDeclaredDims (toTreeInputs pVal)
                      dstCot = if useA then cotA else cotB
                  dp <- allocAndRunLayerBwd pShapes dstCot (cIns ++ toTreeInputs pVal ++ toTreeInputs savedAct ++ toTreeInputs curCot)
                  case rest of
                    [] -> do
                      finalDX0 <- freezeTree dstCot
                      return (dp : gradAcc, finalDX0)
                    _ -> do
                      nextCotView <- unsafeFreezeTree dstCot
                      bwdLoop rest nextCotView (not useA) (dp : gradAcc)
            bwdLoop (reverse savedFwd) dXL True []
      return (res, paramGrads, dX0)
    )
    `finally` freeInternal
  where
    allocAndRunLayerBwd ::
      [[Int]] ->
      TreeVal (Mut (NativeRepr b)) aTree e ->
      [SomeTensor (NativeRepr b) e] ->
      IO (TreeVal (NativeRepr b) pTree e)
    allocAndRunLayerBwd pShapes dstCot bwdInputs = do
      mutDP <- newMutTreeDyn @(NativeRepr b) @pTree @e pShapes
      ( do
          runNInto bwdPlan bwdInputs (mutDP, dstCot)
          unsafeFreezeTree mutDP
        )
        `onException` freeMutTree mutDP

-- ============================================================================
-- Zero-Allocation Reusable Checkpointing Workspace (Stream-Pipelined + CUDA Graphs)
-- ============================================================================

data CheckpointWsState b pTree aTree e = CheckpointWsState
  { cwsActShapes :: ![[Int]],
    cwsParamShapes :: ![[[Int]]],
    cwsActSlots :: ![(TreeVal (Mut (NativeRepr b)) aTree e, TreeVal (NativeRepr b) aTree e)],
    cwsCotA :: !(TreeVal (Mut (NativeRepr b)) aTree e, TreeVal (NativeRepr b) aTree e),
    cwsCotB :: !(TreeVal (Mut (NativeRepr b)) aTree e, TreeVal (NativeRepr b) aTree e),
    cwsGradSlots :: ![(TreeVal (Mut (NativeRepr b)) pTree e, TreeVal (NativeRepr b) pTree e)]
  }

-- | Reusable pre-allocated memory pool for multi-step activation-checkpointed training:
--
--   * Reuses boundary activation buffers, ping-pong cotangent buffers, and per-layer
--     gradient trees in-place across training steps with zero @cudaMalloc@ / @cudaFree@ overhead
--     (automatically resizing if dynamic runtime sequence/batch dimensions change).
--   * Keeps buffer identities stable across steps so every forward and backward layer invocation
--     captures and replays as a single stream-pipelined CUDA Graph on GPU.
--   * Returned gradient views @([dParams_0 .. dParams_{L-1}], dX_0)@ borrow directly from the
--     workspace (valid until the next step on the same workspace or workspace release).
newtype CheckpointWorkspace b pTree aTree e
  = CheckpointWorkspace (IORef (Maybe (CheckpointWsState b pTree aTree e)))

-- | Create an empty lazy 'CheckpointWorkspace' (pair with 'freeCheckpointWorkspace',
-- or prefer exception-safe 'withCheckpointWorkspace').
newCheckpointWorkspace :: IO (CheckpointWorkspace b pTree aTree e)
newCheckpointWorkspace = CheckpointWorkspace <$> newIORef Nothing

freeWsState ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWsState b pTree aTree e ->
  IO ()
freeWsState st = do
  forM_ (cwsActSlots st) (freeMutTree . fst)
  freeMutTree (fst (cwsCotA st))
  freeMutTree (fst (cwsCotB st))
  forM_ (cwsGradSlots st) (freeMutTree . fst)

-- | Deterministically release all native host/GPU buffers owned by a 'CheckpointWorkspace'.
freeCheckpointWorkspace ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWorkspace b pTree aTree e ->
  IO ()
freeCheckpointWorkspace (CheckpointWorkspace ref) = do
  mSt <- readIORef ref
  writeIORef ref Nothing
  case mSt of
    Nothing -> return ()
    Just st -> freeWsState st

-- | Scoped bracket allocating a reusable 'CheckpointWorkspace' for a training loop and
-- deterministically freeing all device/host buffers upon completion or exception.
withCheckpointWorkspace ::
  forall b pTree aTree e r.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  (CheckpointWorkspace b pTree aTree e -> IO r) ->
  IO r
withCheckpointWorkspace = bracket newCheckpointWorkspace freeCheckpointWorkspace

ensureWorkspaceState ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWorkspace b pTree aTree e ->
  [[Int]] ->
  [[[Int]]] ->
  IO (CheckpointWsState b pTree aTree e)
ensureWorkspaceState ws@(CheckpointWorkspace ref) actShapes paramShapes = do
  mSt <- readIORef ref
  case mSt of
    Just st
      | cwsActShapes st == actShapes && cwsParamShapes st == paramShapes ->
          return st
    _ -> do
      freeCheckpointWorkspace ws
      actTracker <- newIORef ([] :: [TreeVal (Mut (NativeRepr b)) aTree e])
      gradTracker <- newIORef ([] :: [TreeVal (Mut (NativeRepr b)) pTree e])
      let cleanupPartial = do
            as <- readIORef actTracker
            gs <- readIORef gradTracker
            forM_ as freeMutTree
            forM_ gs freeMutTree
          allocActPair = do
            m <- newMutTreeDyn @(NativeRepr b) @aTree @e actShapes
            modifyIORef' actTracker (m :)
            v <- unsafeFreezeTree m
            return (m, v)
          allocGradPair pSh = do
            m <- newMutTreeDyn @(NativeRepr b) @pTree @e pSh
            modifyIORef' gradTracker (m :)
            v <- unsafeFreezeTree m
            return (m, v)
      ( do
          actSlots <- forM paramShapes (const allocActPair)
          cotA <- allocActPair
          cotB <- allocActPair
          gradSlots <- forM paramShapes allocGradPair
          let newSt =
                CheckpointWsState
                  { cwsActShapes = actShapes,
                    cwsParamShapes = paramShapes,
                    cwsActSlots = actSlots,
                    cwsCotA = cotA,
                    cwsCotB = cotB,
                    cwsGradSlots = gradSlots
                  }
          writeIORef ref (Just newSt)
          return newSt
        )
        `onException` cleanupPartial

-- | Zero-allocation stream-pipelined variant of 'runStackedVjpCheckpointed' backed by a
-- reusable 'CheckpointWorkspace'. Do not call 'freeTree' on the returned gradient views;
-- they are owned and reused by the workspace and freed automatically by 'withCheckpointWorkspace'.
runStackedVjpCheckpointedWith ::
  forall b pTree aTree e res.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWorkspace b pTree aTree e ->
  CheckpointBlock b pTree aTree e ->
  [TreeVal (NativeRepr b) pTree e] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpCheckpointedWith ws blk layerParams =
  runStackedVjpWithWorkspaceImpl
    ws
    (cbFwdPlan blk)
    (cbBwdPlan blk)
    [([] :: [SomeTensor (NativeRepr b) e], p) | p <- layerParams]

-- | Zero-allocation stream-pipelined context-carrying variant of 'runStackedVjpCheckpointedCtx'
-- backed by a reusable 'CheckpointWorkspace'.
runStackedVjpCheckpointedCtxWith ::
  forall b cTree pTree aTree e res.
  ( Backend b,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWorkspace b pTree aTree e ->
  CheckpointBlockCtx b cTree pTree aTree e ->
  [(TreeVal (NativeRepr b) cTree e, TreeVal (NativeRepr b) pTree e)] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpCheckpointedCtxWith ws blk layerCtxParams =
  runStackedVjpWithWorkspaceImpl
    ws
    (cbcFwdPlan blk)
    (cbcBwdPlan blk)
    [(toTreeInputs c, p) | (c, p) <- layerCtxParams]

runStackedVjpWithWorkspaceImpl ::
  forall b pTree aTree e res.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointWorkspace b pTree aTree e ->
  Plan b '[] aTree e ->
  Plan b '[] (pTree, aTree) e ->
  [([SomeTensor (NativeRepr b) e], TreeVal (NativeRepr b) pTree e)] ->
  TreeVal (NativeRepr b) aTree e ->
  (TreeVal (NativeRepr b) aTree e -> IO (res, TreeVal (NativeRepr b) aTree e)) ->
  IO (res, [TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
runStackedVjpWithWorkspaceImpl _ _ _ [] x0 topFn = do
  (res, dX0) <- topFn x0
  return (res, [], dX0)
runStackedVjpWithWorkspaceImpl ws fwdPlan bwdPlan layers x0 topFn = do
  let actShapes = map someTensorDeclaredDims (toTreeInputs x0)
      paramShapes = [map someTensorDeclaredDims (toTreeInputs pVal) | (_, pVal) <- layers]
  st <- ensureWorkspaceState ws actShapes paramShapes
  let fwdLoop [] [] _ curAct revSaved = do
        syncPlan fwdPlan
        return (curAct, revSaved)
      fwdLoop ((cIns, pVal) : lRest) ((mutAct, viewAct) : aRest) gRest curAct revSaved = do
        case gRest of
          (gSlot : gs) -> do
            runNIntoAsync fwdPlan (cIns ++ toTreeInputs pVal ++ toTreeInputs curAct) mutAct
            fwdLoop lRest aRest gs viewAct ((cIns, pVal, curAct, gSlot) : revSaved)
          [] -> error "Data.Tensor.Compose.runStackedVjpCheckpointedWith: workspace grad slot mismatch"
      fwdLoop _ _ _ _ _ =
        error "Data.Tensor.Compose.runStackedVjpCheckpointedWith: workspace activation slot mismatch"
  (xL, revSavedLayers) <- fwdLoop layers (cwsActSlots st) (cwsGradSlots st) x0 []
  (res, dXL) <- topFn xL
  let (mutCotA, viewCotA) = cwsCotA st
      (mutCotB, viewCotB) = cwsCotB st
      bwdLoop [] _ _ _ =
        error "Data.Tensor.Compose.runStackedVjpCheckpointedWith: unreachable empty backward stack"
      bwdLoop ((cIns, pVal, savedAct, (mutDP, viewDP)) : rest) curCot useA gradAcc = do
        let (dstMutCot, dstViewCot) = if useA then (mutCotA, viewCotA) else (mutCotB, viewCotB)
        runNIntoAsync
          bwdPlan
          (cIns ++ toTreeInputs pVal ++ toTreeInputs savedAct ++ toTreeInputs curCot)
          (mutDP, dstMutCot)
        case rest of
          [] -> do
            syncPlan bwdPlan
            return (viewDP : gradAcc, dstViewCot)
          _ ->
            bwdLoop rest dstViewCot (not useA) (viewDP : gradAcc)
  (paramGrads, dX0) <- bwdLoop revSavedLayers dXL True []
  return (res, paramGrads, dX0)

-- ============================================================================
-- Composable Function-Level Custom VJP / Pullback Stages
-- ============================================================================

-- | Composable reverse-mode differentiable stage from @a@ (cotangent @da@)
-- to @b@ (cotangent @db@), returning the primal output @b@ alongside its
-- linear pullback closure @db -> IO da@.
newtype CustomVjp a da b db = CustomVjp
  { runCustomVjp :: a -> IO (b, db -> IO da)
  }

infixr 1 >>>:

-- | Sequential composition of two 'CustomVjp' stages (forward left-to-right, pullback right-to-left).
{-# INLINE (>>>:) #-}
(>>>:) :: CustomVjp a da b db -> CustomVjp b db c dc -> CustomVjp a da c dc
(>>>:) = composeCustomVjp

-- | Sequential composition of two 'CustomVjp' stages.
composeCustomVjp :: CustomVjp a da b db -> CustomVjp b db c dc -> CustomVjp a da c dc
composeCustomVjp (CustomVjp f) (CustomVjp g) = CustomVjp $ \x -> do
  (y, pullF) <- f x
  (z, pullG) <- g y
  return (z, \dz -> pullG dz >>= pullF)

-- | Construct a 'CustomVjp' stage from an arbitrary IO / FFI forward action
-- (e.g. calling an external C / Rust / CUDA / cuBLAS / FlashAttention kernel via
-- 'Data.Tensor.Source.Storable.unsafeWithTensor' or 'Data.Tensor.Compiler.CUDA.unsafeWithDeviceTensor'
-- + 'Data.Tensor.Compiler.CUDA.withPlanStream') and its custom backward pullback,
-- running @cleanupSaved@ deterministically once the pullback completes.
mkCustomVjp ::
  -- | Custom forward action returning @(output, savedResiduals)@
  (a -> IO (b, saved)) ->
  -- | Custom backward pullback @(savedResiduals -> dOut -> IO dIn)@
  (saved -> db -> IO da) ->
  -- | Cleanup action for @savedResiduals@ (executed deterministically after pullback)
  (saved -> IO ()) ->
  CustomVjp a da b db
mkCustomVjp fwdIO bwdIO cleanupSaved = CustomVjp $ \x -> do
  (y, saved) <- fwdIO x
  let pullback dy = bracket (pure saved) cleanupSaved (\s -> bwdIO s dy)
  return (y, pullback)

-- | Compile any symbolic HTensor function @symA -> symB@ on 'CPU' into a 'CustomVjp' stage.
planCustomVjp ::
  forall symA symB aTree bTree ea eb.
  ( SymbolicInputs symA,
    SymbolicInputs symB,
    DiffTree symA,
    DiffTree symB,
    aTree ~ SymOutTree symA,
    bTree ~ SymOutTree symB,
    ShapeTree aTree,
    ShapeTree bTree,
    SymOutElem symA ~ ea,
    SymOutElem symB ~ eb,
    TensorScalar ea,
    Floating ea,
    TensorScalar eb,
    Floating eb
  ) =>
  (symA -> symB) ->
  IO
    ( CustomVjp
        (TreeVal (NativeRepr CPU) aTree ea)
        (TreeVal (NativeRepr CPU) aTree ea)
        (TreeVal (NativeRepr CPU) bTree eb)
        (TreeVal (NativeRepr CPU) bTree eb)
    )
planCustomVjp = planCustomVjpOn @CPU

-- | Compile any symbolic HTensor function @symA -> symB@ on backend @b@ ('CPU' or 'Data.Tensor.Compiler.CUDA.CUDA')
-- into a composable 'CustomVjp' stage (including cross-precision @ea /= eb@ stages!).
planCustomVjpOn ::
  forall b symA symB aTree bTree ea eb.
  ( Backend b,
    SymbolicInputs symA,
    SymbolicInputs symB,
    DiffTree symA,
    DiffTree symB,
    aTree ~ SymOutTree symA,
    bTree ~ SymOutTree symB,
    ShapeTree aTree,
    ShapeTree bTree,
    SymOutElem symA ~ ea,
    SymOutElem symB ~ eb,
    TensorScalar ea,
    Floating ea,
    TensorScalar eb,
    Floating eb
  ) =>
  (symA -> symB) ->
  IO
    ( CustomVjp
        (TreeVal (NativeRepr b) aTree ea)
        (TreeVal (NativeRepr b) aTree ea)
        (TreeVal (NativeRepr b) bTree eb)
        (TreeVal (NativeRepr b) bTree eb)
    )
planCustomVjpOn fn = do
  cfg <- backendResolveConfig @b Nothing
  let (aSym, k1) = mkSymbolicInputs @symA 0
      (dBSym, _) = mkSymbolicInputs @symB k1
      fwdSym = fn aSym
      (_, dASym) = vjp fn aSym dBSym
  fwdP <- compileRawOnWith @b @'[] cfg fwdSym
  bwdP <- compileRawOnWith @b @'[] cfg dASym
  let retagInputs :: forall a tag. (Storable a) => [SomeTensor (NativeRepr b) a] -> [SomeTensor (NativeRepr b) tag]
      retagInputs =
        map $ \case
          SomeTensor t -> SomeTypedTensor t
          SomeTypedTensor t -> SomeTypedTensor t
  return $ CustomVjp $ \xVal -> do
    let xRaw = toTreeInputs xVal
    yVal <- runN fwdP (retagInputs xRaw)
    let xForBwd = retagInputs xRaw
        pullback dyVal =
          runN bwdP (xForBwd ++ retagInputs (toTreeInputs dyVal))
    return (yVal, pullback)

-- | Lift an \(L\)-layer 'CheckpointBlock' into a composable 'CustomVjp' stage
-- mapping @([params_0 .. params_{L-1}], x_0)@ to @x_L@ with activation-checkpointed pullback.
stackedCheckpointCustomVjp ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlock b pTree aTree e ->
  CustomVjp
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
stackedCheckpointCustomVjp blk =
  stackedCheckpointImpl (cbFwdPlan blk) (cbBwdPlan blk) (\ps -> [([], p) | p <- ps])

-- | Context-carrying variant of 'stackedCheckpointCustomVjp'.
stackedCheckpointCtxCustomVjp ::
  forall b cTree pTree aTree e.
  ( Backend b,
    ShapeTree cTree,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  CheckpointBlockCtx b cTree pTree aTree e ->
  [TreeVal (NativeRepr b) cTree e] ->
  CustomVjp
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
stackedCheckpointCtxCustomVjp blk ctxs =
  stackedCheckpointImpl
    (cbcFwdPlan blk)
    (cbcBwdPlan blk)
    ( \ps ->
        if length ctxs == length ps
          then [(toTreeInputs c, p) | (c, p) <- zip ctxs ps]
          else
            error $
              "Data.Tensor.Compose.stackedCheckpointCtxCustomVjp: context count mismatch (expected "
                ++ show (length ps)
                ++ ", got "
                ++ show (length ctxs)
                ++ ")"
    )

stackedCheckpointImpl ::
  forall b pTree aTree e.
  ( Backend b,
    ShapeTree pTree,
    ShapeTree aTree,
    TensorScalar e,
    MutableRepr (NativeRepr b) e
  ) =>
  Plan b '[] aTree e ->
  Plan b '[] (pTree, aTree) e ->
  ([TreeVal (NativeRepr b) pTree e] -> [([SomeTensor (NativeRepr b) e], TreeVal (NativeRepr b) pTree e)]) ->
  CustomVjp
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    ([TreeVal (NativeRepr b) pTree e], TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
    (TreeVal (NativeRepr b) aTree e)
stackedCheckpointImpl fwdPlan bwdPlan attachCtx = CustomVjp $ \(ps, x0) ->
  case attachCtx ps of
    [] -> do
      y <- thawTree x0 >>= unsafeFreezeTree
      return (y, \dy -> (\dy' -> ([], dy')) <$> (thawTree dy >>= unsafeFreezeTree))
    layers -> do
      allocRef <- newIORef ([] :: [TreeVal (NativeRepr b) aTree e])
      let freeSaved = do
            xs <- readIORef allocRef
            forM_ xs freeTree
          fwdLoop [(_, pLast)] curAct revSaved = do
            let (cLast, _) = last layers
            xL <- runN fwdPlan (cLast ++ toTreeInputs pLast ++ toTreeInputs curAct)
            return (xL, reverse ((cLast, pLast, curAct) : revSaved))
          fwdLoop ((cIns, pVal) : rest) curAct revSaved = do
            nextAct <- runN fwdPlan (cIns ++ toTreeInputs pVal ++ toTreeInputs curAct)
            modifyIORef' allocRef (nextAct :)
            fwdLoop rest nextAct ((cIns, pVal, curAct) : revSaved)
          fwdLoop [] _ _ = error "unreachable"
      (xL, savedFwd) <- fwdLoop layers x0 [] `onException` freeSaved
      let pullback dXL =
            ( do
                let actShapes = map someTensorDeclaredDims (toTreeInputs x0)
                withMutDyn @(NativeRepr b) @aTree @e actShapes $ \cotA ->
                  withMutDyn @(NativeRepr b) @aTree @e actShapes $ \cotB -> do
                    let bwdLoop [] _ _ _ = error "unreachable"
                        bwdLoop ((cIns, pVal, savedAct) : rest) curCot useA gradAcc = do
                          let pShapes = map someTensorDeclaredDims (toTreeInputs pVal)
                              dstCot = if useA then cotA else cotB
                          mutDP <- newMutTreeDyn @(NativeRepr b) @pTree @e pShapes
                          dp <-
                            ( do
                                runNInto bwdPlan (cIns ++ toTreeInputs pVal ++ toTreeInputs savedAct ++ toTreeInputs curCot) (mutDP, dstCot)
                                unsafeFreezeTree mutDP
                              )
                              `onException` freeMutTree mutDP
                          case rest of
                            [] -> do
                              finalDX0 <- freezeTree dstCot
                              return (dp : gradAcc, finalDX0)
                            _ -> do
                              nextCotView <- unsafeFreezeTree dstCot
                              bwdLoop rest nextCotView (not useA) (dp : gradAcc)
                    bwdLoop (reverse savedFwd) dXL True []
            )
              `finally` freeSaved
      return (xL, pullback)
