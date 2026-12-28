{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.Compiler.Backend
  ( -- * Backend Typeclass (with Associated 'NativeRepr') & Compiled Plan
    Backend (..),
    Plan (..),

    -- * Re-exported Storage Tree & Lifecycle Abstractions
    (:&) (..),
    SomeTensor (..),
    SomeMutTensor (..),
    SomeTensorS,
    SymbolicInputs (..),
    SymbolicOutputs (..),
    Compilable (..),
    RunParam (..),
    ShapeTree (..),
    newMutTree,
    newMutTreeDyn,
    freezeTree,
    unsafeFreezeTree,
    thawTree,
    freeMutTree,
    freeTree,
    zeroTree,
    withMut,
    withMutDyn,
    create,
    createDyn,
    iterateMut,
    TensorTree (..),
    TensorTreeRepr,
    zeroRecord,
    envConfig,

    -- * Polymorphic Multi-Backend Compilation & Codegen
    emitOn,
    emitOnWith,
    compileOn,
    compileOnWith,
    compileRawOn,
    compileRawOnWith,
    computeOn,
    computeOnWith,
    clonePlan,

    -- * Polymorphic Execution (Native Storage via 'NativeRepr' & Explicit Cross-Bus Host)
    Runnable (..),
    RunFn,
    RunIntoFn,
    run,
    runInto,
    runIntoAsync,
    syncPlan,
    runHost,
    runHostInto,
    runN,
    runNInto,
    runNIntoAsync,
    runHostN,
    runHostNInto,
    runHostNIntoPtrs,
  )
where

import Control.Monad (forM_, unless)
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.Kind (Type)
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Compiler.SymDim
import Data.Tensor.Source (Mut, TensorRepr)
import Data.Tensor.Source.Storable (S)
import Data.Tensor.Symbolic.Internal (SomeTensorE (..))
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

-- | Compiled execution plan parameterized by backend tag @b@,
-- input shape-trees @ins@, output shape-tree @out@, and scalar element type @e@.
data Plan (b :: Type) (ins :: [Type]) out e = Plan
  { planGraph :: !Graph,
    planMemoryPlan :: !MemoryPlan,
    planStats :: !OptStats,
    planSource :: !String,
    planOutputSizes :: ![Int],
    planOutputShapes :: ![[SymDim]],
    planBackendState :: !(BackendState b e)
  }

resolvePlanOutputShapes ::
  String ->
  Plan b ins out e ->
  [(String, Int)] ->
  [(Int, [Int])] ->
  (IntMap Int, [Int], [[Int]], [Int])
resolvePlanOutputShapes caller p explicitDims slotShapes =
  let (dimEnv, dimVals) = unifyGraphInputs caller (planGraph p) explicitDims slotShapes
      outShapes = [map (evalSymDim dimEnv) sds | sds <- planOutputShapes p]
      outSizes = map product outShapes
   in (dimEnv, dimVals, outShapes, outSizes)

-- | Compilation and execution interface implemented by each HTensor backend ('CPU', 'CUDA').
-- Associated 'NativeRepr' (@NativeRepr CPU = S@, @NativeRepr CUDA = D@) ensures 'run' and
-- 'runInto' execute directly on each backend's native memory without implicit PCIe transfers.
class (TensorRepr (NativeRepr b), TensorRepr (Mut (NativeRepr b))) => Backend (b :: Type) where
  type NativeRepr b :: Type
  data BackendState b e

  backendCostModel :: CostModel
  backendCostModel = defaultCostModel

  backendEmitGraphWith :: CompileConfig -> Graph -> MemoryPlan -> String

  backendResolveConfig :: Maybe CompileConfig -> IO CompileConfig

  backendBuildState ::
    (TensorScalar e) =>
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    [Int] ->
    IO (String, BackendState b e)

  backendCloneState ::
    (Storable e) =>
    Graph ->
    MemoryPlan ->
    [Int] ->
    BackendState b e ->
    IO (BackendState b e)

  -- | Allocate a mutable native output tree of the given runtime output shapes, run the action, and zero-copy freeze it.
  backendCreateNative ::
    (ShapeTree out, TensorScalar e) =>
    [[Int]] ->
    (TreeVal (Mut (NativeRepr b)) out e -> IO ()) ->
    IO (TreeVal (NativeRepr b) out e)

  -- | Execute directly on the backend's 'NativeRepr' buffers (@doSync = False@ enables async stream enqueue on GPU).
  backendRunNativeInto ::
    (TensorScalar e) =>
    Bool ->
    Plan b ins out e ->
    [(String, Int)] ->
    [SomeTensor (NativeRepr b) e] ->
    [SomeMutTensor (NativeRepr b) e] ->
    IO ()

  -- | Execute from host 'S' inputs into caller-provided host output pointers (explicit cross-bus path on GPU).
  backendRunHostIntoPtrs ::
    (Storable e) =>
    Graph ->
    MemoryPlan ->
    [[SymDim]] ->
    BackendState b e ->
    [(String, Int)] ->
    [SomeTensor S e] ->
    [Ptr e] ->
    IO ()

  -- | Synchronize any pending asynchronous work on the plan's execution stream (no-op on synchronous backends).
  backendSync :: Plan b ins out e -> IO ()
  backendSync _ = return ()

-- | Emit backend source code for any 0..N argument HOAS function or symbolic output tree using 'defaultConfig'.
emitOn ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f)) =>
  f ->
  String
emitOn = emitOnWith @b defaultConfig

-- | Emit backend source code for any 0..N argument HOAS function or symbolic output tree with an explicit 'CompileConfig'.
emitOnWith ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f)) =>
  CompileConfig ->
  f ->
  String
emitOnWith cfg f =
  let rawG = lowerTensors (toSymbolicOutputsFn 0 f)
      (optG, mp, _stats) = optimizeGraphWithCost cfg (backendCostModel @b) rawG
   in backendEmitGraphWith @b cfg optG mp

compileOutputsOnWithMaybe ::
  forall b ins out e.
  (Backend b, TensorScalar e) =>
  Maybe CompileConfig ->
  [SomeTensorE e] ->
  IO (Plan b ins out e)
compileOutputsOnWithMaybe mCfg arrs = do
  cfg <- backendResolveConfig @b mCfg
  let rawG = lowerTensors arrs
      (optG, mp, stats) = optimizeGraphWithCost cfg (backendCostModel @b) rawG
      hints = graphHintMap cfg optG
      outNodes = findOutputNodes optG
      outShapeExprs = map nodeDims outNodes
      outSzs = [evalSymDimHint hints defaultDimHint (nodeSize n) | n <- outNodes]
  (src, st) <- backendBuildState @b cfg optG mp outSzs
  return
    Plan
      { planGraph = optG,
        planMemoryPlan = mp,
        planStats = stats,
        planSource = src,
        planOutputSizes = outSzs,
        planOutputShapes = outShapeExprs,
        planBackendState = st
      }

compileRawOn ::
  forall b ins t.
  (Backend b, SymbolicOutputs t, TensorScalar (SymOutElem t)) =>
  t ->
  IO (Plan b ins (SymOutTree t) (SymOutElem t))
compileRawOn out = compileOutputsOnWithMaybe @b Nothing (toSymbolicOutputs out)

compileRawOnWith ::
  forall b ins t.
  (Backend b, SymbolicOutputs t, TensorScalar (SymOutElem t)) =>
  CompileConfig ->
  t ->
  IO (Plan b ins (SymOutTree t) (SymOutElem t))
compileRawOnWith cfg out = compileOutputsOnWithMaybe @b (Just cfg) (toSymbolicOutputs out)

-- | Compile a 0..N argument symbolic HOAS expression (single, tuple, @(:&)@, or 'Generic' HKD outputs)
-- for backend @b@ (e.g. @compileOn \@CUDA@).
compileOn ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f)) =>
  f ->
  IO (Plan b (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileOn f = compileOutputsOnWithMaybe @b Nothing (toSymbolicOutputsFn 0 f)

-- | Compile a 0..N argument symbolic HOAS expression for backend @b@ with an explicit 'CompileConfig'.
compileOnWith ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f)) =>
  CompileConfig ->
  f ->
  IO (Plan b (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileOnWith cfg f = compileOutputsOnWithMaybe @b (Just cfg) (toSymbolicOutputsFn 0 f)

-- | Create an independent concurrent execution instance of a compiled 'Plan'
-- sharing compiled code and immutable constants, with fresh per-instance execution state.
clonePlan :: forall b ins out e. (Backend b, Storable e) => Plan b ins out e -> IO (Plan b ins out e)
clonePlan p = do
  st' <- backendCloneState (planGraph p) (planMemoryPlan p) (planOutputSizes p) (planBackendState p)
  return p {planBackendState = st'}

-- | Synchronize any pending 'runIntoAsync' work on this plan.
syncPlan :: (Backend b) => Plan b ins out e -> IO ()
syncPlan = backendSync

-- | Low-level host execution writing directly into caller-provided host output pointers.
runHostNIntoPtrs ::
  forall b ins out e.
  (Backend b, Storable e) =>
  Plan b ins out e ->
  [SomeTensor S e] ->
  [Ptr e] ->
  IO ()
runHostNIntoPtrs p =
  backendRunHostIntoPtrs (planGraph p) (planMemoryPlan p) (planOutputShapes p) (planBackendState p) []

runHostNIntoPtrsWithDims ::
  forall b ins out e.
  (Backend b, Storable e) =>
  Plan b ins out e ->
  [(String, Int)] ->
  [SomeTensor S e] ->
  [Ptr e] ->
  IO ()
runHostNIntoPtrsWithDims p =
  backendRunHostIntoPtrs (planGraph p) (planMemoryPlan p) (planOutputShapes p) (planBackendState p)

-- | Execute a 'Plan' in-place on a dynamic list of native 'SomeTensor' inputs into mutable native output tree.
runNInto ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  TreeVal (Mut (NativeRepr b)) out e ->
  IO ()
runNInto p = runNIntoWithDims True p []

-- | Asynchronous stream variant of 'runNInto' (pair with 'syncPlan').
runNIntoAsync ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  TreeVal (Mut (NativeRepr b)) out e ->
  IO ()
runNIntoAsync p = runNIntoWithDims False p []

runNIntoWithDims ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Bool ->
  Plan b ins out e ->
  [(String, Int)] ->
  [SomeTensor (NativeRepr b) e] ->
  TreeVal (Mut (NativeRepr b)) out e ->
  IO ()
runNIntoWithDims doSync p explicitDims inputs mutOut =
  backendRunNativeInto doSync p explicitDims inputs (toMutTreeOutputs mutOut)

-- | Execute a 'Plan' on a dynamic list of native 'SomeTensor' inputs, allocating fresh native outputs.
runN ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  IO (TreeVal (NativeRepr b) out e)
runN p = runNWithDims p []

runNWithDims ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [(String, Int)] ->
  [SomeTensor (NativeRepr b) e] ->
  IO (TreeVal (NativeRepr b) out e)
runNWithDims p explicitDims inputs = do
  let g = planGraph p
      expected = gNumInputs g
  unless (length inputs >= expected) $
    error $
      "Data.Tensor.Compiler.Backend.runN: expected at least "
        ++ show expected
        ++ " inputs, got "
        ++ show (length inputs)
  let slotShapes = [(slot, someTensorDeclaredDims (inputs !! slot)) | slot <- IM.keys (gInputShapes g)]
      (_, _, outShapes, _) = resolvePlanOutputShapes "Data.Tensor.Compiler.Backend.runN" p explicitDims slotShapes
  backendCreateNative @b outShapes (runNIntoWithDims True p explicitDims inputs)

-- | Execute any 'Plan' in-place on host 'S' inputs and mutable host @Tensor (Mut S)@ outputs.
runHostNInto ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [SomeTensor S e] ->
  TreeVal (Mut S) out e ->
  IO ()
runHostNInto p = runHostNIntoWithDims p []

runHostNIntoWithDims ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [(String, Int)] ->
  [SomeTensor S e] ->
  TreeVal (Mut S) out e ->
  IO ()
runHostNIntoWithDims p explicitDims inputs mutOut = do
  (dimEnv, _) <- resolveHostInputs "Data.Tensor.Compiler.Backend.runHostNInto" (planGraph p) explicitDims inputs
  let expectedSzs = [product (map (evalSymDim dimEnv) sds) | sds <- planOutputShapes p]
  withMutHostPtrs (toMutTreeOutputs mutOut) $ \lenPtrs -> do
    unless (length lenPtrs == length expectedSzs) $
      error $
        "Data.Tensor.Compiler.Backend.runHostNInto: output count mismatch (expected "
          ++ show (length expectedSzs)
          ++ ", got "
          ++ show (length lenPtrs)
          ++ ")"
    forM_ (zip3 [0 :: Int ..] expectedSzs lenPtrs) $ \(k, expected, (actual, _)) ->
      unless (actual == expected) $
        error $
          "Data.Tensor.Compiler.Backend.runHostNInto: output "
            ++ show k
            ++ " mutable buffer length mismatch (expected "
            ++ show expected
            ++ ", got "
            ++ show actual
            ++ ")"
    runHostNIntoPtrsWithDims p explicitDims inputs (map snd lenPtrs)

-- | Execute any 'Plan' on host 'S' inputs, allocating fresh host 'Tensor S' outputs
-- (explicitly transferring across PCIe when @b ~ CUDA@).
runHostN ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [SomeTensor S e] ->
  IO (TreeVal S out e)
runHostN p = runHostNWithDims p []

runHostNWithDims ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [(String, Int)] ->
  [SomeTensor S e] ->
  IO (TreeVal S out e)
runHostNWithDims p explicitDims inputs = do
  (dimEnv, _) <- resolveHostInputs "Data.Tensor.Compiler.Backend.runHostN" (planGraph p) explicitDims inputs
  let outShapes = [map (evalSymDim dimEnv) sds | sds <- planOutputShapes p]
  createDyn outShapes (runHostNIntoWithDims p explicitDims inputs)

type family RunFn (r :: Type) (ins :: [Type]) (out :: Type) (e :: Type) :: Type where
  RunFn r '[] out e = IO (TreeVal r out e)
  RunFn r (s ': ss) out e = RunParamVal r s e -> RunFn r ss out e

type family RunIntoFn (r :: Type) (ins :: [Type]) (out :: Type) (e :: Type) :: Type where
  RunIntoFn r '[] out e = TreeVal (Mut r) out e -> IO ()
  RunIntoFn r (s ': ss) out e = RunParamVal r s e -> RunIntoFn r ss out e

-- | Unified variadic execution class across all backends, storage representations,
-- tensor trees, and runtime 'DimArg' symbolic dimension parameters.
class Runnable (ins :: [Type]) where
  runNativeGo ::
    (Backend b, ShapeTree out, TensorScalar e) =>
    Plan b anyIns out e ->
    ([(String, Int)], [SomeTensor (NativeRepr b) e]) ->
    RunFn (NativeRepr b) ins out e
  runNativeIntoGo ::
    (Backend b, ShapeTree out, TensorScalar e) =>
    Bool ->
    Plan b anyIns out e ->
    ([(String, Int)], [SomeTensor (NativeRepr b) e]) ->
    RunIntoFn (NativeRepr b) ins out e
  runHostGo ::
    (Backend b, ShapeTree out, Storable e) =>
    Plan b anyIns out e ->
    ([(String, Int)], [SomeTensor S e]) ->
    RunFn S ins out e
  runHostIntoGo ::
    (Backend b, ShapeTree out, Storable e) =>
    Plan b anyIns out e ->
    ([(String, Int)], [SomeTensor S e]) ->
    RunIntoFn S ins out e

instance Runnable '[] where
  runNativeGo p (dimsRev, accRev) = runNWithDims p (reverse dimsRev) (reverse accRev)
  runNativeIntoGo doSync p (dimsRev, accRev) = runNIntoWithDims doSync p (reverse dimsRev) (reverse accRev)
  runHostGo p (dimsRev, accRev) = runHostNWithDims p (reverse dimsRev) (reverse accRev)
  runHostIntoGo p (dimsRev, accRev) = runHostNIntoWithDims p (reverse dimsRev) (reverse accRev)

instance (RunParam s, Runnable ss) => Runnable (s ': ss) where
  runNativeGo p acc x = runNativeGo @ss p (collectRunParam @s x acc)
  runNativeIntoGo doSync p acc x = runNativeIntoGo @ss doSync p (collectRunParam @s x acc)
  runHostGo p acc x = runHostGo @ss p (collectRunParam @s x acc)
  runHostIntoGo p acc x = runHostIntoGo @ss p (collectRunParam @s x acc)

-- | Execute a compiled 'Plan' on its backend's native storage ('Tensor S' on 'CPU',
-- zero-copy VRAM-resident 'Tensor D' on 'CUDA').
run ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunFn (NativeRepr b) ins out e
run p = runNativeGo @ins p ([], [])

-- | Execute a compiled 'Plan' in-place into pre-allocated mutable native buffers
-- (@Tensor (Mut S)@ on 'CPU', @Tensor (Mut D)@ with automatic CUDA Graph replay on 'CUDA').
runInto ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunIntoFn (NativeRepr b) ins out e
runInto p = runNativeIntoGo @ins True p ([], [])

-- | Asynchronous stream-enqueued variant of 'runInto' (pair with 'syncPlan').
runIntoAsync ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunIntoFn (NativeRepr b) ins out e
runIntoAsync p = runNativeIntoGo @ins False p ([], [])

-- | Explicitly execute any compiled 'Plan' ('CPU' or 'CUDA') on host 'Tensor S' tensors
-- (performing H2D -> GPU -> D2H transfers when @b ~ CUDA@).
runHost ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  RunFn S ins out e
runHost p = runHostGo @ins p ([], [])

-- | Explicitly execute any compiled 'Plan' ('CPU' or 'CUDA') into mutable host @Tensor (Mut S)@ buffers.
runHostInto ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  RunIntoFn S ins out e
runHostInto p = runHostIntoGo @ins p ([], [])

-- | Compile and immediately evaluate a closed symbolic tensor or output tree on backend @b@,
-- returning host 'Tensor S' results.
computeOn ::
  forall b t.
  (Backend b, SymbolicOutputs t, ShapeTree (SymOutTree t), TensorScalar (SymOutElem t)) =>
  t ->
  IO (TreeVal S (SymOutTree t) (SymOutElem t))
computeOn out = do
  p <- compileRawOn @b @'[] out
  runHostN p []

-- | Compile and immediately evaluate a closed symbolic tensor or output tree on backend @b@ with an explicit 'CompileConfig'.
computeOnWith ::
  forall b t.
  (Backend b, SymbolicOutputs t, ShapeTree (SymOutTree t), TensorScalar (SymOutElem t)) =>
  CompileConfig ->
  t ->
  IO (TreeVal S (SymOutTree t) (SymOutElem t))
computeOnWith cfg out = do
  p <- compileRawOnWith @b @'[] cfg out
  runHostN p []
