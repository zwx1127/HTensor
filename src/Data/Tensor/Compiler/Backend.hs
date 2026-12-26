{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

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
    ShapeTree (..),
    newMutTree,
    freezeTree,
    unsafeFreezeTree,
    thawTree,
    freeMutTree,
    freeTree,
    zeroTree,
    withMut,
    create,
    iterateMut,
    TensorTree (..),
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
import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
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
    planBackendState :: !(BackendState b e)
  }

-- | Compilation and execution interface implemented by each HTensor backend ('CPU', 'CUDA').
-- Associated 'NativeRepr' (@NativeRepr CPU = S@, @NativeRepr CUDA = D@) ensures 'run' and
-- 'runInto' execute directly on each backend's native memory without implicit PCIe transfers.
class (TensorRepr (NativeRepr b), TensorRepr (Mut (NativeRepr b))) => Backend (b :: Type) where
  type NativeRepr b :: Type
  data BackendState b e

  backendCostModel :: Proxy b -> CostModel
  backendCostModel _ = defaultCostModel

  backendEmitGraphWith :: Proxy b -> CompileConfig -> Graph -> MemoryPlan -> String

  backendResolveConfig :: Proxy b -> Maybe CompileConfig -> IO CompileConfig

  backendBuildState ::
    (TensorScalar e) =>
    Proxy b ->
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    [Int] ->
    IO (String, BackendState b e)

  backendCloneState ::
    (Storable e) =>
    Proxy b ->
    Graph ->
    MemoryPlan ->
    [Int] ->
    BackendState b e ->
    IO (BackendState b e)

  -- | Allocate a mutable native output tree, run the action, and zero-copy freeze it.
  backendCreateNative ::
    (ShapeTree out, TensorScalar e) =>
    Proxy b ->
    (TreeVal (Mut (NativeRepr b)) out e -> IO ()) ->
    IO (TreeVal (NativeRepr b) out e)

  -- | Execute directly on the backend's 'NativeRepr' buffers (@doSync = False@ enables async stream enqueue on GPU).
  backendRunNativeInto ::
    (TensorScalar e) =>
    Proxy b ->
    Bool ->
    Plan b ins out e ->
    [SomeTensor (NativeRepr b) e] ->
    [SomeMutTensor (NativeRepr b) e] ->
    IO ()

  -- | Execute from host 'S' inputs into caller-provided host output pointers (explicit cross-bus path on GPU).
  backendRunHostIntoPtrs ::
    (Storable e) =>
    Proxy b ->
    Graph ->
    [Int] ->
    BackendState b e ->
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
      (optG, mp, _stats) = optimizeGraphWithCost cfg (backendCostModel (Proxy @b)) rawG
   in backendEmitGraphWith (Proxy @b) cfg optG mp

compileOutputsOnWithMaybe ::
  forall b ins out e.
  (Backend b, TensorScalar e) =>
  Maybe CompileConfig ->
  [SomeTensorE e] ->
  IO (Plan b ins out e)
compileOutputsOnWithMaybe mCfg arrs = do
  cfg <- backendResolveConfig (Proxy @b) mCfg
  let rawG = lowerTensors arrs
      (optG, mp, stats) = optimizeGraphWithCost cfg (backendCostModel (Proxy @b)) rawG
      outSzs = map nodeSize (findOutputNodes optG)
  (src, st) <- backendBuildState (Proxy @b) cfg optG mp outSzs
  return
    Plan
      { planGraph = optG,
        planMemoryPlan = mp,
        planStats = stats,
        planSource = src,
        planOutputSizes = outSzs,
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
  st' <- backendCloneState (Proxy @b) (planGraph p) (planMemoryPlan p) (planOutputSizes p) (planBackendState p)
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
  backendRunHostIntoPtrs (Proxy @b) (planGraph p) (planOutputSizes p) (planBackendState p)

-- | Execute a 'Plan' in-place on a dynamic list of native 'SomeTensor' inputs into mutable native output tree.
runNInto ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  TreeVal (Mut (NativeRepr b)) out e ->
  IO ()
runNInto p inputs mutOut =
  backendRunNativeInto (Proxy @b) True p inputs (toMutTreeOutputs (Proxy @(NativeRepr b)) (Proxy @out) mutOut)

-- | Asynchronous stream variant of 'runNInto' (pair with 'syncPlan').
runNIntoAsync ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  TreeVal (Mut (NativeRepr b)) out e ->
  IO ()
runNIntoAsync p inputs mutOut =
  backendRunNativeInto (Proxy @b) False p inputs (toMutTreeOutputs (Proxy @(NativeRepr b)) (Proxy @out) mutOut)

-- | Execute a 'Plan' on a dynamic list of native 'SomeTensor' inputs, allocating fresh native outputs.
runN ::
  forall b ins out e.
  (Backend b, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  [SomeTensor (NativeRepr b) e] ->
  IO (TreeVal (NativeRepr b) out e)
runN p inputs = backendCreateNative (Proxy @b) (runNInto p inputs)

-- | Execute any 'Plan' in-place on host 'S' inputs and mutable host @Tensor (Mut S)@ outputs.
runHostNInto ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [SomeTensor S e] ->
  TreeVal (Mut S) out e ->
  IO ()
runHostNInto p inputs mutOut =
  withMutHostPtrs (toMutTreeOutputs (Proxy @S) (Proxy @out) mutOut) $ \lenPtrs -> do
    let expectedSzs = planOutputSizes p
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
    runHostNIntoPtrs p inputs (map snd lenPtrs)

-- | Execute any 'Plan' on host 'S' inputs, allocating fresh host 'Tensor S' outputs
-- (explicitly transferring across PCIe when @b ~ CUDA@).
runHostN ::
  forall b ins out e.
  (Backend b, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  [SomeTensor S e] ->
  IO (TreeVal S out e)
runHostN p inputs = create (runHostNInto p inputs)

type family RunFn (r :: Type) (ins :: [Type]) (out :: Type) (e :: Type) :: Type where
  RunFn r '[] out e = IO (TreeVal r out e)
  RunFn r (s ': ss) out e = TreeVal r s e -> RunFn r ss out e

type family RunIntoFn (r :: Type) (ins :: [Type]) (out :: Type) (e :: Type) :: Type where
  RunIntoFn r '[] out e = TreeVal (Mut r) out e -> IO ()
  RunIntoFn r (s ': ss) out e = TreeVal r s e -> RunIntoFn r ss out e

-- | Unified variadic execution class across all backends, storage representations, and tensor trees.
class Runnable (ins :: [Type]) where
  runNativeGo ::
    (Backend b, ShapeTree out, TensorScalar e) =>
    Proxy ins ->
    Plan b anyIns out e ->
    [SomeTensor (NativeRepr b) e] ->
    RunFn (NativeRepr b) ins out e
  runNativeIntoGo ::
    (Backend b, ShapeTree out, TensorScalar e) =>
    Bool ->
    Proxy ins ->
    Plan b anyIns out e ->
    [SomeTensor (NativeRepr b) e] ->
    RunIntoFn (NativeRepr b) ins out e
  runHostGo ::
    (Backend b, ShapeTree out, Storable e) =>
    Proxy ins ->
    Plan b anyIns out e ->
    [SomeTensor S e] ->
    RunFn S ins out e
  runHostIntoGo ::
    (Backend b, ShapeTree out, Storable e) =>
    Proxy ins ->
    Plan b anyIns out e ->
    [SomeTensor S e] ->
    RunIntoFn S ins out e

instance Runnable '[] where
  runNativeGo _ p acc = runN p (reverse acc)
  runNativeIntoGo True _ p acc = runNInto p (reverse acc)
  runNativeIntoGo False _ p acc = runNIntoAsync p (reverse acc)
  runHostGo _ p acc = runHostN p (reverse acc)
  runHostIntoGo _ p acc = runHostNInto p (reverse acc)

instance (ShapeTree s, Runnable ss) => Runnable (s ': ss) where
  runNativeGo (_ :: Proxy (s ': ss)) (p :: Plan b anyIns out e) acc x =
    runNativeGo (Proxy @ss) p (reverse (toTreeInputs (Proxy @(NativeRepr b)) (Proxy @s) x) ++ acc)
  runNativeIntoGo doSync (_ :: Proxy (s ': ss)) (p :: Plan b anyIns out e) acc x =
    runNativeIntoGo doSync (Proxy @ss) p (reverse (toTreeInputs (Proxy @(NativeRepr b)) (Proxy @s) x) ++ acc)
  runHostGo (_ :: Proxy (s ': ss)) p acc x =
    runHostGo (Proxy @ss) p (reverse (toTreeInputs (Proxy @S) (Proxy @s) x) ++ acc)
  runHostIntoGo (_ :: Proxy (s ': ss)) p acc x =
    runHostIntoGo (Proxy @ss) p (reverse (toTreeInputs (Proxy @S) (Proxy @s) x) ++ acc)

-- | Execute a compiled 'Plan' on its backend's native storage ('Tensor S' on 'CPU',
-- zero-copy VRAM-resident 'Tensor D' on 'CUDA').
run ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunFn (NativeRepr b) ins out e
run p = runNativeGo (Proxy @ins) p []

-- | Execute a compiled 'Plan' in-place into pre-allocated mutable native buffers
-- (@Tensor (Mut S)@ on 'CPU', @Tensor (Mut D)@ with automatic CUDA Graph replay on 'CUDA').
runInto ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunIntoFn (NativeRepr b) ins out e
runInto p = runNativeIntoGo True (Proxy @ins) p []

-- | Asynchronous stream-enqueued variant of 'runInto' (pair with 'syncPlan').
runIntoAsync ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, TensorScalar e) =>
  Plan b ins out e ->
  RunIntoFn (NativeRepr b) ins out e
runIntoAsync p = runNativeIntoGo False (Proxy @ins) p []

-- | Explicitly execute any compiled 'Plan' ('CPU' or 'CUDA') on host 'Tensor S' tensors
-- (performing H2D -> GPU -> D2H transfers when @b ~ CUDA@).
runHost ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  RunFn S ins out e
runHost p = runHostGo (Proxy @ins) p []

-- | Explicitly execute any compiled 'Plan' ('CPU' or 'CUDA') into mutable host @Tensor (Mut S)@ buffers.
runHostInto ::
  forall b ins out e.
  (Backend b, Runnable ins, ShapeTree out, Storable e) =>
  Plan b ins out e ->
  RunIntoFn S ins out e
runHostInto p = runHostIntoGo (Proxy @ins) p []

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
