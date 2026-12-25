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
  ( -- * Backend Typeclass & Abstract Compiled Plan
    Backend (..),
    Plan,
    planGraph,
    planMemoryPlan,
    planStats,
    planSource,
    planOutputSize,
    planOutputSizes,
    planBackendState,

    -- * Re-exported Compilation & Host Input/Output Abstractions
    SomeTensorS (..),
    SymbolicOutputs (..),
    Compilable (..),
    HostOutputs (..),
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

    -- * Polymorphic Host Execution (Single & Multi-Output Across All Backends)
    Runnable (..),
    RunFn,
    RunIntoFn,
    run,
    runInto,
    runN,
    runNInto,
    runNIntoPtr,
    runNIntoPtrs,
    runNMulti,
    runNMultiInto,
  )
where

import Control.Monad (forM_, unless)
import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.EGraph
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic (E)
import Data.Tensor.Symbolic.Internal (SomeTensorE (..))
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

-- | Abstract compiled execution plan parameterized by backend tag @b@,
-- input shapes @ins@, output shape/tree @out@, and scalar element type @e@.
data Plan (b :: Type) (ins :: [Type]) out e = Plan
  { planGraph :: !Graph,
    planMemoryPlan :: !MemoryPlan,
    planStats :: !OptStats,
    planSource :: !String,
    planOutputSizes :: ![Int],
    planBackendState :: !(BackendState b e)
  }

-- | Primary (first) output element count (backwards-compatible single-output accessor).
planOutputSize :: Plan b ins out e -> Int
planOutputSize p = case planOutputSizes p of
  (sz : _) -> sz
  [] -> 0

-- | Compilation and execution interface implemented by each HTensor backend (e.g. 'CPU', 'CUDA').
class Backend (b :: Type) where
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

  backendRunNIntoPtrs ::
    (Storable e) =>
    Proxy b ->
    Graph ->
    [Int] ->
    BackendState b e ->
    [SomeTensorS e] ->
    [Ptr e] ->
    IO ()

-- | Emit backend source code for a symbolic tensor expression using 'defaultConfig'.
emitOn :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => Tensor E sh e -> String
emitOn = emitOnWith @b defaultConfig

-- | Emit backend source code for a symbolic tensor expression with an explicit 'CompileConfig'.
emitOnWith :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
emitOnWith cfg arr =
  let (optG, mp, _stats) = optimizeGraphWithCost cfg (backendCostModel (Proxy @b)) (lowerTensor arr)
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
  forall b ins sh e.
  (Backend b, TensorScalar e, Shape sh) =>
  Tensor E sh e ->
  IO (Plan b ins sh e)
compileRawOn arr = compileOutputsOnWithMaybe @b Nothing [SomeTensorE arr]

compileRawOnWith ::
  forall b ins sh e.
  (Backend b, TensorScalar e, Shape sh) =>
  CompileConfig ->
  Tensor E sh e ->
  IO (Plan b ins sh e)
compileRawOnWith cfg arr = compileOutputsOnWithMaybe @b (Just cfg) [SomeTensorE arr]

-- | Compile a 0..N argument symbolic HOAS expression (single or tuple outputs)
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

-- | Low-level execution writing directly into caller-provided host output pointers.
runNIntoPtrs ::
  forall b ins out e.
  (Backend b, Storable e) =>
  Plan b ins out e ->
  [SomeTensorS e] ->
  [Ptr e] ->
  IO ()
runNIntoPtrs p =
  backendRunNIntoPtrs (Proxy @b) (planGraph p) (planOutputSizes p) (planBackendState p)

-- | Low-level single-output execution writing directly into a caller-provided host pointer.
runNIntoPtr ::
  forall b ins sh e.
  (Backend b, Storable e) =>
  Plan b ins sh e ->
  [SomeTensorS e] ->
  Ptr e ->
  IO ()
runNIntoPtr p inputs outPtr = runNIntoPtrs p inputs [outPtr]

-- | Execute a compiled single-output 'Plan' on host 'SomeTensorS' inputs, allocating a fresh 'Tensor S'.
runN ::
  forall b ins sh e.
  (Backend b, Shape sh, Storable e) =>
  Plan b ins sh e ->
  [SomeTensorS e] ->
  IO (Tensor S sh e)
runN p inputs = do
  let outLen = size (Proxy @sh)
  outMVec <- VSM.new outLen
  VSM.unsafeWith outMVec $ \outPtr ->
    runNIntoPtrs p inputs [outPtr]
  outVec <- VS.unsafeFreeze outMVec
  return (TStorable @sh outVec)

-- | Execute a compiled single-output 'Plan' into an existing 'MTensor'.
runNInto ::
  (Backend b, Storable e) =>
  Plan b ins sh e ->
  [SomeTensorS e] ->
  MTensor sh e ->
  IO ()
runNInto p inputs (MTensor mv) = do
  let expected = planOutputSize p
      actual = VSM.length mv
  unless (actual == expected) $
    error $
      "Data.Tensor.Compiler.Backend.runNInto: output MTensor length mismatch (expected "
        ++ show expected
        ++ ", got "
        ++ show actual
        ++ ")"
  VSM.unsafeWith mv $ \outPtr ->
    runNIntoPtrs p inputs [outPtr]

-- | Execute a single- or multi-output 'Plan', allocating fresh host outputs matching @out@.
runNMulti ::
  forall b ins out e.
  (Backend b, HostOutputs out, Storable e) =>
  Plan b ins out e ->
  [SomeTensorS e] ->
  IO (HostOut out e)
runNMulti p inputs =
  withAllocHostOutputs (Proxy @out) $ \outPtrs ->
    runNIntoPtrs p inputs outPtrs

-- | Execute a single- or multi-output 'Plan' in-place into pre-allocated mutable host outputs.
runNMultiInto ::
  forall b ins out e.
  (Backend b, HostOutputs out, Storable e) =>
  Plan b ins out e ->
  [SomeTensorS e] ->
  MHostOut out e ->
  IO ()
runNMultiInto p inputs mutOut =
  withMHostOutputs (Proxy @out) mutOut $ \lenPtrs -> do
    let expectedSzs = planOutputSizes p
    unless (length lenPtrs == length expectedSzs) $
      error $
        "Data.Tensor.Compiler.Backend.runNMultiInto: output count mismatch (expected "
          ++ show (length expectedSzs)
          ++ ", got "
          ++ show (length lenPtrs)
          ++ ")"
    forM_ (zip3 [0 :: Int ..] expectedSzs lenPtrs) $ \(k, expected, (actual, _)) ->
      unless (actual == expected) $
        error $
          "Data.Tensor.Compiler.Backend.runNMultiInto: output "
            ++ show k
            ++ " MTensor length mismatch (expected "
            ++ show expected
            ++ ", got "
            ++ show actual
            ++ ")"
    runNIntoPtrs p inputs (map snd lenPtrs)

type family RunFn (ins :: [Type]) out e :: Type where
  RunFn '[] out e = IO (HostOut out e)
  RunFn (s ': ss) out e = Tensor S s e -> RunFn ss out e

type family RunIntoFn (ins :: [Type]) out e :: Type where
  RunIntoFn '[] out e = MHostOut out e -> IO ()
  RunIntoFn (s ': ss) out e = Tensor S s e -> RunIntoFn ss out e

popPlanInput :: Plan b (s ': ss) out e -> Plan b ss out e
popPlanInput p =
  Plan
    { planGraph = planGraph p,
      planMemoryPlan = planMemoryPlan p,
      planStats = planStats p,
      planSource = planSource p,
      planOutputSizes = planOutputSizes p,
      planBackendState = planBackendState p
    }

-- | Polymorphic type-safe host plan execution for 0..N tensor inputs and 1..K outputs across any 'Backend'.
class Runnable (ins :: [Type]) where
  runGo :: (Backend b, HostOutputs out, Storable e) => Plan b ins out e -> [SomeTensorS e] -> RunFn ins out e
  runIntoGo :: (Backend b, HostOutputs out, Storable e) => Plan b ins out e -> [SomeTensorS e] -> RunIntoFn ins out e

instance Runnable '[] where
  runGo p acc = runNMulti p (reverse acc)
  runIntoGo p acc = runNMultiInto p (reverse acc)

instance (Shape s, Runnable ss) => Runnable (s ': ss) where
  runGo p acc x = runGo (popPlanInput p) (SomeTensorS x : acc)
  runIntoGo p acc x = runIntoGo (popPlanInput p) (SomeTensorS x : acc)

-- | Execute any compiled 'Plan' (CPU or CUDA, single or tuple outputs) on 0..N host 'Tensor S' arguments.
run :: (Backend b, Runnable ins, HostOutputs out, Storable e) => Plan b ins out e -> RunFn ins out e
run p = runGo p []

-- | Execute any compiled 'Plan' (CPU or CUDA, single or tuple outputs) in-place into pre-allocated 'MTensor'(s).
runInto :: (Backend b, Runnable ins, HostOutputs out, Storable e) => Plan b ins out e -> RunIntoFn ins out e
runInto p = runIntoGo p []

-- | Compile and immediately run a closed symbolic tensor expression on backend @b@ (e.g. @computeOn \@CUDA@).
computeOn :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => Tensor E sh e -> IO (Tensor S sh e)
computeOn arr = do
  p <- compileRawOn @b @'[] arr
  runN p []

-- | Compile and immediately run a closed symbolic tensor expression on backend @b@ with an explicit 'CompileConfig'.
computeOnWith ::
  forall b e sh.
  (Backend b, TensorScalar e, Shape sh) =>
  CompileConfig ->
  Tensor E sh e ->
  IO (Tensor S sh e)
computeOnWith cfg arr = do
  p <- compileRawOnWith @b @'[] cfg arr
  runN p []
