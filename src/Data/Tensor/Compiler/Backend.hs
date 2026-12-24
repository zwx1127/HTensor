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
    planBackendState,

    -- * Re-exported Compilation & Host Input Abstractions
    SomeTensorS (..),
    Compilable (..),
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

    -- * Polymorphic Host Execution (Works Across All Backends)
    Runnable (..),
    RunFn,
    RunIntoFn,
    run,
    runInto,
    runN,
    runNInto,
    runNIntoPtr,
  )
where

import Control.Monad (unless)
import Data.Kind (Type)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Common
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic (E)
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

-- | Abstract compiled execution plan parameterized by backend tag @b@,
-- input shapes @ins@, output shape @sh@, and scalar element type @e@.
data Plan (b :: Type) (ins :: [Type]) sh e = Plan
  { planGraph :: !Graph,
    planMemoryPlan :: !MemoryPlan,
    planStats :: !OptStats,
    planSource :: !String,
    planOutputSize :: !Int,
    planBackendState :: !(BackendState b e)
  }

-- | Compilation and execution interface implemented by each HTensor backend (e.g. 'CPU', 'CUDA').
class Backend (b :: Type) where
  data BackendState b e

  backendEmitGraphWith :: Proxy b -> CompileConfig -> Graph -> MemoryPlan -> String

  backendResolveConfig :: Proxy b -> Maybe CompileConfig -> IO CompileConfig

  backendBuildState ::
    (TensorScalar e) =>
    Proxy b ->
    CompileConfig ->
    Graph ->
    MemoryPlan ->
    Int ->
    IO (String, BackendState b e)

  backendCloneState ::
    (Storable e) =>
    Proxy b ->
    Graph ->
    MemoryPlan ->
    Int ->
    BackendState b e ->
    IO (BackendState b e)

  backendRunNIntoPtr ::
    (Storable e) =>
    Proxy b ->
    Graph ->
    Int ->
    BackendState b e ->
    [SomeTensorS e] ->
    Ptr e ->
    IO ()

-- | Emit backend source code for a symbolic tensor expression using 'defaultConfig'.
emitOn :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => Tensor E sh e -> String
emitOn = emitOnWith @b defaultConfig

-- | Emit backend source code for a symbolic tensor expression with an explicit 'CompileConfig'.
emitOnWith :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
emitOnWith cfg arr =
  let (optG, mp, _stats) = optimizeGraphWith cfg (lowerTensor arr)
   in backendEmitGraphWith (Proxy @b) cfg optG mp

compileRawOnWithMaybe ::
  forall b ins sh e.
  (Backend b, TensorScalar e, Shape sh) =>
  Maybe CompileConfig ->
  Tensor E sh e ->
  IO (Plan b ins sh e)
compileRawOnWithMaybe mCfg arr = do
  cfg <- backendResolveConfig (Proxy @b) mCfg
  let rawG = lowerTensor arr
      (optG, mp, stats) = optimizeGraphWith cfg rawG
      outSz = nodeSize (findOutputNode optG)
  (src, st) <- backendBuildState (Proxy @b) cfg optG mp outSz
  return
    Plan
      { planGraph = optG,
        planMemoryPlan = mp,
        planStats = stats,
        planSource = src,
        planOutputSize = outSz,
        planBackendState = st
      }

compileRawOn ::
  forall b ins sh e.
  (Backend b, TensorScalar e, Shape sh) =>
  Tensor E sh e ->
  IO (Plan b ins sh e)
compileRawOn = compileRawOnWithMaybe @b Nothing

compileRawOnWith ::
  forall b ins sh e.
  (Backend b, TensorScalar e, Shape sh) =>
  CompileConfig ->
  Tensor E sh e ->
  IO (Plan b ins sh e)
compileRawOnWith cfg = compileRawOnWithMaybe @b (Just cfg)

-- | Compile a 0..N argument symbolic HOAS expression for backend @b@ (e.g. @compileOn \@CUDA@).
compileOn ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f), Shape (CompiledShape f)) =>
  f ->
  IO (Plan b (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileOn f = compileRawOn @b (toSymbolic 0 f)

-- | Compile a 0..N argument symbolic HOAS expression for backend @b@ with an explicit 'CompileConfig'.
compileOnWith ::
  forall b f.
  (Backend b, Compilable f, TensorScalar (CompiledElem f), Shape (CompiledShape f)) =>
  CompileConfig ->
  f ->
  IO (Plan b (CompiledInputs f) (CompiledShape f) (CompiledElem f))
compileOnWith cfg f = compileRawOnWith @b cfg (toSymbolic 0 f)

-- | Create an independent concurrent execution instance of a compiled 'Plan'
-- sharing compiled code and immutable constants, with fresh per-instance execution state.
clonePlan :: forall b ins sh e. (Backend b, Storable e) => Plan b ins sh e -> IO (Plan b ins sh e)
clonePlan p = do
  st' <- backendCloneState (Proxy @b) (planGraph p) (planMemoryPlan p) (planOutputSize p) (planBackendState p)
  return p {planBackendState = st'}

-- | Low-level execution writing directly into a caller-provided host pointer.
runNIntoPtr ::
  forall b ins sh e.
  (Backend b, Storable e) =>
  Plan b ins sh e ->
  [SomeTensorS e] ->
  Ptr e ->
  IO ()
runNIntoPtr p =
  backendRunNIntoPtr (Proxy @b) (planGraph p) (planOutputSize p) (planBackendState p)

-- | Execute a compiled 'Plan' on host 'SomeTensorS' inputs, allocating a fresh output 'Tensor S'.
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
    runNIntoPtr p inputs outPtr
  outVec <- VS.unsafeFreeze outMVec
  return (TStorable @sh outVec)

-- | Execute a compiled 'Plan' on host 'SomeTensorS' inputs, writing into an existing 'MTensor'.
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
    runNIntoPtr p inputs outPtr

type family RunFn (ins :: [Type]) sh e :: Type where
  RunFn '[] sh e = IO (Tensor S sh e)
  RunFn (s ': ss) sh e = Tensor S s e -> RunFn ss sh e

type family RunIntoFn (ins :: [Type]) sh e :: Type where
  RunIntoFn '[] sh e = MTensor sh e -> IO ()
  RunIntoFn (s ': ss) sh e = Tensor S s e -> RunIntoFn ss sh e

popPlanInput :: Plan b (s ': ss) sh e -> Plan b ss sh e
popPlanInput p =
  Plan
    { planGraph = planGraph p,
      planMemoryPlan = planMemoryPlan p,
      planStats = planStats p,
      planSource = planSource p,
      planOutputSize = planOutputSize p,
      planBackendState = planBackendState p
    }

-- | Polymorphic type-safe host plan execution for 0..N tensor inputs across any 'Backend'.
class Runnable (ins :: [Type]) where
  runGo :: (Backend b, Shape sh, Storable e) => Plan b ins sh e -> [SomeTensorS e] -> RunFn ins sh e
  runIntoGo :: (Backend b, Storable e) => Plan b ins sh e -> [SomeTensorS e] -> RunIntoFn ins sh e

instance Runnable '[] where
  runGo p acc = runN p (reverse acc)
  runIntoGo p acc = runNInto p (reverse acc)

instance (Shape s, Runnable ss) => Runnable (s ': ss) where
  runGo p acc x = runGo (popPlanInput p) (SomeTensorS x : acc)
  runIntoGo p acc x = runIntoGo (popPlanInput p) (SomeTensorS x : acc)

-- | Execute any compiled 'Plan' (CPU or CUDA) on 0..N host 'Tensor S' arguments.
run :: (Backend b, Runnable ins, Shape sh, Storable e) => Plan b ins sh e -> RunFn ins sh e
run p = runGo p []

-- | Execute any compiled 'Plan' (CPU or CUDA) in-place into a pre-allocated 'MTensor'.
runInto :: (Backend b, Runnable ins, Storable e) => Plan b ins sh e -> RunIntoFn ins sh e
runInto p = runIntoGo p []

-- | Compile and immediately run a closed symbolic tensor expression on backend @b@ (e.g. @computeOn \@CUDA@).
computeOn :: forall b e sh. (Backend b, TensorScalar e, Shape sh) => Tensor E sh e -> IO (Tensor S sh e)
computeOn arr = do
  p <- compileOn @b arr
  run p

-- | Compile and immediately run a closed symbolic tensor expression on backend @b@ with an explicit 'CompileConfig'.
computeOnWith ::
  forall b e sh.
  (Backend b, TensorScalar e, Shape sh) =>
  CompileConfig ->
  Tensor E sh e ->
  IO (Tensor S sh e)
computeOnWith cfg arr = do
  p <- compileOnWith @b cfg arr
  run p
