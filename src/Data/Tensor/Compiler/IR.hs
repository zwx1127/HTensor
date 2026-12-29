{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE OrPatterns #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeAbstractions #-}

module Data.Tensor.Compiler.IR
  ( Float16 (..),
    floatToFloat16,
    float16ToFloat,
    BFloat16 (..),
    floatToBFloat16,
    bfloat16ToFloat,
    DType (..),
    dtypeBytes,
    isFloatDType,
    isHalfDType,
    computeDType,
    MathFlags (..),
    strictMath,
    balancedMath,
    fastMath,
    mathFlagsLabel,
    CompileConfig (..),
    strictConfig,
    balancedConfig,
    tf32Config,
    fastConfig,
    defaultConfig,
    setMath,
    setTF32,
    setDimHints,
    setMaxCudaGraphs,
    graphHintMap,
    unifyGraphInputs,
    ScalarLit (..),
    litZero,
    litOne,
    litAsFloat,
    litAsF16,
    litAsBF16,
    isAnyZeroLit,
    isPosZeroLit,
    isOneLit,
    isTwoLit,
    isFiniteNonZeroLit,
    negScalarLit,
    mulScalarLit,
    TensorScalar (..),
    NodeId,
    ConstVec (..),
    constVecLength,
    constVecDType,
    ViewRef (..),
    ScatterPiece (..),
    GatherSpec (..),
    ReduceOp (..),
    ReduceSpec (..),
    ContractSpec (..),
    ScalarOp (..),
    symDimToScalarOp,
    ScalarBlock (..),
    scalarBlock,
    NodeOp (..),
    IRNode (..),
    Graph (..),
    gDType,
    gOutput,
    findOutputNode,
    findOutputNodes,
    AdSubGraph (..),
    mkAdSubGraph,
    hash128,
    adParamSlot,
    adOuterRefSlot,
    lowerScalarExp,
    lowerTensor,
    lowerTensors,
    lowerTensorsForAD,
    simplifyScalar,
    simplifyScalarBlock,
    scalarCost,
    blockCost,
    blockHasTranscendental,
    substScalar,
    substScalarWithLocals,
    composeBlockLayouts,
    collectArgs,
    collectBlockArgs,
    nodeInputs,
    remapNodeInputs,
    ScalarFeatures (..),
    graphScalarFeatures,
    graphUsesDType,
    cTypeName,
    cStorageTypeCPU,
    cStorageTypeCUDA,
    cLoadToComputeCPU,
    cLoadToComputeCUDA,
    cStoreFromComputeCPU,
    cStoreFromComputeCUDA,
    cStorageLitCPU,
    cStorageLitCUDA,
    cMathFn,
    cLiteral,
    cZeroLit,
    cOneLit,
    cMathHelpers,
    cGraphHelpers,
    emitScalarCExpr,
    emitScalarCExprAt,
    emitScalarCExprFull,
  )
where

import Control.Monad (foldM, unless, when)
import Control.Monad.State.Strict
import Data.Bits (shiftR, xor, (.&.))
import Data.Char (ord)
import Data.Int (Int64)
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.IntSet (IntSet)
import qualified Data.IntSet as IS
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import qualified Data.Set as Set
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.SymDim
import Data.Tensor.DType
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic.Internal
import Data.Typeable (cast)
import qualified Data.Vector.Storable as VS
import Data.Word (Word16, Word32, Word64)
import Foreign.Ptr (Ptr)

-- | Orthogonal floating-point optimization flags (modeled after LLVM fast-math flags).
-- All flags are @False@ in 'strictMath' and @True@ in 'fastMath'.
data MathFlags = MathFlags
  { -- | Assume floating-point arguments and results are never NaN.
    ignoreNaNs :: !Bool,
    -- | Assume floating-point arguments and results are never ±Infinity.
    ignoreInfs :: !Bool,
    -- | Treat the sign of zero (@+0.0@ vs @-0.0@) as insignificant.
    ignoreSignedZeros :: !Bool,
    -- | Allow floating-point reassociation (e.g., deterministic parallel/pairwise reductions).
    allowReassoc :: !Bool,
    -- | Allow FMA contraction (@a * b + c@).
    allowFMA :: !Bool,
    -- | Allow approximate transcendental / reciprocal math (e.g., @-freciprocal-math@ / @--use_fast_math@).
    allowApproxMath :: !Bool
  }
  deriving (Eq, Ord, Show)

-- | Strict IEEE-754 semantics: preserves NaN, Infinity, signed zero, sequential reductions, and forbids FMA contraction.
strictMath :: MathFlags
strictMath =
  MathFlags
    { ignoreNaNs = False,
      ignoreInfs = False,
      ignoreSignedZeros = False,
      allowReassoc = False,
      allowFMA = False,
      allowApproxMath = False
    }

-- | Balanced default for tensor computing: preserves NaN, Infinity, and signed zero,
-- while permitting FMA contraction and deterministic parallel/pairwise reductions.
balancedMath :: MathFlags
balancedMath =
  strictMath
    { allowReassoc = True,
      allowFMA = True
    }

-- | Maximum-throughput fast-math preset (corresponds to @-ffast-math@).
fastMath :: MathFlags
fastMath =
  MathFlags
    { ignoreNaNs = True,
      ignoreInfs = True,
      ignoreSignedZeros = True,
      allowReassoc = True,
      allowFMA = True,
      allowApproxMath = True
    }

mathFlagsLabel :: MathFlags -> String
mathFlagsLabel mf
  | mf == strictMath = "strict"
  | mf == balancedMath = "balanced"
  | mf == fastMath = "fast"
  | otherwise = show mf

-- | Pure compilation semantics configuration shared across IR optimization and backends.
data CompileConfig = CompileConfig
  { mathFlags :: !MathFlags,
    -- | Permit TF32 Tensor Core execution for F32 cuBLAS contractions on Ampere+ GPUs.
    allowTF32 :: !Bool,
    -- | Optional characteristic size hints @(symbolName, typicalExtent)@ guiding cost-model heuristics.
    dimHints :: ![(String, Int)],
    -- | Maximum cached CUDA Graph buckets per 'Data.Tensor.Compiler.Backend.Plan' (@0@ disables CUDA Graphs).
    maxCudaGraphs :: !Int
  }
  deriving (Eq, Ord, Show)

strictConfig :: CompileConfig
strictConfig = CompileConfig {mathFlags = strictMath, allowTF32 = False, dimHints = [], maxCudaGraphs = 32}

balancedConfig :: CompileConfig
balancedConfig = CompileConfig {mathFlags = balancedMath, allowTF32 = False, dimHints = [], maxCudaGraphs = 32}

-- | Balanced floating-point semantics with TF32 Tensor Cores enabled for F32 cuBLAS contractions.
tf32Config :: CompileConfig
tf32Config = balancedConfig {allowTF32 = True}

fastConfig :: CompileConfig
fastConfig = CompileConfig {mathFlags = fastMath, allowTF32 = True, dimHints = [], maxCudaGraphs = 32}

defaultConfig :: CompileConfig
defaultConfig = balancedConfig

-- | Update the 'MathFlags' of an existing 'CompileConfig'.
setMath :: MathFlags -> CompileConfig -> CompileConfig
setMath mf cfg = cfg {mathFlags = mf}

-- | Enable or disable TF32 Tensor Core acceleration on an existing 'CompileConfig'.
setTF32 :: Bool -> CompileConfig -> CompileConfig
setTF32 tf32 cfg = cfg {allowTF32 = tf32}

-- | Attach symbolic dimension size hints @(name, hint)@ to guide e-graph extraction and loop thresholds.
setDimHints :: [(String, Int)] -> CompileConfig -> CompileConfig
setDimHints hints cfg = cfg {dimHints = hints}

-- | Configure the maximum number of shape-bucketed CUDA Graphs cached per compiled plan (@0@ to disable).
setMaxCudaGraphs :: Int -> CompileConfig -> CompileConfig
setMaxCudaGraphs n cfg = cfg {maxCudaGraphs = max 0 n}

cTypeName :: DType -> String
cTypeName F16 = "float"
cTypeName BF16 = "float"
cTypeName F32 = "float"
cTypeName F64 = "double"
cTypeName I64 = "int64_t"

cStorageTypeCPU :: DType -> String
cStorageTypeCPU F16 = "uint16_t"
cStorageTypeCPU BF16 = "uint16_t"
cStorageTypeCPU F32 = "float"
cStorageTypeCPU F64 = "double"
cStorageTypeCPU I64 = "int64_t"

cStorageTypeCUDA :: DType -> String
cStorageTypeCUDA F16 = "__half"
cStorageTypeCUDA BF16 = "__nv_bfloat16"
cStorageTypeCUDA F32 = "float"
cStorageTypeCUDA F64 = "double"
cStorageTypeCUDA I64 = "int64_t"

cLoadToComputeCPU :: DType -> DType -> String -> String
cLoadToComputeCPU srcDt compDt expr =
  let raw = case srcDt of
        F16 -> "htensor_f16_to_f32(" ++ expr ++ ")"
        BF16 -> "htensor_bf16_to_f32(" ++ expr ++ ")"
        _ -> expr
   in if computeDType srcDt == compDt
        then raw
        else "((" ++ cTypeName compDt ++ ")(" ++ raw ++ "))"

cLoadToComputeCUDA :: DType -> DType -> String -> String
cLoadToComputeCUDA srcDt compDt expr =
  let raw = case srcDt of
        F16 -> "__half2float(" ++ expr ++ ")"
        BF16 -> "__bfloat162float(" ++ expr ++ ")"
        _ -> expr
   in if computeDType srcDt == compDt
        then raw
        else "((" ++ cTypeName compDt ++ ")(" ++ raw ++ "))"

cStoreFromComputeCPU :: DType -> DType -> String -> String
cStoreFromComputeCPU dstDt compDt expr = case dstDt of
  F16 -> "htensor_f32_to_f16((float)(" ++ expr ++ "))"
  BF16 -> "htensor_f32_to_bf16((float)(" ++ expr ++ "))"
  _
    | dstDt == compDt -> expr
    | otherwise -> "((" ++ cStorageTypeCPU dstDt ++ ")(" ++ expr ++ "))"

cStoreFromComputeCUDA :: DType -> DType -> String -> String
cStoreFromComputeCUDA dstDt compDt expr = case dstDt of
  F16 -> "__float2half((float)(" ++ expr ++ "))"
  BF16 -> "__float2bfloat16((float)(" ++ expr ++ "))"
  _
    | dstDt == compDt -> expr
    | otherwise -> "((" ++ cStorageTypeCUDA dstDt ++ ")(" ++ expr ++ "))"

cMathFn :: DType -> String -> String
cMathFn F16 fn = fn ++ "f"
cMathFn BF16 fn = fn ++ "f"
cMathFn F32 fn = fn ++ "f"
cMathFn F64 fn = fn
cMathFn I64 fn = fn

litAsFloat :: ScalarLit -> Float
litAsFloat (LitF16 h) = float16ToFloat h
litAsFloat (LitBF16 b) = bfloat16ToFloat b
litAsFloat (LitF32 x) = x
litAsFloat (LitF64 x) = realToFrac x
litAsFloat (LitI64 n) = fromIntegral n

litAsF16 :: ScalarLit -> Float16
litAsF16 (LitF16 h) = h
litAsF16 other = floatToFloat16 (litAsFloat other)

litAsBF16 :: ScalarLit -> BFloat16
litAsBF16 (LitBF16 b) = b
litAsBF16 other = floatToBFloat16 (litAsFloat other)

cStorageLitCPU :: DType -> ScalarLit -> String
cStorageLitCPU F16 lit = show (unFloat16 (litAsF16 lit)) ++ "U"
cStorageLitCPU BF16 lit = show (unBFloat16 (litAsBF16 lit)) ++ "U"
cStorageLitCPU dt lit = cLiteral dt lit

cStorageLitCUDA :: DType -> ScalarLit -> String
cStorageLitCUDA F16 lit = "htensor_bits_to_f16(" ++ show (unFloat16 (litAsF16 lit)) ++ "U)"
cStorageLitCUDA BF16 lit = "htensor_bits_to_bf16(" ++ show (unBFloat16 (litAsBF16 lit)) ++ "U)"
cStorageLitCUDA dt lit = cLiteral dt lit

cFloat32Lit :: Float -> String
cFloat32Lit x
  | isNaN x = "NAN"
  | isInfinite x = if x > 0 then "INFINITY" else "(-INFINITY)"
  | isNegativeZero x = "(-0.0f)"
  | otherwise = show x ++ "f"

cFloat64Lit :: Double -> String
cFloat64Lit x
  | isNaN x = "NAN"
  | isInfinite x = if x > 0 then "INFINITY" else "(-INFINITY)"
  | isNegativeZero x = "(-0.0)"
  | otherwise = show x

cInt64Lit :: Int64 -> String
cInt64Lit n
  | n == minBound = "(-9223372036854775807LL - 1LL)"
  | otherwise = show n ++ "LL"

cLiteral :: DType -> ScalarLit -> String
cLiteral F16 lit = cFloat32Lit (litAsFloat lit)
cLiteral BF16 lit = cFloat32Lit (litAsFloat lit)
cLiteral F32 (LitF16 x) = cFloat32Lit (float16ToFloat x)
cLiteral F32 (LitBF16 x) = cFloat32Lit (bfloat16ToFloat x)
cLiteral F32 (LitF32 x) = cFloat32Lit x
cLiteral F64 (LitF16 x) = cFloat64Lit (realToFrac (float16ToFloat x))
cLiteral F64 (LitBF16 x) = cFloat64Lit (realToFrac (bfloat16ToFloat x))
cLiteral F64 (LitF32 x) = cFloat64Lit (realToFrac x)
cLiteral I64 (LitF16 x) = cInt64Lit (round (float16ToFloat x))
cLiteral I64 (LitBF16 x) = cInt64Lit (round (bfloat16ToFloat x))
cLiteral I64 (LitF32 x) = cInt64Lit (round x)
cLiteral F32 (LitF64 x) = cFloat32Lit (realToFrac x)
cLiteral F64 (LitF64 x) = cFloat64Lit x
cLiteral I64 (LitF64 x) = cInt64Lit (round x)
cLiteral F32 (LitI64 n) = cFloat32Lit (fromIntegral n)
cLiteral F64 (LitI64 n) = cFloat64Lit (fromIntegral n)
cLiteral I64 (LitI64 n) = cInt64Lit n

cZeroLit :: DType -> String
cZeroLit F16 = "0.0f"
cZeroLit BF16 = "0.0f"
cZeroLit F32 = "0.0f"
cZeroLit F64 = "0.0"
cZeroLit I64 = "0LL"

cOneLit :: DType -> String
cOneLit F16 = "1.0f"
cOneLit BF16 = "1.0f"
cOneLit F32 = "1.0f"
cOneLit F64 = "1.0"
cOneLit I64 = "1LL"

type NodeId = Int

-- | A tensor edge referencing a producer node through a zero-copy 'IndexLayout'.
data ViewRef = ViewRef
  { vrNode :: !NodeId,
    vrLayout :: !IndexLayout
  }
  deriving (Eq, Ord, Show)

-- | A disjoint affine write piece inside 'OpScatter':
-- for each logical index @i in [0 .. layoutSize spDstLayout - 1]@,
-- writes @dst[spDstLayout(i)] = spSrc[spSrcLayout(i)]@.
data ScatterPiece = ScatterPiece
  { spSrc :: !ViewRef,
    spDstLayout :: !IndexLayout
  }
  deriving (Eq, Ord, Show)

-- | Associative reduction monoid inside 'OpMapReduce'.
data ReduceOp
  = RedSum
  | RedMax
  | RedMin
  deriving (Eq, Ord, Show)

-- | Reduction descriptor attached to 'OpMapReduce'.
-- Each output index @o in [0 .. nodeSize - 1]@ reduces over @r in [0 .. rsLen - 1]@
-- using canonical iteration index @idx = r + rsLen * o@.
data ReduceSpec = ReduceSpec
  { rsOp :: !ReduceOp,
    rsLen :: !SymDim
  }
  deriving (Eq, Ord, Show)

-- | Generalized strided-batched bilinear tensor contraction with optional linear epilogue:
--   @out = ctAlpha * (op(ctA) * op(ctB)) + ctBeta * ctC@
data ContractSpec = ContractSpec
  { ctA :: !ViewRef,
    ctB :: !ViewRef,
    ctBatch :: !SymDim,
    ctM :: !SymDim,
    ctK :: !SymDim,
    ctN :: !SymDim,
    ctAlpha :: !ScalarLit,
    ctBeta :: !ScalarLit,
    ctC :: !(Maybe ViewRef)
  }
  deriving (Eq, Ord, Show)

-- | Non-affine sparse projection descriptor shared by dual primitives 'OpGather' and 'OpScatterAdd'
-- under pure @ZeroOut@ indicator semantics:
--   * 'OpGather': reads @gsData@ (logical @[gsInner, gsAxisLen, gsOuter]@) at @k = gsIndices[i, m, o]@
--     into output @[gsInner, gsIdxLen, gsOuter]@ (@0@ when @k < 0@ or @k >= gsAxisLen@).
--   * 'OpScatterAdd': accumulates @gsData@ (logical @[gsInner, gsIdxLen, gsOuter]@) at @k = gsIndices[i, m, o]@
--     into zero-initialized output @[gsInner, gsAxisLen, gsOuter]@ (no-op when @k < 0@ or @k >= gsAxisLen@).
data GatherSpec = GatherSpec
  { gsData :: !ViewRef,
    gsIndices :: !ViewRef,
    gsInner :: !SymDim,
    gsAxisLen :: !SymDim,
    gsIdxLen :: !SymDim,
    gsOuter :: !SymDim
  }
  deriving (Eq, Ord, Show)

data ScalarOp
  = SLit !ScalarLit
  | SArg !Int
  | SLocal !Int
  | SDimVar !DimId
  | SNeg !ScalarOp
  | SAbs !ScalarOp
  | SSignum !ScalarOp
  | SAdd !ScalarOp !ScalarOp
  | SSub !ScalarOp !ScalarOp
  | SMul !ScalarOp !ScalarOp
  | SDiv !ScalarOp !ScalarOp
  | SExp !ScalarOp
  | SLog !ScalarOp
  | SSqrt !ScalarOp
  | SSin !ScalarOp
  | SCos !ScalarOp
  | STanh !ScalarOp
  | SAsin !ScalarOp
  | SAcos !ScalarOp
  | SAtan !ScalarOp
  | SPow !ScalarOp !ScalarOp
  | SMax !ScalarOp !ScalarOp
  | SMin !ScalarOp !ScalarOp
  | SSelectGt !ScalarOp !ScalarOp !ScalarOp !ScalarOp
  | SGuardNz !ScalarOp !ScalarOp
  | SIota !IndexLayout
  | SRandU01 !Word64 !ScalarOp !IndexLayout
  | SCast !DType !ScalarOp
  deriving (Eq, Ord, Show)

-- | Ordered SSA scalar block evaluated per iteration element.
-- Binding @k@ (0-indexed) may only reference 'SArg' and 'SLocal' @< k@.
data ScalarBlock = ScalarBlock
  { sbBindings :: ![ScalarOp],
    sbResult :: !ScalarOp
  }
  deriving (Eq, Ord, Show)

scalarBlock :: ScalarOp -> ScalarBlock
scalarBlock = ScalarBlock []

-- | Orthogonal 6-constructor core IR:
--   * 'OpInput' / 'OpConst': external data sources
--   * 'OpView': pure first-class 'Layout' gather morphism (eliminated by composition into consumers)
--   * 'OpMapReduce': unified pointwise elementwise (@Nothing@) and fused map-view-reduce (@Just@)
--   * 'OpContract': unified 2D/batched tensor contraction with linear epilogue
--   * 'OpScatter': disjoint piecewise affine scatter onto a scalar background (pad/concat/diagMat & slice-adjoint)
data NodeOp
  = OpInput !Int
  | OpConst !Int
  | OpView !ViewRef
  | OpMapReduce ![ViewRef] !ScalarBlock !(Maybe ReduceSpec)
  | OpArgExtremum !Bool !ViewRef !SymDim
  | OpContract !ContractSpec
  | OpScatter !ScalarLit ![ScatterPiece]
  | OpGather !GatherSpec
  | OpScatterAdd !GatherSpec
  deriving (Eq, Ord, Show)

data IRNode = IRNode
  { nodeId :: !NodeId,
    nodeDType :: !DType,
    nodeDims :: ![SymDim],
    nodeSize :: !SymDim,
    nodeOp :: !NodeOp
  }
  deriving (Eq, Show)

data Graph = Graph
  { gDimParams :: ![DimParam],
    gNumInputs :: !Int,
    gInputShapes :: !(IntMap [SymDim]),
    gInputDTypes :: !(IntMap DType),
    gConsts :: ![ConstVec],
    gNodes :: ![IRNode],
    gOutputs :: ![NodeId],
    gStopGradNodes :: !IntSet
  }
  deriving (Eq, Show)

-- | Primary output 'DType' of a 'Graph' (backwards-compatible query for homogeneous graphs).
gDType :: Graph -> DType
gDType g = case gOutputs g of
  (oid : _) -> case filter (\n -> nodeId n == oid) (gNodes g) of
    (n : _) -> nodeDType n
    [] -> F32
  [] -> case gNodes g of
    (n : _) -> nodeDType n
    [] -> F32

-- | Build a @DimId -> Int@ hint map for cost-model heuristics from 'CompileConfig' and 'gDimParams'.
graphHintMap :: CompileConfig -> Graph -> IntMap Int
graphHintMap cfg g =
  IM.fromList
    [ (unDimId (dpId dp), h)
    | dp <- gDimParams g,
      Just h <- [lookup (dpName dp) (dimHints cfg) `firstJust` dpHint dp]
    ]
  where
    firstJust (Just x) _ = Just x
    firstJust Nothing y = y

-- | Unify runtime input tensor shapes (and any explicit @(dimName, val)@ arguments)
-- against 'gDimParams' and 'gInputShapes', returning @(dimEnv, orderedDimValues)@.
unifyGraphInputs ::
  String ->
  Graph ->
  [(String, Int)] ->
  [(Int, [Int])] ->
  (IntMap Int, [Int])
unifyGraphInputs caller g explicitDims slotShapes =
  let nameToParam = Map.fromList [(dpName dp, dp) | dp <- gDimParams g]
      bindVal env0 dp val
        | val < dpMinVal dp =
            error $
              caller
                ++ ": symbolic dimension \""
                ++ dpName dp
                ++ "\" must be >= "
                ++ show (dpMinVal dp)
                ++ ", got "
                ++ show val
        | Just prev <- IM.lookup (unDimId (dpId dp)) env0,
          prev /= val =
            error $
              caller
                ++ ": symbolic dimension \""
                ++ dpName dp
                ++ "\" mismatch across inputs ("
                ++ show prev
                ++ " vs "
                ++ show val
                ++ ")"
        | otherwise = IM.insert (unDimId (dpId dp)) val env0

      env1 =
        foldl'
          ( \env (nm, val) ->
              case Map.lookup nm nameToParam of
                Just dp -> bindVal env dp val
                Nothing -> env
          )
          IM.empty
          explicitDims

      -- First pass: extract direct variable bindings (including c * d_k or d_k + c!)
      slotActualMap = IM.fromList slotShapes
      env2 =
        foldl'
          ( \env (slot, expSymDims) ->
              case IM.lookup slot slotActualMap of
                Nothing ->
                  error (caller ++ ": missing runtime input for slot " ++ show slot)
                Just actDims
                  | length actDims /= length expSymDims ->
                      error $
                        caller
                          ++ ": input slot "
                          ++ show slot
                          ++ " rank mismatch (expected rank "
                          ++ show (length expSymDims)
                          ++ " for shape "
                          ++ show expSymDims
                          ++ ", got shape "
                          ++ show actDims
                          ++ ")"
                  | otherwise ->
                      foldl' solveAxis env (zip expSymDims actDims)
          )
          env1
          (IM.toAscList (gInputShapes g))

      solveAxis env (symD, actD)
        | [dv] <- sdFreeVars symD,
          Just dp <- Map.lookup (dvName dv) nameToParam,
          -- Check linear a * d + b = actD
          let k = unDimId (dpId dp)
              b = evalSymDim (IM.insert k 0 env) symD
              a = evalSymDim (IM.insert k 1 env) symD - b,
          a > 0,
          evalSymDim (IM.insert k 2 env) symD == 2 * a + b =
            if (actD - b) `rem` a /= 0
              then
                error $
                  caller
                    ++ ": input dimension "
                    ++ show actD
                    ++ " cannot satisfy symbolic expression "
                    ++ prettySymDim symD
              else bindVal env dp ((actD - b) `quot` a)
        | otherwise = env

      -- Verify all gDimParams were bound
      dimValues =
        [ case IM.lookup (unDimId (dpId dp)) env2 of
            Just v -> v
            Nothing ->
              error $
                caller
                  ++ ": symbolic dimension \""
                  ++ dpName dp
                  ++ "\" could not be inferred from inputs (bind it explicitly with DimArg)"
        | dp <- gDimParams g
        ]

      -- Second pass: verify every input shape polynomial evaluates identically to actDims
      !_ =
        foldl'
          ( \() (slot, expSymDims) ->
              let actDims = slotActualMap IM.! slot
                  evaled = map (evalSymDim env2) expSymDims
               in if evaled == actDims
                    then ()
                    else
                      error $
                        caller
                          ++ ": input slot "
                          ++ show slot
                          ++ " shape mismatch (expected "
                          ++ show evaled
                          ++ " from "
                          ++ show expSymDims
                          ++ ", got "
                          ++ show actDims
                          ++ ")"
          )
          ()
          (IM.toAscList (gInputShapes g))
   in (env2, dimValues)

-- | Primary (first) output node ID for backwards-compatible single-output callers.
gOutput :: Graph -> NodeId
gOutput g = case gOutputs g of
  (o : _) -> o
  [] -> error "Data.Tensor.Compiler.IR.gOutput: graph has no outputs"

-- | Internal payload stored inside 'ESubGraph' to splice shared AD graphs into 'Tensor E'.
-- Carries a precomputed 128-bit content digest so repeated multi-output projections
-- (e.g. 'valAndGradTree' composed with 'adamStep') memoize in @O(1)@ during lowering.
data AdSubGraph = AdSubGraph
  { asgDigest :: !(Word64, Word64),
    asgGraph :: !Graph,
    asgOuterRefs :: !(IntMap NodeId)
  }
  deriving (Eq, Show)

-- | 128-bit dual FNV-1a hash (byte-granularity, zero external dependencies).
hash128 :: String -> (Word64, Word64)
hash128 = foldl' stepChar (0xcbf29ce484222325, 0x84222325cbf29ce4)
  where
    stepChar (!h1, !h2) c =
      let cp = fromIntegral (ord c) :: Word64
          b0 = cp .&. 0xff
          b1 = (cp `shiftR` 8) .&. 0xff
       in if cp < 256
            then hashByte128 (h1, h2) b0
            else hashByte128 (hashByte128 (h1, h2) b0) b1

hashByte128 :: (Word64, Word64) -> Word64 -> (Word64, Word64)
hashByte128 (!a, !b) !byte =
  ( (a `xor` byte) * 0x100000001b3,
    (b `xor` (byte `xor` 0x9e)) * 0x100000001f7
  )

hashWord64 :: (Word64, Word64) -> Word64 -> (Word64, Word64)
hashWord64 !st !w =
  let !s0 = hashByte128 st (w .&. 0xff)
      !s1 = hashByte128 s0 ((w `shiftR` 8) .&. 0xff)
      !s2 = hashByte128 s1 ((w `shiftR` 16) .&. 0xff)
      !s3 = hashByte128 s2 ((w `shiftR` 24) .&. 0xff)
      !s4 = hashByte128 s3 ((w `shiftR` 32) .&. 0xff)
      !s5 = hashByte128 s4 ((w `shiftR` 40) .&. 0xff)
      !s6 = hashByte128 s5 ((w `shiftR` 48) .&. 0xff)
   in hashByte128 s6 ((w `shiftR` 56) .&. 0xff)

hashConstVec :: (Word64, Word64) -> ConstVec -> (Word64, Word64)
hashConstVec !st cv = case cv of
  ConstF16 v ->
    let !st1 = hashWord64 (hashByte128 st 4) (fromIntegral (VS.length v))
     in VS.foldl' (\s w -> hashWord64 s (fromIntegral w)) st1 (VS.unsafeCast v :: VS.Vector Word16)
  ConstBF16 v ->
    let !st1 = hashWord64 (hashByte128 st 5) (fromIntegral (VS.length v))
     in VS.foldl' (\s w -> hashWord64 s (fromIntegral w)) st1 (VS.unsafeCast v :: VS.Vector Word16)
  ConstF32 v ->
    let !st1 = hashWord64 (hashByte128 st 1) (fromIntegral (VS.length v))
     in VS.foldl' (\s w -> hashWord64 s (fromIntegral w)) st1 (VS.unsafeCast v :: VS.Vector Word32)
  ConstF64 v ->
    let !st1 = hashWord64 (hashByte128 st 2) (fromIntegral (VS.length v))
     in VS.foldl' hashWord64 st1 (VS.unsafeCast v :: VS.Vector Word64)
  ConstI64 v ->
    let !st1 = hashWord64 (hashByte128 st 3) (fromIntegral (VS.length v))
     in VS.foldl' (\s n -> hashWord64 s (fromIntegral n)) st1 v

mkAdSubGraph :: Graph -> IntMap NodeId -> AdSubGraph
mkAdSubGraph g outerRefs =
  let !h0 =
        hash128
          ( show
              ( gDimParams g,
                gNumInputs g,
                gInputShapes g,
                gInputDTypes g,
                gNodes g,
                gOutputs g,
                gStopGradNodes g,
                outerRefs
              )
          )
      !digest = foldl' hashConstVec h0 (gConsts g)
   in AdSubGraph
        { asgDigest = digest,
          asgGraph = g,
          asgOuterRefs = outerRefs
        }

adParamSlot :: Int -> Int
adParamSlot j = -1 - j

adOuterRefSlot :: Int -> Int
adOuterRefSlot j = -1000000 - j

-- | Convert a 'SymDim' polynomial into an equivalent scalar arithmetic 'ScalarOp'.
symDimToScalarOp :: DType -> SymDim -> ScalarOp
symDimToScalarOp dt = polyToOp
  where
    intLit k = case dt of
      F16 -> SLit (LitF16 (fromIntegral k))
      BF16 -> SLit (LitBF16 (fromIntegral k))
      F32 -> SLit (LitF32 (fromIntegral k))
      F64 -> SLit (LitF64 (fromIntegral k))
      I64 -> SLit (LitI64 (fromIntegral k))
    polyToOp sd
      | Just c <- sdAsConst sd = intLit c
      | otherwise =
          let terms = Map.toAscList (unSymDim sd)
              termToOp (Monomial fs, coeff) =
                let factorOps = concat [replicate e (atomToOp a) | (a, e) <- fs]
                    allFactors =
                      if coeff == 1 && not (null factorOps)
                        then factorOps
                        else intLit coeff : factorOps
                 in foldl1 SMul allFactors
              atomToOp (AtomVar dv) = SDimVar (dvId dv)
              atomToOp (AtomDiv p q) = SDiv (polyToOp p) (polyToOp q)
           in case map termToOp terms of
                [] -> intLit 0
                (t : ts) -> foldl' SAdd t ts

lowerScalarExp :: (TensorScalar e) => Exp e -> ScalarBlock
lowerScalarExp e0 = evalState (lowerExpWith [sdConst 1] internLocal e0) (Map.empty, 0)
  where
    internLocal nm _ = do
      (mp, nxt) <- get
      case Map.lookup nm mp of
        Just did -> return did
        Nothing -> do
          let did = DimId nxt
          put (Map.insert nm did mp, nxt + 1)
          return did

lowerExpWith :: (Monad m, TensorScalar e) => [SymDim] -> (String -> Int -> m DimId) -> Exp e -> m ScalarBlock
lowerExpWith dims resolveDim expr = simplifyScalarBlock strictMath . scalarBlock <$> go expr
  where
    linLay = idLayout dims
    go (ELit x) = pure (SLit (toScalarLit x))
    go (EVar i) = pure (SArg i)
    go (EDimVar nm minV) = SDimVar <$> resolveDim nm minV
    go (ENeg a) = SNeg <$> go a
    go (EAbs a) = SAbs <$> go a
    go (ESignum a) = SSignum <$> go a
    go (EAdd a b) = SAdd <$> go a <*> go b
    go (ESub a b) = SSub <$> go a <*> go b
    go (EMul a b) = SMul <$> go a <*> go b
    go (EDiv a b) = SDiv <$> go a <*> go b
    go (EExp a) = SExp <$> go a
    go (ELog a) = SLog <$> go a
    go (ESqrt a) = SSqrt <$> go a
    go (ESin a) = SSin <$> go a
    go (ECos a) = SCos <$> go a
    go (ETanh a) = STanh <$> go a
    go (EAsin a) = SAsin <$> go a
    go (EAcos a) = SAcos <$> go a
    go (EAtan a) = SAtan <$> go a
    go (EPow a b) = SPow <$> go a <*> go b
    go (EMax a b) = SMax <$> go a <*> go b
    go (EMin a b) = SMin <$> go a <*> go b
    go (ESelectGt l r a b) = SSelectGt <$> go l <*> go r <*> go a <*> go b
    go (EGuardNz c v) = SGuardNz <$> go c <*> go v
    go ELinearIdx = pure (SIota linLay)
    go (ECoordAxis ax)
      | ax < 0 || ax >= length dims =
          error $
            "Data.Tensor.Compiler.IR.lowerExpWith: coordinate axis "
              ++ show ax
              ++ " out of bounds for rank "
              ++ show (length dims)
      | otherwise = pure (SIota (coordAxisLayout dims ax))
    go (ERandU01 salt seedE) = (\s -> SRandU01 salt s linLay) <$> go seedE

isAnyZeroLit :: ScalarLit -> Bool
isAnyZeroLit (LitF16 x) = x == 0
isAnyZeroLit (LitBF16 x) = x == 0
isAnyZeroLit (LitF32 x) = x == 0
isAnyZeroLit (LitF64 x) = x == 0
isAnyZeroLit (LitI64 n) = n == 0

isPosZeroLit :: ScalarLit -> Bool
isPosZeroLit (LitF16 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitBF16 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitF32 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitF64 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitI64 n) = n == 0

isNegZeroLit :: ScalarLit -> Bool
isNegZeroLit (LitF16 x) = isNegativeZero x
isNegZeroLit (LitBF16 x) = isNegativeZero x
isNegZeroLit (LitF32 x) = isNegativeZero x
isNegZeroLit (LitF64 x) = isNegativeZero x
isNegZeroLit (LitI64 n) = n == 0

isIntLit :: ScalarLit -> Bool
isIntLit (LitI64 _) = True
isIntLit _ = False

isOneLit :: ScalarLit -> Bool
isOneLit = \case
  (LitF16 1; LitBF16 1; LitF32 1; LitF64 1; LitI64 1) -> True
  _ -> False

isNegOneLit :: ScalarLit -> Bool
isNegOneLit = \case
  (LitF16 (-1); LitBF16 (-1); LitF32 (-1); LitF64 (-1); LitI64 (-1)) -> True
  _ -> False

isTwoLit :: ScalarLit -> Bool
isTwoLit = \case
  (LitF16 2; LitBF16 2; LitF32 2; LitF64 2; LitI64 2) -> True
  _ -> False

litZero :: DType -> ScalarLit
litZero F16 = LitF16 0
litZero BF16 = LitBF16 0
litZero F32 = LitF32 0
litZero F64 = LitF64 0
litZero I64 = LitI64 0

litOne :: DType -> ScalarLit
litOne F16 = LitF16 1
litOne BF16 = LitBF16 1
litOne F32 = LitF32 1
litOne F64 = LitF64 1
litOne I64 = LitI64 1

isFiniteNonZeroLit :: ScalarLit -> Bool
isFiniteNonZeroLit (LitF16 x) = not (isNaN x) && not (isInfinite x) && x /= 0
isFiniteNonZeroLit (LitBF16 x) = not (isNaN x) && not (isInfinite x) && x /= 0
isFiniteNonZeroLit (LitF32 x) = not (isNaN x) && not (isInfinite x) && x /= 0
isFiniteNonZeroLit (LitF64 x) = not (isNaN x) && not (isInfinite x) && x /= 0
isFiniteNonZeroLit (LitI64 n) = n /= 0

negScalarLit :: ScalarLit -> ScalarLit
negScalarLit = foldUnaryLit negate negate negate

mulScalarLit :: ScalarLit -> ScalarLit -> ScalarLit
mulScalarLit = foldBinLit (*) (*) (*)

isExactPow2RecipF32 :: Float -> Maybe Float
isExactPow2RecipF32 x
  | isNaN x || isInfinite x || x == 0 || isDenormalized x = Nothing
  | otherwise =
      let m = abs (fst (decodeFloat x))
          r = 1 / x
       in if m /= 0 && (m .&. (m - 1)) == 0 && not (isDenormalized r) && not (isInfinite r)
            then Just r
            else Nothing

isExactPow2RecipF64 :: Double -> Maybe Double
isExactPow2RecipF64 x
  | isNaN x || isInfinite x || x == 0 || isDenormalized x = Nothing
  | otherwise =
      let m = abs (fst (decodeFloat x))
          r = 1 / x
       in if m /= 0 && (m .&. (m - 1)) == 0 && not (isDenormalized r) && not (isInfinite r)
            then Just r
            else Nothing

litZeroLike :: ScalarLit -> ScalarLit
litZeroLike (LitF16 _) = LitF16 0
litZeroLike (LitBF16 _) = LitBF16 0
litZeroLike (LitF32 _) = LitF32 0
litZeroLike (LitF64 _) = LitF64 0
litZeroLike (LitI64 _) = LitI64 0

litOneLike :: ScalarLit -> ScalarLit
litOneLike (LitF16 _) = LitF16 1
litOneLike (LitBF16 _) = LitBF16 1
litOneLike (LitF32 _) = LitF32 1
litOneLike (LitF64 _) = LitF64 1
litOneLike (LitI64 _) = LitI64 1

cFmax :: (RealFloat a) => a -> a -> a
cFmax x y
  | isNaN x = y
  | isNaN y = x
  | x == 0 && y == 0 = if isNegativeZero x then y else x
  | otherwise = if x >= y then x else y

cFmin :: (RealFloat a) => a -> a -> a
cFmin x y
  | isNaN x = y
  | isNaN y = x
  | x == 0 && y == 0 = if isNegativeZero x then x else y
  | otherwise = if x <= y then x else y

foldUnaryLit ::
  (Float -> Float) ->
  (Double -> Double) ->
  (Int64 -> Int64) ->
  ScalarLit ->
  ScalarLit
foldUnaryLit f32 _ _ (LitF16 x) = LitF16 (floatToFloat16 (f32 (float16ToFloat x)))
foldUnaryLit f32 _ _ (LitBF16 x) = LitBF16 (floatToBFloat16 (f32 (bfloat16ToFloat x)))
foldUnaryLit f32 _ _ (LitF32 x) = LitF32 (f32 x)
foldUnaryLit _ f64 _ (LitF64 x) = LitF64 (f64 x)
foldUnaryLit _ _ fi (LitI64 n) = LitI64 (fi n)

foldBinLit ::
  (Float -> Float -> Float) ->
  (Double -> Double -> Double) ->
  (Int64 -> Int64 -> Int64) ->
  ScalarLit ->
  ScalarLit ->
  ScalarLit
foldBinLit f32 _ _ (LitF16 x) (LitF16 y) = LitF16 (floatToFloat16 (f32 (float16ToFloat x) (float16ToFloat y)))
foldBinLit f32 _ _ (LitBF16 x) (LitBF16 y) = LitBF16 (floatToBFloat16 (f32 (bfloat16ToFloat x) (bfloat16ToFloat y)))
foldBinLit f32 _ _ (LitF32 x) (LitF32 y) = LitF32 (f32 x y)
foldBinLit _ f64 _ (LitF64 x) (LitF64 y) = LitF64 (f64 x y)
foldBinLit _ _ fi (LitI64 x) (LitI64 y) = LitI64 (fi x y)
foldBinLit f32 _ _ (LitF32 x) (LitI64 y) = LitF32 (f32 x (fromIntegral y))
foldBinLit f32 _ _ (LitI64 x) (LitF32 y) = LitF32 (f32 (fromIntegral x) y)
foldBinLit _ f64 _ (LitF64 x) (LitI64 y) = LitF64 (f64 x (fromIntegral y))
foldBinLit _ f64 _ (LitI64 x) (LitF64 y) = LitF64 (f64 (fromIntegral x) y)
foldBinLit _ f64 _ (LitF32 x) (LitF64 y) = LitF64 (f64 (realToFrac x) y)
foldBinLit _ f64 _ (LitF64 x) (LitF32 y) = LitF64 (f64 x (realToFrac y))
foldBinLit f32 _ _ a b = LitF32 (f32 (litAsFloat a) (litAsFloat b))

simplifyScalar :: MathFlags -> ScalarOp -> ScalarOp
simplifyScalar mf = go
  where
    allowZeroMul = ignoreNaNs mf && ignoreInfs mf && ignoreSignedZeros mf
    allowZeroSign = ignoreSignedZeros mf
    fullFast = ignoreNaNs mf && ignoreInfs mf && ignoreSignedZeros mf && allowReassoc mf && allowFMA mf && allowApproxMath mf
    go s = case s of
      SLit x -> SLit x
      SArg i -> SArg i
      SLocal i -> SLocal i
      SDimVar d -> SDimVar d
      SNeg a -> case go a of
        SLit x -> SLit (foldUnaryLit negate negate negate x)
        SNeg x -> x
        x -> SNeg x
      SAbs a -> case go a of
        SLit x -> SLit (foldUnaryLit abs abs abs x)
        SAbs x -> SAbs x
        x -> SAbs x
      SSignum a -> case go a of
        SLit x -> SLit (foldUnaryLit signum signum signum x)
        x -> SSignum x
      SAdd a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (+) (+) (+) x y)
        (SLit x, y) | isNegZeroLit x || (allowZeroSign && isAnyZeroLit x) -> y
        (x, SLit y) | isNegZeroLit y || (allowZeroSign && isAnyZeroLit y) -> x
        (x, SNeg y) -> go (SSub x y)
        (x, y) -> SAdd x y
      SSub a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (-) (-) (-) x y)
        (x, y) | fullFast && x == y -> SLit (LitI64 0)
        (x, SLit y) | isPosZeroLit y || (allowZeroSign && isAnyZeroLit y) -> x
        (SLit x, y) | isNegZeroLit x || (allowZeroSign && isAnyZeroLit x) -> go (SNeg y)
        (x, SNeg y) -> go (SAdd x y)
        (x, y) -> SSub x y
      SMul a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (*) (*) (*) x y)
        (SExp x, SExp y) | fullFast -> go (SExp (SAdd x y))
        (SLit x, _) | (isIntLit x || allowZeroMul) && isAnyZeroLit x -> SLit x
        (_, SLit y) | (isIntLit y || allowZeroMul) && isAnyZeroLit y -> SLit y
        (SLit x, y) | isOneLit x -> y
        (x, SLit y) | isOneLit y -> x
        (SLit x, y) | isNegOneLit x -> go (SNeg y)
        (x, SLit y) | isNegOneLit y -> go (SNeg x)
        (x, y) -> SMul x y
      SDiv a b -> case (go a, go b) of
        (SLit (LitF32 x), SLit (LitF32 y)) | y /= 0 -> SLit (LitF32 (x / y))
        (SLit (LitF64 x), SLit (LitF64 y)) | y /= 0 -> SLit (LitF64 (x / y))
        (x, SLit y) | isOneLit y -> x
        (x, SLit y) | isNegOneLit y -> go (SNeg x)
        -- IEEE-754 exact power-of-two reciprocal strength reduction (valid even in strictMath!)
        (x, SLit (LitF32 y)) | Just r <- isExactPow2RecipF32 y -> go (SMul x (SLit (LitF32 r)))
        (x, SLit (LitF64 y)) | Just r <- isExactPow2RecipF64 y -> go (SMul x (SLit (LitF64 r)))
        -- General approximate reciprocal strength reduction (guarded by allowApproxMath)
        (x, SLit (LitF32 y)) | allowApproxMath mf && isFiniteNonZeroLit (LitF32 y) -> go (SMul x (SLit (LitF32 (1 / y))))
        (x, SLit (LitF64 y)) | allowApproxMath mf && isFiniteNonZeroLit (LitF64 y) -> go (SMul x (SLit (LitF64 (1 / y))))
        (x, y) -> SDiv x y
      SExp a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (exp x))
        SLit (LitF64 x) -> SLit (LitF64 (exp x))
        SLog x | fullFast -> x
        x -> SExp x
      SLog a -> case go a of
        SLit (LitF32 x) | x > 0 -> SLit (LitF32 (log x))
        SLit (LitF64 x) | x > 0 -> SLit (LitF64 (log x))
        SExp x | fullFast -> x
        x -> SLog x
      SSqrt a -> case go a of
        SLit (LitF32 x) | x >= 0 -> SLit (LitF32 (sqrt x))
        SLit (LitF64 x) | x >= 0 -> SLit (LitF64 (sqrt x))
        x -> SSqrt x
      SSin a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (sin x))
        SLit (LitF64 x) -> SLit (LitF64 (sin x))
        x -> SSin x
      SCos a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (cos x))
        SLit (LitF64 x) -> SLit (LitF64 (cos x))
        x -> SCos x
      STanh a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (tanh x))
        SLit (LitF64 x) -> SLit (LitF64 (tanh x))
        x -> STanh x
      SAsin a -> case go a of
        SLit (LitF32 x) | x >= -1 && x <= 1 -> SLit (LitF32 (asin x))
        SLit (LitF64 x) | x >= -1 && x <= 1 -> SLit (LitF64 (asin x))
        x -> SAsin x
      SAcos a -> case go a of
        SLit (LitF32 x) | x >= -1 && x <= 1 -> SLit (LitF32 (acos x))
        SLit (LitF64 x) | x >= -1 && x <= 1 -> SLit (LitF64 (acos x))
        x -> SAcos x
      SAtan a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (atan x))
        SLit (LitF64 x) -> SLit (LitF64 (atan x))
        x -> SAtan x
      SPow a b -> case (go a, go b) of
        (SLit (LitF32 x), SLit (LitF32 y)) -> SLit (LitF32 (x ** y))
        (SLit (LitF64 x), SLit (LitF64 y)) -> SLit (LitF64 (x ** y))
        (x, SLit y) | isOneLit y -> x
        (_, SLit y) | isAnyZeroLit y -> SLit (litOneLike y)
        (x, SLit y) | isTwoLit y -> go (SMul x x)
        (x, y) -> SPow x y
      SMax a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit cFmax cFmax max x y)
        (x, y) -> SMax x y
      SMin a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit cFmin cFmin min x y)
        (x, y) -> SMin x y
      SSelectGt l r a b -> case (go l, go r, go a, go b) of
        (SLit (LitF32 x), SLit (LitF32 y), a', b') -> if x > y then a' else b'
        (SLit (LitF64 x), SLit (LitF64 y), a', b') -> if x > y then a' else b'
        (SLit (LitI64 x), SLit (LitI64 y), a', b') -> if x > y then a' else b'
        (_, _, a', b') | a' == b' -> a'
        (l', r', a', b') -> SSelectGt l' r' a' b'
      SGuardNz c v -> case (go c, go v) of
        (SLit x, _) | isAnyZeroLit x -> SLit (litZeroLike x)
        (SLit _, v') -> v'
        (_, SLit y) | isPosZeroLit y -> SLit y
        (c', SGuardNz c2 v') | c' == c2 -> SGuardNz c' v'
        (c', v') -> SGuardNz c' v'
      SIota lay -> SIota (normalizeLayout lay)
      SRandU01 salt seed lay -> SRandU01 salt (go seed) (normalizeLayout lay)
      SCast dt a -> case go a of
        SCast dtInner x | dtInner == dt -> SCast dt x
        x -> SCast dt x

isAtomicScalar :: ScalarOp -> Bool
isAtomicScalar = \case
  (SLit _; SArg _; SLocal _; SDimVar _) -> True
  _ -> False

-- | Hash-consing DAG node for local CSE inside a 'ScalarBlock'.
data DagOp
  = DLit !ScalarLit
  | DArg !Int
  | DDimVar !DimId
  | DNeg !Int
  | DAbs !Int
  | DSignum !Int
  | DAdd !Int !Int
  | DSub !Int !Int
  | DMul !Int !Int
  | DDiv !Int !Int
  | DExp !Int
  | DLog !Int
  | DSqrt !Int
  | DSin !Int
  | DCos !Int
  | DTanh !Int
  | DAsin !Int
  | DAcos !Int
  | DAtan !Int
  | DPow !Int !Int
  | DMax !Int !Int
  | DMin !Int !Int
  | DSelectGt !Int !Int !Int !Int
  | DGuardNz !Int !Int
  | DIota !IndexLayout
  | DRandU01 !Word64 !Int !IndexLayout
  | DCast !DType !Int
  deriving (Eq, Ord)

dagChildren :: DagOp -> [Int]
dagChildren = \case
  (DLit _; DArg _; DDimVar _; DIota _) -> []
  DNeg a -> [a]
  DAbs a -> [a]
  DSignum a -> [a]
  DAdd a b -> [a, b]
  DSub a b -> [a, b]
  DMul a b -> [a, b]
  DDiv a b -> [a, b]
  DExp a -> [a]
  DLog a -> [a]
  DSqrt a -> [a]
  DSin a -> [a]
  DCos a -> [a]
  DTanh a -> [a]
  DAsin a -> [a]
  DAcos a -> [a]
  DAtan a -> [a]
  DPow a b -> [a, b]
  DMax a b -> [a, b]
  DMin a b -> [a, b]
  DSelectGt l r a b -> [l, r, a, b]
  DGuardNz c v -> [c, v]
  DRandU01 _ s _ -> [s]
  DCast _ a -> [a]

isAtomicDag :: DagOp -> Bool
isAtomicDag = \case
  (DLit _; DArg _; DDimVar _) -> True
  _ -> False

data DagBuild = DagBuild
  { dbNext :: !Int,
    dbNodes :: !(IntMap DagOp),
    dbCse :: !(Map DagOp Int)
  }

internDag :: DagOp -> State DagBuild Int
internDag op = do
  st <- get
  case Map.lookup op (dbCse st) of
    Just existing -> return existing
    Nothing -> do
      let i = dbNext st
      put
        st
          { dbNext = i + 1,
            dbNodes = IM.insert i op (dbNodes st),
            dbCse = Map.insert op i (dbCse st)
          }
      return i

-- | Simplify a 'ScalarBlock': algebraic folding, atomic propagation,
-- hash-consing local CSE (hoisting only shared subexpressions and non-atomic
-- 'SSignum' operands into 'SLocal' bindings), and dead-local pruning.
simplifyScalarBlock :: MathFlags -> ScalarBlock -> ScalarBlock
simplifyScalarBlock mf (ScalarBlock bs res) =
  let -- Step 1: Algebraic simplification + propagate atomic locals
      (bs1Rev, atomicEnv, _) =
        foldl'
          ( \(acc, aEnv, nextL) (oldIdx, expr) ->
              let subst' = substScalarWithLocals SArg (\k -> IM.findWithDefault (SLocal k) k aEnv) expr
                  expr' = simplifyScalar mf subst'
               in if isAtomicScalar expr'
                    then (acc, IM.insert oldIdx expr' aEnv, nextL)
                    else (expr' : acc, IM.insert oldIdx (SLocal nextL) aEnv, nextL + 1)
          )
          ([], IM.empty, 0 :: Int)
          (zip [0 :: Int ..] bs)
      bs1 = reverse bs1Rev
      res1 = simplifyScalar mf (substScalarWithLocals SArg (\k -> IM.findWithDefault (SLocal k) k atomicEnv) res)

      -- Step 2: Hash-cons into a maximal-sharing DAG
      buildAll = do
        localIds <- foldM buildBinding IM.empty (zip [0 ..] bs1)
        buildExpr localIds res1
      buildBinding env (idx, expr) = do
        did <- buildExpr env expr
        return (IM.insert idx did env)
      buildExpr env e =
        let bin ctor a b = do
              x <- buildExpr env a
              y <- buildExpr env b
              internDag (ctor x y)
         in case e of
              SLit x -> internDag (DLit x)
              SArg i -> internDag (DArg i)
              SLocal k -> return (env IM.! k)
              SDimVar d -> internDag (DDimVar d)
              SNeg a -> buildExpr env a >>= internDag . DNeg
              SAbs a -> buildExpr env a >>= internDag . DAbs
              SSignum a -> buildExpr env a >>= internDag . DSignum
              SAdd a b -> bin DAdd a b
              SSub a b -> bin DSub a b
              SMul a b -> bin DMul a b
              SDiv a b -> bin DDiv a b
              SExp a -> buildExpr env a >>= internDag . DExp
              SLog a -> buildExpr env a >>= internDag . DLog
              SSqrt a -> buildExpr env a >>= internDag . DSqrt
              SSin a -> buildExpr env a >>= internDag . DSin
              SCos a -> buildExpr env a >>= internDag . DCos
              STanh a -> buildExpr env a >>= internDag . DTanh
              SAsin a -> buildExpr env a >>= internDag . DAsin
              SAcos a -> buildExpr env a >>= internDag . DAcos
              SAtan a -> buildExpr env a >>= internDag . DAtan
              SPow a b -> bin DPow a b
              SMax a b -> bin DMax a b
              SMin a b -> bin DMin a b
              SSelectGt l r a b -> do
                xl <- buildExpr env l
                xr <- buildExpr env r
                xa <- buildExpr env a
                xb <- buildExpr env b
                internDag (DSelectGt xl xr xa xb)
              SGuardNz c v -> bin DGuardNz c v
              SIota lay -> internDag (DIota (normalizeLayout lay))
              SRandU01 salt s lay -> do
                xs <- buildExpr env s
                internDag (DRandU01 salt xs (normalizeLayout lay))
              SCast dt a -> buildExpr env a >>= internDag . DCast dt

      (rootDagId, dagSt) = runState buildAll (DagBuild 0 IM.empty Map.empty)
      dagNodes = dbNodes dagSt

      -- Step 3: Reachability + in-degree counting from rootDagId
      liveDag = collectLiveDag dagNodes rootDagId IS.empty
      (inDeg, forceHoist) =
        IS.foldl'
          ( \(deg, fh) nid ->
              let op = dagNodes IM.! nid
                  deg' = foldl' (\m c -> IM.insertWith (+) c 1 m) deg (dagChildren op)
                  fh' = case op of
                    DSignum c -> IS.insert c fh
                    _ -> fh
               in (deg', fh')
          )
          (IM.singleton rootDagId (1 :: Int), IS.empty)
          liveDag

      -- Step 4: Re-materialize live DAG into linear SSA ScalarBlock
      -- Bind a DAG node to SLocal iff it is non-atomic and (shared or forced by SSignum) and /= rootDagId.
      materialize (bindingsRev, nextLoc, exprOf) nid =
        let op = dagNodes IM.! nid
            cExpr c = exprOf IM.! c
            rebuilt = case op of
              DLit x -> SLit x
              DArg i -> SArg i
              DDimVar d -> SDimVar d
              DNeg a -> SNeg (cExpr a)
              DAbs a -> SAbs (cExpr a)
              DSignum a -> SSignum (cExpr a)
              DAdd a b -> SAdd (cExpr a) (cExpr b)
              DSub a b -> SSub (cExpr a) (cExpr b)
              DMul a b -> SMul (cExpr a) (cExpr b)
              DDiv a b -> SDiv (cExpr a) (cExpr b)
              DExp a -> SExp (cExpr a)
              DLog a -> SLog (cExpr a)
              DSqrt a -> SSqrt (cExpr a)
              DSin a -> SSin (cExpr a)
              DCos a -> SCos (cExpr a)
              DTanh a -> STanh (cExpr a)
              DAsin a -> SAsin (cExpr a)
              DAcos a -> SAcos (cExpr a)
              DAtan a -> SAtan (cExpr a)
              DPow a b -> SPow (cExpr a) (cExpr b)
              DMax a b -> SMax (cExpr a) (cExpr b)
              DMin a b -> SMin (cExpr a) (cExpr b)
              DSelectGt l r a b -> SSelectGt (cExpr l) (cExpr r) (cExpr a) (cExpr b)
              DGuardNz c v -> SGuardNz (cExpr c) (cExpr v)
              DIota lay -> SIota lay
              DRandU01 salt s lay -> SRandU01 salt (cExpr s) lay
              DCast dt a -> SCast dt (cExpr a)
            uses = IM.findWithDefault 0 nid inDeg
            shouldBind =
              nid /= rootDagId
                && not (isAtomicDag op)
                && (uses >= 2 || IS.member nid forceHoist)
         in if shouldBind
              then (rebuilt : bindingsRev, nextLoc + 1, IM.insert nid (SLocal nextLoc) exprOf)
              else (bindingsRev, nextLoc, IM.insert nid rebuilt exprOf)

      (finalBindsRev, _, finalExprOf) =
        foldl' materialize ([], 0 :: Int, IM.empty) (IS.toAscList liveDag)
   in ScalarBlock
        { sbBindings = reverse finalBindsRev,
          sbResult = finalExprOf IM.! rootDagId
        }
  where
    collectLiveDag nodes nid vis
      | IS.member nid vis = vis
      | otherwise =
          let vis' = IS.insert nid vis
           in case IM.lookup nid nodes of
                Nothing -> vis'
                Just op -> foldl' (\v c -> collectLiveDag nodes c v) vis' (dagChildren op)

scalarCost :: ScalarOp -> Int
scalarCost = \case
  (SLit _; SArg _; SLocal _; SDimVar _) -> 0
  SNeg a -> 1 + scalarCost a
  SAbs a -> 1 + scalarCost a
  SSignum a -> 1 + scalarCost a
  SAdd a b -> 1 + scalarCost a + scalarCost b
  SSub a b -> 1 + scalarCost a + scalarCost b
  SMul a b -> 1 + scalarCost a + scalarCost b
  SDiv a b -> 3 + scalarCost a + scalarCost b
  SExp a -> 8 + scalarCost a
  SLog a -> 8 + scalarCost a
  SSqrt a -> 4 + scalarCost a
  SSin a -> 8 + scalarCost a
  SCos a -> 8 + scalarCost a
  STanh a -> 10 + scalarCost a
  SAsin a -> 10 + scalarCost a
  SAcos a -> 10 + scalarCost a
  SAtan a -> 10 + scalarCost a
  SPow a b -> 10 + scalarCost a + scalarCost b
  SMax a b -> 1 + scalarCost a + scalarCost b
  SMin a b -> 1 + scalarCost a + scalarCost b
  SSelectGt l r a b -> 2 + scalarCost l + scalarCost r + scalarCost a + scalarCost b
  SGuardNz c v -> 1 + scalarCost c + scalarCost v
  SIota _ -> 2
  SRandU01 _ a _ -> 6 + scalarCost a
  SCast _ a -> 1 + scalarCost a

blockCost :: ScalarBlock -> Int
blockCost (ScalarBlock bs r) = sum (map scalarCost bs) + scalarCost r

hasTranscendental :: ScalarOp -> Bool
hasTranscendental = \case
  (SLit _; SArg _; SLocal _; SDimVar _) -> False
  (SExp _; SLog _; SSqrt _; SSin _; SCos _; STanh _; SAsin _; SAcos _; SAtan _; SPow _ _) -> True
  SNeg a -> hasTranscendental a
  SAbs a -> hasTranscendental a
  SSignum a -> hasTranscendental a
  SAdd a b -> hasTranscendental a || hasTranscendental b
  SSub a b -> hasTranscendental a || hasTranscendental b
  SMul a b -> hasTranscendental a || hasTranscendental b
  SDiv a b -> hasTranscendental a || hasTranscendental b
  SMax a b -> hasTranscendental a || hasTranscendental b
  SMin a b -> hasTranscendental a || hasTranscendental b
  SSelectGt l r a b -> hasTranscendental l || hasTranscendental r || hasTranscendental a || hasTranscendental b
  SGuardNz c v -> hasTranscendental c || hasTranscendental v
  SIota _ -> False
  SRandU01 _ a _ -> hasTranscendental a
  SCast _ a -> hasTranscendental a

blockHasTranscendental :: ScalarBlock -> Bool
blockHasTranscendental (ScalarBlock bs r) = any hasTranscendental bs || hasTranscendental r

substScalar :: (Int -> ScalarOp) -> ScalarOp -> ScalarOp
substScalar f = substScalarWithLocals f SLocal

substScalarWithLocals :: (Int -> ScalarOp) -> (Int -> ScalarOp) -> ScalarOp -> ScalarOp
substScalarWithLocals fArg fLoc = go
  where
    go s = case s of
      SLit x -> SLit x
      SArg i -> fArg i
      SLocal i -> fLoc i
      SDimVar d -> SDimVar d
      SNeg a -> SNeg (go a)
      SAbs a -> SAbs (go a)
      SSignum a -> SSignum (go a)
      SAdd a b -> SAdd (go a) (go b)
      SSub a b -> SSub (go a) (go b)
      SMul a b -> SMul (go a) (go b)
      SDiv a b -> SDiv (go a) (go b)
      SExp a -> SExp (go a)
      SLog a -> SLog (go a)
      SSqrt a -> SSqrt (go a)
      SSin a -> SSin (go a)
      SCos a -> SCos (go a)
      STanh a -> STanh (go a)
      SAsin a -> SAsin (go a)
      SAcos a -> SAcos (go a)
      SAtan a -> SAtan (go a)
      SPow a b -> SPow (go a) (go b)
      SMax a b -> SMax (go a) (go b)
      SMin a b -> SMin (go a) (go b)
      SSelectGt l r a b -> SSelectGt (go l) (go r) (go a) (go b)
      SGuardNz c v -> SGuardNz (go c) (go v)
      SIota lay -> SIota lay
      SRandU01 salt a lay -> SRandU01 salt (go a) lay
      SCast dt a -> SCast dt (go a)

-- | Compose any embedded 'SIota' / 'SRandU01' iteration layouts inside a producer
-- 'ScalarBlock' with a downstream consumer 'IndexLayout' during map-reduce fusion.
composeBlockLayouts :: ScalarBlock -> IndexLayout -> Maybe ScalarBlock
composeBlockLayouts (ScalarBlock bs res) cLay =
  ScalarBlock <$> traverse go bs <*> go res
  where
    go s = case s of
      (SLit _; SArg _; SLocal _; SDimVar _) -> Just s
      SNeg a -> SNeg <$> go a
      SAbs a -> SAbs <$> go a
      SSignum a -> SSignum <$> go a
      SAdd a b -> SAdd <$> go a <*> go b
      SSub a b -> SSub <$> go a <*> go b
      SMul a b -> SMul <$> go a <*> go b
      SDiv a b -> SDiv <$> go a <*> go b
      SExp a -> SExp <$> go a
      SLog a -> SLog <$> go a
      SSqrt a -> SSqrt <$> go a
      SSin a -> SSin <$> go a
      SCos a -> SCos <$> go a
      STanh a -> STanh <$> go a
      SAsin a -> SAsin <$> go a
      SAcos a -> SAcos <$> go a
      SAtan a -> SAtan <$> go a
      SPow a b -> SPow <$> go a <*> go b
      SMax a b -> SMax <$> go a <*> go b
      SMin a b -> SMin <$> go a <*> go b
      SSelectGt l r a b -> SSelectGt <$> go l <*> go r <*> go a <*> go b
      SGuardNz c v -> SGuardNz <$> go c <*> go v
      SIota pLay -> SIota <$> composeLayout pLay cLay
      SRandU01 salt a pLay -> SRandU01 salt <$> go a <*> composeLayout pLay cLay
      SCast dt a -> SCast dt <$> go a

collectArgs :: ScalarOp -> IntSet
collectArgs = \case
  (SLit _; SLocal _; SDimVar _) -> IS.empty
  SArg i -> IS.singleton i
  SNeg a -> collectArgs a
  SAbs a -> collectArgs a
  SSignum a -> collectArgs a
  SAdd a b -> IS.union (collectArgs a) (collectArgs b)
  SSub a b -> IS.union (collectArgs a) (collectArgs b)
  SMul a b -> IS.union (collectArgs a) (collectArgs b)
  SDiv a b -> IS.union (collectArgs a) (collectArgs b)
  SExp a -> collectArgs a
  SLog a -> collectArgs a
  SSqrt a -> collectArgs a
  SSin a -> collectArgs a
  SCos a -> collectArgs a
  STanh a -> collectArgs a
  SAsin a -> collectArgs a
  SAcos a -> collectArgs a
  SAtan a -> collectArgs a
  SPow a b -> IS.union (collectArgs a) (collectArgs b)
  SMax a b -> IS.union (collectArgs a) (collectArgs b)
  SMin a b -> IS.union (collectArgs a) (collectArgs b)
  SSelectGt l r a b -> IS.union (IS.union (collectArgs l) (collectArgs r)) (IS.union (collectArgs a) (collectArgs b))
  SGuardNz c v -> IS.union (collectArgs c) (collectArgs v)
  SIota _ -> IS.empty
  SRandU01 _ a _ -> collectArgs a
  SCast _ a -> collectArgs a

collectBlockArgs :: ScalarBlock -> IntSet
collectBlockArgs (ScalarBlock bs r) =
  foldl' (\acc e -> IS.union acc (collectArgs e)) (collectArgs r) bs

findOutputNode :: Graph -> IRNode
findOutputNode g = findNodeById g (gOutput g)

findOutputNodes :: Graph -> [IRNode]
findOutputNodes g = map (findNodeById g) (gOutputs g)

findNodeById :: Graph -> NodeId -> IRNode
findNodeById g nid =
  case filter (\n -> nodeId n == nid) (gNodes g) of
    (n : _) -> n
    [] -> error ("Data.Tensor.Compiler.IR.findOutputNode: missing output node %" ++ show nid)

data ScalarFeatures = ScalarFeatures
  { sfSignum :: !Bool,
    sfMax :: !Bool,
    sfMin :: !Bool,
    sfRand :: !Bool
  }
  deriving (Eq, Show)

noScalarFeatures :: ScalarFeatures
noScalarFeatures = ScalarFeatures False False False False

mergeFeatures :: ScalarFeatures -> ScalarFeatures -> ScalarFeatures
mergeFeatures (ScalarFeatures s1 x1 n1 r1) (ScalarFeatures s2 x2 n2 r2) =
  ScalarFeatures (s1 || s2) (x1 || x2) (n1 || n2) (r1 || r2)

scalarFeaturesOp :: ScalarOp -> ScalarFeatures
scalarFeaturesOp = \case
  (SLit _; SArg _; SLocal _; SDimVar _; SIota _) -> noScalarFeatures
  SNeg a -> scalarFeaturesOp a
  SAbs a -> scalarFeaturesOp a
  SSignum a -> mergeFeatures (ScalarFeatures True False False False) (scalarFeaturesOp a)
  SAdd a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SSub a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SMul a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SDiv a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SExp a -> scalarFeaturesOp a
  SLog a -> scalarFeaturesOp a
  SSqrt a -> scalarFeaturesOp a
  SSin a -> scalarFeaturesOp a
  SCos a -> scalarFeaturesOp a
  STanh a -> scalarFeaturesOp a
  SAsin a -> scalarFeaturesOp a
  SAcos a -> scalarFeaturesOp a
  SAtan a -> scalarFeaturesOp a
  SPow a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SMax a b -> mergeFeatures (ScalarFeatures False True False False) (mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b))
  SMin a b -> mergeFeatures (ScalarFeatures False False True False) (mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b))
  SSelectGt l r a b ->
    mergeFeatures
      (mergeFeatures (scalarFeaturesOp l) (scalarFeaturesOp r))
      (mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b))
  SGuardNz c v -> mergeFeatures (scalarFeaturesOp c) (scalarFeaturesOp v)
  SRandU01 _ a _ -> mergeFeatures (ScalarFeatures False False False True) (scalarFeaturesOp a)
  SCast _ a -> scalarFeaturesOp a

graphUsesDType :: DType -> Graph -> Bool
graphUsesDType target g =
  any (\n -> nodeDType n == target || opMentions n) (gNodes g)
  where
    opMentions n = case nodeOp n of
      OpMapReduce _ (ScalarBlock bs r) _ -> any scMentions (r : bs)
      _ -> False
    scMentions = \case
      SCast dt a -> dt == target || scMentions a
      (SLit _; SArg _; SLocal _; SDimVar _; SIota _) -> False
      SNeg a -> scMentions a
      SAbs a -> scMentions a
      SSignum a -> scMentions a
      SAdd a b -> scMentions a || scMentions b
      SSub a b -> scMentions a || scMentions b
      SMul a b -> scMentions a || scMentions b
      SDiv a b -> scMentions a || scMentions b
      SExp a -> scMentions a
      SLog a -> scMentions a
      SSqrt a -> scMentions a
      SSin a -> scMentions a
      SCos a -> scMentions a
      STanh a -> scMentions a
      SAsin a -> scMentions a
      SAcos a -> scMentions a
      SAtan a -> scMentions a
      SPow a b -> scMentions a || scMentions b
      SMax a b -> scMentions a || scMentions b
      SMin a b -> scMentions a || scMentions b
      SSelectGt l r a b -> scMentions l || scMentions r || scMentions a || scMentions b
      SGuardNz c v -> scMentions c || scMentions v
      SRandU01 _ a _ -> scMentions a

graphScalarFeatures :: Graph -> ScalarFeatures
graphScalarFeatures g = foldl' step noScalarFeatures (gNodes g)
  where
    step acc n = case nodeOp n of
      OpMapReduce _ (ScalarBlock bs r) mRed | not (sdIsZero (nodeSize n)) ->
        let redFeats = case mRed of
              Just (ReduceSpec RedMax len) | not (sdIsZero len) -> ScalarFeatures False True False False
              Just (ReduceSpec RedMin len) | not (sdIsZero len) -> ScalarFeatures False False True False
              _ -> noScalarFeatures
            blkFeats =
              case mRed of
                Just (ReduceSpec _ len) | sdIsZero len -> noScalarFeatures
                _ -> foldl' (\a e -> mergeFeatures a (scalarFeaturesOp e)) (scalarFeaturesOp r) bs
         in mergeFeatures acc (mergeFeatures redFeats blkFeats)
      _ -> acc

cHalfHelpers :: Bool -> Bool -> Bool -> [String]
cHalfHelpers isCuda usesF16 usesBF16
  | isCuda =
      ( if usesF16
          then
            [ "__device__ static inline __half htensor_bits_to_f16(unsigned short u) { __half h; memcpy(&h, &u, sizeof(unsigned short)); return h; }",
              "struct __align__(16) htensor_f16x8 { __half l0, l1, l2, l3, l4, l5, l6, l7; };",
              "__device__ static inline htensor_f16x8 make_htensor_f16x8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {",
              "  htensor_f16x8 r;",
              "  r.l0 = __float2half(a0); r.l1 = __float2half(a1); r.l2 = __float2half(a2); r.l3 = __float2half(a3);",
              "  r.l4 = __float2half(a4); r.l5 = __float2half(a5); r.l6 = __float2half(a6); r.l7 = __float2half(a7);",
              "  return r;",
              "}"
            ]
          else []
      )
        ++ ( if usesBF16
               then
                 [ "__device__ static inline __nv_bfloat16 htensor_bits_to_bf16(unsigned short u) { __nv_bfloat16 b; memcpy(&b, &u, sizeof(unsigned short)); return b; }",
                   "struct __align__(16) htensor_bf16x8 { __nv_bfloat16 l0, l1, l2, l3, l4, l5, l6, l7; };",
                   "__device__ static inline htensor_bf16x8 make_htensor_bf16x8(float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {",
                   "  htensor_bf16x8 r;",
                   "  r.l0 = __float2bfloat16(a0); r.l1 = __float2bfloat16(a1); r.l2 = __float2bfloat16(a2); r.l3 = __float2bfloat16(a3);",
                   "  r.l4 = __float2bfloat16(a4); r.l5 = __float2bfloat16(a5); r.l6 = __float2bfloat16(a6); r.l7 = __float2bfloat16(a7);",
                   "  return r;",
                   "}"
                 ]
               else []
           )
  | otherwise =
      ( if usesF16
          then
            [ "static inline float htensor_f16_to_f32(uint16_t h) {",
              "  uint32_t sgn = ((uint32_t)(h & 0x8000U)) << 16;",
              "  uint32_t exp16 = (h >> 10) & 0x1fU;",
              "  uint32_t mant16 = h & 0x03ffU;",
              "  uint32_t w;",
              "  if (exp16 == 0U) {",
              "    if (mant16 == 0U) { w = sgn; }",
              "    else {",
              "      uint32_t m = mant16 << 1; uint32_t e = 112U;",
              "      while ((m & 0x0400U) == 0U) { m <<= 1; --e; }",
              "      w = sgn | (e << 23) | ((m & 0x03ffU) << 13);",
              "    }",
              "  } else if (exp16 == 31U) {",
              "    w = (mant16 == 0U) ? (sgn | 0x7f800000U) : (sgn | 0x7fc00000U | (mant16 << 13));",
              "  } else {",
              "    w = sgn | ((exp16 + 112U) << 23) | (mant16 << 13);",
              "  }",
              "  float f; memcpy(&f, &w, sizeof(float)); return f;",
              "}",
              "static inline uint16_t htensor_f32_to_f16(float f) {",
              "  uint32_t w; memcpy(&w, &f, sizeof(uint32_t));",
              "  uint32_t sgn = (w >> 16) & 0x8000U;",
              "  uint32_t absW = w & 0x7fffffffU;",
              "  if (absW > 0x7f800000U) return (uint16_t)(sgn | 0x7e00U | ((absW >> 13) & 0x01ffU));",
              "  if (absW >= 0x477ff000U) return (uint16_t)(sgn | 0x7c00U);",
              "  if (absW < 0x33000000U) return (uint16_t)sgn;",
              "  if (absW < 0x38800000U) {",
              "    uint32_t sh = 126U - (absW >> 23);",
              "    uint32_t mant = (absW & 0x007fffffU) | 0x00800000U;",
              "    uint32_t lsb = (mant >> sh) & 1U;",
              "    return (uint16_t)(sgn | ((mant + (1U << (sh - 1U)) - 1U + lsb) >> sh));",
              "  }",
              "  uint32_t reb = absW - 0x38000000U;",
              "  uint32_t lsb = (reb >> 13) & 1U;",
              "  return (uint16_t)(sgn | ((reb + 0x0fffU + lsb) >> 13));",
              "}"
            ]
          else []
      )
        ++ ( if usesBF16
               then
                 [ "static inline float htensor_bf16_to_f32(uint16_t h) {",
                   "  uint32_t w = ((uint32_t)h) << 16;",
                   "  float f; memcpy(&f, &w, sizeof(float)); return f;",
                   "}",
                   "static inline uint16_t htensor_f32_to_bf16(float f) {",
                   "  uint32_t w; memcpy(&w, &f, sizeof(uint32_t));",
                   "  if ((w & 0x7fffffffU) > 0x7f800000U) return (uint16_t)((w >> 16) | 0x0040U);",
                   "  uint32_t lsb = (w >> 16) & 1U;",
                   "  return (uint16_t)((w + 0x7fffU + lsb) >> 16);",
                   "}"
                 ]
               else []
           )

-- | Emit deduplicated C / CUDA helper functions across all active 'DType's in a multi-DType 'Graph'.
cGraphHelpers :: Bool -> MathFlags -> Graph -> [String]
cGraphHelpers isCuda mf g =
  let qual = if isCuda then "__device__ " else ""
      usesF16 = graphUsesDType F16 g
      usesBF16 = graphUsesDType BF16 g
      featsByCompDt =
        foldl'
          ( \mp n ->
              let cdt = computeDType (nodeDType n)
                  nf = case nodeOp n of
                    OpMapReduce _ (ScalarBlock bs r) mRed | not (sdIsZero (nodeSize n)) ->
                      let redF = case mRed of
                            Just (ReduceSpec RedMax len) | not (sdIsZero len) -> ScalarFeatures False True False False
                            Just (ReduceSpec RedMin len) | not (sdIsZero len) -> ScalarFeatures False False True False
                            _ -> noScalarFeatures
                          blkF =
                            case mRed of
                              Just (ReduceSpec _ len) | sdIsZero len -> noScalarFeatures
                              _ -> foldl' (\a e -> mergeFeatures a (scalarFeaturesOp e)) (scalarFeaturesOp r) bs
                       in mergeFeatures redF blkF
                    _ -> noScalarFeatures
               in Map.insertWith mergeFeatures cdt nf mp
          )
          Map.empty
          (gNodes g)
      anyRand = any sfRand (Map.elems featsByCompDt)
      philoxOnce =
        if anyRand
          then
            [ qual ++ "static inline void htensor_philox2x32(uint32_t k0, uint32_t c0, uint32_t c1, uint32_t* o0, uint32_t* o1) {",
              "  #pragma unroll",
              "  for (int r = 0; r < 7; ++r) {",
              "    uint64_t p = (uint64_t)c0 * 0xd256d193ULL;",
              "    uint32_t hi = (uint32_t)(p >> 32);",
              "    uint32_t lo = (uint32_t)p;",
              "    c0 = hi ^ k0 ^ c1;",
              "    c1 = lo;",
              "    k0 += 0x9e3779b9U;",
              "  }",
              "  *o0 = c0;",
              "  *o1 = c1;",
              "}"
            ]
          else []
      perDtHelpers =
        concat
          [ emitDtHelpersWithoutPhilox qual mf cdt ft
          | (cdt, ft) <- Map.toAscList featsByCompDt
          ]
      allLines = cHalfHelpers isCuda usesF16 usesBF16 ++ philoxOnce ++ perDtHelpers
   in if null allLines then [] else allLines ++ [""]

emitDtHelpersWithoutPhilox :: String -> MathFlags -> DType -> ScalarFeatures -> [String]
emitDtHelpersWithoutPhilox qual mf dt feats =
  let fastSignum = ignoreNaNs mf && ignoreSignedZeros mf
      fastMinMax = ignoreSignedZeros mf
      randFn = case dt of
        I64
          | sfRand feats ->
              [ qual ++ "static inline int64_t htensor_rand_u01_i64(uint64_t salt, int64_t seed, size_t idx) {",
                "  uint64_t su = (uint64_t)seed ^ (salt * 0x9e3779b97f4a7c15ULL);",
                "  uint32_t k0 = (uint32_t)su ^ (uint32_t)(su >> 32);",
                "  uint32_t o0 = 0U, o1 = 0U;",
                "  htensor_philox2x32(k0, (uint32_t)idx, (uint32_t)((uint64_t)idx >> 32) ^ (uint32_t)salt, &o0, &o1);",
                "  return (int64_t)((((uint64_t)o0 << 32) | (uint64_t)o1) & 0x7fffffffffffffffULL);",
                "}"
              ]
        (F16; BF16; F32)
          | sfRand feats ->
              let bitCastF32 =
                    if null qual
                      then ["  uint32_t sb = 0U;", "  if (seed != 0.0f) memcpy(&sb, &seed, sizeof(uint32_t));"]
                      else ["  uint32_t sb = (seed == 0.0f) ? 0U : __float_as_uint(seed);"]
               in [qual ++ "static inline float htensor_rand_u01_f32(uint64_t salt, float seed, size_t idx) {"]
                    ++ bitCastF32
                    ++ [ "  uint32_t k0 = sb ^ ((uint32_t)salt * 0x85ebca6bU);",
                         "  uint32_t c1 = (uint32_t)((uint64_t)idx >> 32) ^ ((uint32_t)(salt >> 32) + (uint32_t)salt * 0xc2b2ae35U);",
                         "  uint32_t o0 = 0U, o1 = 0U;",
                         "  htensor_philox2x32(k0, (uint32_t)idx, c1, &o0, &o1);",
                         "  uint32_t m = ((o0 >> 8) | 1U);",
                         "  return (float)m * 5.9604644775390625e-8f;",
                         "}"
                       ]
        F64
          | sfRand feats ->
              let bitCastF64 =
                    if null qual
                      then ["  uint64_t sb = 0ULL;", "  if (seed != 0.0) memcpy(&sb, &seed, sizeof(uint64_t));"]
                      else ["  uint64_t sb = (seed == 0.0) ? 0ULL : (uint64_t)__double_as_longlong(seed);"]
               in [qual ++ "static inline double htensor_rand_u01_f64(uint64_t salt, double seed, size_t idx) {"]
                    ++ bitCastF64
                    ++ [ "  uint32_t k0 = (uint32_t)sb ^ (uint32_t)(sb >> 32) ^ ((uint32_t)salt * 0x85ebca6bU);",
                         "  uint32_t c1 = (uint32_t)((uint64_t)idx >> 32) ^ (uint32_t)(sb >> 17) ^ ((uint32_t)salt * 0xc2b2ae35U);",
                         "  uint32_t o0 = 0U, o1 = 0U;",
                         "  htensor_philox2x32(k0, (uint32_t)idx, c1, &o0, &o1);",
                         "  uint64_t h = ((uint64_t)o0 << 32) | (uint64_t)o1;",
                         "  uint64_t m = ((h >> 11) | 1ULL);",
                         "  return (double)m * 1.11022302462515654042e-16;",
                         "}"
                       ]
        _ -> []
      baseFns = case computeDType dt of
        I64 ->
          [qual ++ "static inline int64_t htensor_imax64(int64_t a, int64_t b) { return a > b ? a : b; }" | sfMax feats]
            ++ [qual ++ "static inline int64_t htensor_imin64(int64_t a, int64_t b) { return a < b ? a : b; }" | sfMin feats]
        F64 ->
          [qual ++ "static inline double htensor_signum_f64(double x) { if (isnan(x) || x == 0.0) return x; return x > 0.0 ? 1.0 : -1.0; }" | sfSignum feats && not fastSignum]
            ++ [qual ++ "static inline double htensor_fmax_f64(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0 && b == 0.0) return signbit(a) ? b : a; return a > b ? a : b; }" | sfMax feats && not fastMinMax]
            ++ [qual ++ "static inline double htensor_fmin_f64(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0 && b == 0.0) return signbit(a) ? a : b; return a < b ? a : b; }" | sfMin feats && not fastMinMax]
        _ ->
          [qual ++ "static inline float htensor_signum_f32(float x) { if (isnan(x) || x == 0.0f) return x; return x > 0.0f ? 1.0f : -1.0f; }" | sfSignum feats && not fastSignum]
            ++ [qual ++ "static inline float htensor_fmax_f32(float a, float b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0f && b == 0.0f) return signbit(a) ? b : a; return a > b ? a : b; }" | sfMax feats && not fastMinMax]
            ++ [qual ++ "static inline float htensor_fmin_f32(float a, float b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0f && b == 0.0f) return signbit(a) ? a : b; return a < b ? a : b; }" | sfMin feats && not fastMinMax]
   in baseFns ++ randFn

-- | Emit only the C / CUDA scalar helper functions actually referenced by a single-DType block.
cMathHelpers :: String -> MathFlags -> DType -> ScalarFeatures -> [String]
cMathHelpers qual mf dt feats =
  let philox =
        if sfRand feats
          then
            [ qual ++ "static inline void htensor_philox2x32(uint32_t k0, uint32_t c0, uint32_t c1, uint32_t* o0, uint32_t* o1) {",
              "  #pragma unroll",
              "  for (int r = 0; r < 7; ++r) {",
              "    uint64_t p = (uint64_t)c0 * 0xd256d193ULL;",
              "    uint32_t hi = (uint32_t)(p >> 32);",
              "    uint32_t lo = (uint32_t)p;",
              "    c0 = hi ^ k0 ^ c1;",
              "    c1 = lo;",
              "    k0 += 0x9e3779b9U;",
              "  }",
              "  *o0 = c0;",
              "  *o1 = c1;",
              "}"
            ]
          else []
      helpers = philox ++ emitDtHelpersWithoutPhilox qual mf dt feats
   in if null helpers then [] else helpers ++ [""]

-- | Shared C99 / CUDA scalar expression emitter (defaulting linear iteration variable to @"i"@).
emitScalarCExpr :: MathFlags -> DType -> (Int -> String) -> ScalarOp -> String
emitScalarCExpr mf dt = emitScalarCExprAt mf dt "i"

-- | Shared C99 / CUDA scalar expression emitter parameterized by the current linear iteration index @idxExpr@.
emitScalarCExprAt :: MathFlags -> DType -> String -> (Int -> String) -> ScalarOp -> String
emitScalarCExprAt = emitScalarCExprFull False

-- | Full C99 / CUDA scalar expression emitter (@isCuda@ selects device half intrinsics for 'SCast').
emitScalarCExprFull :: Bool -> MathFlags -> DType -> String -> (Int -> String) -> ScalarOp -> String
emitScalarCExprFull isCuda mf rawDt idxExpr argExpr = go
  where
    dt = computeDType rawDt
    ty = cTypeName dt
    fn = cMathFn dt
    fastSignum = ignoreNaNs mf && ignoreSignedZeros mf
    fastMinMax = ignoreSignedZeros mf
    go s = case s of
      SLit x -> cLiteral dt x
      SArg i -> argExpr i
      SLocal k -> "t" ++ show k
      SDimVar (DimId k) -> "((" ++ ty ++ ")d" ++ show k ++ ")"
      SNeg a -> "(-(" ++ go a ++ "))"
      SAbs a -> case dt of
        I64 -> "llabs(" ++ go a ++ ")"
        _ -> fn "fabs" ++ "(" ++ go a ++ ")"
      SSignum a -> case dt of
        F32 | not fastSignum -> "htensor_signum_f32(" ++ go a ++ ")"
        F64 | not fastSignum -> "htensor_signum_f64(" ++ go a ++ ")"
        _ ->
          "((" ++ ty ++ ")(((" ++ go a ++ ") > " ++ cZeroLit dt ++ ") - ((" ++ go a ++ ") < " ++ cZeroLit dt ++ ")))"
      SAdd a b -> "(" ++ go a ++ " + " ++ go b ++ ")"
      SSub a b -> "(" ++ go a ++ " - " ++ go b ++ ")"
      SMul a b -> "(" ++ go a ++ " * " ++ go b ++ ")"
      SDiv a b -> "(" ++ go a ++ " / " ++ go b ++ ")"
      SExp a -> fn "exp" ++ "(" ++ go a ++ ")"
      SLog a -> fn "log" ++ "(" ++ go a ++ ")"
      SSqrt a -> fn "sqrt" ++ "(" ++ go a ++ ")"
      SSin a -> fn "sin" ++ "(" ++ go a ++ ")"
      SCos a -> fn "cos" ++ "(" ++ go a ++ ")"
      STanh a -> fn "tanh" ++ "(" ++ go a ++ ")"
      SAsin a -> fn "asin" ++ "(" ++ go a ++ ")"
      SAcos a -> fn "acos" ++ "(" ++ go a ++ ")"
      SAtan a -> fn "atan" ++ "(" ++ go a ++ ")"
      SPow a b -> fn "pow" ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMax a b -> case dt of
        I64 -> "htensor_imax64(" ++ go a ++ ", " ++ go b ++ ")"
        F64 -> (if fastMinMax then "fmax" else "htensor_fmax_f64") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
        _ -> (if fastMinMax then "fmaxf" else "htensor_fmax_f32") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMin a b -> case dt of
        I64 -> "htensor_imin64(" ++ go a ++ ", " ++ go b ++ ")"
        F64 -> (if fastMinMax then "fmin" else "htensor_fmin_f64") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
        _ -> (if fastMinMax then "fminf" else "htensor_fmin_f32") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SSelectGt l r a b ->
        "((" ++ go l ++ ") > (" ++ go r ++ ") ? (" ++ go a ++ ") : (" ++ go b ++ "))"
      SGuardNz c v ->
        "((" ++ go c ++ ") != " ++ cZeroLit dt ++ " ? (" ++ go v ++ ") : " ++ cZeroLit dt ++ ")"
      SIota lay ->
        "((" ++ ty ++ ")(" ++ emitLayoutIndexC idxExpr lay ++ "))"
      SRandU01 salt seed lay ->
        let rFn = case dt of
              F64 -> "htensor_rand_u01_f64"
              I64 -> "htensor_rand_u01_i64"
              _ -> "htensor_rand_u01_f32"
         in rFn ++ "(" ++ show salt ++ "ULL, " ++ go seed ++ ", " ++ emitLayoutIndexC idxExpr lay ++ ")"
      SCast targetDt a
        | targetDt == dt -> go a
        | otherwise ->
            let inner = go a
             in case targetDt of
                  I64 -> "((" ++ ty ++ ")((int64_t)(" ++ inner ++ ")))"
                  F32 -> "((" ++ ty ++ ")((float)(" ++ inner ++ ")))"
                  F64 -> "((" ++ ty ++ ")((double)(" ++ inner ++ ")))"
                  F16
                    | isCuda -> "((" ++ ty ++ ")__half2float(__float2half((float)(" ++ inner ++ "))))"
                    | otherwise -> "((" ++ ty ++ ")htensor_f16_to_f32(htensor_f32_to_f16((float)(" ++ inner ++ "))))"
                  BF16
                    | isCuda -> "((" ++ ty ++ ")__bfloat162float(__float2bfloat16((float)(" ++ inner ++ "))))"
                    | otherwise -> "((" ++ ty ++ ")htensor_bf16_to_f32(htensor_f32_to_bf16((float)(" ++ inner ++ "))))"

nodeInputs :: NodeOp -> [NodeId]
nodeInputs = \case
  (OpInput _; OpConst _) -> []
  OpView vr -> [vrNode vr]
  OpMapReduce xs _ _ -> map vrNode xs
  OpArgExtremum _ vr _ -> [vrNode vr]
  OpContract cs ->
    [vrNode (ctA cs), vrNode (ctB cs)]
      ++ maybe [] (\c -> [vrNode c]) (ctC cs)
  OpScatter _ ps -> map (vrNode . spSrc) ps
  OpGather gs -> [vrNode (gsData gs), vrNode (gsIndices gs)]
  OpScatterAdd gs -> [vrNode (gsData gs), vrNode (gsIndices gs)]

remapViewRef :: (NodeId -> NodeId) -> ViewRef -> ViewRef
remapViewRef f vr = vr {vrNode = f (vrNode vr)}

remapGatherSpecInputs :: (NodeId -> NodeId) -> GatherSpec -> GatherSpec
remapGatherSpecInputs f gs =
  gs
    { gsData = remapViewRef f (gsData gs),
      gsIndices = remapViewRef f (gsIndices gs)
    }

remapNodeInputs :: (NodeId -> NodeId) -> NodeOp -> NodeOp
remapNodeInputs f op = case op of
  OpInput k -> OpInput k
  OpConst k -> OpConst k
  OpView vr -> OpView (remapViewRef f vr)
  OpMapReduce xs blk mRed -> OpMapReduce (map (remapViewRef f) xs) blk mRed
  OpArgExtremum isMax vr rlen -> OpArgExtremum isMax (remapViewRef f vr) rlen
  OpContract cs ->
    OpContract
      cs
        { ctA = remapViewRef f (ctA cs),
          ctB = remapViewRef f (ctB cs),
          ctC = fmap (remapViewRef f) (ctC cs)
        }
  OpScatter bg ps ->
    OpScatter bg [p {spSrc = remapViewRef f (spSrc p)} | p <- ps]
  OpGather gs -> OpGather (remapGatherSpecInputs f gs)
  OpScatterAdd gs -> OpScatterAdd (remapGatherSpecInputs f gs)

data LowerState = LowerState
  { lsNextId :: !NodeId,
    lsNodesRev :: ![IRNode],
    lsNodeDims :: !(IntMap [SymDim]),
    lsNodeDTypes :: !(IntMap DType),
    lsConstsRev :: ![ConstVec],
    lsNextConst :: !Int,
    lsConstMap :: !(Map (Ptr (), Int, Int, DType) Int),
    lsMaxInput :: !Int,
    lsInputShapes :: !(IntMap [SymDim]),
    lsInputDTypes :: !(IntMap DType),
    lsCse :: !(Map (DType, NodeOp, [SymDim]) NodeId),
    lsDimParamsRev :: ![DimParam],
    lsDimByName :: !(Map String DimParam),
    lsNextDimId :: !Int,
    lsAllowAdParams :: !Bool,
    lsNextOuterRef :: !Int,
    lsOuterRefToSlot :: !(IntMap Int),
    lsSlotToOuterRef :: !(IntMap NodeId),
    lsSubGraphMemo :: !(Map ((Word64, Word64), [NodeId]) (IntMap NodeId)),
    lsStopGradNodes :: !IntSet,
    lsStopGradCse :: !(IntMap NodeId)
  }

emptyLowerState :: Bool -> LowerState
emptyLowerState allowAd =
  LowerState
    { lsNextId = 0,
      lsNodesRev = [],
      lsNodeDims = IM.empty,
      lsNodeDTypes = IM.empty,
      lsConstsRev = [],
      lsNextConst = 0,
      lsConstMap = Map.empty,
      lsMaxInput = -1,
      lsInputShapes = IM.empty,
      lsInputDTypes = IM.empty,
      lsCse = Map.empty,
      lsDimParamsRev = [],
      lsDimByName = Map.empty,
      lsNextDimId = 0,
      lsAllowAdParams = allowAd,
      lsNextOuterRef = 0,
      lsOuterRefToSlot = IM.empty,
      lsSlotToOuterRef = IM.empty,
      lsSubGraphMemo = Map.empty,
      lsStopGradNodes = IS.empty,
      lsStopGradCse = IM.empty
    }

internDimParam :: String -> Int -> State LowerState DimParam
internDimParam nm minV = do
  st <- get
  case Map.lookup nm (lsDimByName st) of
    Just existing ->
      if minV > dpMinVal existing
        then do
          let upgraded = existing {dpMinVal = minV}
              rev' = [if dpId d == dpId upgraded then upgraded else d | d <- lsDimParamsRev st]
          put st {lsDimByName = Map.insert nm upgraded (lsDimByName st), lsDimParamsRev = rev'}
          return upgraded
        else return existing
    Nothing -> do
      let did = DimId (lsNextDimId st)
          dp = DimParam {dpId = did, dpName = nm, dpMinVal = minV, dpHint = Nothing}
      put
        st
          { lsNextDimId = lsNextDimId st + 1,
            lsDimParamsRev = dp : lsDimParamsRev st,
            lsDimByName = Map.insert nm dp (lsDimByName st)
          }
      return dp

remapSymDimIds :: IntMap DimParam -> SymDim -> SymDim
remapSymDimIds dimMap = evalPoly
  where
    evalPoly (SymDim mp) =
      Map.foldlWithKey'
        ( \acc (Monomial fs) coeff ->
            acc + sdConst coeff * product [remapAtom a ^ e | (a, e) <- fs]
        )
        0
        mp
    remapAtom (AtomVar dv) =
      case IM.lookup (unDimId (dvId dv)) dimMap of
        Just dp -> sdParam dp
        Nothing -> sdVar dv
    remapAtom (AtomDiv p q) = sdDiv (evalPoly p) (evalPoly q)

remapLayoutDimIds :: IntMap DimParam -> IndexLayout -> IndexLayout
remapLayoutDimIds dm (IndexLayout off ms) =
  normalizeLayout $
    IndexLayout (remapSymDimIds dm off) [Mode (remapSymDimIds dm d) (remapSymDimIds dm s) | Mode d s <- ms]

remapScalarDimIds :: IntMap DimParam -> ScalarOp -> ScalarOp
remapScalarDimIds dm = go
  where
    go s = case s of
      SLit x -> SLit x
      SArg i -> SArg i
      SLocal k -> SLocal k
      SDimVar (DimId k) -> SDimVar (maybe (DimId k) dpId (IM.lookup k dm))
      SNeg a -> SNeg (go a)
      SAbs a -> SAbs (go a)
      SSignum a -> SSignum (go a)
      SAdd a b -> SAdd (go a) (go b)
      SSub a b -> SSub (go a) (go b)
      SMul a b -> SMul (go a) (go b)
      SDiv a b -> SDiv (go a) (go b)
      SExp a -> SExp (go a)
      SLog a -> SLog (go a)
      SSqrt a -> SSqrt (go a)
      SSin a -> SSin (go a)
      SCos a -> SCos (go a)
      STanh a -> STanh (go a)
      SAsin a -> SAsin (go a)
      SAcos a -> SAcos (go a)
      SAtan a -> SAtan (go a)
      SPow a b -> SPow (go a) (go b)
      SMax a b -> SMax (go a) (go b)
      SMin a b -> SMin (go a) (go b)
      SSelectGt l r a b -> SSelectGt (go l) (go r) (go a) (go b)
      SGuardNz c v -> SGuardNz (go c) (go v)
      SIota lay -> SIota (remapLayoutDimIds dm lay)
      SRandU01 salt a lay -> SRandU01 salt (go a) (remapLayoutDimIds dm lay)
      SCast dt a -> SCast dt (go a)

remapNodeOpDimIds :: IntMap DimParam -> NodeOp -> NodeOp
remapNodeOpDimIds dm op =
  let rVR (ViewRef nid lay) = ViewRef nid (remapLayoutDimIds dm lay)
      rGS gs =
        GatherSpec
          { gsData = rVR (gsData gs),
            gsIndices = rVR (gsIndices gs),
            gsInner = remapSymDimIds dm (gsInner gs),
            gsAxisLen = remapSymDimIds dm (gsAxisLen gs),
            gsIdxLen = remapSymDimIds dm (gsIdxLen gs),
            gsOuter = remapSymDimIds dm (gsOuter gs)
          }
   in case op of
        OpInput k -> OpInput k
        OpConst k -> OpConst k
        OpView vr -> OpView (rVR vr)
        OpMapReduce xs (ScalarBlock bs r) mRed ->
          OpMapReduce
            (map rVR xs)
            (ScalarBlock (map (remapScalarDimIds dm) bs) (remapScalarDimIds dm r))
            (fmap (\(ReduceSpec rop rl) -> ReduceSpec rop (remapSymDimIds dm rl)) mRed)
        OpArgExtremum isMax vr rl ->
          OpArgExtremum isMax (rVR vr) (remapSymDimIds dm rl)
        OpContract cs ->
          OpContract
            cs
              { ctA = rVR (ctA cs),
                ctB = rVR (ctB cs),
                ctBatch = remapSymDimIds dm (ctBatch cs),
                ctM = remapSymDimIds dm (ctM cs),
                ctK = remapSymDimIds dm (ctK cs),
                ctN = remapSymDimIds dm (ctN cs),
                ctC = fmap rVR (ctC cs)
              }
        OpScatter bg ps ->
          OpScatter bg [ScatterPiece (rVR (spSrc p)) (remapLayoutDimIds dm (spDstLayout p)) | p <- ps]
        OpGather gs -> OpGather (rGS gs)
        OpScatterAdd gs -> OpScatterAdd (rGS gs)

emitNode :: DType -> [SymDim] -> SymDim -> NodeOp -> State LowerState NodeId
emitNode dt dims sz op = do
  st <- get
  case Map.lookup (dt, op, dims) (lsCse st) of
    Just existing -> return existing
    Nothing -> do
      let nid = lsNextId st
          node = IRNode nid dt dims sz op
      put
        st
          { lsNextId = nid + 1,
            lsNodesRev = node : lsNodesRev st,
            lsNodeDims = IM.insert nid dims (lsNodeDims st),
            lsNodeDTypes = IM.insert nid dt (lsNodeDTypes st),
            lsCse = Map.insert (dt, op, dims) nid (lsCse st)
          }
      return nid

emitStopGradNode :: DType -> [SymDim] -> SymDim -> NodeId -> State LowerState NodeId
emitStopGradNode dt dims sz srcId = do
  st <- get
  case IM.lookup srcId (lsStopGradCse st) of
    Just existing -> return existing
    Nothing -> do
      let nid = lsNextId st
          node = IRNode nid dt dims sz (OpView (ViewRef srcId (idLayout dims)))
      put
        st
          { lsNextId = nid + 1,
            lsNodesRev = node : lsNodesRev st,
            lsNodeDims = IM.insert nid dims (lsNodeDims st),
            lsNodeDTypes = IM.insert nid dt (lsNodeDTypes st),
            lsStopGradNodes = IS.insert nid (lsStopGradNodes st),
            lsStopGradCse = IM.insert srcId nid (lsStopGradCse st)
          }
      return nid

addConst :: ConstVec -> State LowerState Int
addConst vec = do
  st <- get
  let key = constIdentity vec
  case Map.lookup key (lsConstMap st) of
    Just existingCid -> return existingCid
    Nothing -> do
      let cid = lsNextConst st
      put
        st
          { lsNextConst = cid + 1,
            lsConstsRev = vec : lsConstsRev st,
            lsConstMap = Map.insert key cid (lsConstMap st)
          }
      return cid

recordInput :: Int -> DType -> [SymDim] -> State LowerState ()
recordInput slot dt dims = modify' $ \st ->
  case (IM.lookup slot (lsInputShapes st), IM.lookup slot (lsInputDTypes st)) of
    (Just prevDims, _)
      | prevDims /= dims ->
          error $
            "Data.Tensor.Compiler.IR.lowerTensor: input slot "
              ++ show slot
              ++ " shape conflict ("
              ++ show prevDims
              ++ " vs "
              ++ show dims
              ++ ")"
    (_, Just prevDt)
      | prevDt /= dt ->
          error $
            "Data.Tensor.Compiler.IR.lowerTensor: input slot "
              ++ show slot
              ++ " DType conflict ("
              ++ show prevDt
              ++ " vs "
              ++ show dt
              ++ ")"
    _ ->
      st
        { lsMaxInput = max (lsMaxInput st) slot,
          lsInputShapes = IM.insert slot dims (lsInputShapes st),
          lsInputDTypes = IM.insert slot dt (lsInputDTypes st)
        }

lowerDimSpec :: DimSpec -> State LowerState SymDim
lowerDimSpec = \case
  SpecFix n -> return (sdConst n)
  SpecSym nm minV -> sdParam <$> internDimParam nm minV
  SpecAdd a b -> (+) <$> lowerDimSpec a <*> lowerDimSpec b
  SpecMul a b -> (*) <$> lowerDimSpec a <*> lowerDimSpec b
  SpecDiv a b -> sdDiv <$> lowerDimSpec a <*> lowerDimSpec b

requireMinSymDim :: String -> SymDim -> Int -> State LowerState ()
requireMinSymDim opName sd reqMin
  | reqMin <= 0 = return ()
  | Just c <- sdAsConst sd =
      when (c < reqMin) $
        error $
          "Data.Tensor.Compiler.IR.lowerTensor ("
            ++ opName
            ++ "): extent "
            ++ show c
            ++ " is smaller than required minimum "
            ++ show reqMin
  | SymDim mp <- sd,
    [(Monomial [(AtomVar dv, 1)], 1)] <- Map.toList mp = do
      _ <- internDimParam (dvName dv) reqMin
      return ()
  | sdLt sd (sdConst reqMin) =
      error $
        "Data.Tensor.Compiler.IR.lowerTensor ("
          ++ opName
          ++ "): symbolic extent "
          ++ show sd
          ++ " is smaller than required minimum "
          ++ show reqMin
  | otherwise = return ()

lowerTensor :: forall e k (sh :: [k]). (TensorScalar e, TensorShape sh) => Tensor E sh e -> Graph
lowerTensor arr = lowerTensors [SomeTensorE arr]

-- | Lower one or more heterogeneous symbolic outputs into a single shared SSA 'Graph'.
lowerTensors :: [SomeTensorE tag] -> Graph
lowerTensors arrs = fst (lowerTensorsImpl False arrs)

-- | Lower symbolic outputs for reverse-mode AD, permitting 'EAdParam' markers and
-- capturing any free outer 'ERef' bindings cleanly.
lowerTensorsForAD :: [SomeTensorE tag] -> (Graph, IntMap NodeId)
lowerTensorsForAD = lowerTensorsImpl True

lowerTensorsImpl :: Bool -> [SomeTensorE tag] -> (Graph, IntMap NodeId)
lowerTensorsImpl allowAd arrs =
  let (outIds, st) = runState (mapM (\(SomeTensorE t) -> go t) arrs) (emptyLowerState allowAd)
      finalDimParams = reverse (lsDimParamsRev st)
      rawNodes = reverse (lsNodesRev st)
      (finalNodes, finalInputShapes)
        | null finalDimParams = (rawNodes, lsInputShapes st)
        | otherwise =
            let finalDimMap = IM.fromList [(unDimId (dpId dp), dp) | dp <- finalDimParams]
                syncDims = map (remapSymDimIds finalDimMap)
             in ( [ IRNode
                      { nodeId = nodeId n,
                        nodeDType = nodeDType n,
                        nodeDims = syncDims (nodeDims n),
                        nodeSize = remapSymDimIds finalDimMap (nodeSize n),
                        nodeOp = remapNodeOpDimIds finalDimMap (nodeOp n)
                      }
                  | n <- rawNodes
                  ],
                  IM.map syncDims (lsInputShapes st)
                )
      _ = Set.empty
   in ( Graph
          { gDimParams = finalDimParams,
            gNumInputs = lsMaxInput st + 1,
            gInputShapes = finalInputShapes,
            gInputDTypes = lsInputDTypes st,
            gConsts = reverse (lsConstsRev st),
            gNodes = finalNodes,
            gOutputs = outIds,
            gStopGradNodes = lsStopGradNodes st
          },
        lsSlotToOuterRef st
      )
  where
    go :: forall k (sh' :: [k]) e'. (TensorScalar e', TensorShape sh') => Tensor E sh' e' -> State LowerState NodeId
    go e = do
      let curDt = dtypeOf @e'
          emit = emitNode curDt
      dims <- mapM lowerDimSpec (shapeSpecs @sh')
      let sz = product dims
      case e of
        ERef nid -> do
          st <- get
          case IM.lookup nid (lsNodeDims st) of
            Nothing
              | lsAllowAdParams st -> do
                  case IM.lookup nid (lsOuterRefToSlot st) of
                    Just slot -> emit dims sz (OpInput slot)
                    Nothing -> do
                      let idx = lsNextOuterRef st
                          slot = adOuterRefSlot idx
                      put
                        st
                          { lsNextOuterRef = idx + 1,
                            lsOuterRefToSlot = IM.insert nid slot (lsOuterRefToSlot st),
                            lsSlotToOuterRef = IM.insert slot nid (lsSlotToOuterRef st)
                          }
                      emit dims sz (OpInput slot)
              | otherwise ->
                  error $
                    "Data.Tensor.Compiler.IR.lowerTensor: dangling ERef %"
                      ++ show nid
                      ++ " (letTensor variable escaped its scope)"
            Just refDims
              | refDims /= dims ->
                  error $
                    "Data.Tensor.Compiler.IR.lowerTensor: ERef %"
                      ++ show nid
                      ++ " shape mismatch ("
                      ++ show refDims
                      ++ " vs "
                      ++ show dims
                      ++ ")"
              | otherwise -> return nid
        EAdParam j -> do
          st <- get
          unless (lsAllowAdParams st) $
            error "Data.Tensor.Compiler.IR.lowerTensor: internal EAdParam escaped AD context"
          emit dims sz (OpInput (adParamSlot j))
        ESubGraph paramExprs rawPayload outIdx -> do
          case cast rawPayload :: Maybe AdSubGraph of
            Nothing ->
              error "Data.Tensor.Compiler.IR.lowerTensor: invalid ESubGraph payload type"
            Just (AdSubGraph digest subG outerRefMap) -> do
              paramIds <- mapM (\(SomeTensorE pe) -> go pe) paramExprs
              let memoKey = (digest, paramIds)
              mCached <- gets (Map.lookup memoKey . lsSubGraphMemo)
              outMap <- case mCached of
                Just outs -> return outs
                Nothing -> do
                  dimRemapPairs <-
                    mapM
                      (\dp -> (\outerDp -> (unDimId (dpId dp), outerDp)) <$> internDimParam (dpName dp) (dpMinVal dp))
                      (gDimParams subG)
                  let dimRemap = IM.fromList dimRemapPairs
                      paramSlotMap = IM.fromList [(adParamSlot j, pid) | (j, pid) <- zip [0 :: Int ..] paramIds]
                      subConsts = IM.fromList (zip [0 :: Int ..] (gConsts subG))
                  subIdMap <- foldM (spliceNode dimRemap paramSlotMap outerRefMap subConsts (gStopGradNodes subG)) IM.empty (gNodes subG)
                  let outs =
                        IM.fromList
                          [ (k, subIdMap IM.! oid)
                          | (k, oid) <- zip [0 :: Int ..] (gOutputs subG)
                          ]
                  modify' (\s -> s {lsSubGraphMemo = Map.insert memoKey outs (lsSubGraphMemo s)})
                  return outs
              return (outMap IM.! outIdx)
        EInput (InputId slot) -> do
          when (slot < 0) $
            error ("Data.Tensor.Compiler.IR.lowerTensor: negative input slot " ++ show slot)
          recordInput slot curDt dims
          emit dims sz (OpInput slot)
        EConst ts -> do
          let vec = toStorableVector ts
              expectedLen = sdToIntOrErr "lowerTensor.EConst" sz
          when (VS.length vec /= expectedLen) $
            error $
              "Data.Tensor.Compiler.IR.lowerTensor: constTensor backing length mismatch (expected "
                ++ show expectedLen
                ++ " for shape "
                ++ show dims
                ++ ", got "
                ++ show (VS.length vec)
                ++ ")"
          cid <- addConst (packConstVec vec)
          emit dims sz (OpConst cid)
        EPointwise expr args -> do
          argIds <- mapM go args
          rawBlk <- lowerExpWith dims (\nm minV -> dpId <$> internDimParam nm minV) expr
          let lay = idLayout dims
              (dedupRev, oldToDedup, _) =
                foldl'
                  ( \(acc, idxMap, seen) (oldIdx, aid) ->
                      case IM.lookup aid seen of
                        Just newIdx -> (acc, IM.insert oldIdx newIdx idxMap, seen)
                        Nothing ->
                          let newIdx = IM.size seen
                           in (ViewRef aid lay : acc, IM.insert oldIdx newIdx idxMap, IM.insert aid newIdx seen)
                  )
                  ([], IM.empty, IM.empty)
                  (zip [0 :: Int ..] argIds)
              vrs = reverse dedupRev
              blk =
                if length vrs == length argIds
                  then rawBlk
                  else
                    simplifyScalarBlock
                      strictMath
                      ScalarBlock
                        { sbBindings = map (substScalar (\i -> SArg (oldToDedup IM.! i))) (sbBindings rawBlk),
                          sbResult = substScalar (\i -> SArg (oldToDedup IM.! i)) (sbResult rawBlk)
                        }
          emit dims sz (OpMapReduce vrs blk Nothing)
        ETranspose a -> do
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [mVal, nVal] -> emit dims sz (OpView (ViewRef aid (transposeLayout mVal nVal)))
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid ETranspose dims " ++ show other)
        EPermute perm a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
          emit dims sz (OpView (ViewRef aid (permuteLayout srcDims perm)))
        ESliceAxis ax start len a -> do
          when (start < 0 || len < 0) $
            error $
              "Data.Tensor.Compiler.IR.lowerTensor: negative slice bounds (start="
                ++ show start
                ++ ", len="
                ++ show len
                ++ ")"
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
          requireMinSymDim "sliceAxis" (srcDims !! ax) (start + len)
          emit dims sz (OpView (ViewRef aid (sliceAxisLayout srcDims ax (sdConst start) (sdConst len))))
        EPadAxis ax before _after fillVal a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              srcSz = product srcDims
              srcLen = srcDims !! ax
              dstLay = sliceAxisLayout dims ax (sdConst before) srcLen
              pieces =
                [ ScatterPiece (ViewRef aid (idLayout srcDims)) dstLay
                | not (sdIsZero srcSz)
                ]
          emit dims sz (OpScatter (toScalarLit fillVal) pieces)
        EConcatAxis ax a b -> do
          aid <- go a
          bid <- go b
          st <- get
          let dimsA = lsNodeDims st IM.! aid
              dimsB = lsNodeDims st IM.! bid
              lenA = dimsA !! ax
              lenB = dimsB !! ax
              pieces =
                [ ScatterPiece (ViewRef aid (idLayout dimsA)) (sliceAxisLayout dims ax 0 lenA)
                | not (sdIsZero (product dimsA))
                ]
                  ++ [ ScatterPiece (ViewRef bid (idLayout dimsB)) (sliceAxisLayout dims ax lenA lenB)
                     | not (sdIsZero (product dimsB))
                     ]
          emit dims sz (OpScatter (litZero curDt) pieces)
        EDiagMat a -> do
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [nVal] ->
              let pieces =
                    [ ScatterPiece (ViewRef aid (idLayout [nVal])) (diagLayout nVal)
                    | not (sdIsZero nVal)
                    ]
               in emit dims sz (OpScatter (litZero curDt) pieces)
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid EDiagMat dims " ++ show other)
        EBroadcastRow a -> do
          aid <- go a
          case dims of
            [m, n] -> emit dims sz (OpView (ViewRef aid (broadcastRowLayout m n)))
            _ -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid broadcastRow dims " ++ show dims)
        EBroadcastCol a -> do
          aid <- go a
          case dims of
            [m, n] -> emit dims sz (OpView (ViewRef aid (broadcastColLayout m n)))
            _ -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid broadcastCol dims " ++ show dims)
        EBroadcastScalar a -> do
          aid <- go a
          emit dims sz (OpView (ViewRef aid (broadcastScalarLayout sz)))
        EExpandAxis ax newSpec a -> do
          aid <- go a
          newD <- lowerDimSpec newSpec
          st <- get
          let srcDims = lsNodeDims st IM.! aid
          emit dims sz (OpView (ViewRef aid (expandAxisLayout srcDims ax newD)))
        EReshape a -> do
          aid <- go a
          emit dims sz (OpView (ViewRef aid (idLayout dims)))
        EView a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              srcSz = product srcDims
          when (srcSz /= sz) $
            error $
              "Data.Tensor.Compiler.IR.lowerTensor: unsafeReshape size mismatch ("
                ++ show srcDims
                ++ " ["
                ++ show srcSz
                ++ " elems] -> "
                ++ show dims
                ++ " ["
                ++ show sz
                ++ " elems])"
          emit dims sz (OpView (ViewRef aid (idLayout dims)))
        EMatMul a b -> do
          aid <- go a
          bid <- go b
          st <- get
          case (lsNodeDims st IM.! aid, lsNodeDims st IM.! bid) of
            (mVal : pVal : batchDims, _ : nVal : _) -> do
              let batch = product batchDims
                  dimsA = if sdIsOne batch then [mVal, pVal] else [mVal, pVal, batch]
                  dimsB = if sdIsOne batch then [pVal, nVal] else [pVal, nVal, batch]
                  spec =
                    ContractSpec
                      { ctA = ViewRef aid (idLayout dimsA),
                        ctB = ViewRef bid (idLayout dimsB),
                        ctBatch = batch,
                        ctM = mVal,
                        ctK = pVal,
                        ctN = nVal,
                        ctAlpha = litOne curDt,
                        ctBeta = litZero curDt,
                        ctC = Nothing
                      }
              emit dims sz (OpContract spec)
            _ -> error "Data.Tensor.Compiler.IR.lowerTensor: invalid EMatMul rank"
        EIm2Col kH kW sH sW outH outW a -> do
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [hVal, wVal, cInVal, batch] ->
              let outHSD = sdConst outH
                  outWSD = sdConst outW
                  sHSD = sdConst sH
                  sWSD = sdConst sW
                  outHW = outHSD * outWSD
                  kHW = sdConst (kH * kW)
                  kCols = kHW * cInVal
                  pieces =
                    if sdIsZero outHW || sdIsZero kCols || sdIsZero batch
                      then []
                      else
                        [ ScatterPiece (ViewRef aid srcLay) dstLay
                        | kw <- [0 .. kW - 1],
                          kh <- [0 .. kH - 1],
                          let srcLay =
                                normalizeLayout $
                                  IndexLayout
                                    (sdConst kh + hVal * sdConst kw)
                                    [ Mode outHSD sHSD,
                                      Mode outWSD (hVal * sWSD),
                                      Mode cInVal (hVal * wVal),
                                      Mode batch (hVal * wVal * cInVal)
                                    ]
                              patchIdx = sdConst (kh + kH * kw)
                              dstLay =
                                normalizeLayout $
                                  IndexLayout
                                    (patchIdx * outHW)
                                    [ Mode outHW 1,
                                      Mode cInVal (outHW * kHW),
                                      Mode batch (outHW * kCols)
                                    ]
                        ]
               in emit dims sz (OpScatter (litZero curDt) pieces)
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid EIm2Col dims " ++ show other)
        ERow i a -> do
          when (i < 0) $
            error ("Data.Tensor.Compiler.IR.lowerTensor: row index " ++ show i ++ " out of bounds")
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [mVal, nVal] -> do
              requireMinSymDim "rowAt" mVal (i + 1)
              emit dims sz (OpView (ViewRef aid (rowLayout (sdConst i) mVal nVal)))
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid ERow dims " ++ show other)
        ECol j a -> do
          when (j < 0) $
            error ("Data.Tensor.Compiler.IR.lowerTensor: column index " ++ show j ++ " out of bounds")
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [mVal, nVal] -> do
              requireMinSymDim "colAt" nVal (j + 1)
              emit dims sz (OpView (ViewRef aid (colLayout (sdConst j) mVal nVal)))
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid ECol dims " ++ show other)
        EDiag a -> do
          aid <- go a
          st <- get
          case lsNodeDims st IM.! aid of
            [nVal, _] -> emit dims sz (OpView (ViewRef aid (diagLayout nVal)))
            other -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid EDiag dims " ++ show other)
        ESumAll a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              szA = product srcDims
          emit dims sz (OpMapReduce [ViewRef aid (idLayout srcDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum szA)))
        EReduceAll symOp a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              szA = product srcDims
          emit dims sz (OpMapReduce [ViewRef aid (idLayout srcDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec (toRedOp symOp) szA)))
        EReduceAxis symOp ax a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              redLen = srcDims !! ax
              lay = reduceAxisLayout srcDims ax
          emit dims sz (OpMapReduce [ViewRef aid lay] (scalarBlock (SArg 0)) (Just (ReduceSpec (toRedOp symOp) redLen)))
        EArgExtremum isMax ax a -> do
          aid <- go a
          st <- get
          let srcDims = lsNodeDims st IM.! aid
              redLen = srcDims !! ax
              lay = reduceAxisLayout srcDims ax
          requireMinSymDim (if isMax then "argmaxAxis" else "argminAxis") redLen 1
          emit dims sz (OpArgExtremum isMax (ViewRef aid lay) redLen)
        EGather ax dataT idxT -> do
          dataId <- go dataT
          idxId <- go idxT
          st <- get
          let dataDims = lsNodeDims st IM.! dataId
              idxDims = lsNodeDims st IM.! idxId
              inner = product (take ax dataDims)
              axisLen = dataDims !! ax
              outer = product (drop (ax + 1) dataDims)
              idxLen = product idxDims
              dataLay = idLayout [inner, axisLen, outer]
              idxLay = normalizeLayout (IndexLayout 0 [Mode inner 0, Mode idxLen 1, Mode outer 0])
          emit
            dims
            sz
            ( OpGather
                GatherSpec
                  { gsData = ViewRef dataId dataLay,
                    gsIndices = ViewRef idxId idxLay,
                    gsInner = inner,
                    gsAxisLen = axisLen,
                    gsIdxLen = idxLen,
                    gsOuter = outer
                  }
            )
        EGatherAlong ax dataT idxT -> do
          dataId <- go dataT
          idxId <- go idxT
          st <- get
          let dataDims = lsNodeDims st IM.! dataId
              inner = product (take ax dataDims)
              axisLen = dataDims !! ax
              outer = product (drop (ax + 1) dataDims)
              idxLen = if length dims == length dataDims then dims !! ax else sdConst 1
              dataLay = idLayout [inner, axisLen, outer]
              idxLay = idLayout [inner, idxLen, outer]
          emit
            dims
            sz
            ( OpGather
                GatherSpec
                  { gsData = ViewRef dataId dataLay,
                    gsIndices = ViewRef idxId idxLay,
                    gsInner = inner,
                    gsAxisLen = axisLen,
                    gsIdxLen = idxLen,
                    gsOuter = outer
                  }
            )
        EScatterAdd ax srcT idxT -> do
          srcId <- go srcT
          idxId <- go idxT
          st <- get
          let idxDims = lsNodeDims st IM.! idxId
              inner = product (take ax dims)
              axisLen = dims !! ax
              outer = product (drop (ax + 1) dims)
              idxLen = product idxDims
              srcLay = idLayout [inner, idxLen, outer]
              idxLay = normalizeLayout (IndexLayout 0 [Mode inner 0, Mode idxLen 1, Mode outer 0])
          emit
            dims
            sz
            ( OpScatterAdd
                GatherSpec
                  { gsData = ViewRef srcId srcLay,
                    gsIndices = ViewRef idxId idxLay,
                    gsInner = inner,
                    gsAxisLen = axisLen,
                    gsIdxLen = idxLen,
                    gsOuter = outer
                  }
            )
        EScatterAddAlong ax srcT idxT -> do
          srcId <- go srcT
          idxId <- go idxT
          st <- get
          let srcDims = lsNodeDims st IM.! srcId
              inner = product (take ax dims)
              axisLen = dims !! ax
              outer = product (drop (ax + 1) dims)
              idxLen = if length srcDims == length dims then srcDims !! ax else sdConst 1
              srcLay = idLayout [inner, idxLen, outer]
              idxLay = idLayout [inner, idxLen, outer]
          emit
            dims
            sz
            ( OpScatterAdd
                GatherSpec
                  { gsData = ViewRef srcId srcLay,
                    gsIndices = ViewRef idxId idxLay,
                    gsInner = inner,
                    gsAxisLen = axisLen,
                    gsIdxLen = idxLen,
                    gsOuter = outer
                  }
            )
        ECast a -> do
          aid <- go a
          st <- get
          let srcDt = lsNodeDTypes st IM.! aid
          if srcDt == curDt
            then return aid
            else emit dims sz (OpMapReduce [ViewRef aid (idLayout dims)] (scalarBlock (SCast curDt (SArg 0))) Nothing)
        ELet rhs body -> do
          rhsId <- go rhs
          go (body (ERef rhsId))
        ELetTyped rhs body -> do
          rhsId <- go rhs
          go (body (ERef rhsId))
        EStopGrad a -> do
          st <- get
          if lsAllowAdParams st
            then do
              aid <- go a
              emitStopGradNode curDt dims sz aid
            else go a
      where
        toRedOp SymSum = RedSum
        toRedOp SymMax = RedMax
        toRedOp SymMin = RedMin

        spliceNode dimRemap paramSlotMap outerRefMap subConsts subStopGrads idMap sn = do
          let sDt = nodeDType sn
              sDims = map (remapSymDimIds dimRemap) (nodeDims sn)
              sSz = remapSymDimIds dimRemap (nodeSize sn)
              remappedOp = remapNodeOpDimIds dimRemap (nodeOp sn)
          mappedId <-
            if IS.member (nodeId sn) subStopGrads
              then case remappedOp of
                OpView (ViewRef srcId _) ->
                  emitStopGradNode sDt sDims sSz (idMap IM.! srcId)
                _ -> error "Data.Tensor.Compiler.IR.spliceNode: unexpected non-view stopGrad node"
              else case remappedOp of
                OpInput slot
                  | Just pid <- IM.lookup slot paramSlotMap -> return pid
                  | Just outerNid <- IM.lookup slot outerRefMap -> do
                      st <- get
                      case IM.lookup outerNid (lsNodeDims st) of
                        Just _ -> return outerNid
                        Nothing
                          | lsAllowAdParams st -> do
                              case IM.lookup outerNid (lsOuterRefToSlot st) of
                                Just s -> emitNode sDt sDims sSz (OpInput s)
                                Nothing -> do
                                  let idx = lsNextOuterRef st
                                      s = adOuterRefSlot idx
                                  put
                                    st
                                      { lsNextOuterRef = idx + 1,
                                        lsOuterRefToSlot = IM.insert outerNid s (lsOuterRefToSlot st),
                                        lsSlotToOuterRef = IM.insert s outerNid (lsSlotToOuterRef st)
                                      }
                                  emitNode sDt sDims sSz (OpInput s)
                          | otherwise ->
                              error ("Data.Tensor.Compiler.IR.spliceNode: dangling outer ERef %" ++ show outerNid)
                  | slot >= 0 -> do
                      recordInput slot sDt sDims
                      emitNode sDt sDims sSz (OpInput slot)
                  | otherwise -> do
                      st <- get
                      if lsAllowAdParams st
                        then emitNode sDt sDims sSz (OpInput slot)
                        else error ("Data.Tensor.Compiler.IR.spliceNode: unbound AD input slot " ++ show slot)
                OpConst cid -> do
                  newCid <- addConst (subConsts IM.! cid)
                  emitNode sDt sDims sSz (OpConst newCid)
                otherOp ->
                  emitNode sDt sDims sSz (remapNodeInputs (idMap IM.!) otherOp)
          return (IM.insert (nodeId sn) mappedId idMap)
