{-# LANGUAGE OrPatterns #-}

module Data.Tensor.Compiler.EGraph
  ( -- * Backend-Parameterized Cost Model
    CostModel (..),
    defaultCostModel,
    cpuCostModel,
    cudaCostModel,
    graphDagCost,
    graphDagCostWith,

    -- * Pure Functional Equality Saturation (E-Graph)
    EClassId,
    ENode (..),
    RewriteRule (..),
    defaultRewriteRules,
    saturateAndExtract,
    saturateAndExtractWith,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import qualified Data.IntSet as IS
import Data.List (nub)
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.SymDim

-- ============================================================================
-- Backend-Parameterized Hardware Cost Model
-- ============================================================================

-- | Pure hardware cost parameters supplied by each 'Backend' to guide e-graph
-- extraction and fusion-vs-CSE decisions without leaking backend logic into IR.
data CostModel = CostModel
  { cmName :: !String,
    -- | Weight per multiply-accumulate FLOP in 'OpContract'.
    cmContractFlopWeight :: !Double,
    -- | Fixed kernel dispatch / synchronization overhead per materialized node.
    cmLaunchOverhead :: !Double,
    -- | Weight per element read or written to main memory.
    cmMemoryElemWeight :: !Double,
    -- | Weight per scalar arithmetic / transcendental cost unit.
    cmScalarCostWeight :: !Double,
    -- | Maximum 'blockCost' eligible for multi-use recomputation fusion instead of CSE.
    cmRecomputeBudget :: !Int,
    -- | Minimum element count at which a 2D transpose stays materialized (e.g. tiled shared-memory
    -- transpose on GPU) rather than fusing uncoalesced strided reads into a 1D elementwise kernel.
    cmMaterializeTransposeMinElems :: !Int
  }
  deriving (Eq, Ord, Show)

cpuCostModel :: CostModel
cpuCostModel =
  CostModel
    { cmName = "CPU",
      cmContractFlopWeight = 0.05,
      cmLaunchOverhead = 60.0,
      cmMemoryElemWeight = 1.0,
      cmScalarCostWeight = 0.5,
      cmRecomputeBudget = 4,
      cmMaterializeTransposeMinElems = 4194304
    }

cudaCostModel :: CostModel
cudaCostModel =
  CostModel
    { cmName = "CUDA",
      cmContractFlopWeight = 0.02,
      cmLaunchOverhead = 4000.0,
      cmMemoryElemWeight = 4.0,
      cmScalarCostWeight = 0.1,
      cmRecomputeBudget = 12,
      cmMaterializeTransposeMinElems = 16384
    }

defaultCostModel :: CostModel
defaultCostModel = cpuCostModel

-- | Estimate the self execution cost of a single IR operation under a 'CostModel' and dimension hints.
opSelfCost :: IntMap Int -> CostModel -> [SymDim] -> NodeOp -> Double
opSelfCost hints cm dims op =
  let est sd = fromIntegral (evalSymDimHint hints defaultDimHint sd) :: Double
      symSz = product dims
      sz = est symSz
   in case op of
        (OpInput _; OpConst _) -> 0
        OpView (ViewRef _ lay)
          | isIdentityLayout symSz lay -> 0
          | otherwise -> cmLaunchOverhead cm + 2.0 * sz * cmMemoryElemWeight cm
        OpMapReduce xs blk Nothing ->
          let nReads = fromIntegral (length xs) :: Double
              scCost = fromIntegral (blockCost blk) :: Double
           in cmLaunchOverhead cm
                + sz * ((nReads + 1.0) * cmMemoryElemWeight cm + scCost * cmScalarCostWeight cm)
        OpMapReduce xs blk (Just (ReduceSpec _ rlen)) ->
          let iterSz = sz * est rlen
              nReads = fromIntegral (length xs) :: Double
              scCost = fromIntegral (blockCost blk) :: Double
           in cmLaunchOverhead cm
                + (iterSz * nReads + sz) * cmMemoryElemWeight cm
                + iterSz * (scCost + 1.0) * cmScalarCostWeight cm
        OpArgExtremum _ _ rlen ->
          let iterSz = sz * est rlen
           in cmLaunchOverhead cm
                + (iterSz + sz) * cmMemoryElemWeight cm
                + iterSz * cmScalarCostWeight cm
        OpContract cs ->
          let b = est (ctBatch cs)
              m = est (ctM cs)
              k = est (ctK cs)
              n = est (ctN cs)
              flops = 2.0 * b * m * k * n
              mem = b * (m * k + k * n + m * n)
              extraC = case ctC cs of
                Nothing -> 0
                Just _ -> b * m * n * cmMemoryElemWeight cm
           in cmLaunchOverhead cm
                + flops * cmContractFlopWeight cm
                + mem * cmMemoryElemWeight cm
                + extraC
        OpScatter _ ps ->
          let coveredSym = sum [symLayoutSize (spDstLayout p) | p <- ps]
              covered = est coveredSym
              bgWrite = if sdGe coveredSym symSz then 0.0 else sz
              pieceElems = covered
           in cmLaunchOverhead cm
                + (bgWrite + 2.0 * pieceElems) * cmMemoryElemWeight cm
        OpGather _ ->
          cmLaunchOverhead cm + 3.0 * sz * cmMemoryElemWeight cm
        OpScatterAdd gs ->
          let srcElems = est (gsInner gs * gsIdxLen gs * gsOuter gs)
           in cmLaunchOverhead cm + (sz + 3.0 * srcElems) * cmMemoryElemWeight cm

-- | True DAG cost of a 'Graph' (every unique node counted once).
graphDagCost :: CostModel -> Graph -> Double
graphDagCost cm g = graphDagCostWith (graphHintMap defaultConfig g) cm g

graphDagCostWith :: IntMap Int -> CostModel -> Graph -> Double
graphDagCostWith hints cm g =
  sum [opSelfCost hints cm (nodeDims n) (nodeOp n) | n <- gNodes g]

-- ============================================================================
-- Pure Functional E-Graph (Union-Find + Congruence Closure)
-- ============================================================================

type EClassId = Int

data ENode = ENode
  { enDType :: !DType,
    enDims :: ![SymDim],
    enOp :: !NodeOp
  }
  deriving (Eq, Ord, Show)

data EClass = EClass
  { ecId :: !EClassId,
    ecDType :: !DType,
    ecDims :: ![SymDim],
    ecNodes :: ![ENode],
    ecParents :: ![(ENode, EClassId)]
  }
  deriving (Show)

data EGraph = EGraph
  { egNextClass :: !EClassId,
    egUF :: !(IntMap EClassId),
    egClasses :: !(IntMap EClass),
    egHashcons :: !(Map ENode EClassId),
    egWorklist :: ![EClassId],
    egNodeCount :: !Int
  }

emptyEGraph :: EGraph
emptyEGraph =
  EGraph
    { egNextClass = 0,
      egUF = IM.empty,
      egClasses = IM.empty,
      egHashcons = Map.empty,
      egWorklist = [],
      egNodeCount = 0
    }

egFind :: EGraph -> EClassId -> EClassId
egFind eg = go
  where
    uf = egUF eg
    go cid = case IM.lookup cid uf of
      Just p | p /= cid -> go p
      _ -> cid

canonENode :: EGraph -> ENode -> ENode
canonENode eg (ENode dt dims op) = ENode dt dims (remapNodeInputs (egFind eg) op)

egAdd :: ENode -> EGraph -> (EClassId, EGraph)
egAdd rawNode eg =
  let node = canonENode eg rawNode
   in case Map.lookup node (egHashcons eg) of
        Just cid -> (egFind eg cid, eg)
        Nothing ->
          let cid = egNextClass eg
              ec =
                EClass
                  { ecId = cid,
                    ecDType = enDType node,
                    ecDims = enDims node,
                    ecNodes = [node],
                    ecParents = []
                  }
              deps = nub (nodeInputs (enOp node))
              classesWithNode = IM.insert cid ec (egClasses eg)
              classesWithParents =
                foldl'
                  ( \cs dep ->
                      let d = egFind eg dep
                       in IM.adjust (\c -> c {ecParents = (node, cid) : ecParents c}) d cs
                  )
                  classesWithNode
                  deps
              eg' =
                eg
                  { egNextClass = cid + 1,
                    egUF = IM.insert cid cid (egUF eg),
                    egClasses = classesWithParents,
                    egHashcons = Map.insert node cid (egHashcons eg),
                    egNodeCount = egNodeCount eg + 1
                  }
           in (cid, eg')

egUnion :: EClassId -> EClassId -> EGraph -> (EClassId, EGraph)
egUnion a b eg =
  let ra = egFind eg a
      rb = egFind eg b
   in if ra == rb
        then (ra, eg)
        else
          let (keep, dropId) = if ra < rb then (ra, rb) else (rb, ra)
              cKeep = egClasses eg IM.! keep
              cDrop = egClasses eg IM.! dropId
              mergedNodes = dedupNodes (ecNodes cKeep ++ ecNodes cDrop)
              mergedParents = ecParents cKeep ++ ecParents cDrop
              cMerged =
                cKeep
                  { ecNodes = mergedNodes,
                    ecParents = mergedParents
                  }
              eg' =
                eg
                  { egUF = IM.insert dropId keep (egUF eg),
                    egClasses = IM.insert keep cMerged (IM.delete dropId (egClasses eg)),
                    egWorklist = keep : egWorklist eg
                  }
           in (keep, eg')
  where
    dedupNodes = Map.keys . Map.fromList . map (\n -> (n, ()))

egRebuild :: EGraph -> EGraph
egRebuild eg
  | null (egWorklist eg) = eg
  | otherwise =
      let todo = nub (map (egFind eg) (egWorklist eg))
          egCleared = eg {egWorklist = []}
          egRebuilt = foldl' repairClass egCleared todo
       in egRebuild egRebuilt
  where
    repairClass eg0 cid0 =
      let cid = egFind eg0 cid0
       in case IM.lookup cid (egClasses eg0) of
            Nothing -> eg0
            Just ec ->
              let (eg1, newParentsMap) = foldl' repairParent (eg0, Map.empty) (ecParents ec)
                  finalCid = egFind eg1 cid
                  dedupedParents = Map.toList newParentsMap
               in eg1
                    { egClasses =
                        IM.adjust
                          ( \c ->
                              c
                                { ecNodes = dedupCanon eg1 (ecNodes c),
                                  ecParents = dedupedParents
                                }
                          )
                          finalCid
                          (egClasses eg1)
                    }

    repairParent (egAcc, pMap) (pNode, pClass) =
      let pNode' = canonENode egAcc pNode
          pClass' = egFind egAcc pClass
          hm1 = Map.delete pNode (egHashcons egAcc)
       in case Map.lookup pNode' hm1 of
            Just existing ->
              let (_, egU) = egUnion pClass' existing (egAcc {egHashcons = Map.insert pNode' (egFind egAcc existing) hm1})
                  rep = egFind egU pClass'
               in (egU, Map.insert pNode' rep pMap)
            Nothing ->
              let eg1 = egAcc {egHashcons = Map.insert pNode' pClass' hm1}
               in (eg1, Map.insert pNode' pClass' pMap)

    dedupCanon egX ns =
      Map.keys (Map.fromList [(canonENode egX n, ()) | n <- ns])

-- ============================================================================
-- MathFlags-Guarded Declarative Algebraic Rewrite Rules
-- ============================================================================

-- | A declarative algebraic rewrite rule explicitly tagged by the 'MathFlags'
-- and 'DType' semantics required for soundness.
data RewriteRule = RewriteRule
  { rrName :: !String,
    rrGuard :: !(MathFlags -> DType -> Bool),
    rrApply :: !(EGraph -> EClassId -> [EGraph -> EGraph])
  }

maxSaturationIters :: Int
maxSaturationIters = 10

maxEGraphNodes :: Int
maxEGraphNodes = 2048

defaultRewriteRules :: [RewriteRule]
defaultRewriteRules =
  [ ruleContractAssocRight,
    ruleContractAssocLeft,
    ruleContractDistLeft,
    ruleContractDistRight,
    ruleContractHoistScale,
    ruleContractTransposePush,
    ruleReduceHoistScale,
    ruleTraceProductToDot
  ]

-- | @(A * B) * C -> A * (B * C)@ (matrix chain reassociation, guarded by @allowReassoc@).
ruleContractAssocRight :: RewriteRule
ruleContractAssocRight =
  RewriteRule
    { rrName = "contract-assoc-right",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ applyAssoc dt dimsOut csInner csOuter
                | ENode _ dimsOut (OpContract csOuter) <- ecNodes ec,
                  Nothing <- [ctC csOuter],
                  let b = ctBatch csOuter
                      m = ctM csOuter
                      k = ctK csOuter,
                  isIdentityLayout (b * m * k) (vrLayout (ctA csOuter)),
                  Just aClass <- [IM.lookup (egFind eg (vrNode (ctA csOuter))) (egClasses eg)],
                  ecDType aClass == dt,
                  ENode _ _ (OpContract csInner) <- ecNodes aClass,
                  Nothing <- [ctC csInner],
                  ctBatch csInner == b,
                  ctM csInner == m,
                  ctN csInner == k,
                  let p = ctK csInner
                      alpha' = mulScalarLit (ctAlpha csInner) (ctAlpha csOuter),
                  isFiniteNonZeroLit alpha',
                  sdIsPos p,
                  sdIsPos k
                ]
    }
  where
    applyAssoc dt dimsOut csInner csOuter eg0 =
      let b = ctBatch csOuter
          m = ctM csOuter
          p = ctK csInner
          k = ctK csOuter
          n = ctN csOuter
          dimsBC = if sdIsOne b then [p, n] else [p, n, b]
          bcSpec =
            ContractSpec
              { ctA = ctB csInner,
                ctB = ctB csOuter,
                ctBatch = b,
                ctM = p,
                ctK = k,
                ctN = n,
                ctAlpha = litOne dt,
                ctBeta = litZero dt,
                ctC = Nothing
              }
          (bcId, eg1) = egAdd (ENode dt dimsBC (OpContract bcSpec)) eg0
          outerSpec =
            ContractSpec
              { ctA = ctA csInner,
                ctB = ViewRef bcId (idLayout dimsBC),
                ctBatch = b,
                ctM = m,
                ctK = p,
                ctN = n,
                ctAlpha = mulScalarLit (ctAlpha csInner) (ctAlpha csOuter),
                ctBeta = litZero dt,
                ctC = Nothing
              }
          (newOutId, eg2) = egAdd (ENode dt dimsOut (OpContract outerSpec)) eg1
          (origOutId, eg3) = egAdd (ENode dt dimsOut (OpContract csOuter)) eg2
       in snd (egUnion origOutId newOutId eg3)

-- | @A * (B * C) -> (A * B) * C@ (symmetric matrix chain reassociation).
ruleContractAssocLeft :: RewriteRule
ruleContractAssocLeft =
  RewriteRule
    { rrName = "contract-assoc-left",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ applyAssoc dt dimsOut csOuter csInner
                | ENode _ dimsOut (OpContract csOuter) <- ecNodes ec,
                  Nothing <- [ctC csOuter],
                  let b = ctBatch csOuter
                      p = ctK csOuter
                      n = ctN csOuter,
                  isIdentityLayout (b * p * n) (vrLayout (ctB csOuter)),
                  Just bClass <- [IM.lookup (egFind eg (vrNode (ctB csOuter))) (egClasses eg)],
                  ecDType bClass == dt,
                  ENode _ _ (OpContract csInner) <- ecNodes bClass,
                  Nothing <- [ctC csInner],
                  ctBatch csInner == b,
                  ctM csInner == p,
                  ctN csInner == n,
                  let k = ctK csInner
                      alpha' = mulScalarLit (ctAlpha csOuter) (ctAlpha csInner),
                  isFiniteNonZeroLit alpha',
                  sdIsPos p,
                  sdIsPos k
                ]
    }
  where
    applyAssoc dt dimsOut csOuter csInner eg0 =
      let b = ctBatch csOuter
          m = ctM csOuter
          p = ctK csOuter
          k = ctK csInner
          n = ctN csOuter
          dimsAB = if sdIsOne b then [m, k] else [m, k, b]
          abSpec =
            ContractSpec
              { ctA = ctA csOuter,
                ctB = ctA csInner,
                ctBatch = b,
                ctM = m,
                ctK = p,
                ctN = k,
                ctAlpha = litOne dt,
                ctBeta = litZero dt,
                ctC = Nothing
              }
          (abId, eg1) = egAdd (ENode dt dimsAB (OpContract abSpec)) eg0
          outerSpec =
            ContractSpec
              { ctA = ViewRef abId (idLayout dimsAB),
                ctB = ctB csInner,
                ctBatch = b,
                ctM = m,
                ctK = k,
                ctN = n,
                ctAlpha = mulScalarLit (ctAlpha csOuter) (ctAlpha csInner),
                ctBeta = litZero dt,
                ctC = Nothing
              }
          (newOutId, eg2) = egAdd (ENode dt dimsOut (OpContract outerSpec)) eg1
          (origOutId, eg3) = egAdd (ENode dt dimsOut (OpContract csOuter)) eg2
       in snd (egUnion origOutId newOutId eg3)

matchAddSub :: ScalarBlock -> Maybe Bool
matchAddSub (ScalarBlock [] (SAdd (SArg 0) (SArg 1))) = Just True
matchAddSub (ScalarBlock [] (SAdd (SArg 1) (SArg 0))) = Just True
matchAddSub (ScalarBlock [] (SSub (SArg 0) (SArg 1))) = Just False
matchAddSub _ = Nothing

-- | @(A * B) ± (A * C) -> A * (B ± C)@ (horizontal GEMM factoring, halves GEMM count!).
ruleContractDistLeft :: RewriteRule
ruleContractDistLeft =
  RewriteRule
    { rrName = "contract-dist-left",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ applyFactor dt cid dimsOut isAdd cs1 cs2
                | ENode _ dimsOut (OpMapReduce [ViewRef lId lLay, ViewRef rId rLay] blk Nothing) <- ecNodes ec,
                  let sz = product dimsOut,
                  isIdentityLayout sz lLay,
                  isIdentityLayout sz rLay,
                  Just isAdd <- [matchAddSub blk],
                  Just cL <- [IM.lookup (egFind eg lId) (egClasses eg)],
                  Just cR <- [IM.lookup (egFind eg rId) (egClasses eg)],
                  ecDType cL == dt,
                  ecDType cR == dt,
                  ENode _ _ (OpContract cs1) <- ecNodes cL,
                  ENode _ _ (OpContract cs2) <- ecNodes cR,
                  Nothing <- [ctC cs1],
                  Nothing <- [ctC cs2],
                  ctBatch cs1 == ctBatch cs2,
                  ctM cs1 == ctM cs2,
                  ctK cs1 == ctK cs2,
                  ctN cs1 == ctN cs2,
                  ctA cs1 == ctA cs2,
                  ctAlpha cs1 == ctAlpha cs2,
                  sdIsPos (ctK cs1)
                ]
    }
  where
    applyFactor dt targetCid dimsOut isAdd cs1 cs2 eg0 =
      let b = ctBatch cs1
          k = ctK cs1
          n = ctN cs1
          dimsB = if sdIsOne b then [k, n] else [k, n, b]
          combOp = if isAdd then SAdd (SArg 0) (SArg 1) else SSub (SArg 0) (SArg 1)
          (sumBId, eg1) =
            egAdd (ENode dt dimsB (OpMapReduce [ctB cs1, ctB cs2] (scalarBlock combOp) Nothing)) eg0
          factored = cs1 {ctB = ViewRef sumBId (idLayout dimsB)}
          (newId, eg2) = egAdd (ENode dt dimsOut (OpContract factored)) eg1
       in snd (egUnion targetCid newId eg2)

-- | @(A * C) ± (B * C) -> (A ± B) * C@ (symmetric horizontal GEMM factoring).
ruleContractDistRight :: RewriteRule
ruleContractDistRight =
  RewriteRule
    { rrName = "contract-dist-right",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ applyFactor dt cid dimsOut isAdd cs1 cs2
                | ENode _ dimsOut (OpMapReduce [ViewRef lId lLay, ViewRef rId rLay] blk Nothing) <- ecNodes ec,
                  let sz = product dimsOut,
                  isIdentityLayout sz lLay,
                  isIdentityLayout sz rLay,
                  Just isAdd <- [matchAddSub blk],
                  Just cL <- [IM.lookup (egFind eg lId) (egClasses eg)],
                  Just cR <- [IM.lookup (egFind eg rId) (egClasses eg)],
                  ecDType cL == dt,
                  ecDType cR == dt,
                  ENode _ _ (OpContract cs1) <- ecNodes cL,
                  ENode _ _ (OpContract cs2) <- ecNodes cR,
                  Nothing <- [ctC cs1],
                  Nothing <- [ctC cs2],
                  ctBatch cs1 == ctBatch cs2,
                  ctM cs1 == ctM cs2,
                  ctK cs1 == ctK cs2,
                  ctN cs1 == ctN cs2,
                  ctB cs1 == ctB cs2,
                  ctAlpha cs1 == ctAlpha cs2,
                  sdIsPos (ctK cs1)
                ]
    }
  where
    applyFactor dt targetCid dimsOut isAdd cs1 cs2 eg0 =
      let b = ctBatch cs1
          m = ctM cs1
          k = ctK cs1
          dimsA = if sdIsOne b then [m, k] else [m, k, b]
          combOp = if isAdd then SAdd (SArg 0) (SArg 1) else SSub (SArg 0) (SArg 1)
          (sumAId, eg1) =
            egAdd (ENode dt dimsA (OpMapReduce [ctA cs1, ctA cs2] (scalarBlock combOp) Nothing)) eg0
          factored = cs1 {ctA = ViewRef sumAId (idLayout dimsA)}
          (newId, eg2) = egAdd (ENode dt dimsOut (OpContract factored)) eg1
       in snd (egUnion targetCid newId eg2)

matchPureScale :: DType -> ScalarBlock -> Maybe ScalarLit
matchPureScale dt (ScalarBlock [] op) = case op of
  SNeg (SArg 0) -> Just (negScalarLit (litOne dt))
  SMul (SLit k) (SArg 0) | isFiniteNonZeroLit k -> Just k
  SMul (SArg 0) (SLit k) | isFiniteNonZeroLit k -> Just k
  _ -> Nothing
matchPureScale _ _ = Nothing

-- | @(c .*| A) * B -> c * (A * B)@ and @A * (c .*| B) -> c * (A * B)@:
-- eliminates standalone scaling kernels (e.g. attention @Q / sqrt(d)@) by absorbing into @ctAlpha@.
ruleContractHoistScale :: RewriteRule
ruleContractHoistScale =
  RewriteRule
    { rrName = "contract-hoist-scale",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
                fromLeft =
                  [ \eg0 ->
                      let cs' = cs {ctA = ViewRef aSrc compLay, ctAlpha = alpha'}
                          (newId, eg1) = egAdd (ENode dt dimsOut (OpContract cs')) eg0
                       in snd (egUnion cid newId eg1)
                  | ENode _ dimsOut (OpContract cs) <- ecNodes ec,
                    Nothing <- [ctC cs],
                    sdIsPos (ctK cs),
                    Just aClass <- [IM.lookup (egFind eg (vrNode (ctA cs))) (egClasses eg)],
                    ecDType aClass == dt,
                    ENode _ _ (OpMapReduce [ViewRef aSrc aSrcLay] blk Nothing) <- ecNodes aClass,
                    Just origC <- [IM.lookup (egFind eg aSrc) (egClasses eg)],
                    ecDType origC == dt,
                    Just kLit <- [matchPureScale dt blk],
                    Just compLay <- [composeLayout aSrcLay (vrLayout (ctA cs))],
                    Just _ <- [matchBatchedMatrixLayout (ctM cs) (ctK cs) (ctBatch cs) compLay],
                    let alpha' = mulScalarLit (ctAlpha cs) kLit,
                    isFiniteNonZeroLit alpha'
                  ]
                fromRight =
                  [ \eg0 ->
                      let cs' = cs {ctB = ViewRef bSrc compLay, ctAlpha = alpha'}
                          (newId, eg1) = egAdd (ENode dt dimsOut (OpContract cs')) eg0
                       in snd (egUnion cid newId eg1)
                  | ENode _ dimsOut (OpContract cs) <- ecNodes ec,
                    Nothing <- [ctC cs],
                    sdIsPos (ctK cs),
                    Just bClass <- [IM.lookup (egFind eg (vrNode (ctB cs))) (egClasses eg)],
                    ecDType bClass == dt,
                    ENode _ _ (OpMapReduce [ViewRef bSrc bSrcLay] blk Nothing) <- ecNodes bClass,
                    Just origC <- [IM.lookup (egFind eg bSrc) (egClasses eg)],
                    ecDType origC == dt,
                    Just kLit <- [matchPureScale dt blk],
                    Just compLay <- [composeLayout bSrcLay (vrLayout (ctB cs))],
                    Just _ <- [matchBatchedMatrixLayout (ctK cs) (ctN cs) (ctBatch cs) compLay],
                    let alpha' = mulScalarLit (ctAlpha cs) kLit,
                    isFiniteNonZeroLit alpha'
                  ]
             in fromLeft ++ fromRight
    }

-- | @(A * B)^T <-> B^T * A^T@ (IEEE-754 exact even in 'strictMath').
ruleContractTransposePush :: RewriteRule
ruleContractTransposePush =
  RewriteRule
    { rrName = "contract-transpose-push",
      rrGuard = \_ _ -> True,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ \eg0 ->
                    let cs' =
                          cs
                            { ctA = ViewRef (vrNode (ctB cs)) bT,
                              ctB = ViewRef (vrNode (ctA cs)) aT,
                              ctM = ctN cs,
                              ctN = ctM cs
                            }
                        (newId, eg1) = egAdd (ENode dt dimsOut (OpContract cs')) eg0
                     in snd (egUnion cid newId eg1)
                | ENode _ dimsOut (OpView (ViewRef mmId lay)) <- ecNodes ec,
                  Just mmClass <- [IM.lookup (egFind eg mmId) (egClasses eg)],
                  ecDType mmClass == dt,
                  ENode _ _ (OpContract cs) <- ecNodes mmClass,
                  Nothing <- [ctC cs],
                  let b = ctBatch cs
                      m = ctM cs
                      k = ctK cs
                      n = ctN cs,
                  normalizeLayout lay == batchedTransposeLayout m n b,
                  Just bT <- [composeLayout (vrLayout (ctB cs)) (batchedTransposeLayout k n b)],
                  Just aT <- [composeLayout (vrLayout (ctA cs)) (batchedTransposeLayout m k b)],
                  Just _ <- [matchBatchedMatrixLayout n k b bT],
                  Just _ <- [matchBatchedMatrixLayout k m b aT]
                ]
    }

-- | @sum(c * X) -> c * sum(X)@: enables sharing @sum(X)@ and reduces @N@ multiplies to 1.
ruleReduceHoistScale :: RewriteRule
ruleReduceHoistScale =
  RewriteRule
    { rrName = "reduce-hoist-scale",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ \eg0 ->
                    let (sumId, eg1) =
                          egAdd (ENode dt dimsOut (OpMapReduce [vr] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum rlen)))) eg0
                        scaledOp = OpMapReduce [ViewRef sumId (idLayout dimsOut)] (scalarBlock (SMul (SLit kLit) (SArg 0))) Nothing
                        (newId, eg2) = egAdd (ENode dt dimsOut scaledOp) eg1
                     in snd (egUnion cid newId eg2)
                | ENode _ dimsOut (OpMapReduce [vr] blk (Just (ReduceSpec RedSum rlen))) <- ecNodes ec,
                  Just srcC <- [IM.lookup (egFind eg (vrNode vr)) (egClasses eg)],
                  ecDType srcC == dt,
                  sdGt rlen 1,
                  Just kLit <- [matchPureScale dt blk]
                ]
    }

-- | @trace(alpha * A * B) -> alpha * sumAll(A |⊙| B^T)@:
-- reduces an @O(n^2 k)@ matrix multiply + diagonal trace to an @O(n k)@ fused
-- dot product with zero intermediate matrix allocation.
ruleTraceProductToDot :: RewriteRule
ruleTraceProductToDot =
  RewriteRule
    { rrName = "trace-product-to-dot",
      rrGuard = \mf dt -> dt == I64 || allowReassoc mf,
      rrApply = \eg cid ->
        case IM.lookup cid (egClasses eg) of
          Nothing -> []
          Just ec ->
            let dt = ecDType ec
             in [ \eg0 ->
                    let prodOp = SMul (SArg 0) (SArg 1)
                        scOp =
                          if isOneLit (ctAlpha cs)
                            then prodOp
                            else SMul (SLit (ctAlpha cs)) prodOp
                        dotOp =
                          OpMapReduce
                            [ctA cs, ViewRef (vrNode (ctB cs)) bT]
                            (scalarBlock scOp)
                            (Just (ReduceSpec RedSum (n * k)))
                        (newId, eg1) = egAdd (ENode dt dimsOut dotOp) eg0
                     in snd (egUnion cid newId eg1)
                | ENode _ dimsOut (OpMapReduce [ViewRef mmId diagLay] (ScalarBlock [] (SArg 0)) (Just (ReduceSpec RedSum n))) <- ecNodes ec,
                  null dimsOut,
                  sdGt n 1,
                  normalizeLayout diagLay == diagLayout n,
                  Just mmClass <- [IM.lookup (egFind eg mmId) (egClasses eg)],
                  ecDType mmClass == dt,
                  ENode _ _ (OpContract cs) <- ecNodes mmClass,
                  Nothing <- [ctC cs],
                  sdIsOne (ctBatch cs),
                  ctM cs == n,
                  ctN cs == n,
                  let k = ctK cs,
                  sdIsPos k,
                  Just bT <- [composeLayout (vrLayout (ctB cs)) (transposeLayout k n)]
                ]
    }

-- ============================================================================
-- Saturation Loop & Acyclic Cost-Guided DAG Extraction
-- ============================================================================

-- | Run MathFlags-guarded equality saturation on @g@ and extract a strictly cheaper
-- DAG under @cm@ (monotonic: never returns a higher-cost graph than @g@).
saturateAndExtract :: MathFlags -> CostModel -> Graph -> (Graph, Int)
saturateAndExtract mf cm g = saturateAndExtractWith (graphHintMap defaultConfig g) mf cm g

saturateAndExtractWith :: IntMap Int -> MathFlags -> CostModel -> Graph -> (Graph, Int)
saturateAndExtractWith hints mf cm g =
  let (eg0, nodeToClass) = loadGraphIntoEGraph g
      rootClasses = map (\oid -> egFind eg0 (nodeToClass IM.! oid)) (gOutputs g)
      (egSat, appliedSteps) = saturate mf defaultRewriteRules maxSaturationIters eg0 0
   in if appliedSteps == 0
        then (g, 0)
        else
          let bestMap = computeBestCosts hints cm egSat
              roots = map (egFind egSat) rootClasses
              refinedMap = refineDagChoices hints cm egSat roots bestMap
              extracted = extractGraph g egSat refinedMap roots
              origCost = graphDagCostWith hints cm g
              newCost = graphDagCostWith hints cm extracted
           in if newCost + 1e-6 < origCost
                then (extracted, appliedSteps)
                else (g, 0)

loadGraphIntoEGraph :: Graph -> (EGraph, IntMap EClassId)
loadGraphIntoEGraph g =
  foldl' step (emptyEGraph, IM.empty) (gNodes g)
  where
    step (eg, idMap) n =
      let op' = remapNodeInputs (idMap IM.!) (nodeOp n)
          (cid, eg') = egAdd (ENode (nodeDType n) (nodeDims n) op') eg
       in (eg', IM.insert (nodeId n) cid idMap)

saturate :: MathFlags -> [RewriteRule] -> Int -> EGraph -> Int -> (EGraph, Int)
saturate _ _ 0 eg acc = (eg, acc)
saturate mf rules k eg acc
  | egNodeCount eg >= maxEGraphNodes = (eg, acc)
  | otherwise =
      let classList = IM.toList (egClasses eg)
          actions =
            concat
              [ rrApply r eg cid
              | (cid, ec) <- classList,
                r <- rules,
                rrGuard r mf (ecDType ec)
              ]
       in if null actions
            then (eg, acc)
            else
              let prevClasses = IM.size (egClasses eg)
                  prevNodes = egNodeCount eg
                  egApplied =
                    foldl'
                      (\e act -> if egNodeCount e >= maxEGraphNodes then e else act e)
                      eg
                      actions
                  egRebuilt = egRebuild egApplied
                  changed = IM.size (egClasses egRebuilt) /= prevClasses || egNodeCount egRebuilt /= prevNodes
               in if changed
                    then saturate mf rules (k - 1) egRebuilt (acc + 1)
                    else (egRebuilt, acc)

-- | Bottom-up fixed-point cost computation over the e-graph.
-- Only assigns finite cost to an e-node once all child e-classes have finite cost,
-- guaranteeing acyclic extraction even when bidirectional laws create e-graph cycles.
computeBestCosts :: IntMap Int -> CostModel -> EGraph -> IntMap (Double, ENode)
computeBestCosts hints cm eg = go (IM.size (egClasses eg) + 1) IM.empty
  where
    classes = IM.toList (egClasses eg)

    go :: Int -> IntMap (Double, ENode) -> IntMap (Double, ENode)
    go 0 best = best
    go iter best =
      let (best', changed) = foldl' relaxClass (best, False) classes
       in if changed then go (iter - 1) best' else best'

    relaxClass (best, chg) (cid, ec) =
      foldl' (relaxNode cid) (best, chg) (ecNodes ec)

    relaxNode cid (best, chg) en@(ENode _ dims op) =
      let deps = nub (map (egFind eg) (nodeInputs op))
       in case traverse (`IM.lookup` best) deps of
            Nothing -> (best, chg)
            Just childEntries ->
              let !cost = opSelfCost hints cm dims op + sum (map fst childEntries)
               in case IM.lookup cid best of
                    Just (oldCost, _) | oldCost <= cost -> (best, chg)
                    _ -> (IM.insert cid (cost, en) best, True)

-- | DAG-aware greedy refinement starting from the acyclic tree-cost optimum:
-- evaluates true shared-node DAG cost (every shared e-class counted strictly once)
-- and adopts any acyclic alternative e-node that strictly lowers total DAG cost.
refineDagChoices :: IntMap Int -> CostModel -> EGraph -> [EClassId] -> IntMap (Double, ENode) -> IntMap (Double, ENode)
refineDagChoices hints cm eg roots initChoice = go (6 :: Int) initChoice (evalChoiceDagCost initChoice)
  where
    go 0 choice _ = choice
    go iter choice curCost =
      let activeClasses = IS.toList (reachableClasses choice roots)
          (choice', cost', improved) = foldl' tryImproveClass (choice, curCost, False) activeClasses
       in if improved then go (iter - 1) choice' cost' else choice'

    tryImproveClass (choice, bestCost, imp) cid =
      case IM.lookup cid (egClasses eg) of
        Nothing -> (choice, bestCost, imp)
        Just ec
          | length (ecNodes ec) <= 1 -> (choice, bestCost, imp)
          | otherwise ->
              foldl' (tryCandidate cid) (choice, bestCost, imp) (ecNodes ec)

    tryCandidate cid (choice, bestCost, imp) cand@(ENode _ _ op) =
      let deps = nub (map (egFind eg) (nodeInputs op))
       in if all (`IM.member` choice) deps && not (reachesTarget choice cid deps)
            then
              let candChoice = IM.insert cid (0, cand) choice
                  candCost = evalChoiceDagCost candChoice
               in if candCost + 1e-6 < bestCost
                    then (candChoice, candCost, True)
                    else (choice, bestCost, imp)
            else (choice, bestCost, imp)

    reachableClasses choice = foldl' (visit choice) IS.empty
    visit choice vis cid0 =
      let cid = egFind eg cid0
       in if IS.member cid vis
            then vis
            else
              let vis' = IS.insert cid vis
               in case IM.lookup cid choice of
                    Nothing -> vis'
                    Just (_, ENode _ _ op) ->
                      foldl' (visit choice) vis' (nodeInputs op)

    reachesTarget choice target = goReach IS.empty
      where
        goReach _ [] = False
        goReach vis (c0 : cs) =
          let c = egFind eg c0
           in if c == target
                then True
                else
                  if IS.member c vis
                    then goReach vis cs
                    else case IM.lookup c choice of
                      Nothing -> goReach (IS.insert c vis) cs
                      Just (_, ENode _ _ op) ->
                        goReach (IS.insert c vis) (nodeInputs op ++ cs)

    evalChoiceDagCost choice =
      let active = reachableClasses choice roots
       in IS.foldl'
            ( \acc cid ->
                case IM.lookup cid choice of
                  Just (_, ENode _ dims op) -> acc + opSelfCost hints cm dims op
                  Nothing -> acc
            )
            0.0
            active

extractGraph :: Graph -> EGraph -> IntMap (Double, ENode) -> [EClassId] -> Graph
extractGraph origG eg bestMap rootClasses =
  let (outIds, (_, nodesRev, _)) = foldl' extractRoot ([], (0 :: NodeId, [], IM.empty)) rootClasses
   in origG
        { gNodes = reverse nodesRev,
          gOutputs = reverse outIds
        }
  where
    extractRoot (outsAcc, st) rc =
      let (nid, st') = extractClass (egFind eg rc) st
       in (nid : outsAcc, st')

    extractClass cid st@(_, _, memo) =
      case IM.lookup cid memo of
        Just existing -> (existing, st)
        Nothing ->
          let (_, ENode dt dims op) = bestMap IM.! cid
              deps = nub (map (egFind eg) (nodeInputs op))
              stAfterDeps = foldl' (\s d -> snd (extractClass d s)) st deps
              (nextId, nodesRev, memo1) = stAfterDeps
              op' = remapNodeInputs (\d -> memo1 IM.! egFind eg d) op
              node = IRNode nextId dt dims (product dims) op'
           in (nextId, (nextId + 1, node : nodesRev, IM.insert cid nextId memo1))
