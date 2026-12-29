{-# LANGUAGE OrPatterns #-}

module Data.Tensor.Compiler.Optimize
  ( OptStats (..),
    BufferLoc (..),
    MemoryPlan (..),
    mpOutputNeedsCopy,
    evalMemoryPlanSlots,
    evalMemoryPlanSlotBytes,
    optimizeGraph,
    optimizeGraphWith,
    optimizeGraphWithCost,
    planMemory,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import qualified Data.IntSet as IS
import Data.List (sortBy)
import qualified Data.Map.Strict as Map
import Data.Ord (comparing)
import Data.Tensor.Compiler.EGraph
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.SymDim

data OptStats = OptStats
  { statsRawNodes :: !Int,
    statsOptNodes :: !Int,
    statsAlgebraicRewrites :: !Int,
    statsEGraphRewrites :: !Int,
    statsTransposeGemmFusions :: !Int,
    statsElementwiseFusions :: !Int,
    statsScratchSlots :: !Int,
    statsNaiveScratchSlots :: !Int
  }
  deriving (Eq, Show)

data BufferLoc
  = LocInput !Int
  | LocConst !Int
  | LocScratch !Int
  | LocOutput !Int
  deriving (Eq, Ord, Show)

data MemoryPlan = MemoryPlan
  { -- | Characteristic / static element counts per scratch slot (exact for static homogeneous graphs).
    mpSlotSizes :: ![Int],
    -- | Characteristic / static byte capacities per scratch slot.
    mpSlotBytes :: ![Int],
    -- | Symbolic Pareto max-envelope @max(e_1, e_2, ...)@ in elements per scratch slot.
    mpSlotExprs :: ![[SymDim]],
    -- | Symbolic Pareto max-envelope @max(b_1, b_2, ...)@ in bytes per scratch slot.
    mpSlotByteExprs :: ![[SymDim]],
    mpNodeLoc :: !(IntMap BufferLoc),
    mpOutputsNeedsCopy :: ![Bool]
  }
  deriving (Eq, Show)

-- | True if any output requires a copy into its output buffer (backwards-compatible single-output query).
mpOutputNeedsCopy :: MemoryPlan -> Bool
mpOutputNeedsCopy = or . mpOutputsNeedsCopy

-- | Evaluate exact scratch buffer element counts under a concrete runtime dimension valuation.
evalMemoryPlanSlots :: IntMap Int -> MemoryPlan -> [Int]
evalMemoryPlanSlots env mp =
  [ maximum (0 : map (evalSymDim env) exprs)
  | exprs <- mpSlotExprs mp
  ]

-- | Evaluate exact scratch buffer byte capacities under a concrete runtime dimension valuation.
evalMemoryPlanSlotBytes :: IntMap Int -> MemoryPlan -> [Int]
evalMemoryPlanSlotBytes env mp =
  [ maximum (0 : map (evalSymDim env) exprs)
  | exprs <- mpSlotByteExprs mp
  ]

maxFusedBindings :: Int
maxFusedBindings = 128

optimizeGraph :: Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraph = optimizeGraphWith defaultConfig

optimizeGraphWith :: CompileConfig -> Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraphWith cfg = optimizeGraphWithCost cfg defaultCostModel

-- | Full 3-phase optimization pipeline parameterized by 'CompileConfig' and backend 'CostModel':
--   1. View normalization, Map-Reduce fusion, and BLAS view/degenerate lowering (exposing clean contractions)
--   2. 'MathFlags'-guarded Equality Saturation (e-graph) + hardware 'CostModel' extraction
--   3. Final fixpoint (including 'OpContract' @alpha/beta/C@ epilogue absorption) + static 'MemoryPlan'
optimizeGraphWithCost :: CompileConfig -> CostModel -> Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraphWithCost cfg cm rawG =
  let mf = mathFlags cfg
      hints = graphHintMap cfg rawG
      rawCount = length (gNodes rawG)
      (preG, a0, tg0, ew0) = runFixpoint hints False mf cm 16 rawG 0 0 0
      (satG, egSteps) = saturateAndExtractWith hints mf cm preG
      (optG0, a1, tg1, ew1) = runFixpoint hints True mf cm 64 satG 0 0 0
      optG = passDCEandCSE (passMaterializeNonBlasViews optG0)
      (plan, naiveCount) = planMemoryWithHints hints optG
      stats =
        OptStats
          { statsRawNodes = rawCount,
            statsOptNodes = length (gNodes optG),
            statsAlgebraicRewrites = a0 + a1,
            statsEGraphRewrites = egSteps,
            statsTransposeGemmFusions = tg0 + tg1,
            statsElementwiseFusions = ew0 + ew1,
            statsScratchSlots = length (mpSlotSizes plan),
            statsNaiveScratchSlots = naiveCount
          }
   in (optG, plan, stats)

runFixpoint :: IntMap Int -> Bool -> MathFlags -> CostModel -> Int -> Graph -> Int -> Int -> Int -> (Graph, Int, Int, Int)
runFixpoint _ _ _ _ 0 g a tg ew = (g, a, tg, ew)
runFixpoint hints enableEpilogue mf cm k g a tg ew =
  let (g1, a1) = passAlgebraicAndViews mf g
      (g2, ew1) = passFuseMapReduce hints mf cm g1
      (g3, a2, tg1) = passOptimizeContract enableEpilogue mf g2
      g4 = passDCEandCSE g3
      changed = a1 > 0 || a2 > 0 || tg1 > 0 || ew1 > 0 || g4 /= g
   in if changed
        then runFixpoint hints enableEpilogue mf cm (k - 1) g4 (a + a1 + a2) (tg + tg1) (ew + ew1)
        else (g4, a, tg, ew)

nodeMap :: Graph -> IntMap IRNode
nodeMap g = IM.fromList [(nodeId n, n) | n <- gNodes g]

useCounts :: Graph -> IntMap Int
useCounts g =
  let initMap = foldl' (\m o -> IM.insertWith (+) o 1 m) IM.empty (gOutputs g)
   in foldl'
        ( \acc n ->
            foldl' (\m dep -> IM.insertWith (+) dep 1 m) acc (nodeInputs (nodeOp n))
        )
        initMap
        (gNodes g)

-- | Algebraic simplifications and Category-of-Layouts composition on 'OpView'.
passAlgebraicAndViews :: MathFlags -> Graph -> (Graph, Int)
passAlgebraicAndViews mf g =
  let nmap = nodeMap g
      (nodes', rewrites, aliasMap) = foldl' (step nmap) ([], 0, IM.empty) (gNodes g)
      resolve x = IM.findWithDefault x x aliasMap
      finalNodes =
        [ n {nodeOp = remapNodeInputs resolve (nodeOp n)}
        | n <- reverse nodes'
        ]
      outs' = map resolve (gOutputs g)
   in (g {gNodes = finalNodes, gOutputs = outs'}, rewrites)
  where
    step nmap (acc, cnt, aliases) n =
      let dt = nodeDType n
          resolve x = IM.findWithDefault x x aliases
          op = remapNodeInputs resolve (nodeOp n)
          sz = nodeSize n
          dims = nodeDims n
          sameDimsAndDType nid = case IM.lookup nid nmap of
            Just orig -> nodeDims orig == dims && nodeDType orig == dt
            Nothing -> False
          sameDType nid = case IM.lookup nid nmap of
            Just orig -> nodeDType orig == dt
            Nothing -> False
          absorbViewRef (ViewRef x layRaw) =
            let lay = normalizeLayout layRaw
             in case IM.lookup x nmap of
                  Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay)))
                    | Just composed <- composeLayout origLay lay ->
                        (ViewRef (resolve orig) composed, 1)
                  _ ->
                    (ViewRef x lay, if lay /= layRaw then 1 else 0)
          absorbGatherViews gs =
            let (dRef', d1) = absorbViewRef (gsData gs)
                (iRef', d2) = absorbViewRef (gsIndices gs)
             in (gs {gsData = dRef', gsIndices = iRef'}, d1 + d2)
       in case op of
            OpView (ViewRef x layRaw) ->
              let lay = normalizeLayout layRaw
               in case IM.lookup x nmap of
                    Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay))) ->
                      let orig' = resolve orig
                       in case composeLayout origLay lay of
                            Just composed ->
                              if isIdentityLayout sz composed && sameDimsAndDType orig'
                                then (acc, cnt + 1, IM.insert (nodeId n) orig' aliases)
                                else (n {nodeOp = OpView (ViewRef orig' composed)} : acc, cnt + 1, aliases)
                            Nothing ->
                              let changed = lay /= layRaw
                               in (n {nodeOp = OpView (ViewRef x lay)} : acc, cnt + if changed then 1 else 0, aliases)
                    _
                      | isIdentityLayout sz lay && sameDimsAndDType x ->
                          (acc, cnt + 1, IM.insert (nodeId n) x aliases)
                      | otherwise ->
                          let changed = lay /= layRaw
                           in (n {nodeOp = OpView (ViewRef x lay)} : acc, cnt + if changed then 1 else 0, aliases)
            OpArgExtremum isMax (ViewRef x layRaw) rlen ->
              let lay = normalizeLayout layRaw
               in case IM.lookup x nmap of
                    Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay)))
                      | Just composed <- composeLayout origLay lay ->
                          (n {nodeOp = OpArgExtremum isMax (ViewRef (resolve orig) composed) rlen} : acc, cnt + 1, aliases)
                    _ ->
                      let changed = lay /= layRaw
                       in (n {nodeOp = OpArgExtremum isMax (ViewRef x lay) rlen} : acc, cnt + if changed then 1 else 0, aliases)
            OpGather gs ->
              let (gs', delta) = absorbGatherViews gs
               in (n {nodeOp = OpGather gs'} : acc, cnt + delta, aliases)
            OpScatterAdd gs ->
              let (gs', delta) = absorbGatherViews gs
               in (n {nodeOp = OpScatterAdd gs'} : acc, cnt + delta, aliases)
            OpMapReduce _ _ (Just (ReduceSpec RedSum rlen))
              | sdIsZero rlen ->
                  -- Empty reduction evaluates nothing; drop any unused input refs so DCE can prune them.
                  let cleanOp = OpMapReduce [] (scalarBlock (SLit (litZero dt))) (Just (ReduceSpec RedSum 0))
                      changed = cleanOp /= op
                   in (n {nodeOp = cleanOp} : acc, cnt + if changed then 1 else 0, aliases)
            OpMapReduce xs blk mRed ->
              let (xs', blk0) = canonicalizeMapReduce mf xs blk
                  blk' = case (xs', blk0) of
                    ([ViewRef x _], ScalarBlock [] (SCast castDt (SArg 0)))
                      | castDt == dt && sameDType x -> ScalarBlock [] (SArg 0)
                    _ -> blk0
               in case (mRed, xs', blk') of
                    (Nothing, [ViewRef x lay], ScalarBlock [] (SArg 0))
                      | sameDType x ->
                          if isIdentityLayout sz lay && sameDimsAndDType x
                            then (acc, cnt + 1, IM.insert (nodeId n) x aliases)
                            else
                              -- Pure same-DType layout copy lowers to first-class OpView so it composes with neighbors
                              (n {nodeOp = OpView (ViewRef x lay)} : acc, cnt + 1, aliases)
                    (Just (ReduceSpec rop rlen), [ViewRef x lay], ScalarBlock [] (SArg 0))
                      | sameDType x,
                        sdGt rlen 1,
                        Just tailLay <- stripConstantReduceMode rlen sz lay ->
                          case rop of
                            RedSum
                              | dt == I64 || allowReassoc mf ->
                                  let rlenOp = symDimToScalarOp dt rlen
                                      scaledBlk = simplifyScalarBlock mf (scalarBlock (SMul rlenOp (SArg 0)))
                                   in (n {nodeOp = OpMapReduce [ViewRef x tailLay] scaledBlk Nothing} : acc, cnt + 1, aliases)
                              | otherwise ->
                                  let changed = xs' /= xs || blk' /= blk
                                      n' = n {nodeOp = OpMapReduce xs' blk' mRed}
                                   in (n' : acc, cnt + if changed then 1 else 0, aliases)
                            (RedMax; RedMin) ->
                              (n {nodeOp = OpView (ViewRef x tailLay)} : acc, cnt + 1, aliases)
                    _ ->
                      let changed = xs' /= xs || blk' /= blk
                          n' = n {nodeOp = OpMapReduce xs' blk' mRed}
                       in (n' : acc, cnt + if changed then 1 else 0, aliases)
            OpScatter bg ps ->
              let (ps', absorbed) = foldl' simplifyPiece ([], 0 :: Int) ps
                  psFinal = reverse ps'
                  simplifyPiece (pAcc, aCnt) (ScatterPiece (ViewRef srcId srcLayRaw) dstLayRaw) =
                    let srcLay = normalizeLayout srcLayRaw
                        dstLay = normalizeLayout dstLayRaw
                        pSz = symLayoutSize dstLay
                     in if sdIsZero pSz
                          then (pAcc, aCnt + 1)
                          else case IM.lookup srcId nmap of
                            -- Absorb upstream OpView into scatter source
                            Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay)))
                              | Just compSrc <- composeLayout origLay srcLay ->
                                  (ScatterPiece (ViewRef (resolve orig) compSrc) dstLay : pAcc, aCnt + 1)
                            -- Flatten nested OpScatter (e.g. pad2D or chained concatAxis) into 1 zero-scratch scatter
                            Just (IRNode _ innerDt _ innerSz (OpScatter innerBg innerPs))
                              | innerDt == dt,
                                isIdentityIso (layoutMorphism innerSz pSz srcLay),
                                let innerCov = sum [symLayoutSize (spDstLayout ip) | ip <- innerPs],
                                innerBg == bg || innerCov == innerSz,
                                let outerDstMorph = layoutMorphism sz pSz dstLay,
                                Just composedInner <-
                                  traverse
                                    ( \(ScatterPiece iSrc iDst) ->
                                        let innerDstMorph = layoutMorphism innerSz (symLayoutSize iDst) iDst
                                         in ScatterPiece (iSrc {vrNode = resolve (vrNode iSrc)}) . lmLayout
                                              <$> composeMorphism outerDstMorph innerDstMorph
                                    )
                                    innerPs ->
                                  (reverse composedInner ++ pAcc, aCnt + 1)
                            _ ->
                              let changedPiece = srcLay /= srcLayRaw || dstLay /= dstLayRaw
                               in ( ScatterPiece (ViewRef srcId srcLay) dstLay : pAcc,
                                    aCnt + if changedPiece then 1 else 0
                                  )
               in case psFinal of
                    [] ->
                      (n {nodeOp = OpMapReduce [] (scalarBlock (SLit bg)) Nothing} : acc, cnt + 1, aliases)
                    [ScatterPiece srcRef dstLay]
                      | isIdentityLayout sz dstLay ->
                          (n {nodeOp = OpView srcRef} : acc, cnt + 1, aliases)
                    _ ->
                      let op' = OpScatter bg psFinal
                          changed = absorbed > 0 || op' /= op
                       in (n {nodeOp = op'} : acc, cnt + if changed then 1 else 0, aliases)
            _ ->
              (n {nodeOp = op} : acc, cnt, aliases)

canonicalizeMapReduce ::
  MathFlags ->
  [ViewRef] ->
  ScalarBlock ->
  ([ViewRef], ScalarBlock)
canonicalizeMapReduce mf xs blk =
  let normXs = [vr {vrLayout = normalizeLayout (vrLayout vr)} | vr <- xs]
      -- Deduplicate identical ViewRefs first so local CSE can merge them
      (dedupRev, oldToDedup, _) =
        foldl'
          ( \(acc, idxMap, seen) (oldIdx, arg) ->
              case Map.lookup arg seen of
                Just newIdx -> (acc, IM.insert oldIdx newIdx idxMap, seen)
                Nothing ->
                  let newIdx = Map.size seen
                   in (arg : acc, IM.insert oldIdx newIdx idxMap, Map.insert arg newIdx seen)
          )
          ([], IM.empty, Map.empty)
          (zip [0 :: Int ..] normXs)
      dedupXs = reverse dedupRev
      blkDedup =
        ScalarBlock
          { sbBindings = map (substScalar (\i -> SArg (oldToDedup IM.! i))) (sbBindings blk),
            sbResult = substScalar (\i -> SArg (oldToDedup IM.! i)) (sbResult blk)
          }
      blkSimp = simplifyScalarBlock mf blkDedup
   in pruneUnusedArgs dedupXs blkSimp

pruneUnusedArgs ::
  [ViewRef] ->
  ScalarBlock ->
  ([ViewRef], ScalarBlock)
pruneUnusedArgs xs blk =
  let used = collectBlockArgs blk
      kept = [(i, arg) | (i, arg) <- zip [0 ..] xs, IS.member i used]
      newIdxMap = IM.fromList [(oldI, newI) | (newI, (oldI, _)) <- zip [0 ..] kept]
      xs' = map snd kept
      remap = substScalar (\i -> SArg (IM.findWithDefault i i newIdxMap))
      blk' =
        ScalarBlock
          { sbBindings = map remap (sbBindings blk),
            sbResult = remap (sbResult blk)
          }
   in (xs', blk')

-- | Optimize 'OpContract':
--   1. Absorb BLAS-compatible 'OpView's (transpose, slice, permute, reshape) into @ctA@ / @ctB@ / @ctC@.
--   2. Lower degenerate @K == 1@ outer products into fused 'OpMapReduce' (IEEE-exact, 0 BLAS overhead).
--   3. Lower degenerate @1 x K * K x 1@ dot products into fused 'OpMapReduce' reductions.
--   4. Absorb linear epilogues (@alpha * (A * B)@ and @beta * C + alpha * (A * B)@) when permitted by 'MathFlags'.
passOptimizeContract :: Bool -> MathFlags -> Graph -> (Graph, Int, Int)
passOptimizeContract enableEpilogue mf g =
  let nmap = nodeMap g
      uses = useCounts g
      (nodes', algCnt, viewCnt) = foldl' (step nmap uses) ([], 0, 0) (gNodes g)
   in (g {gNodes = reverse nodes'}, algCnt, viewCnt)
  where
    allowEpilogue dt = enableEpilogue && (dt == I64 || allowFMA mf)

    step nmap uses (acc, aCnt, tgCnt) n =
      let dt = nodeDType n
       in case nodeOp n of
            OpContract cs ->
              let (a', c1) = pullContractView nmap (ctM cs) (ctK cs) (ctBatch cs) (ctA cs)
                  (b', c2) = pullContractView nmap (ctK cs) (ctN cs) (ctBatch cs) (ctB cs)
                  (mC', c3) = case ctC cs of
                    Nothing -> (Nothing, 0)
                    Just cRef ->
                      let (cRef', cc) = pullContigView nmap (nodeSize n) cRef
                       in (Just cRef', cc)
                  cs1 = cs {ctA = a', ctB = b', ctC = mC'}
                  tgDelta = c1 + c2 + c3
               in case tryLowerDegenerate mf cs1 of
                    Just loweredOp ->
                      (n {nodeOp = loweredOp} : acc, aCnt + 1, tgCnt + tgDelta)
                    Nothing ->
                      (n {nodeOp = OpContract cs1} : acc, aCnt, tgCnt + tgDelta)
            OpView (ViewRef mmId lay)
              | Just swapped <- tryPushTransposeIntoContract nmap uses mmId lay ->
                  (n {nodeOp = OpContract swapped} : acc, aCnt + 1, tgCnt + 1)
            OpMapReduce xs blk Nothing
              | allowEpilogue dt,
                Just fusedContract <- tryFuseContractEpilogue dt nmap uses (nodeSize n) xs blk ->
                  (n {nodeOp = OpContract fusedContract} : acc, aCnt + 1, tgCnt)
            _ -> (n : acc, aCnt, tgCnt)

    -- (A * B)^T == B^T * A^T: push a single-use pure transpose directly into OpContract
    -- (eliminates transpose kernels in AD backward passes like dw = transpose (x^T * e) -> e^T * x!).
    tryPushTransposeIntoContract nmap uses mmId lay =
      case IM.lookup mmId nmap of
        Just (IRNode _ _ _ _ (OpContract cs))
          | IM.findWithDefault 0 mmId uses == 1,
            Nothing <- ctC cs,
            let batch = ctBatch cs
                m = ctM cs
                k = ctK cs
                n' = ctN cs,
            normalizeLayout lay == batchedTransposeLayout m n' batch,
            Just bT <- composeLayout (vrLayout (ctB cs)) (batchedTransposeLayout k n' batch),
            Just aT <- composeLayout (vrLayout (ctA cs)) (batchedTransposeLayout m k batch),
            Just _ <- matchBatchedMatrixLayout n' k batch bT,
            Just _ <- matchBatchedMatrixLayout k m batch aT ->
              Just
                cs
                  { ctA = ViewRef (vrNode (ctB cs)) bT,
                    ctB = ViewRef (vrNode (ctA cs)) aT,
                    ctM = n',
                    ctN = m
                  }
        _ -> Nothing

    pullContractView nmap rows cols batch vr@(ViewRef nid lay) =
      case IM.lookup nid nmap of
        Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay))) ->
          case composeLayout origLay lay of
            Just comp
              | Just _ <- matchBatchedMatrixLayout rows cols batch comp ->
                  (ViewRef orig comp, 1)
            _ -> (vr, 0)
        _ -> (vr, 0)

    pullContigView nmap sz vr@(ViewRef nid lay) =
      case IM.lookup nid nmap of
        Just (IRNode _ _ _ _ (OpView (ViewRef orig origLay))) ->
          case composeLayout origLay lay of
            Just comp
              | isContiguousLayout sz comp -> (ViewRef orig comp, 1)
            _ -> (vr, 0)
        _ -> (vr, 0)

    tryLowerDegenerate mf' cs
      -- K == 1 outer product (batch == 1, no accum): exact elementwise broadcast multiply!
      | sdIsOne (ctBatch cs),
        sdIsOne (ctK cs),
        sdIsPos (ctM cs),
        sdIsPos (ctN cs),
        Nothing <- ctC cs,
        Just aBcast <- composeLayout (vrLayout (ctA cs)) (broadcastColLayout (ctM cs) (ctN cs)),
        Just bBcast <- composeLayout (vrLayout (ctB cs)) (broadcastRowLayout (ctM cs) (ctN cs)) =
          let prod = SMul (SArg 0) (SArg 1)
              expr = if isOneLit (ctAlpha cs) then prod else SMul (SLit (ctAlpha cs)) prod
              blk = simplifyScalarBlock mf' (scalarBlock expr)
           in Just (OpMapReduce [ViewRef (vrNode (ctA cs)) aBcast, ViewRef (vrNode (ctB cs)) bBcast] blk Nothing)
      -- 1 x K * K x 1 dot product (batch == 1, no accum, alpha == 1): fused map-reduce!
      | sdIsOne (ctBatch cs),
        sdIsOne (ctM cs),
        sdIsOne (ctN cs),
        sdGt (ctK cs) 1,
        Nothing <- ctC cs,
        isOneLit (ctAlpha cs) =
          Just
            ( OpMapReduce
                [ctA cs, ctB cs]
                (scalarBlock (SMul (SArg 0) (SArg 1)))
                (Just (ReduceSpec RedSum (ctK cs)))
            )
      | otherwise = Nothing

    -- Match pure scaling or linear combination of a single-use OpContract:
    --   alpha' * mm  OR  beta * C + alpha' * mm
    tryFuseContractEpilogue dt nmap uses sz xs (ScalarBlock [] res) = case xs of
      [ViewRef nid lay]
        | isIdentityLayout sz lay,
          Just (0, k) <- matchScaledArg dt res,
          Just (IRNode _ mmDt _ _ (OpContract cs)) <- IM.lookup nid nmap,
          mmDt == dt,
          IM.findWithDefault 0 nid uses == 1,
          Nothing <- ctC cs,
          sdIsPos (ctK cs) && not (sdIsOne (ctK cs)) ->
            let alpha' = mulScalarLit (ctAlpha cs) k
             in if isFiniteNonZeroLit alpha'
                  then Just cs {ctAlpha = alpha'}
                  else Nothing
      [vr0, vr1]
        | Just (c0, c1) <- matchLinearComb2 dt res ->
            tryAbsorbAdd nid0 lay0 c0 vr1 c1 `orMaybe` tryAbsorbAdd nid1 lay1 c1 vr0 c0
        where
          ViewRef nid0 lay0 = vr0
          ViewRef nid1 lay1 = vr1
          tryAbsorbAdd mmId mmLay mmCoeff cRef cCoeff =
            case (IM.lookup mmId nmap, IM.lookup (vrNode cRef) nmap) of
              (Just (IRNode _ mmDt _ _ (OpContract cs)), Just cNode)
                | mmDt == dt,
                  nodeDType cNode == dt,
                  isIdentityLayout sz mmLay,
                  isContiguousLayout sz (vrLayout cRef),
                  not (isNonIdentityViewNode cNode),
                  IM.findWithDefault 0 mmId uses == 1,
                  Nothing <- ctC cs,
                  sdIsPos (ctK cs) && not (sdIsOne (ctK cs)),
                  vrNode cRef /= vrNode (ctA cs),
                  vrNode cRef /= vrNode (ctB cs),
                  let alpha' = mulScalarLit (ctAlpha cs) mmCoeff,
                  isFiniteNonZeroLit alpha',
                  isFiniteNonZeroLit cCoeff ->
                    Just cs {ctAlpha = alpha', ctBeta = cCoeff, ctC = Just cRef}
              _ -> Nothing
          isNonIdentityViewNode cNode = case nodeOp cNode of
            OpView (ViewRef _ lay) -> not (isIdentityLayout (nodeSize cNode) lay)
            _ -> False
      _ -> Nothing
    tryFuseContractEpilogue _ _ _ _ _ _ = Nothing

    orMaybe (Just x) _ = Just x
    orMaybe Nothing y = y

    matchScaledArg dt e = case e of
      SArg i -> Just (i, litOne dt)
      SNeg (SArg i) -> Just (i, negScalarLit (litOne dt))
      SMul (SLit k) (SArg i) | isFiniteNonZeroLit k -> Just (i, k)
      SMul (SArg i) (SLit k) | isFiniteNonZeroLit k -> Just (i, k)
      _ -> Nothing

    matchLinearComb2 dt e = case e of
      SAdd a b -> combine AddOp a b
      SSub a b -> combine SubOp a b
      _ -> Nothing
      where
        combine op a b = do
          (i, ci) <- matchScaledArg dt a
          (j, cjRaw) <- matchScaledArg dt b
          let cj = case op of
                AddOp -> cjRaw
                SubOp -> negScalarLit cjRaw
          case (i, j) of
            (0, 1) -> Just (ci, cj)
            (1, 0) -> Just (cj, ci)
            _ -> Nothing

data LinOp = AddOp | SubOp

-- | Unified Layout-View absorption and Producer-Consumer Map-Reduce fusion.
-- Fuses:
--   * Any composable 'OpView' (broadcast, slice, row, col, diag, reshape, transpose, permute)
--     directly into 'OpMapReduce' inputs.
--   * Any upstream pure elementwise 'OpMapReduce' into both downstream elementwise AND
--     downstream reduction 'OpMapReduce' nodes, composing layouts automatically.
passFuseMapReduce :: IntMap Int -> MathFlags -> CostModel -> Graph -> (Graph, Int)
passFuseMapReduce hints mf cm g =
  let recompBudget = cmRecomputeBudget cm
      transMatThresh = cmMaterializeTransposeMinElems cm
      nmap = nodeMap g
      uses = useCounts g
      (nodes', cnt, _nmap') = foldl' (step recompBudget transMatThresh uses) ([], 0, nmap) (gNodes g)
   in (g {gNodes = reverse nodes'}, cnt)
  where
    step recompBudget transMatThresh uses (acc, cnt, nmap) n = case nodeOp n of
      OpMapReduce xs blk mRed ->
        let isEmptyRed = case mRed of
              Just (ReduceSpec _ rlen) -> sdIsZero rlen
              _ -> False
            (xsFinal, blkFinal, fusedHere) =
              if isEmptyRed
                then (xs, blk, 0)
                else fuseNodeAll (nodeDType n) recompBudget transMatThresh nmap uses xs blk 0
            n' = n {nodeOp = OpMapReduce xsFinal blkFinal mRed}
         in (n' : acc, cnt + fusedHere, IM.insert (nodeId n') n' nmap)
      _ -> (n : acc, cnt, nmap)

    fuseNodeAll cDt recompBudget transMatThresh nmap uses xs blk !fusedAcc =
      case findComposableView transMatThresh nmap uses xs of
        Just (argPos, newRef) ->
          let xs' = updateAt argPos newRef xs
              (canonXs, canonBlk) = canonicalizeMapReduce mf xs' blk
           in fuseNodeAll cDt recompBudget transMatThresh nmap uses canonXs canonBlk (fusedAcc + 1)
        Nothing ->
          case findFusibleProducer cDt recompBudget nmap uses xs blk of
            Nothing -> (xs, blk, fusedAcc)
            Just (argPos, composedPXs, pBlk) ->
              let (mergedXs, mergedBlk) = inlineProducer argPos xs blk composedPXs pBlk
                  (canonXs, canonBlk) = canonicalizeMapReduce mf mergedXs mergedBlk
               in fuseNodeAll cDt recompBudget transMatThresh nmap uses canonXs canonBlk (fusedAcc + 1)

    -- Absorb composable OpView into OpMapReduce; respect backend CostModel's transpose
    -- materialization threshold (e.g. shared-memory coalesced tiled transpose on GPU).
    findComposableView transMatThresh nmap uses xs = go 0 xs
      where
        go _ [] = Nothing
        go !idx (ViewRef dep cLay : rest) =
          case IM.lookup dep nmap of
            Just (IRNode _ _ pDims pSz (OpView (ViewRef orig origLay)))
              | not (shouldKeepTransposeMaterialized pDims pSz origLay (IM.findWithDefault 0 dep uses)),
                Just composed <- composeLayout origLay cLay ->
                  Just (idx, ViewRef orig composed)
            _ -> go (idx + 1) rest

        shouldKeepTransposeMaterialized [r, c] sz lay u =
          let szEst = evalSymDimHint hints defaultDimHint sz
           in matchTransposeLayout r c lay /= Nothing
                && (szEst >= transMatThresh || (u >= 2 && szEst >= 65536))
        shouldKeepTransposeMaterialized _ _ _ _ = False

    -- Fuse upstream elementwise OpMapReduce into elementwise OR reduction consumer
    -- whenever compute precisions match and all producer layouts compose with the consumer's access layout.
    findFusibleProducer cDt recompBudget nmap uses xs cBlk = go 0 xs
      where
        cCompDt = computeDType cDt
        cBindCount = length (sbBindings cBlk)
        go _ [] = Nothing
        go !idx (ViewRef dep cLay : rest) =
          case IM.lookup dep nmap of
            Just (IRNode _ pDt _ _ (OpMapReduce pXs pBlk Nothing))
              | computeDType pDt == cCompDt,
                shouldFuse dep pXs pBlk,
                Just composedPXs <- composeAll pXs cLay,
                Just composedPBlk0 <- composeBlockLayouts pBlk cLay ->
                  let composedPBlk =
                        if pDt == cCompDt
                          then composedPBlk0
                          else composedPBlk0 {sbResult = SCast pDt (sbResult composedPBlk0)}
                   in Just (idx, composedPXs, composedPBlk)
            _ -> go (idx + 1) rest

        composeAll pXs cLay =
          traverse (\(ViewRef pSrc pLay) -> ViewRef pSrc <$> composeLayout pLay cLay) pXs

        shouldFuse nid pXs pBlk =
          let u = IM.findWithDefault 0 nid uses
              withinBudget = cBindCount + length (sbBindings pBlk) + 1 <= maxFusedBindings
              pCost = blockCost pBlk
           in withinBudget && ((null pXs && pCost <= max recompBudget 16) || u <= 1 || pCost <= recompBudget)

    -- Linear-time ANF/SSA inlining: append producer bindings and bind its result as an SLocal
    inlineProducer argPos cXs cBlk pXs pBlk =
      let addArg (revLst, !nextIdx, mp) arg =
            case Map.lookup arg mp of
              Just _ -> (revLst, nextIdx, mp)
              Nothing -> (arg : revLst, nextIdx + 1, Map.insert arg nextIdx mp)
          baseArgs = [arg | (i, arg) <- zip [0 ..] cXs, i /= argPos]
          (rev1, next1, mp1) = foldl' addArg ([], 0 :: Int, Map.empty) baseArgs
          (rev2, _, finalPosMap) = foldl' addArg (rev1, next1, mp1) pXs
          finalArgs = reverse rev2
          pIdxMap = IM.fromList [(i, finalPosMap Map.! arg) | (i, arg) <- zip [0 :: Int ..] pXs]
          cIdxMap = IM.fromList [(i, finalPosMap Map.! arg) | (i, arg) <- zip [0 :: Int ..] cXs, i /= argPos]
          remapP = substScalar (\pIdx -> SArg (pIdxMap IM.! pIdx))
          pBindsRemapped = map remapP (sbBindings pBlk)
          pResRemapped = remapP (sbResult pBlk)
          pBindCount = length pBindsRemapped
          (prefixBinds, replacementExpr, cShift) =
            case pResRemapped of
              SLit _ -> (pBindsRemapped, pResRemapped, pBindCount)
              SArg _ -> (pBindsRemapped, pResRemapped, pBindCount)
              SLocal _ -> (pBindsRemapped, pResRemapped, pBindCount)
              _ -> (pBindsRemapped ++ [pResRemapped], SLocal pBindCount, pBindCount + 1)
          remapC =
            substScalarWithLocals
              ( \ci ->
                  if ci == argPos
                    then replacementExpr
                    else SArg (cIdxMap IM.! ci)
              )
              (\k -> SLocal (k + cShift))
          cBindsRemapped = map remapC (sbBindings cBlk)
          cResRemapped = remapC (sbResult cBlk)
       in ( finalArgs,
            ScalarBlock
              { sbBindings = prefixBinds ++ cBindsRemapped,
                sbResult = cResRemapped
              }
          )

-- | Post-fixpoint invariant pass: ensure every 'OpContract' operand has a
-- BLAS-compatible 'BatchedMatrixLayout' (and contiguous @ctC@), inserting an
-- explicit materializing 'OpView' only if an exotic non-BLAS layout slipped through.
passMaterializeNonBlasViews :: Graph -> Graph
passMaterializeNonBlasViews g =
  let startId = 1 + foldl' (\m n -> max m (nodeId n)) (-1) (gNodes g)
      (nodesRev, _) = foldl' step ([], startId) (gNodes g)
   in g {gNodes = reverse nodesRev}
  where
    step (acc, nextId) n =
      let dt = nodeDType n
       in case nodeOp n of
            OpContract cs ->
              let dimsA = if sdIsOne (ctBatch cs) then [ctM cs, ctK cs] else [ctM cs, ctK cs, ctBatch cs]
                  dimsB = if sdIsOne (ctBatch cs) then [ctK cs, ctN cs] else [ctK cs, ctN cs, ctBatch cs]
                  (acc1, next1, a') =
                    ensureBlas dt acc nextId dimsA (ctM cs) (ctK cs) (ctBatch cs) (ctA cs)
                  (acc2, next2, b') =
                    ensureBlas dt acc1 next1 dimsB (ctK cs) (ctN cs) (ctBatch cs) (ctB cs)
                  (acc3, next3, mC') = case ctC cs of
                    Nothing -> (acc2, next2, Nothing)
                    Just cRef ->
                      let (a3, n3, c') = ensureContig dt acc2 next2 (nodeDims n) (nodeSize n) cRef
                       in (a3, n3, Just c')
                  cs' = cs {ctA = a', ctB = b', ctC = mC'}
               in (n {nodeOp = OpContract cs'} : acc3, next3)
            _ -> (n : acc, nextId)

    ensureBlas dt acc nextId dims rows cols batch vr =
      case matchBatchedMatrixLayout rows cols batch (vrLayout vr) of
        Just _ -> (acc, nextId, vr)
        Nothing ->
          let sz = product dims
              matNode = IRNode nextId dt dims sz (OpView vr)
           in (matNode : acc, nextId + 1, ViewRef nextId (idLayout dims))

    ensureContig dt acc nextId dims sz vr =
      if isContiguousLayout sz (vrLayout vr)
        then (acc, nextId, vr)
        else
          let matNode = IRNode nextId dt dims sz (OpView vr)
           in (matNode : acc, nextId + 1, ViewRef nextId (idLayout dims))

-- | CSE re-canonicalization, dead node and dead/duplicate small-constant elimination.
passDCEandCSE :: Graph -> Graph
passDCEandCSE g =
  let nmap = nodeMap g
      live = foldl' (\v o -> collectLive nmap o v) IS.empty (gOutputs g)
      liveNodes = [n | n <- gNodes g, IS.member (nodeId n) live]
      usedConsts =
        IS.toAscList $
          foldl'
            ( \s n -> case nodeOp n of
                OpConst cid -> IS.insert cid s
                _ -> s
            )
            IS.empty
            liveNodes
      constById = IM.fromList (zip [0 :: Int ..] (gConsts g))
      (constsRev, _, constRemap, _) =
        foldl'
          ( \(acc, !nextCid, rmap, seenSmall) oldCid ->
              let cv = constById IM.! oldCid
                  isSmall = constVecLength cv <= 16
               in case if isSmall then Map.lookup cv seenSmall else Nothing of
                    Just dupIdx -> (acc, nextCid, IM.insert oldCid dupIdx rmap, seenSmall)
                    Nothing ->
                      let seen' = if isSmall then Map.insert cv nextCid seenSmall else seenSmall
                       in (cv : acc, nextCid + 1, IM.insert oldCid nextCid rmap, seen')
          )
          ([], 0 :: Int, IM.empty, Map.empty)
          usedConsts
      consts' = reverse constsRev
      remappedConsts =
        [ case nodeOp n of
            OpConst cid -> n {nodeOp = OpConst (constRemap IM.! cid)}
            _ -> n
        | n <- liveNodes
        ]
      (nodesRev, _, idMap, _) = foldl' reindex ([], 0, IM.empty, Map.empty) remappedConsts
      outs' = map (idMap IM.!) (gOutputs g)
      stopGrads' = IS.fromList [n' | n <- IS.toList (gStopGradNodes g), Just n' <- [IM.lookup n idMap]]
   in g {gConsts = consts', gNodes = reverse nodesRev, gOutputs = outs', gStopGradNodes = stopGrads'}
  where
    collectLive nmap nid visited
      | IS.member nid visited = visited
      | otherwise =
          let visited' = IS.insert nid visited
           in case IM.lookup nid nmap of
                Nothing -> visited'
                Just n -> foldl' (\v dep -> collectLive nmap dep v) visited' (nodeInputs (nodeOp n))

    reindex (acc, nextId, idMap, cseMap) n =
      let op' = remapNodeInputs (idMap IM.!) (nodeOp n)
          key = (nodeDType n, op', nodeDims n)
       in case Map.lookup key cseMap of
            Just existing ->
              (acc, nextId, IM.insert (nodeId n) existing idMap, cseMap)
            Nothing ->
              let n' = n {nodeId = nextId, nodeOp = op'}
               in ( n' : acc,
                    nextId + 1,
                    IM.insert (nodeId n) nextId idMap,
                    Map.insert key nextId cseMap
                  )

-- | Static buffer liveness analysis, zero-copy identity view aliasing,
-- in-place 'OpContract' accumulator reuse, and scratch slot reuse.
planMemory :: Graph -> MemoryPlan
planMemory g = fst (planMemoryWithHints (graphHintMap defaultConfig g) g)

isZeroCopyViewNode :: IntMap IRNode -> IRNode -> Bool
isZeroCopyViewNode nmap n = case nodeOp n of
  OpView (ViewRef x lay)
    | Just srcNode <- IM.lookup x nmap ->
        nodeDType srcNode == nodeDType n
          && isIdentityIso (layoutMorphism (nodeSize srcNode) (nodeSize n) lay)
  _ -> False

planMemoryWithHints :: IntMap Int -> Graph -> (MemoryPlan, Int)
planMemoryWithHints hints g =
  let nodes = gNodes g
      nmap = nodeMap g
      uses = useCounts g
      outs = gOutputs g
      rootOf nid = case IM.lookup nid nmap of
        Just n
          | OpView (ViewRef x _) <- nodeOp n,
            isZeroCopyViewNode nmap n ->
              rootOf x
        _ -> nid
      -- For each output index k, claim rootOf out_k -> LocOutput k if computable and unclaimed.
      (directOutMap, needsCopyRev) =
        foldl'
          ( \(dom, ncRev) (outIdx, outId) ->
              let r = rootOf outId
                  canDirect = case IM.lookup r nmap of
                    Just n -> canWriteDirect n && not (IM.member r dom)
                    Nothing -> False
               in if canDirect
                    then
                      let dom' = collectDirectAccumChain nmap uses rootOf outIdx r (IM.insert r outIdx dom)
                       in (dom', False : ncRev)
                    else (dom, True : ncRev)
          )
          (IM.empty, [])
          (zip [0 :: Int ..] outs)
      needsCopies = reverse needsCopyRev
      initLastUse =
        foldl' (\m o -> IM.insert (rootOf o) (length nodes) m) IM.empty outs
      lastUse :: IntMap Int
      lastUse =
        foldl'
          ( \acc (stepIdx, n) ->
              foldl'
                (\m dep -> IM.insertWith max (rootOf dep) stepIdx m)
                acc
                (nodeInputs (nodeOp n))
          )
          initLastUse
          (zip [0 ..] nodes)
      initState = (IM.empty, IM.empty, IM.empty, IS.empty)
      (locMap, slotElemMap, slotByteMap, _) =
        foldl' (assignStep nmap uses rootOf directOutMap lastUse) initState (zip [0 ..] nodes)
      slotExprsList = IM.elems slotElemMap
      slotByteExprsList = IM.elems slotByteMap
      slotHintSizes = [maximum (0 : map (evalSymDimHint hints defaultDimHint) es) | es <- slotExprsList]
      slotHintBytes = [maximum (0 : map (evalSymDimHint hints defaultDimHint) es) | es <- slotByteExprsList]
      naiveCount =
        length
          [ n
          | n <- nodes,
            canWriteDirect n,
            not (isZeroCopyViewNode nmap n),
            not (IM.member (nodeId n) directOutMap)
          ]
   in ( MemoryPlan
          { mpSlotSizes = slotHintSizes,
            mpSlotBytes = slotHintBytes,
            mpSlotExprs = slotExprsList,
            mpSlotByteExprs = slotByteExprsList,
            mpNodeLoc = locMap,
            mpOutputsNeedsCopy = needsCopies
          },
        naiveCount
      )
  where
    nodeBytes :: IRNode -> SymDim
    nodeBytes n = sdConst (dtypeBytes (nodeDType n)) * nodeSize n

    hintEnvelope :: [SymDim] -> Int
    hintEnvelope es = maximum (0 : map (evalSymDimHint hints defaultDimHint) es)

    dominatesEnvelope :: [SymDim] -> SymDim -> Bool
    dominatesEnvelope es req = any (`sdGe` req) es

    mergeEnvelope :: SymDim -> [SymDim] -> [SymDim]
    mergeEnvelope req es
      | dominatesEnvelope es req = es
      | otherwise = req : filter (not . sdGe req) es

    collectDirectAccumChain nmap uses rootOf outIdx cur dom =
      case IM.lookup cur nmap of
        Just (IRNode _ dt _ sz (OpContract cs))
          | Just (ViewRef cId cLay) <- ctC cs,
            let cRoot = rootOf cId,
            cRoot /= rootOf (vrNode (ctA cs)),
            cRoot /= rootOf (vrNode (ctB cs)),
            IM.findWithDefault 0 cRoot uses == 1,
            not (IM.member cRoot dom),
            Just cNode <- IM.lookup cRoot nmap,
            nodeDType cNode == dt,
            isIdentityIso (layoutMorphism (nodeSize cNode) sz cLay),
            canWriteDirect cNode ->
              collectDirectAccumChain nmap uses rootOf outIdx cRoot (IM.insert cRoot outIdx dom)
        _ -> dom

    canWriteDirect (IRNode _ _ _ _ (OpInput _; OpConst _)) = False
    canWriteDirect _ = True

    assignStep nmap uses rootOf directOutMap lastUse (locMap, slotElems, slotBytes, freeSlots) (stepIdx, n) =
      let nid = nodeId n
          reqElems = nodeSize n
          reqBytes = nodeBytes n
          nElemBytes = dtypeBytes (nodeDType n)
          inPlaceScratchSlot = case nodeOp n of
            OpContract cs
              | Just (ViewRef cId cLay) <- ctC cs,
                let cRoot = rootOf cId,
                cRoot /= rootOf (vrNode (ctA cs)),
                cRoot /= rootOf (vrNode (ctB cs)),
                IM.findWithDefault 0 cRoot uses == 1,
                IM.findWithDefault (-1) cRoot lastUse == stepIdx,
                Just (LocScratch sId) <- IM.lookup cRoot locMap,
                Just cNode <- IM.lookup cRoot nmap,
                nodeDType cNode == nodeDType n,
                isIdentityIso (layoutMorphism (nodeSize cNode) (nodeSize n) cLay) ->
                  Just sId
            -- Safe in-place elementwise scratch reuse: when a same-width scratch operand is accessed
            -- strictly 1-to-1 (identity isomorphism) and dies at this step, overwrite it in-place.
            OpMapReduce xs _ Nothing ->
              let sz = nodeSize n
                  candidates =
                    [ sId
                    | ViewRef dep lay <- xs,
                      let r = rootOf dep,
                      IM.findWithDefault (-1) r lastUse == stepIdx,
                      Just rNode <- [IM.lookup r nmap],
                      dtypeBytes (nodeDType rNode) == nElemBytes,
                      isIdentityIso (layoutMorphism (nodeSize rNode) sz lay),
                      Just (LocScratch sId) <- [IM.lookup r locMap],
                      dominatesEnvelope (IM.findWithDefault [] sId slotBytes) reqBytes,
                      -- Every reference to the same root in xs must be 1-to-1 identity
                      all (\vr -> rootOf (vrNode vr) /= r || isIdentityIso (layoutMorphism (nodeSize rNode) sz (vrLayout vr))) xs
                    ]
               in case candidates of
                    (sId : _) -> Just sId
                    [] -> Nothing
            _ -> Nothing
          (locMap', slotElems', slotBytes', freeSlots', reusedSlot) = case nodeOp n of
            OpInput k ->
              (IM.insert nid (LocInput k) locMap, slotElems, slotBytes, freeSlots, Nothing)
            OpConst k ->
              (IM.insert nid (LocConst k) locMap, slotElems, slotBytes, freeSlots, Nothing)
            OpView (ViewRef x _)
              | isZeroCopyViewNode nmap n ->
                  let loc = locMap IM.! x
                   in (IM.insert nid loc locMap, slotElems, slotBytes, freeSlots, Nothing)
            _
              | Just outIdx <- IM.lookup nid directOutMap ->
                  (IM.insert nid (LocOutput outIdx) locMap, slotElems, slotBytes, freeSlots, Nothing)
              | Just sId <- inPlaceScratchSlot ->
                  (IM.insert nid (LocScratch sId) locMap, slotElems, slotBytes, freeSlots, Just sId)
              | otherwise ->
                  let (slotId, slotElemsNext, slotBytesNext, freeAfterAlloc) =
                        allocSlot reqElems reqBytes slotElems slotBytes freeSlots
                   in ( IM.insert nid (LocScratch slotId) locMap,
                        slotElemsNext,
                        slotBytesNext,
                        freeAfterAlloc,
                        Nothing
                      )
          freedNow =
            [ sId
            | dep <- nodeInputs (nodeOp n),
              let r = rootOf dep,
              IM.findWithDefault (-1) r lastUse == stepIdx,
              Just (LocScratch sId) <- [IM.lookup r locMap'],
              Just sId /= reusedSlot
            ]
          freeSlotsFinal = foldl' (flip IS.insert) freeSlots' freedNow
       in (locMap', slotElems', slotBytes', freeSlotsFinal)

    allocSlot reqElems reqBytes slotElems slotBytes freeSlots =
      let indexedFree = [(sId, slotBytes IM.! sId) | sId <- IS.toList freeSlots]
          fitting =
            sortBy
              (comparing (hintEnvelope . snd))
              [p | p@(_, es) <- indexedFree, dominatesEnvelope es reqBytes]
       in case fitting of
            (bestId, _) : _ ->
              let elemsUpd = IM.adjust (mergeEnvelope reqElems) bestId slotElems
               in (bestId, elemsUpd, slotBytes, IS.delete bestId freeSlots)
            [] ->
              case sortBy (comparing (negate . hintEnvelope . snd)) indexedFree of
                (largestId, oldByteEs) : _ ->
                  let oldElemEs = slotElems IM.! largestId
                   in ( largestId,
                        IM.insert largestId (mergeEnvelope reqElems oldElemEs) slotElems,
                        IM.insert largestId (mergeEnvelope reqBytes oldByteEs) slotBytes,
                        IS.delete largestId freeSlots
                      )
                [] ->
                  let newId = IM.size slotBytes
                   in ( newId,
                        IM.insert newId [reqElems] slotElems,
                        IM.insert newId [reqBytes] slotBytes,
                        freeSlots
                      )

updateAt :: Int -> a -> [a] -> [a]
updateAt idx val xs =
  take idx xs ++ [val] ++ drop (idx + 1) xs

-- | Recognize an 'IndexLayout' whose innermost reduction dimension @rlen@ has stride 0
-- (i.e. every reduction step reads the exact same physical element), returning the
-- residual layout over the outer @outSz@ elements.
stripConstantReduceMode :: SymDim -> SymDim -> IndexLayout -> Maybe IndexLayout
stripConstantReduceMode rlen outSz lay
  | sdIsZero outSz || isZeroSizeLayout lay = Just emptyLayout
  | otherwise =
      let IndexLayout off ms = normalizeLayout lay
       in case ms of
            [] -> Just (constOffsetLayout off outSz)
            [Mode _ s0] | sdIsZero s0 -> Just (constOffsetLayout off outSz)
            (Mode d0 s0 : rest)
              | sdIsZero s0 && d0 == rlen -> Just (normalizeLayout (IndexLayout off rest))
              | sdIsZero s0,
                Just q <- divExactSymDim d0 rlen,
                sdGt q 1 ->
                  Just (normalizeLayout (IndexLayout off (Mode q 0 : rest)))
            _ -> Nothing
