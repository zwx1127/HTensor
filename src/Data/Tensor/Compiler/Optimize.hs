{-# LANGUAGE BangPatterns #-}

module Data.Tensor.Compiler.Optimize
  ( OptStats (..),
    BufferLoc (..),
    MemoryPlan (..),
    optimizeGraph,
    optimizeGraphWith,
    planMemory,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import qualified Data.IntSet as IS
import Data.List (foldl', sortBy)
import qualified Data.Map.Strict as Map
import Data.Ord (comparing)
import Data.Tensor.Compiler.IR

data OptStats = OptStats
  { statsRawNodes :: !Int,
    statsOptNodes :: !Int,
    statsAlgebraicRewrites :: !Int,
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
  | LocOutput
  deriving (Eq, Ord, Show)

data MemoryPlan = MemoryPlan
  { mpSlotSizes :: ![Int],
    mpNodeLoc :: !(IntMap BufferLoc),
    mpOutputNeedsCopy :: !Bool
  }
  deriving (Eq, Show)

maxFusedBindings :: Int
maxFusedBindings = 128

optimizeGraph :: Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraph = optimizeGraphWith defaultConfig

optimizeGraphWith :: CompileConfig -> Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraphWith cfg rawG =
  let mf = mathFlags cfg
      rawCount = length (gNodes rawG)
      (optG, algCount, tgCount, ewCount) = runFixpoint mf 64 rawG 0 0 0
      (plan, naiveCount) = planMemoryWithNaive optG
      stats =
        OptStats
          { statsRawNodes = rawCount,
            statsOptNodes = length (gNodes optG),
            statsAlgebraicRewrites = algCount,
            statsTransposeGemmFusions = tgCount,
            statsElementwiseFusions = ewCount,
            statsScratchSlots = length (mpSlotSizes plan),
            statsNaiveScratchSlots = naiveCount
          }
   in (optG, plan, stats)

runFixpoint :: MathFlags -> Int -> Graph -> Int -> Int -> Int -> (Graph, Int, Int, Int)
runFixpoint _ 0 g a tg ew = (g, a, tg, ew)
runFixpoint mf k g a tg ew =
  let (g1, a1) = passAlgebraic mf g
      (g2, tg1) = passTransposeMatMul g1
      (g3, ew1) = passFuseElementwise mf g2
      g4 = passDCEandCSE g3
      changed = a1 > 0 || tg1 > 0 || ew1 > 0 || g4 /= g
   in if changed
        then runFixpoint mf (k - 1) g4 (a + a1) (tg + tg1) (ew + ew1)
        else (g4, a, tg, ew)

nodeMap :: Graph -> IntMap IRNode
nodeMap g = IM.fromList [(nodeId n, n) | n <- gNodes g]

useCounts :: Graph -> IntMap Int
useCounts g =
  let initMap = IM.singleton (gOutput g) 1
   in foldl'
        ( \acc n ->
            foldl' (\m dep -> IM.insertWith (+) dep 1 m) acc (nodeInputs (nodeOp n))
        )
        initMap
        (gNodes g)

-- Algebraic and structural simplifications
passAlgebraic :: MathFlags -> Graph -> (Graph, Int)
passAlgebraic mf g =
  let nmap = nodeMap g
      (nodes', rewrites, aliasMap) = foldl' (step nmap) ([], 0, IM.empty) (gNodes g)
      resolve x = IM.findWithDefault x x aliasMap
      finalNodes =
        [ n {nodeOp = remapNodeInputs resolve (nodeOp n)}
        | n <- reverse nodes'
        ]
      out' = resolve (gOutput g)
   in (g {gNodes = finalNodes, gOutput = out'}, rewrites)
  where
    step nmap (acc, cnt, aliases) n =
      let resolve x = IM.findWithDefault x x aliases
          op = remapNodeInputs resolve (nodeOp n)
       in case op of
            OpTranspose x _ _
              | Just (IRNode _ _ _ (OpTranspose orig _ _)) <- IM.lookup x nmap ->
                  (acc, cnt + 1, IM.insert (nodeId n) (resolve orig) aliases)
            OpReshape x
              | Just origNode <- IM.lookup x nmap,
                nodeDims origNode == nodeDims n ->
                  (acc, cnt + 1, IM.insert (nodeId n) x aliases)
            OpReshape x
              | Just (IRNode _ _ _ (OpReshape orig)) <- IM.lookup x nmap ->
                  let n' = n {nodeOp = OpReshape (resolve orig)}
                   in (n' : acc, cnt + 1, aliases)
            OpBroadcastScalar x 1
              | null (nodeDims n) ->
                  (acc, cnt + 1, IM.insert (nodeId n) x aliases)
            OpElementwise [(x, AccessLinear)] (ScalarBlock [] (SArg 0)) ->
              (acc, cnt + 1, IM.insert (nodeId n) x aliases)
            OpElementwise xs blk ->
              let (xs', blk') = canonicalizeElementwise mf xs blk
               in case (xs', blk') of
                    ([(x, AccessLinear)], ScalarBlock [] (SArg 0)) ->
                      (acc, cnt + 1, IM.insert (nodeId n) x aliases)
                    _ ->
                      let changed = xs' /= xs || blk' /= blk
                          n' = n {nodeOp = OpElementwise xs' blk'}
                       in (n' : acc, cnt + if changed then 1 else 0, aliases)
            _ ->
              (n {nodeOp = op} : acc, cnt, aliases)

canonicalizeElementwise ::
  MathFlags ->
  [(NodeId, AccessMode)] ->
  ScalarBlock ->
  ([(NodeId, AccessMode)], ScalarBlock)
canonicalizeElementwise mf xs blk =
  let -- Deduplicate identical (NodeId, AccessMode) arguments first so local CSE can merge them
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
          (zip [0 :: Int ..] xs)
      dedupXs = reverse dedupRev
      blkDedup =
        ScalarBlock
          { sbBindings = map (substScalar (\i -> SArg (oldToDedup IM.! i))) (sbBindings blk),
            sbResult = substScalar (\i -> SArg (oldToDedup IM.! i)) (sbResult blk)
          }
      blkSimp = simplifyScalarBlock mf blkDedup
   in pruneUnusedArgs dedupXs blkSimp

pruneUnusedArgs ::
  [(NodeId, AccessMode)] ->
  ScalarBlock ->
  ([(NodeId, AccessMode)], ScalarBlock)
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

-- Fold transpose into BLAS GEMM flags
passTransposeMatMul :: Graph -> (Graph, Int)
passTransposeMatMul g =
  let nmap = nodeMap g
      (nodes', cnt) = foldl' (step nmap) ([], 0) (gNodes g)
   in (g {gNodes = reverse nodes'}, cnt)
  where
    step nmap (acc, cnt) n = case nodeOp n of
      OpMatMul a ta b tb m p n' ->
        let (a', ta', c1) = unfoldTrans nmap a ta
            (b', tb', c2) = unfoldTrans nmap b tb
         in (n {nodeOp = OpMatMul a' ta' b' tb' m p n'} : acc, cnt + c1 + c2)
      _ -> (n : acc, cnt)

    unfoldTrans nmap nid flag = case IM.lookup nid nmap of
      Just (IRNode _ _ _ (OpTranspose orig _ _)) -> (orig, not flag, 1)
      _ -> (nid, flag, 0)

-- Multi-operator elementwise kernel fusion + zero-copy broadcast view fusion
passFuseElementwise :: MathFlags -> Graph -> (Graph, Int)
passFuseElementwise mf g =
  let nmap = nodeMap g
      uses = useCounts g
      (nodes', cnt, _nmap') = foldl' (step uses) ([], 0, nmap) (gNodes g)
   in (g {gNodes = reverse nodes'}, cnt)
  where
    step uses (acc, cnt, nmap) n = case nodeOp n of
      OpElementwise xs blk ->
        let (xsFinal, blkFinal, fusedHere) =
              fuseNodeAll nmap uses (nodeDims n) (nodeSize n) xs blk 0
            n' = n {nodeOp = OpElementwise xsFinal blkFinal}
         in (n' : acc, cnt + fusedHere, IM.insert (nodeId n') n' nmap)
      _ -> (n : acc, cnt, nmap)

    fuseNodeAll nmap uses targetDims targetSz xs blk !fusedAcc =
      case findBroadcastView nmap targetDims xs of
        Just (argPos, newArg) ->
          let xs' = updateAt argPos newArg xs
              (canonXs, canonBlk) = canonicalizeElementwise mf xs' blk
           in fuseNodeAll nmap uses targetDims targetSz canonXs canonBlk (fusedAcc + 1)
        Nothing ->
          case findFusible nmap uses targetSz xs blk of
            Nothing -> (xs, blk, fusedAcc)
            Just (argPos, pXs, pBlk) ->
              let (mergedXs, mergedBlk) = inlineProducer argPos xs blk pXs pBlk
                  (canonXs, canonBlk) = canonicalizeElementwise mf mergedXs mergedBlk
               in fuseNodeAll nmap uses targetDims targetSz canonXs canonBlk (fusedAcc + 1)

    -- Fuse OpBroadcastRow / OpBroadcastCol / OpBroadcastScalar into elementwise access modes
    findBroadcastView nmap targetDims xs = go 0 xs
      where
        go _ [] = Nothing
        go !idx ((nid, accessMode) : rest) =
          case accessMode of
            AccessLinear ->
              case IM.lookup nid nmap of
                Just (IRNode _ _ _ (OpBroadcastScalar src _)) ->
                  Just (idx, (src, AccessScalar))
                Just (IRNode _ _ _ (OpBroadcastRow src m n'))
                  | targetDims == [m, n'] ->
                      Just (idx, (src, AccessBroadcastRow m))
                Just (IRNode _ _ _ (OpBroadcastCol src m n'))
                  | targetDims == [m, n'] ->
                      Just (idx, (src, AccessBroadcastCol m))
                _ -> go (idx + 1) rest
            _ -> go (idx + 1) rest

    findFusible nmap uses targetSz xs cBlk = go 0 xs
      where
        cBindCount = length (sbBindings cBlk)
        go _ [] = Nothing
        go !idx ((nid, accessMode) : rest) =
          case accessMode of
            AccessLinear ->
              case IM.lookup nid nmap of
                Just (IRNode _ _ pSz (OpElementwise pXs pBlk))
                  | pSz == targetSz && shouldFuse nid pXs pBlk ->
                      Just (idx, pXs, pBlk)
                _ -> go (idx + 1) rest
            _ -> go (idx + 1) rest

        shouldFuse nid pXs pBlk =
          let u = IM.findWithDefault 0 nid uses
              withinBudget = cBindCount + length (sbBindings pBlk) + 1 <= maxFusedBindings
           in withinBudget && (null pXs || u <= 1 || blockCost pBlk <= 4)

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

-- CSE re-canonicalization, dead node and dead/duplicate small-constant elimination
passDCEandCSE :: Graph -> Graph
passDCEandCSE g =
  let nmap = nodeMap g
      live = collectLive nmap (gOutput g) IS.empty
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
      -- Deduplicate small live constants (len <= 16) in O(log K) via bitwise-ordered ConstVec Map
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
      out' = idMap IM.! gOutput g
   in g {gConsts = consts', gNodes = reverse nodesRev, gOutput = out'}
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
          key = (op', nodeDims n)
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

-- Static buffer liveness analysis and scratch slot reuse
planMemory :: Graph -> MemoryPlan
planMemory = fst . planMemoryWithNaive

planMemoryWithNaive :: Graph -> (MemoryPlan, Int)
planMemoryWithNaive g =
  let nodes = gNodes g
      nmap = nodeMap g
      outId = gOutput g
      rootOf nid = case IM.lookup nid nmap of
        Just (IRNode _ _ _ (OpReshape x)) -> rootOf x
        _ -> nid
      outRoot = rootOf outId
      outRootCanWriteDirect = case IM.lookup outRoot nmap of
        Just (IRNode _ _ _ (OpInput _)) -> False
        Just (IRNode _ _ _ (OpConst _)) -> False
        Just _ -> True
        Nothing -> False
      lastUse :: IntMap Int
      lastUse =
        foldl'
          ( \acc (stepIdx, n) ->
              foldl'
                (\m dep -> IM.insertWith max (rootOf dep) stepIdx m)
                acc
                (nodeInputs (nodeOp n))
          )
          (IM.singleton outRoot (length nodes))
          (zip [0 ..] nodes)
      initState = (IM.empty, IM.empty, IS.empty, 0 :: Int)
      (locMap, slotSizes, _, naiveCount) =
        foldl' (assignStep rootOf outRoot outRootCanWriteDirect lastUse) initState (zip [0 ..] nodes)
      needsCopy = not outRootCanWriteDirect
   in ( MemoryPlan
          { mpSlotSizes = IM.elems slotSizes,
            mpNodeLoc = locMap,
            mpOutputNeedsCopy = needsCopy
          },
        naiveCount
      )
  where
    assignStep rootOf outRoot directOut lastUse (locMap, slotSizes, freeSlots, naiveCnt) (stepIdx, n) =
      let nid = nodeId n
          (locMap', slotSizes', freeSlots', naiveCnt') = case nodeOp n of
            OpInput k ->
              (IM.insert nid (LocInput k) locMap, slotSizes, freeSlots, naiveCnt)
            OpConst k ->
              (IM.insert nid (LocConst k) locMap, slotSizes, freeSlots, naiveCnt)
            OpReshape x ->
              let loc = locMap IM.! x
               in (IM.insert nid loc locMap, slotSizes, freeSlots, naiveCnt)
            _
              | nid == outRoot && directOut ->
                  (IM.insert nid LocOutput locMap, slotSizes, freeSlots, naiveCnt)
              | otherwise ->
                  let reqSz = nodeSize n
                      (slotId, slotSizesNext, freeAfterAlloc) = allocSlot reqSz slotSizes freeSlots
                   in ( IM.insert nid (LocScratch slotId) locMap,
                        slotSizesNext,
                        freeAfterAlloc,
                        naiveCnt + 1
                      )
          freedNow =
            [ sId
            | dep <- nodeInputs (nodeOp n),
              let r = rootOf dep,
              IM.findWithDefault (-1) r lastUse == stepIdx,
              Just (LocScratch sId) <- [IM.lookup r locMap']
            ]
          freeSlotsFinal = foldl' (flip IS.insert) freeSlots' freedNow
       in (locMap', slotSizes', freeSlotsFinal, naiveCnt')

    allocSlot reqSz slotSizes freeSlots =
      let indexedFree = [(sId, slotSizes IM.! sId) | sId <- IS.toList freeSlots]
          fitting = sortBy (comparing snd) [p | p@(_, sz) <- indexedFree, sz >= reqSz]
       in case fitting of
            (bestId, _) : _ ->
              (bestId, slotSizes, IS.delete bestId freeSlots)
            [] ->
              case sortBy (comparing (negate . snd)) indexedFree of
                (largestId, _) : _ ->
                  (largestId, IM.insert largestId reqSz slotSizes, IS.delete largestId freeSlots)
                [] ->
                  let newId = IM.size slotSizes
                   in (newId, IM.insert newId reqSz slotSizes, freeSlots)

updateAt :: Int -> a -> [a] -> [a]
updateAt idx val xs =
  take idx xs ++ [val] ++ drop (idx + 1) xs
