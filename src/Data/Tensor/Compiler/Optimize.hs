{-# LANGUAGE BangPatterns #-}

module Data.Tensor.Compiler.Optimize
  ( OptStats (..),
    BufferLoc (..),
    MemoryPlan (..),
    optimizeGraph,
    planMemory,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.IntSet (IntSet)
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

optimizeGraph :: Graph -> (Graph, MemoryPlan, OptStats)
optimizeGraph rawG =
  let rawCount = length (gNodes rawG)
      (optG, algCount, tgCount, ewCount) = runFixpoint 64 rawG 0 0 0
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

runFixpoint :: Int -> Graph -> Int -> Int -> Int -> (Graph, Int, Int, Int)
runFixpoint 0 g a tg ew = (g, a, tg, ew)
runFixpoint k g a tg ew =
  let (g1, a1) = passAlgebraic g
      (g2, tg1) = passTransposeMatMul g1
      (g3, ew1) = passFuseElementwise g2
      g4 = passDCEandCSE g3
      changed = a1 > 0 || tg1 > 0 || ew1 > 0 || g4 /= g
   in if changed
        then runFixpoint (k - 1) g4 (a + a1) (tg + tg1) (ew + ew1)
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
passAlgebraic :: Graph -> (Graph, Int)
passAlgebraic g =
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
            OpElementwise [x] (SArg 0) ->
              (acc, cnt + 1, IM.insert (nodeId n) x aliases)
            OpElementwise xs sop ->
              let sop' = simplifyScalar sop
                  (xs', sop'') = pruneUnusedArgs xs sop'
                  changed = sop'' /= sop || length xs' /= length xs
                  n' = n {nodeOp = OpElementwise xs' sop''}
               in (n' : acc, cnt + if changed then 1 else 0, aliases)
            _ ->
              (n {nodeOp = op} : acc, cnt, aliases)

pruneUnusedArgs :: [NodeId] -> ScalarOp -> ([NodeId], ScalarOp)
pruneUnusedArgs xs sop =
  let used = collectArgs sop
      kept = [(i, nid) | (i, nid) <- zip [0 ..] xs, IS.member i used]
      newIdxMap = IM.fromList [(oldI, newI) | (newI, (oldI, _)) <- zip [0 ..] kept]
      xs' = map snd kept
      sop' = substScalar (\i -> SArg (IM.findWithDefault i i newIdxMap)) sop
   in (xs', sop')

collectArgs :: ScalarOp -> IntSet
collectArgs s = case s of
  SLit _ -> IS.empty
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
  SPow a b -> IS.union (collectArgs a) (collectArgs b)
  SMax a b -> IS.union (collectArgs a) (collectArgs b)
  SMin a b -> IS.union (collectArgs a) (collectArgs b)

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

-- Multi-operator elementwise kernel fusion
passFuseElementwise :: Graph -> (Graph, Int)
passFuseElementwise g =
  let nmap = nodeMap g
      uses = useCounts g
      (nodes', cnt, _nmap') = foldl' (step uses) ([], 0, nmap) (gNodes g)
   in (g {gNodes = reverse nodes'}, cnt)
  where
    step uses (acc, cnt, nmap) n = case nodeOp n of
      OpElementwise xs sop ->
        let (xsFinal, sopFinal, fusedHere) = fuseNodeAll nmap uses (nodeSize n) xs sop 0
            n' = n {nodeOp = OpElementwise xsFinal sopFinal}
         in (n' : acc, cnt + fusedHere, IM.insert (nodeId n') n' nmap)
      _ -> (n : acc, cnt, nmap)

    fuseNodeAll nmap uses targetSz xs sop !fusedAcc =
      case findFusible nmap uses targetSz xs of
        Nothing -> (xs, sop, fusedAcc)
        Just (argPos, pXs, pSop) ->
          let (mergedXs, mergedSop) = inlineProducer argPos xs sop pXs pSop
              (prunedXs, prunedSop) = pruneUnusedArgs mergedXs (simplifyScalar mergedSop)
           in fuseNodeAll nmap uses targetSz prunedXs prunedSop (fusedAcc + 1)

    findFusible nmap uses targetSz xs = go 0 xs
      where
        go _ [] = Nothing
        go !idx (nid : rest) =
          case IM.lookup nid nmap of
            Just (IRNode _ _ pSz (OpElementwise pXs pSop))
              | pSz == targetSz && shouldFuse nid pXs pSop ->
                  Just (idx, pXs, pSop)
            _ -> go (idx + 1) rest

        shouldFuse nid pXs pSop =
          let u = IM.findWithDefault 0 nid uses
           in null pXs || u <= 1 || scalarCost pSop <= 4

    inlineProducer argPos cXs cSop pXs pSop =
      let baseArgs = [(i, nid) | (i, nid) <- zip [0 ..] cXs, i /= argPos]
          (dedupList, posMap) =
            foldl'
              ( \(lst, mp) (_, nid) ->
                  case Map.lookup nid mp of
                    Just _ -> (lst, mp)
                    Nothing ->
                      let newIdx = length lst
                       in (lst ++ [nid], Map.insert nid newIdx mp)
              )
              ([], Map.empty)
              baseArgs
          (finalArgs, finalPosMap) =
            foldl'
              ( \(lst, mp) nid ->
                  case Map.lookup nid mp of
                    Just _ -> (lst, mp)
                    Nothing ->
                      let newIdx = length lst
                       in (lst ++ [nid], Map.insert nid newIdx mp)
              )
              (dedupList, posMap)
              pXs
          pSopRemapped =
            substScalar
              (\pIdx -> SArg (finalPosMap Map.! (pXs !! pIdx)))
              pSop
          cSopFused =
            substScalar
              ( \ci ->
                  if ci == argPos
                    then pSopRemapped
                    else SArg (finalPosMap Map.! (cXs !! ci))
              )
              cSop
       in (finalArgs, cSopFused)

-- CSE re-canonicalization, dead node and dead constant elimination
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
      constRemap = IM.fromList (zip usedConsts [0 ..])
      consts' = [gConsts g !! oldCid | oldCid <- usedConsts]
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
      initState = (IM.empty, [], [], 0 :: Int)
      (locMap, slotSizes, _, naiveCount) =
        foldl' (assignStep rootOf outRoot outRootCanWriteDirect lastUse) initState (zip [0 ..] nodes)
      needsCopy = not outRootCanWriteDirect
   in ( MemoryPlan
          { mpSlotSizes = slotSizes,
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
          freeSlotsFinal = foldl' (\fs s -> if s `elem` fs then fs else s : fs) freeSlots' freedNow
       in (locMap', slotSizes', freeSlotsFinal, naiveCnt')

    allocSlot reqSz slotSizes freeSlots =
      let indexedFree = [(sId, slotSizes !! sId) | sId <- freeSlots]
          fitting = sortBy (comparing snd) [p | p@(_, sz) <- indexedFree, sz >= reqSz]
       in case fitting of
            (bestId, _) : _ ->
              (bestId, slotSizes, filter (/= bestId) freeSlots)
            [] ->
              case sortBy (comparing (negate . snd)) indexedFree of
                (largestId, _) : _ ->
                  let slotSizes' = updateAt largestId reqSz slotSizes
                   in (largestId, slotSizes', filter (/= largestId) freeSlots)
                [] ->
                  let newId = length slotSizes
                   in (newId, slotSizes ++ [reqSz], freeSlots)

    updateAt idx val xs =
      take idx xs ++ [val] ++ drop (idx + 1) xs
