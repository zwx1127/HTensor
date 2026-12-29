{-# LANGUAGE DefaultSignatures #-}
{-# LANGUAGE OrPatterns #-}
{-# LANGUAGE TypeAbstractions #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.AD
  ( -- * Scalar Symbolic Differentiation
    diffExp,

    -- * Arbitrary-Arity Differentiable Parameter Trees (PyTree) & DAG Sharing
    DiffTree (..),
    shareTree,
    letTree,
    stopGrad,

    -- * Unified Reverse-Mode Automatic Differentiation
    vjp,
    valAndGrad,
    grad,
  )
where

import Control.Monad (foldM, forM, forM_, when)
import Control.Monad.State.Strict
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import qualified Data.IntSet as IS
import Data.Kind (Type)
import Data.List (sortBy)
import qualified Data.Map.Strict as Map
import Data.Tensor.Compiler.Common ((:&) (..), SymbolicOutputs (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.SymDim
import Data.Tensor.Linear.Base (Scalar)
import Data.Tensor.Shape (TensorShape)
import Data.Tensor.Symbolic.Internal
import GHC.Generics (Generic (..), K1 (..), M1 (..), (:*:) (..))

-- ============================================================================
-- Scalar Reverse-Mode AD on SSA ScalarBlock
-- ============================================================================

litTwo :: DType -> ScalarLit
litTwo F16 = LitF16 2
litTwo BF16 = LitBF16 2
litTwo F32 = LitF32 2
litTwo F64 = LitF64 2
litTwo I64 = LitI64 2

subLitOne :: ScalarLit -> ScalarLit
subLitOne (LitF16 x) = LitF16 (x - 1)
subLitOne (LitBF16 x) = LitBF16 (x - 1)
subLitOne (LitF32 x) = LitF32 (x - 1)
subLitOne (LitF64 x) = LitF64 (x - 1)
subLitOne (LitI64 n) = LitI64 (n - 1)

-- | Flatten a 'ScalarBlock' into strictly atomic-operand SSA bindings
-- so reverse-mode differentiation runs in linear time with full subexpression sharing.
flattenScalarBlock :: ScalarBlock -> ([ScalarOp], ScalarOp)
flattenScalarBlock (ScalarBlock bs res) =
  let (rootAtom, (_, bindsRev)) = runState go (0 :: Int, [])
   in (reverse bindsRev, rootAtom)
  where
    go = do
      locMap <- foldM bindOne IM.empty (zip [0 :: Int ..] bs)
      emitAtom locMap res

    bindOne env (idx, expr) = do
      atom <- emitAtom env expr
      return (IM.insert idx atom env)

    emitBinding op = do
      (nextIdx, acc) <- get
      put (nextIdx + 1, op : acc)
      return (SLocal nextIdx)

    emitAtom env e = case e of
      SLit x -> return (SLit x)
      SArg i -> return (SArg i)
      SLocal k -> return (env IM.! k)
      SDimVar d -> return (SDimVar d)
      SNeg a -> emitAtom env a >>= emitBinding . SNeg
      SAbs a -> emitAtom env a >>= emitBinding . SAbs
      SSignum a -> emitAtom env a >>= emitBinding . SSignum
      SAdd a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SAdd x y)
      SSub a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SSub x y)
      SMul a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SMul x y)
      SDiv a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SDiv x y)
      SExp a -> emitAtom env a >>= emitBinding . SExp
      SLog a -> emitAtom env a >>= emitBinding . SLog
      SSqrt a -> emitAtom env a >>= emitBinding . SSqrt
      SSin a -> emitAtom env a >>= emitBinding . SSin
      SCos a -> emitAtom env a >>= emitBinding . SCos
      STanh a -> emitAtom env a >>= emitBinding . STanh
      SAsin a -> emitAtom env a >>= emitBinding . SAsin
      SAcos a -> emitAtom env a >>= emitBinding . SAcos
      SAtan a -> emitAtom env a >>= emitBinding . SAtan
      SPow a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SPow x y)
      SMax a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SMax x y)
      SMin a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SMin x y)
      SSelectGt l r a b -> do
        xl <- emitAtom env l
        xr <- emitAtom env r
        xa <- emitAtom env a
        xb <- emitAtom env b
        emitBinding (SSelectGt xl xr xa xb)
      SGuardNz c v -> do
        xc <- emitAtom env c
        xv <- emitAtom env v
        emitBinding (SGuardNz xc xv)
      SIota lay -> emitBinding (SIota lay)
      SRandU01 salt a lay -> do
        xa <- emitAtom env a
        emitBinding (SRandU01 salt xa lay)
      SCast dt a -> emitAtom env a >>= emitBinding . SCast dt

-- | Cotangent semimodule element tracking whether an adjoint has passed through
-- a discrete branch mask ('SSelectGt' / 'SMax' / 'SMin').
-- Unmasked smooth paths emit zero extra guards; masked paths wrap multiplicative/divisive
-- local Jacobians in 'SGuardNz' so dead-branch @NaN@/@Inf@ partials are annihilated to @0@
-- while upstream @NaN@ cotangents still propagate under IEEE-754 (@NaN != 0@ is @True@).
data Adjoint = Adjoint !Bool !ScalarOp

adjOp :: Adjoint -> ScalarOp
adjOp (Adjoint _ g) = g

addAdjoint :: Adjoint -> Adjoint -> Adjoint
addAdjoint (Adjoint m1 g1) (Adjoint m2 g2) =
  Adjoint (m1 || m2) (SAdd g1 g2)

applyJacobian :: Adjoint -> (ScalarOp -> ScalarOp) -> Adjoint
applyJacobian (Adjoint masked g) mkDelta =
  let raw = mkDelta g
      safe = if masked then SGuardNz g raw else raw
   in Adjoint masked safe

-- | Differentiate a 'ScalarBlock' with @nArgs@ inputs in reverse mode.
-- Returns @nArgs@ derivative blocks, each taking @(arg_0 .. arg_{nArgs-1}, dOut)@
-- where @SArg nArgs@ is the incoming upstream adjoint @dOut@.
diffScalarBlock :: DType -> Int -> ScalarBlock -> [ScalarBlock]
diffScalarBlock dt nArgs blk =
  let (flatBinds, rootAtom) = flattenScalarBlock blk
      dOutAdj = Adjoint False (SArg nArgs)
      (initArgAdjs, initLocAdjs) = case rootAtom of
        SArg i -> (IM.singleton i dOutAdj, IM.empty)
        SLocal k -> (IM.empty, IM.singleton k dOutAdj)
        (SLit _; SDimVar _) -> (IM.empty, IM.empty)
        _ -> error "Data.Tensor.AD.diffScalarBlock: non-atomic root"
      (finalArgAdjs, _) =
        foldl' backStep (initArgAdjs, initLocAdjs) (reverse (zip [0 :: Int ..] flatBinds))
   in [ simplifyScalarBlock
          strictMath
          (ScalarBlock flatBinds (maybe zeroLit adjOp (IM.lookup i finalArgAdjs)))
      | i <- [0 .. nArgs - 1]
      ]
  where
    zeroLit = SLit (litZero dt)
    oneLit = SLit (litOne dt)
    twoLit = SLit (litTwo dt)

    addTo target delta (aMap, lMap) = case target of
      SArg i -> (IM.insertWith (flip addAdjoint) i delta aMap, lMap)
      SLocal k -> (aMap, IM.insertWith (flip addAdjoint) k delta lMap)
      _ -> (aMap, lMap)

    negAdj (Adjoint m g) = Adjoint m (SNeg g)

    backStep st@(_, lMap) (k, rhs) =
      case IM.lookup k lMap of
        Nothing -> st
        Just adj@(Adjoint _ g) ->
          let outRef = SLocal k
           in case rhs of
                (SLit _; SDimVar _; SSignum _; SIota _; SRandU01 {}) -> st
                SArg i -> addTo (SArg i) adj st
                SLocal j -> addTo (SLocal j) adj st
                SNeg a -> addTo a (negAdj adj) st
                SAbs a -> addTo a (applyJacobian adj (\gv -> SMul gv (SSignum a))) st
                SAdd a b -> addTo b adj (addTo a adj st)
                SSub a b -> addTo b (negAdj adj) (addTo a adj st)
                SMul a b ->
                  let dA = applyJacobian adj (\gv -> SMul gv b)
                      dB = applyJacobian adj (\gv -> SMul gv a)
                   in addTo b dB (addTo a dA st)
                SDiv a b ->
                  let dA = applyJacobian adj (\gv -> SDiv gv b)
                      dB = applyJacobian adj (\gv -> SNeg (SDiv (SMul gv outRef) b))
                   in addTo b dB (addTo a dA st)
                SExp a -> addTo a (applyJacobian adj (\gv -> SMul gv outRef)) st
                SLog a -> addTo a (applyJacobian adj (\gv -> SDiv gv a)) st
                SSqrt a -> addTo a (applyJacobian adj (\gv -> SDiv gv (SMul twoLit outRef))) st
                SSin a -> addTo a (applyJacobian adj (\gv -> SMul gv (SCos a))) st
                SCos a -> addTo a (applyJacobian adj (\gv -> SNeg (SMul gv (SSin a)))) st
                STanh a -> addTo a (applyJacobian adj (\gv -> SMul gv (SSub oneLit (SMul outRef outRef)))) st
                SAsin a -> addTo a (applyJacobian adj (\gv -> SDiv gv (SSqrt (SSub oneLit (SMul a a))))) st
                SAcos a -> addTo a (applyJacobian adj (\gv -> SNeg (SDiv gv (SSqrt (SSub oneLit (SMul a a)))))) st
                SAtan a -> addTo a (applyJacobian adj (\gv -> SDiv gv (SAdd oneLit (SMul a a)))) st
                SPow a b -> case b of
                  SLit c
                    | isAnyZeroLit c -> st
                    | isOneLit c -> addTo a adj st
                    | isTwoLit c -> addTo a (applyJacobian adj (\gv -> SMul gv (SMul twoLit a))) st
                    | otherwise ->
                        let dA = applyJacobian adj (\gv -> SMul gv (SMul (SLit c) (SPow a (SLit (subLitOne c)))))
                         in addTo a dA st
                  _ ->
                    let dA = applyJacobian adj (\gv -> SMul gv (SMul b (SPow a (SSub b oneLit))))
                        dB = applyJacobian adj (\gv -> SMul gv (SMul outRef (SLog a)))
                     in addTo b dB (addTo a dA st)
                SMax a b ->
                  let dA = Adjoint True (SSelectGt a b g zeroLit)
                      dB = Adjoint True (SSelectGt a b zeroLit g)
                   in addTo b dB (addTo a dA st)
                SMin a b ->
                  let dA = Adjoint True (SSelectGt b a g zeroLit)
                      dB = Adjoint True (SSelectGt b a zeroLit g)
                   in addTo b dB (addTo a dA st)
                SSelectGt l r a b ->
                  let dA = Adjoint True (SSelectGt l r g zeroLit)
                      dB = Adjoint True (SSelectGt l r zeroLit g)
                   in addTo b dB (addTo a dA st)
                SGuardNz c a ->
                  addTo a (Adjoint True (SGuardNz c g)) st
                SCast targetDt a
                  | isFloatDType targetDt -> addTo a adj st
                  | otherwise -> st

isZeroBlock :: ScalarBlock -> Bool
isZeroBlock (ScalarBlock [] (SLit lit)) = isAnyZeroLit lit
isZeroBlock _ = False

-- | Symbolic derivative of a scalar 'Exp' function @f :: Exp e -> Exp e@.
diffExp :: forall e. (TensorScalar e, Floating e) => (Exp e -> Exp e) -> Exp e -> Exp e
diffExp f x =
  let dt = dtypeOf @e
      fwdBlk = lowerScalarExp (f (EVar 0))
      dBlk = case diffScalarBlock dt 1 fwdBlk of
        (b : _) -> b
        [] -> scalarBlock (SLit (litZero dt))
      -- Substitute dOut = 1 (SArg 1 -> SLit 1) and simplify
      dBlkUnit =
        simplifyScalarBlock
          strictMath
          ScalarBlock
            { sbBindings = map (substScalar (\i -> if i == 1 then SLit (litOne dt) else SArg i)) (sbBindings dBlk),
              sbResult = substScalar (\i -> if i == 1 then SLit (litOne dt) else SArg i) (sbResult dBlk)
            }
   in scalarBlockToExp x dBlkUnit

scalarLitToExp :: (Fractional e) => ScalarLit -> Exp e
scalarLitToExp (LitF16 v) = ELit (realToFrac (float16ToFloat v))
scalarLitToExp (LitBF16 v) = ELit (realToFrac (bfloat16ToFloat v))
scalarLitToExp (LitF32 v) = ELit (realToFrac v)
scalarLitToExp (LitF64 v) = ELit (realToFrac v)
scalarLitToExp (LitI64 n) = ELit (fromIntegral n)

scalarBlockToExp :: (Floating e) => Exp e -> ScalarBlock -> Exp e
scalarBlockToExp x (ScalarBlock bs res) =
  let env = foldl' step IM.empty (zip [0 :: Int ..] bs)
   in go env res
  where
    step env (k, op) = IM.insert k (go env op) env
    go env op = case op of
      SLit l -> scalarLitToExp l
      SArg 0 -> x
      SArg i -> EVar i
      SLocal k -> env IM.! k
      SDimVar (DimId k) -> EDimVar ("d" ++ show k) 1
      SNeg a -> ENeg (go env a)
      SAbs a -> EAbs (go env a)
      SSignum a -> ESignum (go env a)
      SAdd a b -> EAdd (go env a) (go env b)
      SSub a b -> ESub (go env a) (go env b)
      SMul a b -> EMul (go env a) (go env b)
      SDiv a b -> EDiv (go env a) (go env b)
      SExp a -> EExp (go env a)
      SLog a -> ELog (go env a)
      SSqrt a -> ESqrt (go env a)
      SSin a -> ESin (go env a)
      SCos a -> ECos (go env a)
      STanh a -> ETanh (go env a)
      SAsin a -> EAsin (go env a)
      SAcos a -> EAcos (go env a)
      SAtan a -> EAtan (go env a)
      SPow a b -> EPow (go env a) (go env b)
      SMax a b -> EMax (go env a) (go env b)
      SMin a b -> EMin (go env a) (go env b)
      SSelectGt l r a b -> ESelectGt (go env l) (go env r) (go env a) (go env b)
      SGuardNz c v -> EGuardNz (go env c) (go env v)
      SIota _ -> ELinearIdx
      SRandU01 salt a _ -> ERandU01 salt (go env a)
      SCast _ a -> go env a

-- ============================================================================
-- Closed Reverse-Mode AD on the Orthogonal Multi-DType Graph IR
-- ============================================================================

data ADState = ADState
  { adNextId :: !NodeId,
    adNodesRev :: ![IRNode],
    adNodeDims :: !(IntMap [SymDim]),
    adNodeDTypes :: !(IntMap DType),
    adCse :: !(Map.Map (DType, NodeOp, [SymDim]) NodeId),
    adAdjs :: !(IntMap NodeId)
  }

initADState :: Graph -> ADState
initADState g =
  let ns = gNodes g
      maxId = foldl' (\m n -> max m (nodeId n)) (-1) ns
   in ADState
        { adNextId = maxId + 1,
          adNodesRev = reverse ns,
          adNodeDims = IM.fromList [(nodeId n, nodeDims n) | n <- ns],
          adNodeDTypes = IM.fromList [(nodeId n, nodeDType n) | n <- ns],
          adCse = Map.fromList [((nodeDType n, nodeOp n, nodeDims n), nodeId n) | n <- ns],
          adAdjs = IM.empty
        }

adEmit :: DType -> [SymDim] -> NodeOp -> State ADState NodeId
adEmit dt dims op = do
  st <- get
  let sz = product dims
  case Map.lookup (dt, op, dims) (adCse st) of
    Just existing -> return existing
    Nothing -> do
      let nid = adNextId st
          node = IRNode nid dt dims sz op
      put
        st
          { adNextId = nid + 1,
            adNodesRev = node : adNodesRev st,
            adNodeDims = IM.insert nid dims (adNodeDims st),
            adNodeDTypes = IM.insert nid dt (adNodeDTypes st),
            adCse = Map.insert (dt, op, dims) nid (adCse st)
          }
      return nid

adDimsOf :: NodeId -> State ADState [SymDim]
adDimsOf nid = gets (\st -> adNodeDims st IM.! nid)

adDTypeOf :: NodeId -> State ADState DType
adDTypeOf nid = gets (\st -> adNodeDTypes st IM.! nid)

adZeroTensor :: DType -> [SymDim] -> State ADState NodeId
adZeroTensor dt dims =
  adEmit dt dims (OpMapReduce [] (scalarBlock (SLit (litZero dt))) Nothing)

adAccum :: NodeId -> NodeId -> State ADState ()
adAccum target contrib = do
  st <- get
  case IM.lookup target (adAdjs st) of
    Nothing -> put st {adAdjs = IM.insert target contrib (adAdjs st)}
    Just prev -> do
      dims <- adDimsOf target
      dt <- adDTypeOf target
      let lay = idLayout dims
      summed <-
        adEmit
          dt
          dims
          (OpMapReduce [ViewRef prev lay, ViewRef contrib lay] (scalarBlock (SAdd (SArg 0) (SArg 1))) Nothing)
      modify' (\s -> s {adAdjs = IM.insert target summed (adAdjs s)})

-- | Exact algebraic adjoint (pullback) of an 'IndexLayout' view morphism.
-- Handles identity, reshape, scalar/row/col/N-D broadcast, transpose, N-D permute,
-- reduceAxisLayout, and injective non-surjective / offset views (sliceAxis, slice2D,
-- row/rowAt, column/colAt, diagonal, trace) and any composition thereof in one unified rule.
cmpAdjStride :: SymDim -> SymDim -> Ordering
cmpAdjStride a b
  | a == b = EQ
  | sdLt a b = LT
  | sdGt a b = GT
  | otherwise =
      compare (evalSymDimHint IM.empty defaultDimHint a) (evalSymDimHint IM.empty defaultDimHint b)
        <> compare a b

pullbackLayoutInto :: NodeId -> IndexLayout -> [SymDim] -> NodeId -> State ADState ()
pullbackLayoutInto srcId layRaw outDims adjOut = do
  srcDims <- adDimsOf srcId
  dt <- adDTypeOf srcId
  let srcSz = product srcDims
      outSz = product outDims
      lay@(IndexLayout off ms) = normalizeLayout layRaw
  when (isFloatDType dt && not (sdIsZero srcSz)) $
    if sdIsZero outSz
      then return ()
      else
        if isIdentityLayout outSz lay && srcSz == outSz
          then do
            contrib <-
              if srcDims == outDims
                then return adjOut
                else adEmit dt srcDims (OpView (ViewRef adjOut (idLayout srcDims)))
            adAccum srcId contrib
          else
            if isScalarLayout lay && sdIsZero off && sdIsOne srcSz
              then do
                contrib <-
                  adEmit
                    dt
                    srcDims
                    (OpMapReduce [ViewRef adjOut (idLayout outDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum outSz)))
                adAccum srcId contrib
              else do
                let outStrides = colMajorStrides (map modeExtent ms)
                    tagged = zip ms outStrides
                    zeroModes = [(modeExtent m, os) | (m, os) <- tagged, sdIsZero (modeStride m)]
                    posModes =
                      sortBy
                        (\a b -> cmpAdjStride (modeStride (fst a)) (modeStride (fst b)))
                        [(m, os) | (m, os) <- tagged, sdIsPos (modeStride m)]
                    posDstLay = normalizeLayout (IndexLayout off (map fst posModes))
                    posDims = map (modeExtent . fst) posModes
                    redLen = product (map fst zeroModes)
                    pullModes =
                      [Mode d os | (d, os) <- zeroModes]
                        ++ [Mode (modeExtent m) os | (m, os) <- posModes]
                    pullLay = normalizeLayout (IndexLayout 0 pullModes)
                    isSurjectiveBijection =
                      sdIsZero off
                        && if sdIsOne srcSz
                          then null posModes
                          else posDstLay == IndexLayout 0 [Mode srcSz 1]
                if isSurjectiveBijection
                  then do
                    contrib <-
                      if sdIsOne redLen
                        then adEmit dt srcDims (OpView (ViewRef adjOut pullLay))
                        else
                          adEmit
                            dt
                            srcDims
                            (OpMapReduce [ViewRef adjOut pullLay] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum redLen)))
                    adAccum srcId contrib
                  else
                    if isInjectiveLayout srcSz posDstLay
                      then do
                        adjPosRef <-
                          if sdIsOne redLen
                            then return (ViewRef adjOut pullLay)
                            else do
                              adjRed <-
                                adEmit
                                  dt
                                  posDims
                                  (OpMapReduce [ViewRef adjOut pullLay] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum redLen)))
                              return (ViewRef adjRed (idLayout posDims))
                        contrib <- adEmit dt srcDims (OpScatter (litZero dt) [ScatterPiece adjPosRef posDstLay])
                        adAccum srcId contrib
                      else
                        error $
                          "Data.Tensor.AD: cannot differentiate through non-injective overlapping view layout "
                            ++ show lay

-- | Differentiate a single- or multi-output SSA 'Graph' with respect to the given @paramSlots@,
-- returning a multi-output 'Graph' whose outputs are @fwdOuts ++ [grad_0, ..., grad_{P-1}]@.
differentiateGraph :: Graph -> [Int] -> Maybe [Int] -> Graph
differentiateGraph fwdG paramSlots mSeedSlots =
  let fwdOuts = gOutputs fwdG
      st0 = initADState fwdG
      (outIds, stFinal) = runState (runAD fwdOuts) st0
   in fwdG
        { gNodes = reverse (adNodesRev stFinal),
          gOutputs = outIds
        }
  where
    slotToNode =
      IM.fromList
        [ (slot, nodeId n)
        | n <- gNodes fwdG,
          OpInput slot <- [nodeOp n]
        ]

    runAD fwdOuts = do
      case mSeedSlots of
        Nothing ->
          case fwdOuts of
            [fwdOut] -> do
              outDims <- adDimsOf fwdOut
              outDt <- adDTypeOf fwdOut
              seedNode <- adEmit outDt outDims (OpMapReduce [] (scalarBlock (SLit (litOne outDt))) Nothing)
              adAccum fwdOut seedNode
            _ ->
              error "Data.Tensor.AD.differentiateGraph: implicit unit seed requires a single scalar output"
        Just seedSlots -> do
          when (length seedSlots /= length fwdOuts) $
            error "Data.Tensor.AD.differentiateGraph: cotangent seed count mismatch"
          forM_ (zip fwdOuts seedSlots) $ \(fwdOut, seedSlot) -> do
            outDims <- adDimsOf fwdOut
            outDt <- adDTypeOf fwdOut
            seedNode <- case IM.lookup seedSlot slotToNode of
              Just sid -> return sid
              Nothing -> adEmit outDt outDims (OpInput seedSlot)
            adAccum fwdOut seedNode
      forM_ (reverse (gNodes fwdG)) backpropNode
      gradNodes <- forM paramSlots $ \pSlot ->
        case IM.lookup pSlot slotToNode of
          Nothing ->
            error ("Data.Tensor.AD: missing parameter node for slot " ++ show pSlot)
          Just pNid -> do
            adjs <- gets adAdjs
            case IM.lookup pNid adjs of
              Just gNid -> return gNid
              Nothing -> do
                pDt <- adDTypeOf pNid
                pDims <- adDimsOf pNid
                adZeroTensor pDt pDims
      return (fwdOuts ++ gradNodes)

    emitLocalGrad dtSrc compDt dims vrs dBlk
      | computeDType dtSrc == compDt =
          adEmit dtSrc dims (OpMapReduce vrs dBlk Nothing)
      | otherwise = do
          rawGrad <- adEmit compDt dims (OpMapReduce vrs dBlk Nothing)
          adEmit
            dtSrc
            dims
            (OpMapReduce [ViewRef rawGrad (idLayout dims)] (scalarBlock (SCast dtSrc (SArg 0))) Nothing)

    backpropNode n = do
      let nid = nodeId n
          dtOut = nodeDType n
          compDt = computeDType dtOut
          outDims = nodeDims n
          outSz = nodeSize n
      mAdj <- gets (IM.lookup nid . adAdjs)
      case mAdj of
        Nothing -> return ()
        Just _ | not (isFloatDType dtOut) || IS.member nid (gStopGradNodes fwdG) -> return ()
        Just adjOut -> case nodeOp n of
          (OpInput _; OpConst _; OpArgExtremum {}) -> return ()
          OpView (ViewRef srcId lay) ->
            pullbackLayoutInto srcId lay outDims adjOut
          OpScatter _ pieces ->
            forM_ pieces $ \(ScatterPiece (ViewRef srcId srcLay) dstLay) -> do
              let pSz = symLayoutSize dstLay
              when (not (sdIsZero pSz)) $ do
                let pDims = [pSz]
                adjPiece <- adEmit dtOut pDims (OpView (ViewRef adjOut dstLay))
                pullbackLayoutInto srcId srcLay pDims adjPiece
          OpGather gs -> do
            let ViewRef srcId dataLay = gsData gs
                data3DDims = [gsInner gs, gsAxisLen gs, gsOuter gs]
                out3DDims = [gsInner gs, gsIdxLen gs, gsOuter gs]
            dtSrc <- adDTypeOf srcId
            when (isFloatDType dtSrc && not (sdIsZero (product data3DDims))) $ do
              dDataLocal <-
                adEmit
                  dtOut
                  data3DDims
                  (OpScatterAdd gs {gsData = ViewRef adjOut (idLayout out3DDims)})
              pullbackLayoutInto srcId dataLay data3DDims dDataLocal
          OpScatterAdd gs -> do
            let ViewRef srcId srcLay = gsData gs
                src3DDims = [gsInner gs, gsIdxLen gs, gsOuter gs]
                out3DDims = [gsInner gs, gsAxisLen gs, gsOuter gs]
            dtSrc <- adDTypeOf srcId
            when (isFloatDType dtSrc && not (sdIsZero (product src3DDims))) $ do
              dSrcLocal <-
                adEmit
                  dtOut
                  src3DDims
                  (OpGather gs {gsData = ViewRef adjOut (idLayout out3DDims)})
              pullbackLayoutInto srcId srcLay src3DDims dSrcLocal
          OpMapReduce xs blk Nothing -> do
            let dBlks = diffScalarBlock compDt (length xs) blk
                adjRef = ViewRef adjOut (idLayout outDims)
            forM_ (zip xs dBlks) $ \(ViewRef srcId lay, dBlk) -> do
              dtSrc <- adDTypeOf srcId
              when (isFloatDType dtSrc && not (isZeroBlock dBlk)) $ do
                localGrad <- emitLocalGrad dtSrc compDt outDims (xs ++ [adjRef]) dBlk
                pullbackLayoutInto srcId lay outDims localGrad
          OpMapReduce _ _ (Just (ReduceSpec _ rlen)) | sdIsZero rlen -> return ()
          OpMapReduce xs blk (Just (ReduceSpec rop rlen)) -> do
            let iterDims = rlen : outDims
                bcastLay = normalizeLayout (IndexLayout 0 [Mode rlen 0, Mode outSz 1])
                bcastAdjRef = ViewRef adjOut bcastLay
            -- Compute per-iteration upstream adjoint dVal (shape: rlen : outDims):
            --   RedSum: dVal = adjOut[o]
            --   RedMax: mask = (y[o] - val > 0 ? 0 : 1); dVal = mask * (adjOut[o] / sum_r mask)
            --   RedMin: mask = (val - y[o] > 0 ? 1 : 0); dVal = mask * (adjOut[o] / sum_r mask)
            dValRef <- case rop of
              RedSum -> return bcastAdjRef
              RedMax -> emitExtremumAdjoint dtOut compDt True iterDims outDims bcastLay nid xs blk rlen adjOut
              RedMin -> emitExtremumAdjoint dtOut compDt False iterDims outDims bcastLay nid xs blk rlen adjOut
            let dBlks = diffScalarBlock compDt (length xs) blk
            forM_ (zip xs dBlks) $ \(ViewRef srcId lay, dBlk) -> do
              dtSrc <- adDTypeOf srcId
              when (isFloatDType dtSrc && not (isZeroBlock dBlk)) $ do
                localGrad <- emitLocalGrad dtSrc compDt iterDims (xs ++ [dValRef]) dBlk
                pullbackLayoutInto srcId lay iterDims localGrad
          OpContract cs -> do
            let batch = ctBatch cs
                m = ctM cs
                k = ctK cs
                n' = ctN cs
                alpha = ctAlpha cs
                beta = ctBeta cs
                dimsA = if sdIsOne batch then [m, k] else [m, k, batch]
                dimsB = if sdIsOne batch then [k, n'] else [k, n', batch]
                dimsOut = if sdIsOne batch then [m, n'] else [m, n', batch]
                adjRef = ViewRef adjOut (idLayout dimsOut)
            when (not (sdIsZero k)) $ do
              bTransRef <- transposedViewRef dtOut (ctB cs) k n' batch
              dALocal <-
                adEmit
                  dtOut
                  dimsA
                  ( OpContract
                      ContractSpec
                        { ctA = adjRef,
                          ctB = bTransRef,
                          ctBatch = batch,
                          ctM = m,
                          ctK = n',
                          ctN = k,
                          ctAlpha = alpha,
                          ctBeta = litZero dtOut,
                          ctC = Nothing
                        }
                  )
              pullbackLayoutInto (vrNode (ctA cs)) (vrLayout (ctA cs)) dimsA dALocal

              aTransRef <- transposedViewRef dtOut (ctA cs) m k batch
              dBLocal <-
                adEmit
                  dtOut
                  dimsB
                  ( OpContract
                      ContractSpec
                        { ctA = aTransRef,
                          ctB = adjRef,
                          ctBatch = batch,
                          ctM = k,
                          ctK = m,
                          ctN = n',
                          ctAlpha = alpha,
                          ctBeta = litZero dtOut,
                          ctC = Nothing
                        }
                  )
              pullbackLayoutInto (vrNode (ctB cs)) (vrLayout (ctB cs)) dimsB dBLocal
            case ctC cs of
              Nothing -> return ()
              Just (ViewRef cId cLay) -> do
                dCLocal <-
                  if isOneLit beta
                    then return adjOut
                    else
                      adEmit
                        dtOut
                        outDims
                        (OpMapReduce [ViewRef adjOut (idLayout outDims)] (scalarBlock (SMul (SLit beta) (SArg 0))) Nothing)
                pullbackLayoutInto cId cLay outDims dCLocal

    emitExtremumAdjoint dtOut compDt isMax iterDims outDims bcastLay nid xs blk rlen adjOut = do
      let nXs = length xs
          (flatBinds, valAtom) = flattenScalarBlock blk
          (cmpL, cmpR) = if isMax then (SArg nXs, valAtom) else (valAtom, SArg nXs)
          maskRes = SSelectGt cmpL cmpR (SLit (litZero compDt)) (SLit (litOne compDt))
          maskBlk = simplifyScalarBlock strictMath (ScalarBlock flatBinds maskRes)
      maskNode <-
        adEmit
          dtOut
          iterDims
          (OpMapReduce (xs ++ [ViewRef nid bcastLay]) maskBlk Nothing)
      tieCount <-
        adEmit
          dtOut
          outDims
          (OpMapReduce [ViewRef maskNode (idLayout iterDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum rlen)))
      scaledAdj <-
        adEmit
          dtOut
          outDims
          ( OpMapReduce
              [ViewRef adjOut (idLayout outDims), ViewRef tieCount (idLayout outDims)]
              (scalarBlock (SDiv (SArg 0) (SArg 1)))
              Nothing
          )
      dValNode <-
        adEmit
          dtOut
          iterDims
          ( OpMapReduce
              [ViewRef maskNode (idLayout iterDims), ViewRef scaledAdj bcastLay]
              (scalarBlock (SMul (SArg 0) (SArg 1)))
              Nothing
          )
      return (ViewRef dValNode (idLayout iterDims))

    transposedViewRef dtOut (ViewRef nid lay) rows cols batch =
      let transLay = batchedTransposeLayout rows cols batch
       in case composeLayout lay transLay of
            Just comp -> return (ViewRef nid comp)
            Nothing -> do
              let inDims = if sdIsOne batch then [rows, cols] else [rows, cols, batch]
              matId <- adEmit dtOut inDims (OpView (ViewRef nid lay))
              return (ViewRef matId transLay)

-- ============================================================================
-- Arbitrary-Arity Differentiable Parameter Trees (PyTree)
-- ============================================================================

eraseSomeTensorE :: [SomeTensorE tag] -> [SomeTensorE ()]
eraseSomeTensorE = map (\(SomeTensorE t) -> SomeTensorE t)

buildAdSubGraphMulti ::
  [SomeTensorE ()] ->
  [SomeTensorE ()] ->
  Maybe [SomeTensorE ()] ->
  ([SomeTensorE ()], AdSubGraph)
buildAdSubGraphMulti paramExprs fwdExprs mSeedExprs =
  let nParams = length paramExprs
      nFwd = length fwdExprs
      -- Include all parameter nodes in the lowered graph so unused parameters retain their shape & DType
      (fwdG0, outerRefs) = lowerTensorsForAD (fwdExprs ++ paramPlaceholders)
      paramPlaceholders =
        [ case pe of
            SomeTensorE (_ :: Tensor E s a) -> SomeTensorE (EAdParam j :: Tensor E s a)
        | (j, pe) <- zip [0 :: Int ..] paramExprs
        ]
      paramSlots = [adParamSlot j | j <- [0 .. nParams - 1]]
      (allBoundExprs, mSeedSlots) = case mSeedExprs of
        Nothing -> (paramExprs, Nothing)
        Just seedEs ->
          ( paramExprs ++ seedEs,
            Just [adParamSlot (nParams + k) | k <- [0 .. length seedEs - 1]]
          )
      fwdG = fwdG0 {gOutputs = take nFwd (gOutputs fwdG0)}
      adG = differentiateGraph fwdG paramSlots mSeedSlots
   in (allBoundExprs, mkAdSubGraph adG outerRefs)

-- | Generic helper for deriving 'DiffTree' on user-defined HKD product records.
class GDiffTree f where
  type GDiffElem f :: Type
  gMakeAdParams :: Int -> f p -> (f p, Int)
  gReconstructSubGraph :: [SomeTensorE ()] -> AdSubGraph -> Int -> f p -> (f p, Int)
  gMapTree :: (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p
  gZipWithTree :: (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p -> f p
  gZipWith3Tree :: (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p -> f p -> f p

instance (GDiffTree f) => GDiffTree (M1 i c f) where
  type GDiffElem (M1 i c f) = GDiffElem f
  gMakeAdParams k (M1 x) = let (x', k') = gMakeAdParams k x in (M1 x', k')
  gReconstructSubGraph bound pl k (M1 x) = let (x', k') = gReconstructSubGraph bound pl k x in (M1 x', k')
  gMapTree f (M1 x) = M1 (gMapTree f x)
  gZipWithTree f (M1 x) (M1 y) = M1 (gZipWithTree f x y)
  gZipWith3Tree f (M1 x) (M1 y) (M1 z) = M1 (gZipWith3Tree f x y z)

instance (DiffTree a) => GDiffTree (K1 i a) where
  type GDiffElem (K1 i a) = SymOutElem a
  gMakeAdParams k (K1 x) = let (x', k') = makeAdParams k x in (K1 x', k')
  gReconstructSubGraph bound pl k (K1 x) = let (x', k') = reconstructSubGraph bound pl k x in (K1 x', k')
  gMapTree f (K1 x) = K1 (mapTree f x)
  gZipWithTree f (K1 x) (K1 y) = K1 (zipWithTree f x y)
  gZipWith3Tree f (K1 x) (K1 y) (K1 z) = K1 (zipWith3Tree f x y z)

instance (GDiffTree a, GDiffTree b, GDiffElem a ~ GDiffElem b) => GDiffTree (a :*: b) where
  type GDiffElem (a :*: b) = GDiffElem a
  gMakeAdParams k0 (a :*: b) =
    let (a', k1) = gMakeAdParams k0 a
        (b', k2) = gMakeAdParams k1 b
     in (a' :*: b', k2)
  gReconstructSubGraph bound pl k0 (a :*: b) =
    let (a', k1) = gReconstructSubGraph bound pl k0 a
        (b', k2) = gReconstructSubGraph bound pl k1 b
     in (a' :*: b', k2)
  gMapTree f (a :*: b) = gMapTree f a :*: gMapTree f b
  gZipWithTree f (a1 :*: b1) (a2 :*: b2) = gZipWithTree f a1 a2 :*: gZipWithTree f b1 b2
  gZipWith3Tree f (a1 :*: b1) (a2 :*: b2) (a3 :*: b3) = gZipWith3Tree f a1 a2 a3 :*: gZipWith3Tree f b1 b2 b3

-- | Arbitrary-arity differentiable symbolic tensor tree (PyTree).
-- Supports single tensors, arbitrary nested tuples, 2..6 tuples,
-- right-associative @(:&)@ chains of unlimited depth, and 'Generic' product records.
class (SymbolicOutputs t) => DiffTree t where
  makeAdParams :: Int -> t -> (t, Int)
  default makeAdParams :: (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) => Int -> t -> (t, Int)
  makeAdParams k x = let (r, k') = gMakeAdParams k (from x) in (to r, k')

  reconstructSubGraph :: [SomeTensorE ()] -> AdSubGraph -> Int -> t -> (t, Int)
  default reconstructSubGraph :: (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) => [SomeTensorE ()] -> AdSubGraph -> Int -> t -> (t, Int)
  reconstructSubGraph bound pl k x = let (r, k') = gReconstructSubGraph bound pl k (from x) in (to r, k')

  mapTree ::
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t
  default mapTree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t
  mapTree f = to . gMapTree f . from

  zipWithTree ::
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t
  default zipWithTree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t
  zipWithTree f x y = to (gZipWithTree f (from x) (from y))

  zipWith3Tree ::
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t ->
    t
  default zipWith3Tree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall k (sh :: [k]). (TensorShape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t ->
    t
  zipWith3Tree f x y z = to (gZipWith3Tree f (from x) (from y) (from z))

instance (TensorScalar e, TensorShape sh) => DiffTree (Tensor E sh e) where
  makeAdParams k _ = (EAdParam k, k + 1)
  reconstructSubGraph bound payload k _ = (ESubGraph bound payload k, k + 1)
  mapTree f x = f x
  zipWithTree f x y = f x y
  zipWith3Tree f x y z = f x y z

instance (DiffTree a, DiffTree b, SymOutElem a ~ SymOutElem b) => DiffTree (a :& b)

instance (DiffTree a, DiffTree b, SymOutElem a ~ SymOutElem b) => DiffTree (a, b)

instance
  (DiffTree a, DiffTree b, DiffTree c, SymOutElem a ~ SymOutElem b, SymOutElem a ~ SymOutElem c) =>
  DiffTree (a, b, c)

instance
  ( DiffTree a,
    DiffTree b,
    DiffTree c,
    DiffTree d,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d
  ) =>
  DiffTree (a, b, c, d)

instance
  ( DiffTree a,
    DiffTree b,
    DiffTree c,
    DiffTree d,
    DiffTree g,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g
  ) =>
  DiffTree (a, b, c, d, g)

instance
  ( DiffTree a,
    DiffTree b,
    DiffTree c,
    DiffTree d,
    DiffTree g,
    DiffTree h,
    SymOutElem a ~ SymOutElem b,
    SymOutElem a ~ SymOutElem c,
    SymOutElem a ~ SymOutElem d,
    SymOutElem a ~ SymOutElem g,
    SymOutElem a ~ SymOutElem h
  ) =>
  DiffTree (a, b, c, d, g, h)

-- | Pure observable DAG sharing over any 'DiffTree' (single tensor, tuple, @(:&)@ chain,
-- or 'Generic' HKD record). Lowers @t@ strictly once into a content-addressed 'AdSubGraph'
-- so unrolled loops, multi-output optimizers, and residual blocks compile in linear @O(N)@
-- time without exponential AST re-traversal, while remaining 100% differentiable under 'grad'.
shareTree ::
  (DiffTree t, TensorScalar (SymOutElem t)) =>
  t ->
  t
shareTree tree =
  let (subG, outerRefs) = lowerTensorsForAD (toSymbolicOutputs tree)
      payload = mkAdSubGraph subG outerRefs
   in fst (reconstructSubGraph [] payload 0 tree)

-- | Scoped DAG-sharing let-combinator generalized to arbitrary 'DiffTree' bindings
-- and arbitrary return types @r@ (generalizing 'Data.Tensor.Symbolic.letTensor').
{-# INLINE letTree #-}
letTree ::
  (DiffTree a, TensorScalar (SymOutElem a)) =>
  a ->
  (a -> r) ->
  r
letTree x body = body (shareTree x)

-- | Zero-overhead primal identity blocking reverse-mode gradient propagation across any
-- 'DiffTree' (single tensor, tuple, @(:&)@ tree, or 'Generic' HKD record).
{-# INLINE stopGrad #-}
stopGrad :: (DiffTree t) => t -> t
stopGrad = mapTree EStopGrad

-- ============================================================================
-- Public Type-Safe Symbolic AD Combinators (Polymorphic over Any 'DiffTree')
-- ============================================================================

-- | General Vector-Jacobian Product over arbitrary 'DiffTree' inputs and outputs
-- (single tensor, 2..6 tuple, @(:&)@ chain, or 'Generic' HKD record):
-- given @f :: a -> b@, primal input @x@, and cotangent @dOut@, returns @(f x, (df/dx)^T dOut)@
-- sharing all forward subexpressions in one fused SSA graph.
vjp ::
  forall a b ea eb.
  ( DiffTree a,
    DiffTree b,
    TensorScalar ea,
    Floating ea,
    TensorScalar eb,
    Floating eb,
    SymOutElem a ~ ea,
    SymOutElem b ~ eb
  ) =>
  (a -> b) ->
  a ->
  b ->
  (b, a)
vjp f x dOut =
  let (xParams, _) = makeAdParams 0 x
      fwdTree = f xParams
      fwdList = eraseSomeTensorE (toSymbolicOutputs fwdTree)
      nFwd = length fwdList
      (bound, payload) =
        buildAdSubGraphMulti
          (eraseSomeTensorE (toSymbolicOutputs x))
          fwdList
          (Just (eraseSomeTensorE (toSymbolicOutputs dOut)))
      (outTree, _) = reconstructSubGraph bound payload 0 fwdTree
      (gradTreeRes, _) = reconstructSubGraph bound payload nFwd x
   in (outTree, gradTreeRes)

-- | Reverse-mode value and gradients of a scalar loss @f :: t -> Scalar E e@
-- with respect to any 'DiffTree' @t@ (single tensor, tuple, @(:&)@ tree, or 'Generic' HKD record),
-- supporting both homogeneous precision and mixed-precision training (e.g. 'BFloat16'/'Float16'
-- parameters with a 'Float' master loss).
valAndGrad ::
  forall t e ep.
  (DiffTree t, TensorScalar e, Floating e, TensorScalar ep, Floating ep, SymOutElem t ~ ep) =>
  (t -> Scalar E e) ->
  t ->
  (Scalar E e, t)
valAndGrad f params =
  let (paramPlaceholders, _) = makeAdParams 0 params
      fwdLoss = f paramPlaceholders
      (bound, payload) =
        buildAdSubGraphMulti (eraseSomeTensorE (toSymbolicOutputs params)) [SomeTensorE fwdLoss] Nothing
      (grads, _) = reconstructSubGraph bound payload 1 params
   in (ESubGraph bound payload 0, grads)

-- | Reverse-mode gradients of a scalar loss @f :: t -> Scalar E e@
-- with respect to any 'DiffTree' @t@ (single tensor, tuple, @(:&)@ tree, or 'Generic' HKD record).
grad ::
  forall t e ep.
  (DiffTree t, TensorScalar e, Floating e, TensorScalar ep, Floating ep, SymOutElem t ~ ep) =>
  (t -> Scalar E e) ->
  t ->
  t
grad f params = snd (valAndGrad f params)
