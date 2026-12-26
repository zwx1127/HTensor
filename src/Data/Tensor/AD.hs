{-# LANGUAGE DataKinds #-}
{-# LANGUAGE DefaultSignatures #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE FlexibleInstances #-}
{-# LANGUAGE MultiParamTypeClasses #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeFamilies #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.AD
  ( -- * Scalar Symbolic Differentiation
    diffExp,

    -- * Arbitrary-Arity Differentiable Parameter Trees (PyTree) & DAG Sharing
    DiffTree (..),
    shareTree,
    letTree,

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
import Data.Kind (Type)
import Data.List (foldl', sortBy)
import qualified Data.Map.Strict as Map
import Data.Ord (comparing)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.Common ((:&) (..), SymbolicOutputs (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Linear.Base (Scalar)
import Data.Tensor.Shape (Shape)
import Data.Tensor.Symbolic.Internal
import GHC.Generics (Generic (..), K1 (..), M1 (..), (:*:) (..))

-- ============================================================================
-- Scalar Reverse-Mode AD on SSA ScalarBlock
-- ============================================================================

litTwo :: DType -> ScalarLit
litTwo F32 = LitF32 2
litTwo F64 = LitF64 2
litTwo I64 = LitI64 2

subLitOne :: ScalarLit -> ScalarLit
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
        SLit _ -> (IM.empty, IM.empty)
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
                SLit _ -> st
                SArg i -> addTo (SArg i) adj st
                SLocal j -> addTo (SLocal j) adj st
                SNeg a -> addTo a (negAdj adj) st
                SAbs a -> addTo a (applyJacobian adj (\gv -> SMul gv (SSignum a))) st
                SSignum _ -> st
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

isZeroBlock :: ScalarBlock -> Bool
isZeroBlock (ScalarBlock [] (SLit lit)) = isAnyZeroLit lit
isZeroBlock _ = False

-- | Symbolic derivative of a scalar 'Exp' function @f :: Exp e -> Exp e@.
diffExp :: forall e. (TensorScalar e, Floating e) => (Exp e -> Exp e) -> Exp e -> Exp e
diffExp f x =
  let dt = dtypeOf (Proxy @e)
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

-- ============================================================================
-- Closed Reverse-Mode AD on the 5-Primitive Orthogonal Graph IR
-- ============================================================================

data ADState = ADState
  { adDType :: !DType,
    adNextId :: !NodeId,
    adNodesRev :: ![IRNode],
    adNodeDims :: !(IntMap [Int]),
    adCse :: !(Map.Map (NodeOp, [Int]) NodeId),
    adAdjs :: !(IntMap NodeId)
  }

initADState :: Graph -> ADState
initADState g =
  let ns = gNodes g
      maxId = foldl' (\m n -> max m (nodeId n)) (-1) ns
   in ADState
        { adDType = gDType g,
          adNextId = maxId + 1,
          adNodesRev = reverse ns,
          adNodeDims = IM.fromList [(nodeId n, nodeDims n) | n <- ns],
          adCse = Map.fromList [((nodeOp n, nodeDims n), nodeId n) | n <- ns],
          adAdjs = IM.empty
        }

adEmit :: [Int] -> NodeOp -> State ADState NodeId
adEmit dims op = do
  st <- get
  let sz = product dims
  case Map.lookup (op, dims) (adCse st) of
    Just existing -> return existing
    Nothing -> do
      let nid = adNextId st
          node = IRNode nid dims sz op
      put
        st
          { adNextId = nid + 1,
            adNodesRev = node : adNodesRev st,
            adNodeDims = IM.insert nid dims (adNodeDims st),
            adCse = Map.insert (op, dims) nid (adCse st)
          }
      return nid

adDimsOf :: NodeId -> State ADState [Int]
adDimsOf nid = gets (\st -> adNodeDims st IM.! nid)

adZeroTensor :: [Int] -> State ADState NodeId
adZeroTensor dims = do
  dt <- gets adDType
  adEmit dims (OpMapReduce [] (scalarBlock (SLit (litZero dt))) Nothing)

adAccum :: NodeId -> NodeId -> State ADState ()
adAccum target contrib = do
  st <- get
  case IM.lookup target (adAdjs st) of
    Nothing -> put st {adAdjs = IM.insert target contrib (adAdjs st)}
    Just prev -> do
      dims <- adDimsOf target
      let lay = idLayout dims
      summed <-
        adEmit
          dims
          (OpMapReduce [ViewRef prev lay, ViewRef contrib lay] (scalarBlock (SAdd (SArg 0) (SArg 1))) Nothing)
      modify' (\s -> s {adAdjs = IM.insert target summed (adAdjs s)})

-- | Exact algebraic adjoint (pullback) of an 'IndexLayout' view morphism.
-- Handles identity, reshape, scalar/row/col/N-D broadcast, transpose, N-D permute,
-- reduceAxisLayout, and injective non-surjective / offset views (sliceAxis, slice2D,
-- row/rowAt, column/columnAt, diagonal, trace) and any composition thereof in one unified rule.
pullbackLayoutInto :: NodeId -> IndexLayout -> [Int] -> NodeId -> State ADState ()
pullbackLayoutInto srcId layRaw outDims adjOut = do
  srcDims <- adDimsOf srcId
  dt <- gets adDType
  let srcSz = product srcDims
      outSz = product outDims
      lay@(IndexLayout off ms) = normalizeLayout layRaw
  when (srcSz > 0) $
    if outSz == 0
      then return ()
      else
        if isIdentityLayout outSz lay && srcSz == outSz
          then do
            contrib <-
              if srcDims == outDims
                then return adjOut
                else adEmit srcDims (OpView (ViewRef adjOut (idLayout srcDims)))
            adAccum srcId contrib
          else
            if isScalarLayout lay && off == 0 && srcSz == 1
              then do
                contrib <-
                  adEmit
                    srcDims
                    (OpMapReduce [ViewRef adjOut (idLayout outDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum outSz)))
                adAccum srcId contrib
              else do
                let outStrides = colMajorStrides (map modeExtent ms)
                    tagged = zip ms outStrides
                    zeroModes = [(modeExtent m, os) | (m, os) <- tagged, modeStride m == 0]
                    posModes =
                      sortBy
                        (comparing (modeStride . fst))
                        [(m, os) | (m, os) <- tagged, modeStride m > 0]
                    posDstLay = normalizeLayout (IndexLayout off (map fst posModes))
                    posDims = map (modeExtent . fst) posModes
                    redLen = product (map fst zeroModes)
                    pullModes =
                      [Mode d os | (d, os) <- zeroModes]
                        ++ [Mode (modeExtent m) os | (m, os) <- posModes]
                    pullLay = normalizeLayout (IndexLayout 0 pullModes)
                    isSurjectiveBijection =
                      off == 0
                        && if srcSz == 1
                          then null posModes
                          else posDstLay == IndexLayout 0 [Mode srcSz 1]
                if isSurjectiveBijection
                  then do
                    contrib <-
                      if redLen == 1
                        then adEmit srcDims (OpView (ViewRef adjOut pullLay))
                        else
                          adEmit
                            srcDims
                            (OpMapReduce [ViewRef adjOut pullLay] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum redLen)))
                    adAccum srcId contrib
                  else
                    if isInjectiveLayout srcSz posDstLay
                      then do
                        adjPosRef <-
                          if redLen == 1
                            then return (ViewRef adjOut pullLay)
                            else do
                              adjRed <-
                                adEmit
                                  posDims
                                  (OpMapReduce [ViewRef adjOut pullLay] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum redLen)))
                              return (ViewRef adjRed (idLayout posDims))
                        contrib <- adEmit srcDims (OpScatter (litZero dt) [ScatterPiece adjPosRef posDstLay])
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
    dt = gDType fwdG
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
              seedNode <- adEmit outDims (OpMapReduce [] (scalarBlock (SLit (litOne dt))) Nothing)
              adAccum fwdOut seedNode
            _ ->
              error "Data.Tensor.AD.differentiateGraph: implicit unit seed requires a single scalar output"
        Just seedSlots -> do
          when (length seedSlots /= length fwdOuts) $
            error "Data.Tensor.AD.differentiateGraph: cotangent seed count mismatch"
          forM_ (zip fwdOuts seedSlots) $ \(fwdOut, seedSlot) -> do
            outDims <- adDimsOf fwdOut
            seedNode <- case IM.lookup seedSlot slotToNode of
              Just sid -> return sid
              Nothing -> adEmit outDims (OpInput seedSlot)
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
              Nothing -> adDimsOf pNid >>= adZeroTensor
      return (fwdOuts ++ gradNodes)

    backpropNode n = do
      let nid = nodeId n
          outDims = nodeDims n
          outSz = nodeSize n
      mAdj <- gets (IM.lookup nid . adAdjs)
      case mAdj of
        Nothing -> return ()
        Just adjOut -> case nodeOp n of
          OpInput _ -> return ()
          OpConst _ -> return ()
          OpView (ViewRef srcId lay) ->
            pullbackLayoutInto srcId lay outDims adjOut
          OpScatter _ pieces ->
            forM_ pieces $ \(ScatterPiece (ViewRef srcId srcLay) dstLay) -> do
              let pSz = layoutSize dstLay
              when (pSz > 0) $ do
                let pDims = [pSz]
                adjPiece <- adEmit pDims (OpView (ViewRef adjOut dstLay))
                pullbackLayoutInto srcId srcLay pDims adjPiece
          OpMapReduce xs blk Nothing -> do
            let dBlks = diffScalarBlock dt (length xs) blk
                adjRef = ViewRef adjOut (idLayout outDims)
            forM_ (zip xs dBlks) $ \(ViewRef srcId lay, dBlk) ->
              unless (isZeroBlock dBlk) $ do
                localGrad <- adEmit outDims (OpMapReduce (xs ++ [adjRef]) dBlk Nothing)
                pullbackLayoutInto srcId lay outDims localGrad
          OpMapReduce _ _ (Just (ReduceSpec _ 0)) -> return ()
          OpMapReduce xs blk (Just (ReduceSpec rop rlen)) -> do
            let iterDims = rlen : outDims
                bcastLay = normalizeLayout (IndexLayout 0 [Mode rlen 0, Mode outSz 1])
                bcastAdjRef = ViewRef adjOut bcastLay
            -- Compute per-iteration upstream adjoint dVal (shape: rlen : outDims):
            --   RedSum: dVal = adjOut[o]
            --   RedMax: mask = (y[o] - val > 0 ? 0 : 1); dVal = mask * (adjOut[o] / sum_r mask)
            --   RedMin: mask = (val - y[o] > 0 ? 0 : 1); dVal = mask * (adjOut[o] / sum_r mask)
            dValRef <- case rop of
              RedSum -> return bcastAdjRef
              RedMax -> emitExtremumAdjoint True iterDims outDims bcastLay nid xs blk rlen adjOut
              RedMin -> emitExtremumAdjoint False iterDims outDims bcastLay nid xs blk rlen adjOut
            let dBlks = diffScalarBlock dt (length xs) blk
            forM_ (zip xs dBlks) $ \(ViewRef srcId lay, dBlk) ->
              unless (isZeroBlock dBlk) $ do
                localGrad <- adEmit iterDims (OpMapReduce (xs ++ [dValRef]) dBlk Nothing)
                pullbackLayoutInto srcId lay iterDims localGrad
          OpContract cs -> do
            let batch = ctBatch cs
                m = ctM cs
                k = ctK cs
                n' = ctN cs
                alpha = ctAlpha cs
                beta = ctBeta cs
                dimsA = if batch > 1 then [m, k, batch] else [m, k]
                dimsB = if batch > 1 then [k, n', batch] else [k, n']
                dimsOut = if batch > 1 then [m, n', batch] else [m, n']
                adjRef = ViewRef adjOut (idLayout dimsOut)
            when (k > 0) $ do
              bTransRef <- transposedViewRef (ctB cs) k n' batch
              dALocal <-
                adEmit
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
                          ctBeta = litZero dt,
                          ctC = Nothing
                        }
                  )
              pullbackLayoutInto (vrNode (ctA cs)) (vrLayout (ctA cs)) dimsA dALocal

              aTransRef <- transposedViewRef (ctA cs) m k batch
              dBLocal <-
                adEmit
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
                          ctBeta = litZero dt,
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
                        outDims
                        (OpMapReduce [ViewRef adjOut (idLayout outDims)] (scalarBlock (SMul (SLit beta) (SArg 0))) Nothing)
                pullbackLayoutInto cId cLay outDims dCLocal

    emitExtremumAdjoint isMax iterDims outDims bcastLay nid xs blk rlen adjOut = do
      let nXs = length xs
          (flatBinds, valAtom) = flattenScalarBlock blk
          (cmpL, cmpR) = if isMax then (SArg nXs, valAtom) else (valAtom, SArg nXs)
          maskRes = SSelectGt cmpL cmpR (SLit (litZero dt)) (SLit (litOne dt))
          maskBlk = simplifyScalarBlock strictMath (ScalarBlock flatBinds maskRes)
      maskNode <-
        adEmit
          iterDims
          (OpMapReduce (xs ++ [ViewRef nid bcastLay]) maskBlk Nothing)
      tieCount <-
        adEmit
          outDims
          (OpMapReduce [ViewRef maskNode (idLayout iterDims)] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum rlen)))
      scaledAdj <-
        adEmit
          outDims
          ( OpMapReduce
              [ViewRef adjOut (idLayout outDims), ViewRef tieCount (idLayout outDims)]
              (scalarBlock (SDiv (SArg 0) (SArg 1)))
              Nothing
          )
      dValNode <-
        adEmit
          iterDims
          ( OpMapReduce
              [ViewRef maskNode (idLayout iterDims), ViewRef scaledAdj bcastLay]
              (scalarBlock (SMul (SArg 0) (SArg 1)))
              Nothing
          )
      return (ViewRef dValNode (idLayout iterDims))

    transposedViewRef (ViewRef nid lay) rows cols batch =
      let transLay = batchedTransposeLayout rows cols batch
       in case composeLayout lay transLay of
            Just comp -> return (ViewRef nid comp)
            Nothing -> do
              let inDims = if batch > 1 then [rows, cols, batch] else [rows, cols]
              matId <- adEmit inDims (OpView (ViewRef nid lay))
              return (ViewRef matId transLay)

    unless cond act = if cond then return () else act

-- ============================================================================
-- Arbitrary-Arity Differentiable Parameter Trees (PyTree)
-- ============================================================================

buildAdSubGraphMulti ::
  (TensorScalar e) =>
  [SomeTensorE e] ->
  [SomeTensorE e] ->
  Maybe [SomeTensorE e] ->
  ([SomeTensorE e], AdSubGraph)
buildAdSubGraphMulti paramExprs fwdExprs mSeedExprs =
  let nParams = length paramExprs
      nFwd = length fwdExprs
      -- Include all parameter nodes in the lowered graph so unused parameters retain their shape
      (fwdG0, outerRefs) = lowerTensorsForAD (fwdExprs ++ paramPlaceholders)
      paramPlaceholders =
        [ case pe of
            SomeTensorE (_ :: Tensor E s e) -> SomeTensorE (EAdParam j :: Tensor E s e)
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
  gReconstructSubGraph :: [SomeTensorE (GDiffElem f)] -> AdSubGraph -> Int -> f p -> (f p, Int)
  gMapTree :: (forall sh. (Shape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p
  gZipWithTree :: (forall sh. (Shape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p -> f p
  gZipWith3Tree :: (forall sh. (Shape sh) => Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f) -> Tensor E sh (GDiffElem f)) -> f p -> f p -> f p -> f p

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

  reconstructSubGraph :: [SomeTensorE (SymOutElem t)] -> AdSubGraph -> Int -> t -> (t, Int)
  default reconstructSubGraph :: (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) => [SomeTensorE (SymOutElem t)] -> AdSubGraph -> Int -> t -> (t, Int)
  reconstructSubGraph bound pl k x = let (r, k') = gReconstructSubGraph bound pl k (from x) in (to r, k')

  mapTree ::
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t
  default mapTree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t
  mapTree f = to . gMapTree f . from

  zipWithTree ::
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t
  default zipWithTree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t
  zipWithTree f x y = to (gZipWithTree f (from x) (from y))

  zipWith3Tree ::
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t ->
    t
  default zipWith3Tree ::
    (Generic t, GDiffTree (Rep t), GDiffElem (Rep t) ~ SymOutElem t) =>
    (forall sh. (Shape sh) => Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t) -> Tensor E sh (SymOutElem t)) ->
    t ->
    t ->
    t ->
    t
  zipWith3Tree f x y z = to (gZipWith3Tree f (from x) (from y) (from z))

instance (TensorScalar e, Shape sh) => DiffTree (Tensor E sh e) where
  makeAdParams k _ = (EAdParam k, k + 1)
  reconstructSubGraph bound payload k _ = (ESubGraph bound payload k, k + 1)
  mapTree f x = f x
  zipWithTree f x y = f x y
  zipWith3Tree f x y z = f x y z

instance (DiffTree a, DiffTree b, SymOutElem a ~ SymOutElem b) => DiffTree (a :& b) where
  makeAdParams k0 (a :& b) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
     in (a' :& b', k2)
  reconstructSubGraph bound payload k0 (a :& b) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
     in (a' :& b', k2)
  mapTree f (a :& b) = mapTree f a :& mapTree f b
  zipWithTree f (a1 :& b1) (a2 :& b2) = zipWithTree f a1 a2 :& zipWithTree f b1 b2
  zipWith3Tree f (a1 :& b1) (a2 :& b2) (a3 :& b3) = zipWith3Tree f a1 a2 a3 :& zipWith3Tree f b1 b2 b3

instance (DiffTree a, DiffTree b, SymOutElem a ~ SymOutElem b) => DiffTree (a, b) where
  makeAdParams k0 (a, b) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
     in ((a', b'), k2)
  reconstructSubGraph bound payload k0 (a, b) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
     in ((a', b'), k2)
  mapTree f (a, b) = (mapTree f a, mapTree f b)
  zipWithTree f (a1, b1) (a2, b2) = (zipWithTree f a1 a2, zipWithTree f b1 b2)
  zipWith3Tree f (a1, b1) (a2, b2) (a3, b3) = (zipWith3Tree f a1 a2 a3, zipWith3Tree f b1 b2 b3)

instance
  (DiffTree a, DiffTree b, DiffTree c, SymOutElem a ~ SymOutElem b, SymOutElem a ~ SymOutElem c) =>
  DiffTree (a, b, c)
  where
  makeAdParams k0 (a, b, c) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
        (c', k3) = makeAdParams k2 c
     in ((a', b', c'), k3)
  reconstructSubGraph bound payload k0 (a, b, c) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
        (c', k3) = reconstructSubGraph bound payload k2 c
     in ((a', b', c'), k3)
  mapTree f (a, b, c) = (mapTree f a, mapTree f b, mapTree f c)
  zipWithTree f (a1, b1, c1) (a2, b2, c2) =
    (zipWithTree f a1 a2, zipWithTree f b1 b2, zipWithTree f c1 c2)
  zipWith3Tree f (a1, b1, c1) (a2, b2, c2) (a3, b3, c3) =
    (zipWith3Tree f a1 a2 a3, zipWith3Tree f b1 b2 b3, zipWith3Tree f c1 c2 c3)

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
  where
  makeAdParams k0 (a, b, c, d) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
        (c', k3) = makeAdParams k2 c
        (d', k4) = makeAdParams k3 d
     in ((a', b', c', d'), k4)
  reconstructSubGraph bound payload k0 (a, b, c, d) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
        (c', k3) = reconstructSubGraph bound payload k2 c
        (d', k4) = reconstructSubGraph bound payload k3 d
     in ((a', b', c', d'), k4)
  mapTree f (a, b, c, d) = (mapTree f a, mapTree f b, mapTree f c, mapTree f d)
  zipWithTree f (a1, b1, c1, d1) (a2, b2, c2, d2) =
    (zipWithTree f a1 a2, zipWithTree f b1 b2, zipWithTree f c1 c2, zipWithTree f d1 d2)
  zipWith3Tree f (a1, b1, c1, d1) (a2, b2, c2, d2) (a3, b3, c3, d3) =
    (zipWith3Tree f a1 a2 a3, zipWith3Tree f b1 b2 b3, zipWith3Tree f c1 c2 c3, zipWith3Tree f d1 d2 d3)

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
  where
  makeAdParams k0 (a, b, c, d, g) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
        (c', k3) = makeAdParams k2 c
        (d', k4) = makeAdParams k3 d
        (g', k5) = makeAdParams k4 g
     in ((a', b', c', d', g'), k5)
  reconstructSubGraph bound payload k0 (a, b, c, d, g) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
        (c', k3) = reconstructSubGraph bound payload k2 c
        (d', k4) = reconstructSubGraph bound payload k3 d
        (g', k5) = reconstructSubGraph bound payload k4 g
     in ((a', b', c', d', g'), k5)
  mapTree f (a, b, c, d, g) = (mapTree f a, mapTree f b, mapTree f c, mapTree f d, mapTree f g)
  zipWithTree f (a1, b1, c1, d1, g1) (a2, b2, c2, d2, g2) =
    (zipWithTree f a1 a2, zipWithTree f b1 b2, zipWithTree f c1 c2, zipWithTree f d1 d2, zipWithTree f g1 g2)
  zipWith3Tree f (a1, b1, c1, d1, g1) (a2, b2, c2, d2, g2) (a3, b3, c3, d3, g3) =
    ( zipWith3Tree f a1 a2 a3,
      zipWith3Tree f b1 b2 b3,
      zipWith3Tree f c1 c2 c3,
      zipWith3Tree f d1 d2 d3,
      zipWith3Tree f g1 g2 g3
    )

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
  where
  makeAdParams k0 (a, b, c, d, g, h) =
    let (a', k1) = makeAdParams k0 a
        (b', k2) = makeAdParams k1 b
        (c', k3) = makeAdParams k2 c
        (d', k4) = makeAdParams k3 d
        (g', k5) = makeAdParams k4 g
        (h', k6) = makeAdParams k5 h
     in ((a', b', c', d', g', h'), k6)
  reconstructSubGraph bound payload k0 (a, b, c, d, g, h) =
    let (a', k1) = reconstructSubGraph bound payload k0 a
        (b', k2) = reconstructSubGraph bound payload k1 b
        (c', k3) = reconstructSubGraph bound payload k2 c
        (d', k4) = reconstructSubGraph bound payload k3 d
        (g', k5) = reconstructSubGraph bound payload k4 g
        (h', k6) = reconstructSubGraph bound payload k5 h
     in ((a', b', c', d', g', h'), k6)
  mapTree f (a, b, c, d, g, h) = (mapTree f a, mapTree f b, mapTree f c, mapTree f d, mapTree f g, mapTree f h)
  zipWithTree f (a1, b1, c1, d1, g1, h1) (a2, b2, c2, d2, g2, h2) =
    (zipWithTree f a1 a2, zipWithTree f b1 b2, zipWithTree f c1 c2, zipWithTree f d1 d2, zipWithTree f g1 g2, zipWithTree f h1 h2)
  zipWith3Tree f (a1, b1, c1, d1, g1, h1) (a2, b2, c2, d2, g2, h2) (a3, b3, c3, d3, g3, h3) =
    ( zipWith3Tree f a1 a2 a3,
      zipWith3Tree f b1 b2 b3,
      zipWith3Tree f c1 c2 c3,
      zipWith3Tree f d1 d2 d3,
      zipWith3Tree f g1 g2 g3,
      zipWith3Tree f h1 h2 h3
    )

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

-- ============================================================================
-- Public Type-Safe Symbolic AD Combinators (Polymorphic over Any 'DiffTree')
-- ============================================================================

-- | General Vector-Jacobian Product over arbitrary 'DiffTree' inputs and outputs
-- (single tensor, 2..6 tuple, @(:&)@ chain, or 'Generic' HKD record):
-- given @f :: a -> b@, primal input @x@, and cotangent @dOut@, returns @(f x, (df/dx)^T dOut)@
-- sharing all forward subexpressions in one fused SSA graph.
vjp ::
  forall a b e.
  (DiffTree a, DiffTree b, TensorScalar e, Floating e, SymOutElem a ~ e, SymOutElem b ~ e) =>
  (a -> b) ->
  a ->
  b ->
  (b, a)
vjp f x dOut =
  let (xParams, _) = makeAdParams 0 x
      fwdTree = f xParams
      fwdList = toSymbolicOutputs fwdTree
      nFwd = length fwdList
      (bound, payload) =
        buildAdSubGraphMulti (toSymbolicOutputs x) fwdList (Just (toSymbolicOutputs dOut))
      (outTree, _) = reconstructSubGraph bound payload 0 fwdTree
      (gradTreeRes, _) = reconstructSubGraph bound payload nFwd x
   in (outTree, gradTreeRes)

-- | Reverse-mode value and gradients of a scalar loss @f :: t -> Scalar E e@
-- with respect to any 'DiffTree' @t@ (single tensor, tuple, @(:&)@ tree, or 'Generic' HKD record).
valAndGrad ::
  forall t e.
  (DiffTree t, TensorScalar e, Floating e, SymOutElem t ~ e) =>
  (t -> Scalar E e) ->
  t ->
  (Scalar E e, t)
valAndGrad f params =
  let (paramPlaceholders, _) = makeAdParams 0 params
      fwdLoss = f paramPlaceholders
      (bound, payload) =
        buildAdSubGraphMulti (toSymbolicOutputs params) [SomeTensorE fwdLoss] Nothing
      (grads, _) = reconstructSubGraph bound payload 1 params
   in (ESubGraph bound payload 0, grads)

-- | Reverse-mode gradients of a scalar loss @f :: t -> Scalar E e@
-- with respect to any 'DiffTree' @t@ (single tensor, tuple, @(:&)@ tree, or 'Generic' HKD record).
grad ::
  forall t e.
  (DiffTree t, TensorScalar e, Floating e, SymOutElem t ~ e) =>
  (t -> Scalar E e) ->
  t ->
  t
grad f params = snd (valAndGrad f params)
