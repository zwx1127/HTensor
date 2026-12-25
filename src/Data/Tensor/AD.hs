{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.AD
  ( -- * Scalar Symbolic Differentiation
    diffExp,

    -- * Vector-Jacobian Product (General Tensor -> Tensor)
    vjp,

    -- * Scalar-Loss Reverse-Mode Differentiation (Single & Multi-Parameter)
    valAndGrad,
    grad,
    valAndGrad2,
    grad2,
    valAndGrad3,
    grad3,
    valAndGrad4,
    grad4,
  )
where

import Control.Monad (foldM, forM, forM_, when)
import Control.Monad.State.Strict
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.List (foldl', sortBy)
import Data.Ord (comparing)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Linear.Base (Scalar)
import Data.Tensor.Shape (Shape)
import Data.Tensor.Symbolic.Internal
import qualified Data.Map.Strict as Map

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
      SPow a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SPow x y)
      SMax a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SMax x y)
      SMin a b -> do x <- emitAtom env a; y <- emitAtom env b; emitBinding (SMin x y)
      SSelectPos c a b -> do
        xc <- emitAtom env c
        xa <- emitAtom env a
        xb <- emitAtom env b
        emitBinding (SSelectPos xc xa xb)

-- | Differentiate a 'ScalarBlock' with @nArgs@ inputs in reverse mode.
-- Returns @nArgs@ derivative blocks, each taking @(arg_0 .. arg_{nArgs-1}, dOut)@
-- where @SArg nArgs@ is the incoming upstream adjoint @dOut@.
diffScalarBlock :: DType -> Int -> ScalarBlock -> [ScalarBlock]
diffScalarBlock dt nArgs blk =
  let (flatBinds, rootAtom) = flattenScalarBlock blk
      dOutArg = SArg nArgs
      (initArgAdjs, initLocAdjs) = case rootAtom of
        SArg i -> (IM.singleton i dOutArg, IM.empty)
        SLocal k -> (IM.empty, IM.singleton k dOutArg)
        SLit _ -> (IM.empty, IM.empty)
        _ -> error "Data.Tensor.AD.diffScalarBlock: non-atomic root"
      (finalArgAdjs, _) =
        foldl' backStep (initArgAdjs, initLocAdjs) (reverse (zip [0 :: Int ..] flatBinds))
   in [ simplifyScalarBlock
          balancedMath
          (ScalarBlock flatBinds (IM.findWithDefault zeroLit i finalArgAdjs))
      | i <- [0 .. nArgs - 1]
      ]
  where
    zeroLit = SLit (litZero dt)
    oneLit = SLit (litOne dt)
    twoLit = SLit (litTwo dt)

    addTo target delta (aMap, lMap) = case target of
      SArg i -> (IM.insertWith SAdd i delta aMap, lMap)
      SLocal k -> (aMap, IM.insertWith SAdd k delta lMap)
      _ -> (aMap, lMap)

    backStep st@(_, lMap) (k, rhs) =
      case IM.lookup k lMap of
        Nothing -> st
        Just g ->
          let outRef = SLocal k
           in case rhs of
                SLit _ -> st
                SArg i -> addTo (SArg i) g st
                SLocal j -> addTo (SLocal j) g st
                SNeg a -> addTo a (SNeg g) st
                SAbs a -> addTo a (SMul g (SSignum a)) st
                SSignum _ -> st
                SAdd a b -> addTo b g (addTo a g st)
                SSub a b -> addTo b (SNeg g) (addTo a g st)
                SMul a b -> addTo b (SMul g a) (addTo a (SMul g b) st)
                SDiv a b ->
                  let dA = SDiv g b
                      dB = SNeg (SDiv (SMul g outRef) b)
                   in addTo b dB (addTo a dA st)
                SExp a -> addTo a (SMul g outRef) st
                SLog a -> addTo a (SDiv g a) st
                SSqrt a -> addTo a (SDiv g (SMul twoLit outRef)) st
                SSin a -> addTo a (SMul g (SCos a)) st
                SCos a -> addTo a (SNeg (SMul g (SSin a))) st
                STanh a -> addTo a (SMul g (SSub oneLit (SMul outRef outRef))) st
                SPow a b -> case b of
                  SLit c ->
                    let dA = SMul g (SMul (SLit c) (SPow a (SLit (subLitOne c))))
                     in addTo a dA st
                  _ ->
                    let dA = SMul g (SMul b (SPow a (SSub b oneLit)))
                        dB = SMul g (SMul outRef (SLog a))
                     in addTo b dB (addTo a dA st)
                SMax a b ->
                  let cond = SSub a b
                      dA = SSelectPos cond g zeroLit
                      dB = SSelectPos cond zeroLit g
                   in addTo b dB (addTo a dA st)
                SMin a b ->
                  let cond = SSub b a
                      dA = SSelectPos cond g zeroLit
                      dB = SSelectPos cond zeroLit g
                   in addTo b dB (addTo a dA st)
                SSelectPos c a b ->
                  let dA = SSelectPos c g zeroLit
                      dB = SSelectPos c zeroLit g
                   in addTo b dB (addTo a dA st)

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
          balancedMath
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
      SPow a b -> EPow (go env a) (go env b)
      SMax a b -> EMax (go env a) (go env b)
      SMin a b -> EMin (go env a) (go env b)
      SSelectPos c a b -> ESelectPos (go env c) (go env a) (go env b)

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
-- reduceAxisLayout, and any composition thereof in one unified rule.
pullbackLayoutInto :: NodeId -> IndexLayout -> [Int] -> NodeId -> State ADState ()
pullbackLayoutInto srcId layRaw outDims adjOut = do
  srcDims <- adDimsOf srcId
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
              else
                if off == 0
                  then do
                    let outStrides = colMajorStrides (map modeExtent ms)
                        tagged = zip ms outStrides
                        zeroModes = [(modeExtent m, os) | (m, os) <- tagged, modeStride m == 0]
                        posModes =
                          sortBy
                            (comparing (modeStride . fst))
                            [(m, os) | (m, os) <- tagged, modeStride m > 0]
                        posPhysical = normalizeLayout (IndexLayout 0 (map fst posModes))
                        isSurjectiveBijection =
                          if srcSz == 1
                            then null posModes
                            else posPhysical == IndexLayout 0 [Mode srcSz 1]
                    if isSurjectiveBijection
                      then do
                        let redLen = product (map fst zeroModes)
                            pullModes =
                              [Mode d os | (d, os) <- zeroModes]
                                ++ [Mode (modeExtent m) os | (m, os) <- posModes]
                            pullLay = normalizeLayout (IndexLayout 0 pullModes)
                        contrib <-
                          if redLen == 1
                            then adEmit srcDims (OpView (ViewRef adjOut pullLay))
                            else
                              adEmit
                                srcDims
                                (OpMapReduce [ViewRef adjOut pullLay] (scalarBlock (SArg 0)) (Just (ReduceSpec RedSum redLen)))
                        adAccum srcId contrib
                      else
                        error $
                          "Data.Tensor.AD: cannot differentiate through non-surjective view layout "
                            ++ show lay
                            ++ " (slice/row/col/diagonal scatter-adjoints are not yet supported)"
                  else
                    error $
                      "Data.Tensor.AD: cannot differentiate through non-zero-offset view layout "
                        ++ show lay
                        ++ " (slice/row/col scatter-adjoints are not yet supported)"

-- | Differentiate a single-output SSA 'Graph' with respect to the given @paramSlots@,
-- returning a multi-output 'Graph' whose outputs are @[fwdOut, grad_0, ..., grad_{P-1}]@.
differentiateGraph :: Graph -> [Int] -> Maybe Int -> Graph
differentiateGraph fwdG paramSlots mSeedSlot =
  let fwdOut = gOutput fwdG
      st0 = initADState fwdG
      (outIds, stFinal) = runState (runAD fwdOut) st0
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

    runAD fwdOut = do
      outDims <- adDimsOf fwdOut
      seedNode <- case mSeedSlot of
        Nothing ->
          adEmit outDims (OpMapReduce [] (scalarBlock (SLit (litOne dt))) Nothing)
        Just seedSlot ->
          case IM.lookup seedSlot slotToNode of
            Just sid -> return sid
            Nothing -> adEmit outDims (OpInput seedSlot)
      modify' (\s -> s {adAdjs = IM.singleton fwdOut seedNode})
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
      return (fwdOut : gradNodes)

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
            --   RedMax: dVal = (y[o] - val > 0) ? 0 : adjOut[o]
            --   RedMin: dVal = (val - y[o] > 0) ? 0 : adjOut[o]
            dValRef <- case rop of
              RedSum -> return bcastAdjRef
              RedMax -> do
                let nXs = length xs
                    -- args: 0..nXs-1 = xs, nXs = forward y[o], nXs+1 = adjOut[o]
                    (flatBinds, valAtom) = flattenScalarBlock blk
                    maskRes = SSelectPos (SSub (SArg nXs) valAtom) (SLit (litZero dt)) (SArg (nXs + 1))
                    maskBlk = simplifyScalarBlock balancedMath (ScalarBlock flatBinds maskRes)
                dValNode <-
                  adEmit
                    iterDims
                    (OpMapReduce (xs ++ [ViewRef nid bcastLay, bcastAdjRef]) maskBlk Nothing)
                return (ViewRef dValNode (idLayout iterDims))
              RedMin -> do
                let nXs = length xs
                    (flatBinds, valAtom) = flattenScalarBlock blk
                    maskRes = SSelectPos (SSub valAtom (SArg nXs)) (SLit (litZero dt)) (SArg (nXs + 1))
                    maskBlk = simplifyScalarBlock balancedMath (ScalarBlock flatBinds maskRes)
                dValNode <-
                  adEmit
                    iterDims
                    (OpMapReduce (xs ++ [ViewRef nid bcastLay, bcastAdjRef]) maskBlk Nothing)
                return (ViewRef dValNode (idLayout iterDims))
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
-- Public Type-Safe Symbolic AD Combinators
-- ============================================================================

buildAdSubGraph ::
  (TensorScalar e, Shape shOut) =>
  [SomeTensorE e] ->
  Tensor E shOut e ->
  Maybe (SomeTensorE e) ->
  ([SomeTensorE e], AdSubGraph)
buildAdSubGraph paramExprs fwdExpr mSeedExpr =
  let nParams = length paramExprs
      -- Include all parameter nodes in the lowered graph so unused parameters retain their shape
      (fwdG0, outerRefs) = lowerTensorsForAD (SomeTensorE fwdExpr : paramPlaceholders)
      paramPlaceholders =
        [ case pe of
            SomeTensorE (_ :: Tensor E s e) -> SomeTensorE (EAdParam j :: Tensor E s e)
        | (j, pe) <- zip [0 :: Int ..] paramExprs
        ]
      paramSlots = [adParamSlot j | j <- [0 .. nParams - 1]]
      (allBoundExprs, mSeedSlot) = case mSeedExpr of
        Nothing -> (paramExprs, Nothing)
        Just seedE -> (paramExprs ++ [seedE], Just (adParamSlot nParams))
      fwdG = fwdG0 {gOutputs = [gOutput fwdG0]}
      adG = differentiateGraph fwdG paramSlots mSeedSlot
   in (allBoundExprs, AdSubGraph adG outerRefs)

-- | Vector-Jacobian Product: given @f :: Tensor E shIn e -> Tensor E shOut e@,
-- primal input @x@, and cotangent @dOut@, returns @(f x, (df/dx)^T dOut)@ sharing
-- all forward subexpressions in one fused SSA graph.
vjp ::
  forall shIn shOut e.
  (TensorScalar e, Floating e, Shape shIn, Shape shOut) =>
  (Tensor E shIn e -> Tensor E shOut e) ->
  Tensor E shIn e ->
  Tensor E shOut e ->
  (Tensor E shOut e, Tensor E shIn e)
vjp f x dOut =
  let fwdExpr = f (EAdParam 0)
      (bound, payload) = buildAdSubGraph [SomeTensorE x] fwdExpr (Just (SomeTensorE dOut))
   in ( ESubGraph bound payload 0,
        ESubGraph bound payload 1
      )

-- | Reverse-mode value and gradient of a scalar loss @f :: Tensor E sh e -> Scalar E e@.
valAndGrad ::
  forall sh e.
  (TensorScalar e, Floating e, Shape sh) =>
  (Tensor E sh e -> Scalar E e) ->
  Tensor E sh e ->
  (Scalar E e, Tensor E sh e)
valAndGrad f x =
  let fwdExpr = f (EAdParam 0)
      (bound, payload) = buildAdSubGraph [SomeTensorE x] fwdExpr Nothing
   in ( ESubGraph bound payload 0,
        ESubGraph bound payload 1
      )

-- | Reverse-mode gradient of a scalar loss @f :: Tensor E sh e -> Scalar E e@.
grad ::
  (TensorScalar e, Floating e, Shape sh) =>
  (Tensor E sh e -> Scalar E e) ->
  Tensor E sh e ->
  Tensor E sh e
grad f x = snd (valAndGrad f x)

-- | Reverse-mode value and gradients with respect to 2 tensor parameters (single shared backward graph).
valAndGrad2 ::
  forall sh1 sh2 e.
  (TensorScalar e, Floating e, Shape sh1, Shape sh2) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  (Scalar E e, (Tensor E sh1 e, Tensor E sh2 e))
valAndGrad2 f x1 x2 =
  let fwdExpr = f (EAdParam 0) (EAdParam 1)
      (bound, payload) = buildAdSubGraph [SomeTensorE x1, SomeTensorE x2] fwdExpr Nothing
   in ( ESubGraph bound payload 0,
        ( ESubGraph bound payload 1,
          ESubGraph bound payload 2
        )
      )

grad2 ::
  (TensorScalar e, Floating e, Shape sh1, Shape sh2) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  (Tensor E sh1 e, Tensor E sh2 e)
grad2 f x1 x2 = snd (valAndGrad2 f x1 x2)

-- | Reverse-mode value and gradients with respect to 3 tensor parameters (single shared backward graph).
valAndGrad3 ::
  forall sh1 sh2 sh3 e.
  (TensorScalar e, Floating e, Shape sh1, Shape sh2, Shape sh3) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Tensor E sh3 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E sh3 e ->
  (Scalar E e, (Tensor E sh1 e, Tensor E sh2 e, Tensor E sh3 e))
valAndGrad3 f x1 x2 x3 =
  let fwdExpr = f (EAdParam 0) (EAdParam 1) (EAdParam 2)
      (bound, payload) = buildAdSubGraph [SomeTensorE x1, SomeTensorE x2, SomeTensorE x3] fwdExpr Nothing
   in ( ESubGraph bound payload 0,
        ( ESubGraph bound payload 1,
          ESubGraph bound payload 2,
          ESubGraph bound payload 3
        )
      )

grad3 ::
  (TensorScalar e, Floating e, Shape sh1, Shape sh2, Shape sh3) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Tensor E sh3 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E sh3 e ->
  (Tensor E sh1 e, Tensor E sh2 e, Tensor E sh3 e)
grad3 f x1 x2 x3 = snd (valAndGrad3 f x1 x2 x3)

-- | Reverse-mode value and gradients with respect to 4 tensor parameters (single shared backward graph).
valAndGrad4 ::
  forall sh1 sh2 sh3 sh4 e.
  (TensorScalar e, Floating e, Shape sh1, Shape sh2, Shape sh3, Shape sh4) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Tensor E sh3 e -> Tensor E sh4 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E sh3 e ->
  Tensor E sh4 e ->
  (Scalar E e, (Tensor E sh1 e, Tensor E sh2 e, Tensor E sh3 e, Tensor E sh4 e))
valAndGrad4 f x1 x2 x3 x4 =
  let fwdExpr = f (EAdParam 0) (EAdParam 1) (EAdParam 2) (EAdParam 3)
      (bound, payload) =
        buildAdSubGraph [SomeTensorE x1, SomeTensorE x2, SomeTensorE x3, SomeTensorE x4] fwdExpr Nothing
   in ( ESubGraph bound payload 0,
        ( ESubGraph bound payload 1,
          ESubGraph bound payload 2,
          ESubGraph bound payload 3,
          ESubGraph bound payload 4
        )
      )

grad4 ::
  (TensorScalar e, Floating e, Shape sh1, Shape sh2, Shape sh3, Shape sh4) =>
  (Tensor E sh1 e -> Tensor E sh2 e -> Tensor E sh3 e -> Tensor E sh4 e -> Scalar E e) ->
  Tensor E sh1 e ->
  Tensor E sh2 e ->
  Tensor E sh3 e ->
  Tensor E sh4 e ->
  (Tensor E sh1 e, Tensor E sh2 e, Tensor E sh3 e, Tensor E sh4 e)
grad4 f x1 x2 x3 x4 = snd (valAndGrad4 f x1 x2 x3 x4)
