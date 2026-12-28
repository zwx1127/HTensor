{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeData #-}

module TestNewFeatures
  ( testNewFeatures,
  )
where

import Control.Exception (evaluate)
import Control.Monad (forM_)
import qualified Data.IntMap.Strict as IM
import Data.List (isInfixOf, permutations)
import qualified Data.Set as Set
import Data.Tensor
import Data.Tensor.Compiler
import Data.Tensor.NN
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Vector.Storable as VS
import GHC.Generics (Generic)
import GHC.TypeLits (KnownNat)
import Test.Hspec
import Test.QuickCheck hiding (generate)

input0, input1 :: (TensorShape sh) => Tensor E sh e
input0 = fst (mkSymbolicInputs 0)
input1 = fst (mkSymbolicInputs 1)

shouldMatchS ::
  (TensorShape sh, VS.Storable e, Real e, Show e) =>
  Double ->
  Tensor S sh e ->
  Tensor S sh e ->
  Expectation
shouldMatchS tol got expected = do
  tensorDims got `shouldBe` tensorDims expected
  let gList = VS.toList (toStorableVector got)
      eList = VS.toList (toStorableVector expected)
  length gList `shouldBe` length eList
  let maxDiff = maximum (0 : zipWith (\a b -> abs (realToFrac a - realToFrac b)) gList eList)
  maxDiff `shouldSatisfy` (<= tol)

checkGradFDDyn ::
  forall sh.
  (TensorShape sh) =>
  Double ->
  (Tensor S sh Double -> IO Double) ->
  Tensor S sh Double ->
  Tensor S sh Double ->
  Expectation
checkGradFDDyn tol evalLoss x0 gotGrad = do
  let eps = 1e-6 :: Double
      dims = tensorDims x0
      v0 = toStorableVector x0
      vg = toStorableVector gotGrad
      n = VS.length v0
  tensorDims gotGrad `shouldBe` dims
  VS.length vg `shouldBe` n
  forM_ [0 .. n - 1] $ \idx -> do
    let vPlus = fromStorableVectorDyn sh dims (v0 VS.// [(idx, (v0 VS.! idx) + eps)])
        vMinus = fromStorableVectorDyn sh dims (v0 VS.// [(idx, (v0 VS.! idx) - eps)])
    lPlus <- evalLoss vPlus
    lMinus <- evalLoss vMinus
    let fd = (lPlus - lMinus) / (2 * eps)
        g = vg VS.! idx
    abs (g - fd) `shouldSatisfy` (<= tol)

checkGradFD ::
  forall sh.
  (Shape sh) =>
  Double ->
  (Tensor S sh Double -> IO Double) ->
  Tensor S sh Double ->
  Tensor S sh Double ->
  Expectation
checkGradFD tol evalLoss x0 gotGrad = do
  let eps = 1e-6 :: Double
      n = shapeSize sh
      v0 = toStorableVector x0
      vg = toStorableVector gotGrad
  forM_ [0 .. n - 1] $ \idx -> do
    let vPlus = fromStorableVector @sh (v0 VS.// [(idx, (v0 VS.! idx) + eps)])
        vMinus = fromStorableVector @sh (v0 VS.// [(idx, (v0 VS.! idx) - eps)])
    lPlus <- evalLoss vPlus
    lMinus <- evalLoss vMinus
    let fd = (lPlus - lMinus) / (2 * eps)
        g = vg VS.! idx
    abs (g - fd) `shouldSatisfy` (<= tol)

-- | Generate a random small N-D shape (rank 1..4, total size <= 48).
genSmallDims :: Gen [Int]
genSmallDims = do
  r <- chooseInt (1, 4)
  go r 48
  where
    go 0 _ = return []
    go k budget = do
      let hi = max 1 (min 5 budget)
      d <- chooseInt (1, hi)
      rest <- go (k - 1) (budget `div` d)
      return (d : rest)

-- | Generate a random valid view layout over @dims@ and its resulting output dims.
genViewOp :: [Int] -> Gen (IndexLayout, [Int])
genViewOp dims = do
  let r = length dims
      sdims = map sdConst dims
  choice <- chooseInt (0, 3)
  case choice of
    0 -> do
      -- Random permutation
      let perms = permutations [0 .. r - 1]
      perm <- elements perms
      return (permuteLayout sdims perm, [dims !! p | p <- perm])
    1 -> do
      -- Random axis slice
      ax <- chooseInt (0, r - 1)
      let d = dims !! ax
      start <- chooseInt (0, d - 1)
      len <- chooseInt (1, d - start)
      let outDims = take ax dims ++ [len] ++ drop (ax + 1) dims
      return (sliceAxisLayout sdims ax (sdConst start) (sdConst len), outDims)
    2 -> do
      -- Random axis broadcast (if product stays small)
      if product dims <= 16
        then do
          ax <- chooseInt (0, r)
          newD <- chooseInt (1, 3)
          let outDims = take ax dims ++ [newD] ++ drop ax dims
          return (expandAxisLayout sdims ax (sdConst newD), outDims)
        else return (idLayout sdims, dims)
    _ ->
      case dims of
        [m, n] -> do
          sub <- chooseInt (0, 2)
          case sub of
            0 -> return (transposeLayout (sdConst m) (sdConst n), [n, m])
            1 -> do
              i <- chooseInt (0, m - 1)
              return (rowLayout (sdConst i) (sdConst m) (sdConst n), [n])
            _ -> do
              j <- chooseInt (0, n - 1)
              return (colLayout (sdConst j) (sdConst m) (sdConst n), [m])
        _ -> return (idLayout sdims, dims)

propLayoutNormalize :: Property
propLayoutNormalize = forAll genSmallDims $ \dims ->
  forAll (genViewOp dims) $ \(lay, _) ->
    let normLay = normalizeLayout lay
        n = layoutSize lay
     in layoutSize normLay == n
          && all (\i -> evalLayout lay i == evalLayout normLay i) [0 .. n - 1]

propLayoutCompose :: Property
propLayoutCompose = forAll genSmallDims $ \dims0 ->
  forAll (genViewOp dims0) $ \(lay1, dims1) ->
    forAll (genViewOp dims1) $ \(lay2, _) ->
      case composeLayout lay1 lay2 of
        Nothing -> property True
        Just comp ->
          let n = layoutSize lay2
           in counterexample ("lay1=" ++ show lay1 ++ " lay2=" ++ show lay2 ++ " comp=" ++ show comp) $
                layoutSize comp == n
                  && all (\i -> evalLayout comp i == evalLayout lay1 (evalLayout lay2 i)) [0 .. n - 1]

propInjectiveMatchesExact :: Property
propInjectiveMatchesExact = forAll genSmallDims $ \dims ->
  forAll (genViewOp dims) $ \(lay, _) ->
    let dstSz = product dims
        n = layoutSize lay
        addrs = [evalLayout lay i | i <- [0 .. n - 1]]
        isExactInj =
          all (\a -> a >= 0 && a < dstSz) addrs
            && Set.size (Set.fromList addrs) == n
     in counterexample ("dims=" ++ show dims ++ " lay=" ++ show lay) $
          isInjectiveLayout (sdConst dstSz) lay == isExactInj

refConv2d ::
  forall sH sW h w cIn cOut batch kH kW outH outW.
  ( KnownNat sH,
    KnownNat sW,
    KnownNat h,
    KnownNat w,
    KnownNat cIn,
    KnownNat cOut,
    KnownNat batch,
    KnownNat kH,
    KnownNat kW,
    KnownNat outH,
    KnownNat outW
  ) =>
  Tensor S '[h, w, cIn, batch] Double ->
  Tensor S '[kH, kW, cIn, cOut] Double ->
  Tensor S '[outH, outW, cOut, batch] Double
refConv2d x k =
  let sHVal = natInt sH
      sWVal = natInt sW
      kHVal = natInt kH
      kWVal = natInt kW
      cInVal = natInt cIn
   in generate $ \(oh :. ow :. co :. b :. Z) ->
        sum
          [ (x ! ((oh * sHVal + kh) :. (ow * sWVal + kw) :. ci :. b :. Z))
              * (k ! (kh :. kw :. ci :. co :. Z))
          | kh <- [0 .. kHVal - 1],
            kw <- [0 .. kWVal - 1],
            ci <- [0 .. cInVal - 1]
          ]

-- | Representation-polymorphic 3-layer MLP parameter tree (works identically for E, S, Mut S, D, Mut D!).
type MLP3 r e =
  Matrix r 8 2 e
    :& Vector r 8 e
    :& Matrix r 6 8 e
    :& Vector r 6 e
    :& Matrix r 1 6 e
    :& Vector r 1 e

-- | Representation-polymorphic 2-layer MLP parameter tree.
type MLP2 r e =
  Matrix r 12 8 e
    :& Vector r 12 e
    :& Matrix r 4 12 e
    :& Vector r 4 e

-- | User-defined 5-state HKD record deriving SymbolicInputs, SymbolicOutputs, DiffTree, and polymorphic TensorTree via GHC.Generics!
data AffineBlock r e = AffineBlock
  { abWeight :: !(Matrix r 4 3 e),
    abBias :: !(Vector r 4 e)
  }
  deriving (Generic)

instance (TensorScalar e) => SymbolicInputs (AffineBlock E e)

instance (TensorScalar e) => SymbolicOutputs (AffineBlock E e)

instance (TensorScalar e) => Compilable (AffineBlock E e)

instance (TensorScalar e) => DiffTree (AffineBlock E e)

instance (TensorTreeRepr r) => TensorTree (AffineBlock r e)

testNewFeatures :: Spec
testNewFeatures = do
  describe "QuickCheck Properties (Layout Algebra & Injectivity)" $ do
    it "normalizeLayout preserves evalLayout across 200 random N-D views" $
      quickCheckWith stdArgs {maxSuccess = 200} propLayoutNormalize

    it "composeLayout satisfies evalLayout (compose l1 l2) i == evalLayout l1 (evalLayout l2 i) across 200 random chains" $
      quickCheckWith stdArgs {maxSuccess = 200} propLayoutCompose

    it "isInjectiveLayout matches exact collision/bounds check across 200 random N-D views" $
      quickCheckWith stdArgs {maxSuccess = 200} propInjectiveMatchesExact

  describe "Idiomatic Overhaul (Tensor E Num/Floating, Applicative Pointwise, #axis Labels, Mut r, iterateMut)" $ do
    it "supports natural Num/Fractional/Floating math on Tensor E and single-node N-ary Applicative Pointwise fusion" $ do
      let a0 :: Matrix S 3 4 Double
          a0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 4 + j + 1)) * 0.5)
          b0 :: Matrix S 3 4 Double
          b0 = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 3 + 2)) * 0.4)
          c0 :: Matrix S 3 4 Double
          c0 = generate (\(i :. j :. Z) -> fromIntegral (i + j + 1) * 0.15)
          -- Natural mathematical syntax directly on Tensor E (auto-broadcast literals + polymorphic sigmoid/gelu/silu!)
          natExpr :: Matrix E 3 4 Double -> Matrix E 3 4 Double -> Matrix E 3 4 Double -> Matrix E 3 4 Double
          natExpr x y z = sigmoid (2.5 * (x - y) * z + 1) + gelu x - silu y / (sqrt (abs z + 0.25))
          refNat :: Matrix S 3 4 Double
          refNat =
            generate $ \ix ->
              let x = a0 ! ix
                  y = b0 ! ix
                  z = c0 ! ix
               in sigmoid (2.5 * (x - y) * z + 1) + gelu x - silu y / sqrt (abs z + 0.25)
      pNat <- compile natExpr
      gotNat <- run pNat a0 b0 c0
      shouldMatchS 1e-12 gotNat refNat

      -- AD through natural Num/Fractional/Floating Tensor E expressions
      let natLoss x = sumAll (natExpr x (constTensor b0) (constTensor c0))
      pNatLoss <- compile natLoss
      pNatGrad <- compile (grad natLoss)
      gotNatGrad <- run pNatGrad a0
      checkGradFD 1e-6 (\x' -> (! Z) <$> run pNatLoss x') a0 gotNatGrad

      -- 5-argument Applicative Pointwise (`pw` + `runPointwise`) lowers to 1 OpMapReduce node even BEFORE optimization!
      let t1 :: Vector S 6 Double
          t1 = fromList [0.2, -0.4, 0.7, 1.1, -0.9, 0.5]
          t2 :: Vector S 6 Double
          t2 = fromList [1.3, 0.8, -0.5, 0.3, 0.6, -1.2]
          t3 :: Vector S 6 Double
          t3 = fromList [-0.1, 0.5, 0.9, -0.7, 0.2, 0.4]
          t4 :: Vector S 6 Double
          t4 = fromList [0.6, -0.3, 0.2, 0.8, -0.5, 1.0]
          t5 :: Vector S 6 Double
          t5 = fromList [0.4, 0.9, -0.6, 0.5, 1.2, -0.3]
          pw5Expr ::
            Vector E 6 Double ->
            Vector E 6 Double ->
            Vector E 6 Double ->
            Vector E 6 Double ->
            Vector E 6 Double ->
            Vector E 6 Double
          pw5Expr u1 u2 u3 u4 u5 =
            runPointwise $
              (\a b c d g -> (a * b + c) - d / (abs g + 1) + fillVal)
                <$> pw u1
                <*> pw u2
                <*> pw u3
                <*> pw u4
                <*> pw u5
            where
              fillVal = 0.25
          rawPw5 =
            lowerTensor $
              pw5Expr
                (fst (mkSymbolicInputs 0))
                (fst (mkSymbolicInputs 1))
                (fst (mkSymbolicInputs 2))
                (fst (mkSymbolicInputs 3))
                (fst (mkSymbolicInputs 4))
      -- Raw graph has 5 OpInput + 1 OpMapReduce = 6 nodes total (zero intermediate tensor nodes!)
      length [n | n <- gNodes rawPw5, case nodeOp n of OpMapReduce {} -> True; _ -> False] `shouldBe` 1
      pPw5 <- compile pw5Expr
      gotPw5 <- run pPw5 t1 t2 t3 t4 t5
      let refPw5 :: Vector S 6 Double
          refPw5 =
            generate $ \ix ->
              ((t1 ! ix) * (t2 ! ix) + (t3 ! ix)) - (t4 ! ix) / (abs (t5 ! ix) + 1) + 0.25
      shouldMatchS 1e-12 gotPw5 refPw5

    it "supports OverloadedLabels named-axis reductions & normalizations (#axis) and CPU withMut / create / iterateMut + 5-state HKD" $ do
      let m :: Matrix S 4 5 Double
          m = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.7)
          tgt :: Matrix S 4 5 Double
          tgt = generate (\(i :. j :. Z) -> if j == (i `mod` 5) then 1.0 else 0.0)

      -- Named reductions match numeric axis reductions identically
      gotSumCol <- compute (sumNamed @'["batch", "cls"] #cls (constTensor m))
      refSumCol <- compute (sumAxis @1 (constTensor m))
      shouldMatchS 1e-12 gotSumCol refSumCol

      gotMaxBatch <- compute (maxNamed @'["batch", "cls"] #batch (constTensor m))
      refMaxBatch <- compute (maxAxis @0 (constTensor m))
      shouldMatchS 1e-12 gotMaxBatch refMaxBatch

      gotMinCol <- compute (minNamed @'["batch", "cls"] #cls (constTensor m))
      refMinCol <- compute (minAxis @1 (constTensor m))
      shouldMatchS 1e-12 gotMinCol refMinCol

      gotMeanCol <- compute (meanNamed @'["batch", "cls"] #cls (constTensor m))
      refMeanCol <- compute (meanAxis @1 (constTensor m))
      shouldMatchS 1e-12 gotMeanCol refMeanCol

      gotVarCol <- compute (varNamed @'["batch", "cls"] #cls (constTensor m))
      refVarCol <- compute (varAxis @1 (constTensor m))
      shouldMatchS 1e-12 gotVarCol refVarCol

      gotSmNamed <- compute (softmaxNamed @'["batch", "cls"] #cls (constTensor m))
      refSmAxis <- compute (softmaxAxis @1 (constTensor m))
      shouldMatchS 1e-12 gotSmNamed refSmAxis

      -- Named layerNorm / rmsNorm / logSoftmax / crossEntropyWithLogits + AD
      let namedLoss zE =
            let a = layerNormNamed @'["batch", "cls"] #cls 1e-5 (gelu zE)
                b = rmsNormNamed @'["batch", "cls"] #cls 1e-5 (silu zE)
                ls = logSoftmaxNamed @'["batch", "cls"] #cls (a + b)
             in crossEntropyWithLogitsNamed @'["batch", "cls"] #cls (a + b) (constTensor tgt)
                  + 0.01 .*| sumAll ls
      pNamedL <- compile namedLoss
      pNamedG <- compile (grad namedLoss)
      gotNamedG <- run pNamedG m
      checkGradFD 1e-5 (\z' -> (! Z) <$> run pNamedL z') m gotNamedG

      -- Scoped `create`, `withMut` + 5-state HKD (`AffineBlock (Mut S)`), and `iterateMut` ping-pong loop on CPU
      let xIn :: Matrix S 5 3 Double
          xIn = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
          yIn :: Matrix S 5 4 Double
          yIn = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.25)
          blk0 :: AffineBlock S Double
          blk0 =
            AffineBlock
              (generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.3))
              (fromList [0.1, -0.2, 0.3, -0.1])
      sgdPlan <- compile $ \(xE :: Matrix E 5 3 Double) (yE :: Matrix E 5 4 Double) (blk :: AffineBlock E Double) ->
        let gBlk = grad (\b -> mseLoss (linear xE (abWeight b) (abBias b)) yE) blk
         in sgdStep 0.15 blk gBlk

      -- 1) `create` zero-copy builder
      blk1Tree <- create (\mutTree -> runInto sgdPlan xIn yIn (toTree blk0) mutTree)
      -- 2) `withMut` + `AffineBlock (Mut S)` HKD round-trip
      blk1ViaMutHKD <- withMut $ \rawMutTree -> do
        let mutBlk :: AffineBlock (Mut S) Double
            mutBlk = fromTree rawMutTree
        runInto sgdPlan xIn yIn (toTree blk0) (toTree mutBlk)
        fromTree <$> freezeTree (toTree mutBlk)
      shouldMatchS 1e-12 (abWeight (fromTree blk1Tree :: AffineBlock S Double)) (abWeight blk1ViaMutHKD)
      shouldMatchS 1e-12 (abBias (fromTree blk1Tree :: AffineBlock S Double)) (abBias blk1ViaMutHKD)

      -- 3) `iterateMut` ping-pong training loop (zero per-step allocations, bit-exact match with pure `run` loop!)
      finalTreeCpu <-
        iterateMut 25 (toTree blk0) $ \_ curTree dstMutTree ->
          runInto sgdPlan xIn yIn curTree dstMutTree
      let pureLoop 0 !cur = return cur
          pureLoop k !cur = run sgdPlan xIn yIn cur >>= pureLoop (k - 1)
      refTreeCpu <- pureLoop (25 :: Int) (toTree blk0)
      let finalBlkCpu = fromTree finalTreeCpu :: AffineBlock S Double
          refBlkCpu = fromTree refTreeCpu :: AffineBlock S Double
      shouldMatchS 1e-12 (abWeight finalBlkCpu) (abWeight refBlkCpu)
      shouldMatchS 1e-12 (abBias finalBlkCpu) (abBias refBlkCpu)
      lossCheck <- compile $ \(xE :: Matrix E 5 3 Double) (yE :: Matrix E 5 4 Double) (blk :: AffineBlock E Double) ->
        mseLoss (linear xE (abWeight blk) (abBias blk)) yE
      lStart <- run lossCheck xIn yIn (toTree blk0)
      lEnd <- run lossCheck xIn yIn finalTreeCpu
      (lEnd ! Z) `shouldSatisfy` (< (lStart ! Z) * 0.5)

  describe "OpScatter (padAxis/pad2D/concatAxis/diagMat), Trig & Ternary Ops, and Scatter-Adjoint AD" $ do
    it "flattens pad2D and chained concatAxis into 1 OpScatter and matches reference on CPU" $ do
      let m :: Matrix S 3 4 Double
          m = generate (\(i :. j :. Z) -> fromIntegral (i * 4 + j + 1))
      pPad <- compile $ \(x :: Matrix E 3 4 Double) -> pad2D @1 @2 @2 @1 (-1.0) x
      length [n | n <- gNodes (planGraph pPad), case nodeOp n of OpScatter {} -> True; _ -> False] `shouldBe` 1
      mpSlotSizes (planMemoryPlan pPad) `shouldBe` []
      gotPad <- run pPad m
      let refPad :: Matrix S 6 7 Double
          refPad =
            generate $ \(i :. j :. Z) ->
              if i >= 1 && i < 4 && j >= 2 && j < 6
                then m ! ((i - 1) :. (j - 2) :. Z)
                else -1.0
      shouldMatchS 1e-12 gotPad refPad

      let a :: Matrix S 3 2 Double
          a = generate (\(i :. j :. Z) -> fromIntegral (i + j + 1))
          b :: Matrix S 3 3 Double
          b = generate (\(i :. j :. Z) -> fromIntegral (10 + i * 3 + j))
          c :: Matrix S 3 2 Double
          c = generate (\(i :. j :. Z) -> fromIntegral (30 + i + j))
      pCat <- compile $ \(x :: Matrix E 3 2 Double) (y :: Matrix E 3 3 Double) (z :: Matrix E 3 2 Double) ->
        concatAxis @1 x (concatAxis @1 y z)
      length [n | n <- gNodes (planGraph pCat), case nodeOp n of OpScatter {} -> True; _ -> False] `shouldBe` 1
      gotCat <- run pCat a b c
      let refCat :: Matrix S 3 7 Double
          refCat =
            generate $ \(i :. j :. Z) ->
              if j < 2
                then a ! (i :. j :. Z)
                else
                  if j < 5
                    then b ! (i :. (j - 2) :. Z)
                    else c ! (i :. (j - 5) :. Z)
      shouldMatchS 1e-12 gotCat refCat

      -- fromDiagonal, wherePos, whereGt, asin/acos/atan
      let v :: Vector S 4 Double
          v = fromList [-0.5, 0.2, 0.6, -0.3]
      gotDM <- compute (fromDiagonal (constTensor v))
      let refDM :: Matrix S 4 4 Double
          refDM = generate (\(i :. j :. Z) -> if i == j then v ! (i :. Z) else 0)
      shouldMatchS 1e-12 gotDM refDM

      gotWhere <-
        compute $
          wherePos
            (constTensor v)
            (constTensor (fromList [10, 20, 30, 40] :: Vector S 4 Double))
            (constTensor (fromList [-1, -2, -3, -4] :: Vector S 4 Double))
      VS.toList (toStorableVector gotWhere) `shouldBe` [-1, 20, 30, -4]

      gotTrig <- compute (let t = constTensor v in asin t + acos t + atan t)
      let refTrig :: Vector S 4 Double
          refTrig = generate (\ix -> let t = v ! ix in asin t + acos t + atan t)
      shouldMatchS 1e-12 gotTrig refTrig

    it "differentiates through sliceAxis, slice2D, rowAt, colAt, diagonal, trace, pad2D, concatAxis, diagMat, and 2nd-order slice/pad AD" $ do
      let x0 :: Matrix S 5 6 Double
          x0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 6 + j + 1)) * 0.4)
          w0 :: Matrix S 3 4 Double
          w0 = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 4 + j + 2)) * 0.5)
          sq0 :: Matrix S 4 4 Double
          sq0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.35)
          lossViews xE =
            let s1 = slice2D @1 @3 @2 @4 xE
                s2 = transpose (slice2D @0 @4 @1 @3 xE)
                r2 = rowAt @2 xE
                c3 = colAt @3 xE
                p = pad2D @1 @1 @0 @1 0.5 s1
                cat = concatAxis @1 s1 s2
             in sumAll ((s1 * constTensor w0) + s2)
                  + sumAll (r2 * r2)
                  + sumAll (c3 * c3)
                  + 0.3 .*| sumAll (p * p)
                  + 0.2 .*| sumAll (cat * cat)
      pLossV <- compile lossViews
      pGradV <- compile (\xE -> grad lossViews xE)
      gotGV <- run pGradV x0
      checkGradFD 1e-6 (\x' -> (! Z) <$> run pLossV x') x0 gotGV

      -- trace & diagonal & fromDiagonal AD + asin/acos/atan AD
      let lossDiag mE =
            let t = trace (mE * mE)
                dm = fromDiagonal (diagonal mE)
             in t + 0.5 .*| sumAll (dm * mE) + sumAll (asin mE + acos mE + atan mE)
      pLossD <- compile lossDiag
      pGradD <- compile (\mE -> grad lossDiag mE)
      gotGD <- run pGradD sq0
      checkGradFD 1e-6 (\m' -> (! Z) <$> run pLossD m') sq0 gotGD

      -- 2nd-order AD through sliceAxis + padAxis (closed OpView <-> OpScatter duality)
      let v0 :: Vector S 6 Double
          v0 = fromList [-0.8, -0.3, 0.2, 0.5, 0.9, 1.1]
          fSlicePad :: Vector E 6 Double -> Scalar E Double
          fSlicePad u =
            let p = padAxis @0 @1 @1 0 (sliceAxis @0 @1 @4 u)
             in sumAll (p * p * p)
      pD2 <- compile $ \(u :: Vector E 6 Double) -> grad (\u' -> sumAll (grad fSlicePad u')) u
      gotD2 <- run pD2 v0
      -- Only indices 1..4 are sliced; f''(t) = 6*t on [1..4], 0 on 0 and 5
      let refD2 :: Vector S 6 Double
          refD2 = fromList [0.0, 6 * (-0.3), 6 * 0.2, 6 * 0.5, 6 * 0.9, 0.0]
      shouldMatchS 1e-10 gotD2 refD2

      -- RedMax / RedMin tie-splitting gradient check
      let tied :: Matrix S 3 2 Double
          tied = fromLists [[5.0, 1.0], [5.0, 2.0], [2.0, 1.0]]
      pMaxGrad <- compile $ \(m :: Matrix E 3 2 Double) -> grad (sumAll . maxAxis @0) m
      gotMaxG <- run pMaxGrad tied
      shouldMatchS 1e-12 gotMaxG (fromLists [[0.5, 0.0], [0.5, 1.0], [0.0, 0.0]])

      pMinGrad <- compile $ \(m :: Matrix E 3 2 Double) -> grad (sumAll . minAxis @0) m
      gotMinG <- run pMinGrad tied
      shouldMatchS 1e-12 gotMinG (fromLists [[0.0, 0.5], [0.0, 0.0], [1.0, 0.5]])

  describe "PyTree (DiffTree, :&, Generic HKD) + 3-Layer MLP Adam + N-D Contractions & Data.Tensor.NN" $ do
    it "trains a 3-layer MLP (6 params, 19 outputs) with symmetric input/output TensorTree and derives Generic DiffTree" $ do
      let xIn :: Matrix S 8 2 Double
          xIn = fromLists [[0, 0], [0, 1], [1, 0], [1, 1], [0.1, 0.2], [0.1, 0.9], [0.9, 0.1], [0.9, 0.8]]
          yIn :: Matrix S 8 1 Double
          yIn = fromLists [[0], [1], [1], [0], [0], [1], [1], [0]]
          p0 :: MLP3 S Double
          p0 =
            generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.5)
              :& repeatTensor 0
              :& generate (\(i :. j :. Z) -> cos (fromIntegral (i * 5 + j + 1)) * 0.5)
              :& repeatTensor 0
              :& generate (\(i :. j :. Z) -> sin (fromIntegral (i + j * 4 + 2)) * 0.5)
              :& repeatTensor 0

      -- Symmetric input & output trees: only 7 arguments instead of 22!
      adamPlan <- compile $
        \(xE :: Matrix E 8 2 Double)
         (yE :: Matrix E 8 1 Double)
         (bc1E :: Scalar E Double)
         (bc2E :: Scalar E Double)
         (params :: MLP3 E Double)
         (mTree :: MLP3 E Double)
         (vTree :: MLP3 E Double) ->
          let loss (w1 :& b1 :& w2 :& b2 :& w3 :& b3) =
                let h1 = tanh (linear xE w1 b1)
                    h2 = tanh (linear h1 w2 b2)
                    logits = linear h2 w3 b3
                 in binaryCrossEntropyWithLogits logits yE
              (lVal, grads) = valAndGrad loss params
              (params', m', v') = adamStep 0.05 0.9 0.999 1e-8 bc1E bc2E params grads mTree vTree
           in lVal :& params' :& m' :& v'

      let runStep t p m v =
            let invBc1 = repeatTensor (1 / (1 - (0.9 :: Double) ^ t)) :: Scalar S Double
                invBc2 = repeatTensor (1 / (1 - (0.999 :: Double) ^ t)) :: Scalar S Double
             in run adamPlan xIn yIn invBc1 invBc2 p m v
          zTree :: MLP3 S Double
          zTree = zeroTree
          loop t maxT !p !m !v = do
            (l :& p' :& m' :& v') <- runStep t p m v
            if t >= maxT then return l else loop (t + 1) maxT p' m' v'
      lFinal <- loop (1 :: Int) 200 p0 zTree zTree
      (lFinal ! Z) `shouldSatisfy` (< 0.05)

      -- Generic HKD record with 1-line derived SymbolicInputs / SymbolicOutputs / DiffTree / TensorTree
      let bx :: Matrix S 5 3 Double
          bx = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
          bw :: Matrix S 4 3 Double
          bw = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.3)
          bb :: Vector S 4 Double
          bb = fromList [0.1, -0.2, 0.3, -0.1]
          blk0 :: AffineBlock S Double
          blk0 = AffineBlock bw bb
          zBlk :: AffineBlock S Double
          zBlk = zeroRecord
      VS.all (== 0) (toStorableVector (abBias zBlk)) `shouldBe` True
      genPlan <- compile $ \(xE :: Matrix E 5 3 Double) (blk :: AffineBlock E Double) ->
        let loss b = mseLoss (linear xE (abWeight b) (abBias b)) 0
            (lv, gBlk) = valAndGrad loss blk
         in lv :& sgdStep 0.1 blk gBlk
      (gL :& blk1Tree) <- run genPlan bx (toTree blk0)
      let blk1 :: AffineBlock S Double
          blk1 = fromTree blk1Tree
      (gL ! Z) `shouldSatisfy` (> 0)
      abWeight blk1 `seq` abBias blk1 `seq` return ()

      -- Multi-input, multi-output unified `vjp` check (symmetric (:&) input!)
      let aIn :: Matrix S 3 4 Double
          aIn = generate (\(i :. j :. Z) -> sin (fromIntegral (i + j * 2 + 1)) * 0.4)
          bIn :: Matrix S 3 4 Double
          bIn = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 1)) * 0.3)
          d1In :: Matrix S 3 4 Double
          d1In = generate (\(i :. _ :. Z) -> fromIntegral (i + 1) * 0.2)
          d2In :: Matrix S 3 4 Double
          d2In = generate (\(_ :. j :. Z) -> fromIntegral (j + 1) * (-0.15))
          fMulti ((aE :: Matrix E 3 4 Double) :& bE) = (aE * bE) :& (sin aE + bE)
      pVjpTree <- compile $ \abE cotE -> vjp fMulti abE cotE
      pScalarMulti <- compile $ \aE bE d1E d2E ->
        let (y1 :& y2) = fMulti (aE :& bE)
         in sumAll (y1 * d1E) + sumAll (y2 * d2E)
      (_, gA :& gB) <- run pVjpTree (aIn :& bIn) (d1In :& d2In)
      checkGradFD 1e-6 (\a' -> (! Z) <$> run pScalarMulti a' bIn d1In d2In) aIn gA
      checkGradFD 1e-6 (\b' -> (! Z) <$> run pScalarMulti aIn b' d1In d2In) bIn gB

    it "verifies 4D scaledDotProductAttention, softmax/logSoftmax/layerNorm/rmsNorm/gelu/silu/crossEntropy, and conv2d (forward + AD)" $ do
      -- 1. Numerically stable softmax & logSoftmax on huge logits [1000, 1001, 999]
      let hugeLogits :: Matrix S 2 3 Double
          hugeLogits = fromLists [[1000.0, 1001.0, 999.0], [-500.0, -501.0, -499.0]]
      smGot <- compute (softmaxAxis @1 (constTensor hugeLogits))
      let smSum :: Vector S 2 Double
          smSum = generate (\(i :. Z) -> sum [smGot ! (i :. j :. Z) | j <- [0 .. 2]])
      shouldMatchS 1e-12 smSum (fromList [1.0, 1.0])

      -- Polymorphic activations work on plain Floating values, Exp, and Tensor E
      abs (silu (0.0 :: Double)) `shouldSatisfy` (<= 1e-12)
      abs (gelu (0.0 :: Double)) `shouldSatisfy` (<= 1e-12)

      -- 2. NN activations + layerNorm + rmsNorm + crossEntropy AD check
      let z0 :: Matrix S 4 5 Double
          z0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.7)
          tgt :: Matrix S 4 5 Double
          tgt = generate (\(i :. j :. Z) -> if j == (i `mod` 5) then 1.0 else 0.0)
          nnLoss zE =
            let a = layerNormAxis @1 1e-5 (gelu zE)
                b = rmsNormAxis @1 1e-5 (silu zE)
             in crossEntropyWithLogitsAxis @1 (a + b) (constTensor tgt)
      pNNLoss <- compile nnLoss
      pNNGrad <- compile (\zE -> grad nnLoss zE)
      gotNNG <- run pNNGrad z0
      checkGradFD 1e-5 (\z' -> (! Z) <$> run pNNLoss z') z0 gotNNG

      -- 3. 4D Scaled Dot-Product Multi-Head Attention forward + AD
      let q0 :: Tensor S '[4, 3, 2, 2] Double
          q0 = generate (\(s :. d :. h :. b :. Z) -> sin (fromIntegral (s + d * 2 + h * 5 + b * 7 + 1)) * 0.4)
          k0 :: Tensor S '[5, 3, 2, 2] Double
          k0 = generate (\(s :. d :. h :. b :. Z) -> cos (fromIntegral (s * 2 + d + h * 3 + b * 5 + 1)) * 0.4)
          v0 :: Tensor S '[5, 4, 2, 2] Double
          v0 = generate (\(s :. d :. h :. b :. Z) -> sin (fromIntegral (s * 3 + d * 2 + h + b * 4 + 2)) * 0.3)
          attnLoss qE kE vE =
            let out = scaledDotProductAttention qE kE vE
             in 0.5 .*| sumAll (out * out)
      pAttnLoss <- compile attnLoss
      pAttnGrad <- compile $ \qE kE vE -> valAndGrad (\(q', k', v') -> attnLoss q' k' v') (qE, kE, vE)
      (_, (gQ, gK, gV)) <- run pAttnGrad q0 k0 v0
      checkGradFD 1e-5 (\q' -> (! Z) <$> run pAttnLoss q' k0 v0) q0 gQ
      checkGradFD 1e-5 (\k' -> (! Z) <$> run pAttnLoss q0 k' v0) k0 gK
      checkGradFD 1e-5 (\v' -> (! Z) <$> run pAttnLoss q0 k0 v') v0 gV

      -- 4. conv2d & conv2dBias (stride 1 & stride 2) oracle + AD check
      let img :: Tensor S '[6, 6, 2, 2] Double
          img = generate (\(i :. j :. c :. b :. Z) -> sin (fromIntegral (i * 7 + j * 3 + c * 5 + b * 11 + 1)) * 0.5)
          ker :: Tensor S '[3, 3, 2, 3] Double
          ker = generate (\(i :. j :. ci :. co :. Z) -> cos (fromIntegral (i * 5 + j * 2 + ci * 3 + co * 7 + 1)) * 0.4)
          bias :: Vector S 3 Double
          bias = fromList [0.1, -0.2, 0.3]
      gotConv1 <- compute (conv2d @1 @1 (constTensor img) (constTensor ker))
      shouldMatchS 1e-11 gotConv1 (refConv2d @1 @1 img ker)

      gotConv2 <- compute (conv2d @2 @2 (constTensor img) (constTensor ker))
      shouldMatchS 1e-11 gotConv2 (refConv2d @2 @2 img ker)

      let convLoss xE kE bE =
            let y = conv2dBias @1 @1 xE kE bE
             in 0.5 .*| sumAll (y * y)
      pConvL <- compile convLoss
      pConvG <- compile $ \xE kE bE -> valAndGrad (\(x', k', b') -> convLoss x' k' b') (xE, kE, bE)
      (_, (gImg, gKer, gBias)) <- run pConvG img ker bias
      checkGradFD 1e-5 (\x' -> (! Z) <$> run pConvL x' ker bias) img gImg
      checkGradFD 1e-5 (\k' -> (! Z) <$> run pConvL img k' bias) ker gKer
      checkGradFD 1e-5 (\b' -> (! Z) <$> run pConvL img ker b') bias gBias

      -- 5. Asymmetric spatial conv2d (h=5 /= w=7, kH=2 /= kW=3, sH=1 /= sW=2 -> outH=4, outW=3)
      let asymImg :: Tensor S '[5, 7, 2, 2] Double
          asymImg = generate (\(i :. j :. c :. b :. Z) -> sin (fromIntegral (i * 11 + j * 3 + c * 7 + b * 5 + 1)) * 0.45)
          asymKer :: Tensor S '[2, 3, 2, 3] Double
          asymKer = generate (\(i :. j :. ci :. co :. Z) -> cos (fromIntegral (i * 7 + j * 4 + ci * 3 + co * 5 + 2)) * 0.35)
      gotAsym <- compute (conv2d @1 @2 (constTensor asymImg) (constTensor asymKer))
      shouldMatchS 1e-11 gotAsym (refConv2d @1 @2 asymImg asymKer)
      let asymLoss xE kE = 0.5 .*| sumAll (let y = conv2d @1 @2 xE kE in y * y)
      pAsymL <- compile asymLoss
      pAsymG <- compile $ \xE kE -> valAndGrad (\(x', k') -> asymLoss x' k') (xE, kE)
      (_, (gAsymX, gAsymK)) <- run pAsymG asymImg asymKer
      checkGradFD 1e-5 (\x' -> (! Z) <$> run pAsymL x' asymKer) asymImg gAsymX
      checkGradFD 1e-5 (\k' -> (! Z) <$> run pAsymL asymImg k') asymKer gAsymK

  describe "Regression Suite (Prefix-Slice Morphisms, Masked Branch AD, SubGraph Digest)" $ do
    it "safely handles prefix-sliced GEMM outputs and nested prefix-sliced OpScatter without buffer overflow" $ do
      -- P0 #1: Prefix column slice of GEMM output (size 8 < producer size 20)
      let ma :: Matrix S 4 3 Double
          ma = generate (\(i :. j :. Z) -> fromIntegral (i * 3 + j + 1) * 0.25)
          mb :: Matrix S 3 5 Double
          mb = generate (\(i :. j :. Z) -> fromIntegral (i * 5 + j + 2) * 0.2)
          fullRef :: Matrix S 4 5 Double
          fullRef =
            generate $ \(i :. j :. Z) ->
              sum [(ma ! (i :. k :. Z)) * (mb ! (k :. j :. Z)) | k <- [0 .. 2]]
          sliceRef :: Matrix S 4 2 Double
          sliceRef = generate $ \(i :. j :. Z) -> fullRef ! (i :. j :. Z)
      pSliceGemm <- compile $ \(aE :: Matrix E 4 3 Double) (bE :: Matrix E 3 5 Double) ->
        sliceAxis @1 @0 @2 (aE |*| bE)
      gotSlice <- run pSliceGemm ma mb
      shouldMatchS 1e-12 gotSlice sliceRef

      pMultiSlice <- compile $ \(aE :: Matrix E 4 3 Double) (bE :: Matrix E 3 5 Double) ->
        let prod = aE |*| bE
         in (sliceAxis @1 @0 @2 prod, prod)
      (gotS2, gotFull) <- run pMultiSlice ma mb
      shouldMatchS 1e-12 gotS2 sliceRef
      shouldMatchS 1e-12 gotFull fullRef

      -- P0 #2: Nested OpScatter separated by a prefix slice (pSz=5 < innerSz=10, outerSz=7)
      let vx :: Vector S 6 Double
          vx = fromList [10, 20, 30, 40, 50, 60]
      pNestedPad <- compile $ \(xE :: Vector E 6 Double) ->
        padAxis @0 @1 @1 (-1.0) (sliceAxis @0 @0 @5 (padAxis @0 @2 @2 (-1.0) xE))
      gotNestedPad <- run pNestedPad vx
      shouldMatchS 1e-12 gotNestedPad (fromList [-1, -1, -1, 10, 20, 30, -1])

    it "prevents NaN gradient leaks from masked dead branches, handles x**0 at 0, avoids I64 overflow, and supports shareTree/multi-output compute" $ do
      -- P1 #4: Guarded sqrt / log / reciprocal on out-of-domain inputs + multi-step dead branch
      let xs :: Vector S 5 Double
          xs = fromList [-2.0, -0.5, 0.0, 0.25, 4.0]
          fMasked :: Exp Double -> Exp Double
          fMasked t =
            selectPos t (sin (sqrt t) + log t + (1 / t)) (3 * t + t ** 0)
      pMaskGrad <- compile $ \(vE :: Vector E 5 Double) -> grad (sumAll . mapTensor fMasked) vE
      gotMG <- run pMaskGrad xs
      let mgList = VS.toList (toStorableVector gotMG)
      any isNaN mgList `shouldBe` False
      take 3 mgList `shouldBe` [3.0, 3.0, 3.0]
      pPow0 <- compile (mapTensor (diffExp (\t -> t ** 0)) :: Vector E 1 Double -> Vector E 1 Double)
      gotPow0 <- run pPow0 (fromList [0.0])
      VS.toList (toStorableVector gotPow0) `shouldBe` [0.0]

      -- Upstream NaN cotangent must still propagate NaN under IEEE-754
      pVjpMask <- compile $ \(vE :: Vector E 2 Double) (cotE :: Vector E 2 Double) ->
        snd (vjp (mapTensor (\t -> selectPos t (sqrt t) (2 * t))) vE cotE)
      gotNanProp <- run pVjpMask (fromList [-1.0, 4.0]) (fromList [0 / 0, 0 / 0])
      all isNaN (VS.toList (toStorableVector gotNanProp)) `shouldBe` True

      -- P2 #7: Shared-condition maxScalar AD + overflow-free I64 whereGt on [-5e18, 5e18]
      let pSharedMax = emitC (\(xE :: Vector E 4 Double) -> grad (sumAll . mapTensor (\t -> maxScalar (2 * t) (3 * t + 1))) xE)
      pSharedMax `shouldSatisfy` (" > " `isInfixOf`)
      let bigPos :: Vector S 2 Int
          bigPos = fromList [-5000000000000000000, 5000000000000000000]
          bigNeg :: Vector S 2 Int
          bigNeg = fromList [5000000000000000000, -5000000000000000000]
      gotWhereGtI64 <-
        compute $
          whereGt
            (constTensor bigPos)
            (constTensor bigNeg)
            (constTensor (fromList [100, 200] :: Vector S 2 Int))
            (constTensor (fromList [-100, -200] :: Vector S 2 Int))
      VS.toList (toStorableVector gotWhereGtI64) `shouldBe` [-100, 200]

      -- P2 #8: Two distinct AD subgraphs with same-shape different-value constTensors do not collide
      let w1 :: Vector S 4 Double
          w1 = fromList [1.0, 2.0, 3.0, 4.0]
          w2 :: Vector S 4 Double
          w2 = fromList [10.0, 20.0, 30.0, 40.0]
      (directVal, directGrad) <-
        compute $
          valAndGrad (\z -> sumAll (z * constTensor w1) + sumAll (z * constTensor w2)) (constTensor w1)
      abs ((directVal ! Z) - 330.0) `shouldSatisfy` (<= 1e-12)
      shouldMatchS 1e-12 directGrad (fromList [11.0, 22.0, 33.0, 44.0])

      -- 25-step unrolled coupled two-state recurrence using shareTree compiles in O(N) (instead of O(2^25)) and differentiates accurately
      let hInit :: Vector S 4 Double
          hInit = fromList [0.2, -0.3, 0.4, -0.1]
          cInit :: Vector S 4 Double
          cInit = fromList [-0.1, 0.25, -0.2, 0.3]
          rnnStep (h, c) =
            shareTree
              ( tanh ((0.7 .*| h) + (0.3 .*| c)),
                sin h - (0.5 .*| c)
              )
          rnnLoss :: Vector E 4 Double -> Vector E 4 Double -> Scalar E Double
          rnnLoss h0 c0 =
            let (hT, cT) = iterate rnnStep (h0, c0) !! 25
             in sumAll (hT * hT) + 0.5 .*| sumAll (cT * cT)
      pRnnL <- compile rnnLoss
      pRnnG <- compile $ \hE cE -> valAndGrad (\(h', c') -> rnnLoss h' c') (hE, cE)
      (_, (gH0, gC0)) <- run pRnnG hInit cInit
      checkGradFD 1e-6 (\h' -> (! Z) <$> run pRnnL h' cInit) hInit gH0
      checkGradFD 1e-6 (\c' -> (! Z) <$> run pRnnL hInit c') cInit gC0
      prettyOptReport rnnLoss `shouldSatisfy` ("Optimized SSA Graph" `isInfixOf`)

  describe "Compiler Optimizations (Trace-to-Dot, Broadcast-Reduce Fold, In-Place Scratch, CUDA Vectorized/Warp/TF32/Graph)" $ do
    it "rewrites trace(A * B) -> O(nk) dot product (0 GEMMs, 0 scratch) and folds sumAxis/maxAxis over expandAxis" $ do
      let a :: Matrix S 16 12 Double
          a = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
          b :: Matrix S 12 16 Double
          b = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 5 + 2)) * 0.3)
          refTr = sum [(a ! (i :. k :. Z)) * (b ! (k :. i :. Z)) | i <- [0 .. 15], k <- [0 .. 11]]
      pTr <- compile $ \(x :: Matrix E 16 12 Double) (y :: Matrix E 12 16 Double) -> trace (x |*| y)
      any (\n -> case nodeOp n of OpContract {} -> True; _ -> False) (gNodes (planGraph pTr)) `shouldBe` False
      mpSlotSizes (planMemoryPlan pTr) `shouldBe` []
      gotTr <- run pTr a b
      abs ((gotTr ! Z) - refTr) `shouldSatisfy` (<= 1e-11)

      -- Broadcast-reduce folding
      let v :: Vector S 8 Double
          v = fromList [1 .. 8]
      pSumBcast <- compile $ \(x :: Vector E 8 Double) -> sumAxis @0 (broadcastRow @5 x)
      any (\n -> case nodeOp n of OpMapReduce _ _ (Just _) -> True; _ -> False) (gNodes (planGraph pSumBcast)) `shouldBe` False
      gotSB <- run pSumBcast v
      shouldMatchS 1e-12 gotSB (fromList (map (* 5) [1 .. 8]))

      pMaxBcast <- compile $ \(x :: Vector E 8 Double) -> maxAxis @0 (broadcastRow @5 x)
      length (gNodes (planGraph pMaxBcast)) `shouldBe` 1
      gotMB <- run pMaxBcast v
      shouldMatchS 1e-12 gotMB v

    it "emits CUDA float4/double2 vectorization, warp-shuffle reductions, and TF32 cuBLAS mode" $ do
      let ewF32 :: Vector E 4096 Float
          ewF32 = (input0 :: Vector E 4096 Float) * 2 + 1
          srcF32 = emitCUDA ewF32
      srcF32 `shouldSatisfy` ("float4" `isInfixOf`)
      srcF32 `shouldSatisfy` ("make_float4" `isInfixOf`)

      let ewF64 :: Vector E 2048 Double
          ewF64 = (input0 :: Vector E 2048 Double) * 2 + 1
          srcF64 = emitCUDA ewF64
      srcF64 `shouldSatisfy` ("double2" `isInfixOf`)
      srcF64 `shouldSatisfy` ("make_double2" `isInfixOf`)

      let redAxis :: Vector E 64 Float
          redAxis = sumAxis @0 (input0 :: Matrix E 128 64 Float)
          srcRed = emitCUDA redAxis
      srcRed `shouldSatisfy` ("__shfl_down_sync" `isInfixOf`)

      let mmF32 :: Matrix E 32 32 Float
          mmF32 = (input0 :: Matrix E 32 32 Float) |*| (input1 :: Matrix E 32 32 Float)
          srcTF32 = emitCUDAWith tf32Config mmF32
          srcTF32Set = emitCUDAWith (setTF32 True balancedConfig) mmF32
      srcTF32 `shouldSatisfy` ("CUBLAS_TF32_TENSOR_OP_MATH" `isInfixOf`)
      srcTF32Set `shouldSatisfy` ("CUBLAS_TF32_TENSOR_OP_MATH" `isInfixOf`)

    it "matches CPU on CUDA for pad2D, concatAxis, conv2d, 4D attention, scatter-adjoint AD, 5-state HKD, and iterateMut CUDA Graph replay" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          -- 1. pad2D, concatAxis, conv2d, attention on CUDA (explicit runHost)
          let img :: Tensor S '[6, 6, 2, 2] Double
              img = generate (\(i :. j :. c :. b :. Z) -> sin (fromIntegral (i * 7 + j * 3 + c * 5 + b * 11 + 1)) * 0.5)
              ker :: Tensor S '[3, 3, 2, 3] Double
              ker = generate (\(i :. j :. ci :. co :. Z) -> cos (fromIntegral (i * 5 + j * 2 + ci * 3 + co * 7 + 1)) * 0.4)
              bias :: Vector S 3 Double
              bias = fromList [0.1, -0.2, 0.3]
              convLoss xE kE bE =
                let y = conv2dBias @1 @1 xE kE bE
                 in 0.5 .*| sumAll (y * y)
          cpuConvG <- compileOn @CPU $ \xE kE bE -> valAndGrad (\(x', k', b') -> convLoss x' k' b') (xE, kE, bE)
          gpuConvG <- compileOn @CUDA $ \xE kE bE -> valAndGrad (\(x', k', b') -> convLoss x' k' b') (xE, kE, bE)
          (cl, (cgX, cgK, cgB)) <- run cpuConvG img ker bias
          (gl, (ggX, ggK, ggB)) <- runHost gpuConvG img ker bias
          shouldMatchS 1e-10 gl cl
          shouldMatchS 1e-10 ggX cgX
          shouldMatchS 1e-10 ggK cgK
          shouldMatchS 1e-10 ggB cgB

          -- 2. 4D Attention (using softmaxNamed #seqK + unified |*|) on CUDA
          let q0 :: Tensor S '[4, 3, 2, 2] Double
              q0 = generate (\(s :. d :. h :. b :. Z) -> sin (fromIntegral (s + d * 2 + h * 5 + b * 7 + 1)) * 0.4)
              k0 :: Tensor S '[5, 3, 2, 2] Double
              k0 = generate (\(s :. d :. h :. b :. Z) -> cos (fromIntegral (s * 2 + d + h * 3 + b * 5 + 1)) * 0.4)
              v0 :: Tensor S '[5, 4, 2, 2] Double
              v0 = generate (\(s :. d :. h :. b :. Z) -> sin (fromIntegral (s * 3 + d * 2 + h + b * 4 + 2)) * 0.3)
          cpuAttn <- compileOn @CPU scaledDotProductAttention
          gpuAttn <- compileOn @CUDA scaledDotProductAttention
          refAttn <- run cpuAttn q0 k0 v0
          gotAttn <- runHost gpuAttn q0 k0 v0
          shouldMatchS 1e-11 gotAttn refAttn

          -- 3. Multi-step GPU-resident `iterateMut @D` ping-pong training loop with automatic CUDA Graph capture & replay!
          let xM :: Matrix S 16 8 Float
              xM = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
              paramsM :: MLP2 S Float
              paramsM =
                generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.3)
                  :& repeatTensor 0.05
                  :& generate (\(i :. j :. Z) -> sin (fromIntegral (i * 2 + j + 3)) * 0.25)
                  :& repeatTensor (-0.05)
              yM :: Matrix S 16 4 Float
              yM = generate (\(i :. j :. Z) -> fromIntegral ((i + j) `mod` 2))
              stepOnlyExpr (xE :: Matrix E 16 8 Float) (params :: MLP2 E Float) (yE :: Matrix E 16 4 Float) =
                let loss (w1 :& b1 :& w2 :& b2) =
                      let h = tanh (linear xE w1 b1)
                          out = linear h w2 b2
                       in mseLoss out yE
                    grads = grad loss params
                 in sgdStep 0.05 params grads
          cpuMlp <- compileOn @CPU stepOnlyExpr
          gpuMlp <- compileOn @CUDA stepOnlyExpr

          -- Run 12 ping-pong steps on CPU (@S) and 12 ping-pong steps on CUDA (@D, warming + capturing + replaying CUDA Graphs!)
          (refW1 :& refB1 :& refW2 :& refB2) <-
            iterateMut 12 paramsM $ \_ cur dst ->
              runInto cpuMlp xM cur yM dst

          dx <- toDevice xM
          dParams0 <- toDevice paramsM
          dy <- toDevice yM
          dParamsFinal <-
            iterateMut 12 dParams0 $ \_ cur dst ->
              runInto gpuMlp dx cur dy dst
          (gotW1 :& gotB1 :& gotW2 :& gotB2) <- fromDevice dParamsFinal
          shouldMatchS 1e-4 gotW1 refW1
          shouldMatchS 1e-4 gotB1 refB1
          shouldMatchS 1e-4 gotW2 refW2
          shouldMatchS 1e-4 gotB2 refB2
          freeImm dx
          freeTree dParams0
          freeTree dParamsFinal
          freeImm dy

          -- 4. 5-state Device HKD record (`AffineBlock D` & `AffineBlock (Mut D)` with `withMut`) + prefix-slice GEMM on CUDA
          let hRec :: AffineBlock S Float
              hRec =
                AffineBlock
                  (generate (\(i :. j :. Z) -> fromIntegral (i * 3 + j + 1) * 0.25))
                  (fromList [0.1, -0.2, 0.3, -0.4])
              hx :: Matrix S 5 3 Float
              hx = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
          dRec :: AffineBlock D Float <- toDeviceRecord hRec
          dxHkd <- toDevice hx
          gpuHkdPlan <- compileOn @CUDA $ \(xE :: Matrix E 5 3 Float) (blk :: AffineBlock E Float) ->
            let gBlk = grad (\b -> mseLoss (linear xE (abWeight b) (abBias b)) 0) blk
             in sgdStep 0.1 blk gBlk
          cpuHkdPlan <- compileOn @CPU $ \(xE :: Matrix E 5 3 Float) (blk :: AffineBlock E Float) ->
            let gBlk = grad (\b -> mseLoss (linear xE (abWeight b) (abBias b)) 0) blk
             in sgdStep 0.1 blk gBlk
          refHkdTree <- run cpuHkdPlan hx (toTree hRec)
          let refHkd :: AffineBlock S Float
              refHkd = fromTree refHkdTree
          gotHkd <- withMut $ \rawMutDevTree -> do
            let mutDevRec :: AffineBlock (Mut D) Float
                mutDevRec = fromTree rawMutDevTree
            runInto gpuHkdPlan dxHkd (toTree dRec) (toTree mutDevRec)
            dNext <- fromTree <$> unsafeFreezeTree (toTree mutDevRec)
            fromDeviceRecord (dNext :: AffineBlock D Float)
          shouldMatchS 1e-5 (abWeight gotHkd) (abWeight refHkd)
          shouldMatchS 1e-5 (abBias gotHkd) (abBias refHkd)
          freeImm dxHkd
          freeDeviceRecord dRec

          let maG :: Matrix S 4 3 Double
              maG = generate (\(i :. j :. Z) -> fromIntegral (i * 3 + j + 1) * 0.25)
              mbG :: Matrix S 3 5 Double
              mbG = generate (\(i :. j :. Z) -> fromIntegral (i * 5 + j + 2) * 0.2)
          cpuSG <- compileOn @CPU $ \(aE :: Matrix E 4 3 Double) (bE :: Matrix E 3 5 Double) ->
            sliceAxis @1 @0 @2 (aE |*| bE)
          gpuSG <- compileOn @CUDA $ \(aE :: Matrix E 4 3 Double) (bE :: Matrix E 3 5 Double) ->
            sliceAxis @1 @0 @2 (aE |*| bE)
          refSG <- run cpuSG maG mbG
          gotSG <- runHost gpuSG maG mbG
          shouldMatchS 1e-11 gotSG refSG

  describe "GHC 9.14 LTS Modernization (RequiredTypeArguments Shape Reifiers)" $ do
    it "reifies type-level naturals, shapes, and indices via visible RequiredTypeArguments without Proxy" $ do
      natInt 42 `shouldBe` 42
      natValsOf [2, 0, 1] `shouldBe` [2, 0, 1]
      shapeRank [2, 3, 4] `shouldBe` 3
      shapeSize [2, 3, 4] `shouldBe` 24
      dimsOf [2, 3, 4] `shouldBe` [2, 3, 4]
      shapeStr [2, 3, 4] `shouldBe` "[2×3×4]"
      forM_ [0 .. 23] $ \lin ->
        indexTo [2, 3, 4] (indexFrom [2, 3, 4] lin) `shouldBe` lin
      inShapeOf [2, 3, 4] (1 :. 2 :. 3 :. Z) `shouldBe` True
      inShapeOf [2, 3, 4] (2 :. 0 :. 0 :. Z) `shouldBe` False
      rowMajorIndexTo [2, 3, 4] (1 :. 2 :. 3 :. Z) `shouldBe` 23

  describe "Algebraic Dimension System (Compile-Once Dynamic Shapes on CPU & CUDA)" $ do
    it "satisfies SymDim polynomial positivity, coalescing, and symbolic composeLayout QuickCheck laws" $ do
      let dpSeq = DimParam (DimId 0) "seq" 1 Nothing
          dpBatch = DimParam (DimId 1) "batch" 1 Nothing
          dpZero = DimParam (DimId 2) "pad" 0 Nothing
          dSeq = sdParam dpSeq
          dBatch = sdParam dpBatch
          dZero = sdParam dpZero
      sdIsPos dSeq `shouldBe` True
      sdIsPos dZero `shouldBe` False
      sdIsNonNeg dZero `shouldBe` True
      sdIsPos (dSeq * dBatch) `shouldBe` True
      sdGt (dSeq + 3) dSeq `shouldBe` True
      divExactSymDim (64 * dSeq * dBatch) (64 * dSeq) `shouldBe` Just dBatch
      -- Symbolic contiguous mode coalescing: [64, seq, 8, batch] -> single 1D mode 512*seq*batch!
      normalizeLayout (idLayout [sdConst 64, dSeq, sdConst 8, dBatch])
        `shouldBe` IndexLayout 0 [Mode (512 * dSeq * dBatch) 1]

      let genSymDims = do
            c0 <- chooseInt (2, 4)
            c1 <- chooseInt (1, 3)
            order <- chooseInt (0, 2)
            return $ case order of
              0 -> [sdConst c0, dSeq, dBatch]
              1 -> [dSeq, sdConst c0, sdConst c1]
              _ -> [sdConst c0, dSeq + 2]
          genSymView sdims = do
            let r = length sdims
            op <- chooseInt (0, 2)
            case op of
              0 -> do
                perm <- elements (permutations [0 .. r - 1])
                return (permuteLayout sdims perm, [sdims !! p | p <- perm])
              1 -> do
                ax <- chooseInt (0, r)
                ext <- elements [sdConst 2, dBatch]
                return (expandAxisLayout sdims ax ext, take ax sdims ++ [ext] ++ drop ax sdims)
              _ ->
                case sdims of
                  [a, b] -> return (transposeLayout a b, [b, a])
                  _ -> return (idLayout sdims, sdims)
          propSymCompose =
            forAll genSymDims $ \sdims0 ->
              forAll (genSymView sdims0) $ \(l1, sdims1) ->
                forAll (genSymView sdims1) $ \(l2, sdims2) ->
                  forAll (chooseInt (1, 4)) $ \vSeq ->
                    forAll (chooseInt (1, 3)) $ \vBatch ->
                      let env = IM.fromList [(0, vSeq), (1, vBatch)]
                          n1 = evalSymDim env (product sdims1)
                          n2 = evalSymDim env (product sdims2)
                          normOk =
                            all (\i -> evalLayoutWith env (normalizeLayout l1) i == evalLayoutWith env l1 i) [0 .. n1 - 1]
                          compOk = case composeLayout l1 l2 of
                            Nothing -> True
                            Just comp ->
                              all (\i -> evalLayoutWith env comp i == evalLayoutWith env l1 (evalLayoutWith env l2 i)) [0 .. n2 - 1]
                       in normOk && compOk
      quickCheck (withNumTests 200 propSymCompose)

    it "validates dynamic runtime boundaries, liftStatic, generalizeShape, dim #label, dynamic dot/copy, and compile-once multi-shape execution on CPU" $ do
      shapeRank [Fix 8, Sym "seq", Sym "batch"] `shouldBe` 3
      shapeSpecsOf [Fix 8, Sym "seq"] `shouldBe` [SpecFix 8, SpecSym "seq" 1]

      -- Structured ShapeError validation at IO boundary via ...DynEither
      fmap tensorDims (fromListDynEither [Fix 4, Sym "seq"] [4] [1 .. 4 :: Double] :: Either ShapeError (Tensor S '[Fix 4, Sym "seq"] Double))
        `shouldBe` Left (RankMismatch 2 [4])
      fmap tensorDims (fromListDynEither [Fix 4, Sym "seq"] [3, 2] [1 .. 6 :: Double] :: Either ShapeError (Tensor S '[Fix 4, Sym "seq"] Double))
        `shouldBe` Left (StaticDimMismatch 0 4 3)
      fmap tensorDims (fromListDynEither [Fix 4, Sym "seq"] [4, 0] ([] :: [Double]) :: Either ShapeError (Tensor S '[Fix 4, Sym "seq"] Double))
        `shouldBe` Left (DimBelowMin "seq" 1 0)
      fmap tensorDims (fromListDynEither [Sym "n", Sym "n"] [3, 4] [1 .. 12 :: Double] :: Either ShapeError (Tensor S '[Sym "n", Sym "n"] Double))
        `shouldBe` Left (SymDimConflict "n" 3 4)
      fmap tensorDims (fromListDynEither [Fix 2, Sym "seq"] [2, 3] [1 .. 5 :: Double] :: Either ShapeError (Tensor S '[Fix 2, Sym "seq"] Double))
        `shouldBe` Left (ElementCountMismatch 6 5)
      fmap tensorDims (fromStorableVectorDynEither [Fix 2, Sym "seq"] [2, 3] (VS.fromList [1 .. 5 :: Double]))
        `shouldBe` Left (ElementCountMismatch 6 5)

      -- Sym0 allows 0 while rejecting negative extents
      fmap tensorDims (fromListDynEither [Fix 4, Sym0 "emptyOk"] [4, 0] ([] :: [Double]) :: Either ShapeError (Tensor S '[Fix 4, Sym0 "emptyOk"] Double))
        `shouldBe` Right [4, 0]
      fmap tensorDims (fromListDynEither [Fix 4, Sym0 "emptyOk"] [4, -1] ([] :: [Double]) :: Either ShapeError (Tensor S '[Fix 4, Sym0 "emptyOk"] Double))
        `shouldBe` Left (DimBelowMin "emptyOk" 0 (-1))

      -- Polymorphic Source/Fillable dynamic builders (S & U), RowMajor fromListWithDyn, copy, zeroTensorDyn / oneTensorDyn, newMutDyn
      let rowMajDyn :: Tensor S '[Fix 2, Sym "n"] Double
          rowMajDyn = fromListWithDyn [Fix 2, Sym "n"] RowMajor [2, 3] [1, 2, 3, 4, 5, 6]
          unboxedDyn :: Tensor UT.U '[Fix 2, Sym "n"] Double
          unboxedDyn = copy rowMajDyn
          backStorable :: Tensor S '[Fix 2, Sym "n"] Double
          backStorable = copy unboxedDyn
          onesDyn :: Tensor S '[Fix 2, Sym "n"] Double
          onesDyn = oneTensorDyn [Fix 2, Sym "n"] [2, 3]
          zerosDyn :: Tensor S '[Fix 2, Sym "n"] Double
          zerosDyn = zeroTensorDyn [Fix 2, Sym "n"] [2, 3]
      (rowMajDyn ! (1 :. 2 :. Z)) `shouldBe` 6.0
      shouldMatchS 1e-12 backStorable rowMajDyn
      VS.toList (toStorableVector onesDyn) `shouldBe` replicate 6 1.0
      VS.toList (toStorableVector zerosDyn) `shouldBe` replicate 6 0.0
      mutDyn <- newMutDyn [Fix 2, Sym "n"] [2, 3] :: IO (Tensor (Mut S) '[Fix 2, Sym "n"] Double)
      tensorDims mutDyn `shouldBe` [2, 3]

      -- Poly-kinded dynamic 1D Vector dot (|⋅|), matVec, vecMat, and outer
      pDynDot <- compile $ \(uE :: Vector E (Sym "n") Double) (vE :: Vector E (Sym "n") Double) ->
        (uE |⋅| vE, outer uE vE)
      let u5 = fromListDyn [Sym "n"] [5] [1, 2, 3, 4, 5 :: Double]
          v5 = fromListDyn [Sym "n"] [5] [10, 20, 30, 40, 50 :: Double]
      (gotDot, gotOuter) <- run pDynDot u5 v5
      (gotDot ! Z) `shouldBe` 550.0
      tensorDims gotOuter `shouldBe` [5, 5]
      (gotOuter ! (2 :. 4 :. Z)) `shouldBe` 150.0

      -- Zero-copy generalizeShape & zero-annotation liftStatic from static [Nat] to algebraic [Dim]
      let staticM :: Matrix S 5 8 Double
          staticM = generate (\(i :. j :. Z) -> fromIntegral (i * 8 + j + 1) * 0.1)
          dynM :: Tensor S '[Sym "batch", Fix 8] Double
          dynM = generalizeShape staticM
          liftedM = liftStatic staticM
      tensorDims dynM `shouldBe` [5, 8]
      tensorDims liftedM `shouldBe` [5, 8]
      (dynM ! (3 :. 6 :. Z)) `shouldBe` (staticM ! (3 :. 6 :. Z))

      -- Compile ONCE with small hints (seq=2, batch=1) to force arena growth on larger shapes
      let smallHintCfg = setDimHints [("seq", 2), ("batch", 1)] defaultConfig
          wProj :: Matrix S 6 8 Double
          wProj = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 1)) * 0.25)
          bProj :: Vector S 6 Double
          bProj = fromList [0.1, -0.15, 0.2, -0.05, 0.12, -0.08]
          dynPipeline ::
            Tensor E '[Fix 8, Sym "seq", Sym "batch"] Double ->
            Matrix E 6 8 Double ->
            Vector E 6 Double ->
            ( Tensor E '[Fix 6, Sym "seq", Sym "batch"] Double,
              Tensor E '[Fix 6, Sym "batch"] Double,
              Tensor E '[DimAdd (Fix 6) (Fix 8), Sym "seq", Sym "batch"] Double,
              Tensor E '[Fix 6, DimAdd (Sym "seq") (Fix 3), Sym "batch"] Double
            )
          dynPipeline xE wE bE =
            let xNorm = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xE
                xAtt = softmaxNamed @'["d", "seq", "batch"] #seq xNorm
                w3d = expandAxis @2 @(Sym "batch") (liftStatic wE)
                b3d = expandAxis @2 @(Sym "batch") (expandAxis @1 @(Sym "seq") (liftStatic bE))
                proj = (w3d |*| xAtt) + b3d
                pooled = meanAxis @1 proj
                catFeat = concatAxis @0 proj xNorm
                paddedSeq = padAxis @1 @1 @2 0.25 proj
             in (proj, pooled, catFeat, paddedSeq)
      cpuDynPlan <- compileWith smallHintCfg dynPipeline

      -- Run the EXACT SAME compiled Plan across 3 wildly different (seq, batch) shapes!
      let mkInput seqLen batchSz =
            generateDyn [Fix 8, Sym "seq", Sym "batch"] [8, seqLen, batchSz] $ \(d :. s :. b :. Z) ->
              sin (fromIntegral (d * 5 + s * 3 + b * 7 + 1)) * 0.4
          verifyShapeCase (seqLen, batchSz) = do
            let xDyn = mkInput seqLen batchSz
            (gotProj, gotPool, gotCat, gotPad) <- run cpuDynPlan xDyn wProj bProj
            tensorDims gotProj `shouldBe` [6, seqLen, batchSz]
            tensorDims gotPool `shouldBe` [6, batchSz]
            tensorDims gotCat `shouldBe` [14, seqLen, batchSz]
            tensorDims gotPad `shouldBe` [6, seqLen + 3, batchSz]
            -- Verify values against host reference formula
            forM_ [0 .. batchSz - 1] $ \b -> do
              -- Compute per-(s,b) rmsNorm along axis 0, then softmax along axis 1, then affine wProj*xAtt + bProj
              let xNormAt d s =
                    let ms = sum [(xDyn ! (d' :. s :. b :. Z)) ^ (2 :: Int) | d' <- [0 .. 7]] / 8.0
                     in (xDyn ! (d :. s :. b :. Z)) / sqrt (ms + 1e-5)
                  xAttAt d s =
                    let rowVals = [xNormAt d s' | s' <- [0 .. seqLen - 1]]
                        mx = maximum rowVals
                        exps = [exp (v - mx) | v <- rowVals]
                     in (exps !! s) / sum exps
                  projAt o s =
                    sum [(wProj ! (o :. d :. Z)) * xAttAt d s | d <- [0 .. 7]] + (bProj ! (o :. Z))
              forM_ [0 .. 5] $ \o -> do
                let refMean = sum [projAt o s | s <- [0 .. seqLen - 1]] / fromIntegral seqLen
                abs ((gotPool ! (o :. b :. Z)) - refMean) `shouldSatisfy` (<= 1e-11)
                forM_ [0 .. seqLen - 1] $ \s -> do
                  abs ((gotProj ! (o :. s :. b :. Z)) - projAt o s) `shouldSatisfy` (<= 1e-11)
                  abs ((gotCat ! (o :. s :. b :. Z)) - projAt o s) `shouldSatisfy` (<= 1e-11)
                  abs ((gotPad ! (o :. (s + 1) :. b :. Z)) - projAt o s) `shouldSatisfy` (<= 1e-11)
                abs ((gotPad ! (o :. 0 :. b :. Z)) - 0.25) `shouldSatisfy` (<= 1e-12)
                abs ((gotPad ! (o :. (seqLen + 1) :. b :. Z)) - 0.25) `shouldSatisfy` (<= 1e-12)
                abs ((gotPad ! (o :. (seqLen + 2) :. b :. Z)) - 0.25) `shouldSatisfy` (<= 1e-12)
              forM_ [0 .. 7] $ \d ->
                forM_ [0 .. seqLen - 1] $ \s ->
                  abs ((gotCat ! ((6 + d) :. s :. b :. Z)) - xNormAt d s) `shouldSatisfy` (<= 1e-11)

      mapM_ verifyShapeCase [(5, 1), (17, 4), (65, 3)]

      -- Algebraic reshape (Size / DimMul) on both host Tensor S and compiled symbolic Tensor E, plus explicit dim #k / dimArg
      let x3d = mkInput 7 2
          xMerged2d :: Tensor S '[DimMul (Fix 8) (Sym "seq"), Sym "batch"] Double
          xMerged2d = reshape x3d
          xBack :: Tensor S '[Fix 4, Fix 2, Sym "seq", Sym "batch"] Double
          xBack = reshape xMerged2d
          xFlat1d :: Tensor S '[Size '[Fix 8, Sym "seq", Sym "batch"]] Double
          xFlat1d = reshape x3d
      tensorDims xMerged2d `shouldBe` [56, 2]
      tensorDims xBack `shouldBe` [4, 2, 7, 2]
      tensorDims xFlat1d `shouldBe` [112]
      -- Underdetermined 1D -> 2-unknown symbolic reshape on standalone host Tensor S is safely rejected
      evaluate (reshape xFlat1d :: Tensor S '[Fix 4, Fix 2, Sym "seq", Sym "batch"] Double) `shouldThrow` anyErrorCall
      -- Inside a compiled Tensor E graph, 1D flatten -> 4D unflatten resolves both (seq, batch) from the graph input!
      pRoundtrip <- compile $ \(tE :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Double) ->
        let flatE :: Tensor E '[Size '[Fix 8, Sym "seq", Sym "batch"]] Double
            flatE = reshape tE
         in (reshape flatE :: Tensor E '[Fix 4, Fix 2, Sym "seq", Sym "batch"] Double)
      gotRoundtrip <- run pRoundtrip x3d
      shouldMatchS 1e-12 gotRoundtrip xBack

      pDimArg <- compile $ \(kArg :: DimArg "k") (vE :: Tensor E '[Fix 4] Double) ->
        let _ = kArg
         in expandAxis @1 @(Sym "k") vE
      let v4 = liftStatic (fromList [1.5, -2.0, 3.25, 0.5] :: Vector S 4 Double)
      outK5 <- run pDimArg (dim #k 5) v4
      outK11 <- run pDimArg (dimArg "k" 11) v4
      tensorDims outK5 `shouldBe` [4, 5]
      tensorDims outK11 `shouldBe` [4, 11]
      forM_ [0 .. 10] $ \j ->
        forM_ [0 .. 3] $ \i ->
          (outK11 ! (i :. j :. Z)) `shouldBe` (v4 ! (i :. Z))

      -- Runtime unification rejects conflicting "seq" across two inputs & enforces sliceAxis minimum extent
      pAddDyn <- compile $ \(a :: Tensor E '[Fix 4, Sym "seq"] Double) (b :: Tensor E '[Fix 4, Sym "seq"] Double) -> a + b
      let a4x5 = repeatTensorDyn [Fix 4, Sym "seq"] [4, 5] 1.0
          b4x7 = repeatTensorDyn [Fix 4, Sym "seq"] [4, 7] 2.0
      run pAddDyn a4x5 b4x7 `shouldThrow` anyErrorCall

      pSliceGrad <- compile $ \(v :: Tensor E '[Sym "seq"] Double) ->
        valAndGrad (sumAll . sliceAxis @0 @2 @3) v
      let vTooShort = repeatTensorDyn [Sym "seq"] [4] 1.0
          vLen7 = generateDyn [Sym "seq"] [7] (\(i :. Z) -> fromIntegral (i + 1))
      run pSliceGrad vTooShort `shouldThrow` anyErrorCall
      (sVal, sGrad) <- run pSliceGrad vLen7
      (sVal ! Z) `shouldBe` (3.0 + 4.0 + 5.0)
      VS.toList (toStorableVector sGrad) `shouldBe` [0, 0, 1, 1, 1, 0, 0]
      _ <- evaluate (tensorDims sGrad)
      return ()

    it "differentiates dynamic 4D scaledDotProductAttention with compile-once reverse-mode AD across varying (seqQ, seqK, batch)" $ do
      let dynAttnLoss ::
            Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double ->
            Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double ->
            Tensor E '[Sym "seqK", Fix 3, Fix 2, Sym "batch"] Double ->
            Scalar E Double
          dynAttnLoss q k v =
            let out = scaledDotProductAttention q k v
             in meanAll (out * out)
      pLoss <- compile dynAttnLoss
      pValGrad <- compile $ \qE kE vE ->
        valAndGrad (\(q', k', v') -> dynAttnLoss q' k' v') (qE, kE, vE)

      forM_ [(3, 4, 2), (5, 2, 1)] $ \(sq, sk, bsz) -> do
        let q =
              generateDyn [Sym "seqQ", Fix 4, Fix 2, Sym "batch"] [sq, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                sin (fromIntegral (s * 3 + d * 5 + h * 7 + b * 11 + 1)) * 0.35
            k =
              generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [sk, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                cos (fromIntegral (s * 5 + d * 2 + h * 3 + b * 7 + 2)) * 0.35
            v =
              generateDyn [Sym "seqK", Fix 3, Fix 2, Sym "batch"] [sk, 3, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                sin (fromIntegral (s * 2 + d * 7 + h * 5 + b * 3 + 3)) * 0.3
        (lVal, (gQ, gK, gV)) <- run pValGrad q k v
        lDirect <- run pLoss q k v
        abs ((lVal ! Z) - (lDirect ! Z)) `shouldSatisfy` (<= 1e-12)
        checkGradFDDyn 1e-6 (\q' -> (! Z) <$> run pLoss q' k v) q gQ
        checkGradFDDyn 1e-6 (\k' -> (! Z) <$> run pLoss q k' v) k gK
        checkGradFDDyn 1e-6 (\v' -> (! Z) <$> run pLoss q k v') v gV

    it "executes single-compiled dynamic Plans, dynamic AD, DimArg, arena growth, and multi-shape CUDA Graph replay on GPU" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          let smallHintCfg = setDimHints [("seq", 2), ("batch", 1), ("seqQ", 2), ("seqK", 2)] defaultConfig
              wProj :: Matrix S 6 8 Double
              wProj = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 1)) * 0.25)
              bProj :: Vector S 6 Double
              bProj = fromList [0.1, -0.15, 0.2, -0.05, 0.12, -0.08]
              dynExpr ::
                Tensor E '[Fix 8, Sym "seq", Sym "batch"] Double ->
                Matrix E 6 8 Double ->
                Vector E 6 Double ->
                ( Tensor E '[Fix 6, Sym "seq", Sym "batch"] Double,
                  Tensor E '[DimAdd (Fix 6) (Fix 8), Sym "seq", Sym "batch"] Double
                )
              dynExpr xE wE bE =
                let xNorm = layerNormNamed @'["d", "seq", "batch"] #d 1e-5 xE
                    xAtt = softmaxNamed @'["d", "seq", "batch"] #seq xNorm
                    w3d = expandAxis @2 @(Sym "batch") (liftStatic wE)
                    b3d = expandAxis @2 @(Sym "batch") (expandAxis @1 @(Sym "seq") (liftStatic bE))
                    proj = gelu ((w3d |*| xAtt) + b3d)
                 in (proj, concatAxis @0 proj xNorm)

          cpuDyn <- compileOnWith @CPU smallHintCfg dynExpr
          gpuDyn <- compileOnWith @CUDA smallHintCfg dynExpr

          dw <- toDevice wProj
          db <- toDevice bProj
          forM_ [(5, 1), (19, 4), (64, 3)] $ \(seqLen, batchSz) -> do
            let xHost =
                  generateDyn [Fix 8, Sym "seq", Sym "batch"] [8, seqLen, batchSz] $ \(d :. s :. b :. Z) ->
                    sin (fromIntegral (d * 7 + s * 3 + b * 11 + 1)) * 0.45
            (refP, refC) <- run cpuDyn xHost wProj bProj
            -- Cross-bus runHost (grows internal H2D/scratch/D2H arenas automatically)
            (gotHostP, gotHostC) <- runHost gpuDyn xHost wProj bProj
            shouldMatchS 1e-10 gotHostP refP
            shouldMatchS 1e-10 gotHostC refC
            -- Native zero-copy Tensor D execution
            dx <- toDevice xHost
            (dOutP, dOutC) <- run gpuDyn dx dw db
            gotDevP <- fromDevice dOutP
            gotDevC <- fromDevice dOutC
            shouldMatchS 1e-10 gotDevP refP
            shouldMatchS 1e-10 gotDevC refC
            freeImm dx
            freeImm dOutP
            freeImm dOutC
          freeImm dw
          freeImm db

          -- Dynamic 4D Attention + Reverse-Mode AD on CUDA across multiple (seqQ, seqK, batch) shapes
          let attnAdExpr
                (qE :: Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double)
                (kE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double)
                (vE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double) =
                  valAndGrad
                    (\(q', k', v') -> meanAll (scaledDotProductAttention q' k' v' ^ (2 :: Int)))
                    (qE, kE, vE)
          cpuAttnAd <- compileOnWith @CPU smallHintCfg attnAdExpr
          gpuAttnAd <- compileOnWith @CUDA smallHintCfg attnAdExpr
          forM_ [(4, 6, 2), (9, 5, 3)] $ \(sq, sk, bsz) -> do
            let q =
                  generateDyn [Sym "seqQ", Fix 4, Fix 2, Sym "batch"] [sq, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                    sin (fromIntegral (s * 3 + d * 5 + h * 7 + b * 11 + 1)) * 0.35
                k =
                  generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [sk, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                    cos (fromIntegral (s * 5 + d * 2 + h * 3 + b * 7 + 2)) * 0.35
                v =
                  generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [sk, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                    sin (fromIntegral (s * 2 + d * 7 + h * 5 + b * 3 + 3)) * 0.3
            (cl, (cGQ, cGK, cGV)) <- run cpuAttnAd q k v
            (gl, (gGQ, gGK, gGV)) <- runHost gpuAttnAd q k v
            shouldMatchS 1e-10 gl cl
            shouldMatchS 1e-10 gGQ cGQ
            shouldMatchS 1e-10 gGK cGK
            shouldMatchS 1e-10 gGV cGV

          -- DimArg execution on CUDA (via OverloadedLabels dim #k)
          gpuDimArg <- compileOn @CUDA $ \(kArg :: DimArg "k") (vE :: Tensor E '[Fix 4] Float) ->
            let _ = kArg
             in mapTensor (* 2) (expandAxis @1 @(Sym "k") vE)
          let v4f = liftStatic (fromList [1, 2, 3, 4] :: Vector S 4 Float)
          dv4f <- toDevice v4f
          dOutK6 <- run gpuDimArg (dim #k 6) dv4f
          dOutK9 <- run gpuDimArg (dim #k 9) dv4f
          hOutK6 <- fromDevice dOutK6
          hOutK9 <- fromDevice dOutK9
          tensorDims hOutK6 `shouldBe` [4, 6]
          tensorDims hOutK9 `shouldBe` [4, 9]
          (hOutK9 ! (2 :. 8 :. Z)) `shouldBe` 6.0
          freeImm dv4f
          freeImm dOutK6
          freeImm dOutK9

          -- Multi-bucket shape-keyed CUDA Graph capture & replay via iterateMut across [8,16,2] -> [8,32,3] -> [8,16,2]!
          let dynStepExpr
                (stE :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Float)
                (wE :: Matrix E 8 8 Float) =
                  let nrm = rmsNormAxis @0 1e-4 stE
                      w3d = expandAxis @2 @(Sym "batch") (liftStatic wE)
                   in tanh ((0.85 .*| stE) + (0.15 .*| (w3d |*| nrm)))
              wStep :: Matrix S 8 8 Float
              wStep = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.2)
              mkInitState sq bsz =
                generateDyn [Fix 8, Sym "seq", Sym "batch"] [8, sq, bsz] $ \(d :. s :. b :. Z) ->
                  cos (fromIntegral (d * 5 + s * 2 + b * 3 + 1)) * 0.3
              stBucketA = mkInitState 16 2
              stBucketB = mkInitState 32 3
          cpuIter <- compileOn @CPU dynStepExpr
          gpuIter <- compileOn @CUDA dynStepExpr

          refA <- iterateMut 6 stBucketA $ \_ cur dst -> runInto cpuIter cur wStep dst
          refB <- iterateMut 6 stBucketB $ \_ cur dst -> runInto cpuIter cur wStep dst

          dwStep <- toDevice wStep
          dStA0 <- toDevice stBucketA
          dStB0 <- toDevice stBucketB
          -- Bucket A (warms + captures + replays CUDA Graph for dims=[16,2])
          dResA1 <- iterateMut 6 dStA0 $ \_ cur dst -> runInto gpuIter cur dwStep dst
          -- Bucket B (grows scratch if needed, warms + captures + replays distinct CUDA Graph for dims=[32,3])
          dResB <- iterateMut 6 dStB0 $ \_ cur dst -> runInto gpuIter cur dwStep dst
          -- Bucket A again (verifies shape-keyed cache never replays [32,3] graph on [16,2] buffers!)
          dResA2 <- iterateMut 6 dStA0 $ \_ cur dst -> runInto gpuIter cur dwStep dst

          gotA1 <- fromDevice dResA1
          gotB <- fromDevice dResB
          gotA2 <- fromDevice dResA2
          shouldMatchS 1e-5 gotA1 refA
          shouldMatchS 1e-5 gotB refB
          shouldMatchS 1e-5 gotA2 refA

          freeImm dwStep
          freeImm dStA0
          freeImm dStB0
          freeImm dResA1
          freeImm dResB
          freeImm dResA2
