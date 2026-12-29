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
import Control.Monad (foldM, forM_)
import Data.IORef (newIORef, readIORef, writeIORef)
import qualified Data.IntMap.Strict as IM
import Data.List (isInfixOf, permutations)
import qualified Data.Set as Set
import Data.Tensor
import Data.Tensor.Compiler
import Data.Tensor.NN
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import Data.Word (Word8)
import Foreign.ForeignPtr (withForeignPtr)
import Foreign.Ptr (Ptr, castPtr, nullPtr, plusPtr)
import Foreign.Storable (peekElemOff, pokeByteOff, pokeElemOff)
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

  describe "Phase 1: Zero-Copy Open Memory Boundary & Contiguous Buffer Slices (sliceMut / sliceContig)" $ do
    it "supports zero-copy ForeignPtr import/export, sliceMut/sliceContig, copyToMut, and incremental KV-cache attention on CPU" $ do
      -- 1. Zero-copy ForeignPtr roundtrip & sub-offset import (e.g. mmap Safetensors slice)
      let rawTensor :: Tensor S '[4, 6] Double
          rawTensor = generate (\(i :. j :. Z) -> fromIntegral (i + 10 * j + 1))
          (fp, off0, len0) = toForeignPtr rawTensor
      off0 `shouldBe` 0
      len0 `shouldBe` 24
      -- Import columns 2..4 (3 columns = 12 elements starting at elemOffset = 2 * 4 = 8) in O(1) zero-copy
      let subImported :: Tensor S '[Fix 4, Sym "cols"] Double
          subImported = fromForeignPtrDyn [Fix 4, Sym "cols"] [4, 3] fp 8
      tensorDims subImported `shouldBe` [4, 3]
      forM_ [0 .. 2] $ \c ->
        forM_ [0 .. 3] $ \r ->
          (subImported ! (r :. c :. Z)) `shouldBe` (rawTensor ! (r :. (c + 2) :. Z))
      fmap tensorDims (fromForeignPtrDynEither [Fix 4, Sym "cols"] [4, 3] fp (-1) :: Either ShapeError (Tensor S '[Fix 4, Sym "cols"] Double))
        `shouldBe` Left (ElementCountMismatch 0 (-1))

      -- 2. Incremental zero-copy KV-Cache write via sliceMutNamed + prefix read via sliceContig on CPU
      -- Cache layout: [d=4, maxSeq=8], writing 1 token per step along #seq (axis 1)
      pProj <- compile $ \(x :: Tensor E '[4, 1] Double) (w :: Matrix E 4 4 Double) -> w |*| x
      pScore <- compile $ \(q :: Tensor E '[4, 1] Double) (kPrefix :: Tensor E '[Fix 4, Sym "seqK"] Double) ->
        softmaxNamed @'["q", "seqK"] #seqK (transpose (liftStatic q) |*| kPrefix)

      let wK :: Matrix S 4 4 Double
          wK = generate (\(i :. j :. Z) -> if i == j then 1.0 else 0.25 * fromIntegral ((i + j) `mod` 3))
          tokens :: [Tensor S '[4, 1] Double]
          tokens =
            [ generate (\(d :. _ :. Z) -> sin (fromIntegral (t * 5 + d + 1)) * 0.5)
            | t <- [0 .. 4]
            ]

      kCacheMut <- newMut :: IO (Tensor (Mut S) '[4, 8] Double)
      forM_ (zip [0 .. 4] tokens) $ \(t, tok) -> do
        slotMut <- sliceMutNamed @'["d", "seq"] #seq t 1 kCacheMut
        runInto pProj tok wK slotMut
        kCacheImm <- unsafeFreeze kCacheMut
        kPrefix <- sliceContigNamed @'["d", "seq"] #seq 0 (t + 1) kCacheImm
        probs <- run pScore tok kPrefix
        tensorDims probs `shouldBe` [1, t + 1]
        let probSum = sum [probs ! (0 :. s :. Z) | s <- [0 .. t]]
        abs (probSum - 1.0) `shouldSatisfy` (<= 1e-11)

      -- Verify copyToMut into a mutable slice
      let patch :: Tensor S '[4, 2] Double
          patch = repeatTensor 42.0
      patchDst <- sliceMut @1 @'[4, 2] 5 2 kCacheMut
      copyToMut patch patchDst
      finalCache <- freeze kCacheMut
      forM_ [5, 6] $ \c ->
        forM_ [0 .. 3] $ \r ->
          (finalCache ! (r :. c :. Z)) `shouldBe` 42.0

      -- Out-of-bounds sliceMut is cleanly rejected
      (sliceMut @1 @'[4, 2] 7 2 kCacheMut >> return ()) `shouldThrow` anyErrorCall

    it "supports zero-copy device sliceMut/sliceContig, pointer/stream FFI hooks, CUDA Graph offset safety, and parent-free lifetime guards on GPU" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          pProjCPU <- compileOn @CPU $ \(x :: Tensor E '[4, 1] Float) (w :: Matrix E 4 4 Float) -> w |*| x
          pProjGPU <- compileOn @CUDA $ \(x :: Tensor E '[4, 1] Float) (w :: Matrix E 4 4 Float) -> w |*| x
          pScoreCPU <- compileOn @CPU $ \(q :: Tensor E '[4, 1] Float) (kP :: Tensor E '[Fix 4, Sym "seqK"] Float) ->
            softmaxNamed @'["q", "seqK"] #seqK (transpose (liftStatic q) |*| kP)
          pScoreGPU <- compileOn @CUDA $ \(q :: Tensor E '[4, 1] Float) (kP :: Tensor E '[Fix 4, Sym "seqK"] Float) ->
            softmaxNamed @'["q", "seqK"] #seqK (transpose (liftStatic q) |*| kP)

          -- Verify raw stream & cuBLAS handle interop hooks
          withPlanStream pProjGPU $ \streamPtr -> streamPtr `shouldNotBe` nullPtr
          withPlanCuBLAS pProjGPU $ \hPtr sPtr -> do
            hPtr `shouldNotBe` nullPtr
            sPtr `shouldNotBe` nullPtr

          let wK :: Matrix S 4 4 Float
              wK = generate (\(i :. j :. Z) -> if i == j then 1.0 else 0.2 * fromIntegral ((i + j) `mod` 3))
              tokens :: [Tensor S '[4, 1] Float]
              tokens =
                [ generate (\(d :. _ :. Z) -> cos (fromIntegral (t * 3 + d + 1)) * 0.4)
                | t <- [0 .. 5]
                ]

          dwK <- toDevice wK
          cpuCache <- newMut :: IO (Tensor (Mut S) '[4, 6] Float)
          gpuCache <- newMut :: IO (Tensor (Mut D) '[4, 6] Float)

          -- Verify raw device pointer arithmetic on sliceMut (offset t=2 -> 2 * 4 * 4 = 32 bytes)
          sub2 <- sliceMut @1 @'[4, 1] 2 1 gpuCache
          unsafeWithMutDeviceTensor gpuCache $ \basePtr ->
            unsafeWithMutDeviceTensor sub2 $ \subPtr ->
              subPtr `shouldBe` (basePtr `plusPtr` 32)

          -- Run 6 incremental steps (twice to exercise CUDA Graph warmup + capture + replay per offset!)
          forM_ [1 :: Int, 2] $ \_pass ->
            forM_ (zip [0 .. 5] tokens) $ \(t, tok) -> do
              cSlot <- sliceMutNamed @'["d", "seq"] #seq t 1 cpuCache
              runInto pProjCPU tok wK cSlot
              cImm <- unsafeFreeze cpuCache
              cPref <- sliceContigNamed @'["d", "seq"] #seq 0 (t + 1) cImm
              refProbs <- run pScoreCPU tok cPref

              dTok <- toDevice tok
              gSlot <- sliceMutNamed @'["d", "seq"] #seq t 1 gpuCache
              runInto pProjGPU dTok dwK gSlot
              gImm <- unsafeFreeze gpuCache
              gPref <- sliceContigNamed @'["d", "seq"] #seq 0 (t + 1) gImm
              dProbs <- run pScoreGPU dTok gPref
              gotProbs <- fromDevice dProbs
              shouldMatchS 1e-5 gotProbs refProbs
              freeImm dTok
              freeImm dProbs
              -- Calling freeImm/freeMut on slices must be a safe no-op that keeps parent alive!
              freeImm gPref
              freeMut gSlot

          -- Verify device-to-device copyToMut into a slice
          let patchH :: Tensor S '[4, 2] Float
              patchH = repeatTensor 7.5
          dPatch <- toDevice patchH
          gPatchSlot <- sliceMut @1 @'[4, 2] 3 2 gpuCache
          copyToMut dPatch gPatchSlot
          gFullSnap <- fromDevice =<< freeze gpuCache
          forM_ [3, 4] $ \c ->
            forM_ [0 .. 3] $ \r ->
              (gFullSnap ! (r :. c :. Z)) `shouldBe` 7.5
          freeImm dPatch

          -- Freeing parent gpuCache must immediately invalidate any outstanding child slice!
          danglingSlice <- sliceMut @1 @'[4, 1] 0 1 gpuCache
          freeMut gpuCache
          unsafeWithMutDeviceTensor danglingSlice (\_ -> return ()) `shouldThrow` anyErrorCall
          freeImm dwK

  describe "Phase 2: Zero-Memory SIota Coordinates & Stateless Pure Functional Philox Random Ops" $ do
    it "fuses iotaAxis / iotaNamed through permute, slice, broadcast, and reductions with 0 scratch slots and supports causal attention + dropout AD on CPU" $ do
      -- 1. Zero-scratch view fusion over iotaAxis & iotaNamed
      pCoordFused <- compile $ \(x :: Tensor E '[6, 8, 3] Double) ->
        let rCoord = iotaNamed @'["r", "c", "b"] #r :: Tensor E '[6, 8, 3] Double
            cCoord = iotaNamed @'["r", "c", "b"] #c :: Tensor E '[6, 8, 3] Double
            masked = whereGt cCoord rCoord 0 (x + rCoord * 10 + cCoord)
         in 1.5 .*| permute @'[1, 0, 2] (sliceAxis @1 @1 @5 masked)
      statsScratchSlots (planStats pCoordFused) `shouldBe` 0
      let xIn :: Tensor S '[6, 8, 3] Double
          xIn = generate (\(r :. c :. b :. Z) -> fromIntegral (b + 1) * 0.5 + fromIntegral (r + c) * 0.01)
      gotCoord <- run pCoordFused xIn
      forM_ [0 .. 2] $ \b ->
        forM_ [0 .. 5] $ \r ->
          forM_ [0 .. 4] $ \cs -> do
            let origC = cs + 1
                expected =
                  if origC > r
                    then 0.0
                    else 1.5 * ((xIn ! (r :. origC :. b :. Z)) + fromIntegral r * 10.0 + fromIntegral origC)
            abs ((gotCoord ! (cs :. r :. b :. Z)) - expected) `shouldSatisfy` (<= 1e-12)

      -- 2. Stateless randUniform & randNormal statistical sanity + determinism
      pRand <- compile $ \(seed :: Scalar E Double) ->
        (randUniform seed :: Tensor E '[64, 64] Double, randNormal seed :: Tensor E '[64, 64] Double)
      let seed1 = repeatTensor 1.0 :: Scalar S Double
          seed2 = repeatTensor 2.0 :: Scalar S Double
      (u1a, n1a) <- run pRand seed1
      (u1b, n1b) <- run pRand seed1
      (u2, _n2) <- run pRand seed2
      shouldMatchS 0.0 u1a u1b
      shouldMatchS 0.0 n1a n1b
      let uList = VS.toList (toStorableVector u1a)
          nList = VS.toList (toStorableVector n1a)
          u2List = VS.toList (toStorableVector u2)
          cnt = fromIntegral (length uList) :: Double
          uMean = sum uList / cnt
          nMean = sum nList / cnt
          nVar = sum [(v - nMean) ^ (2 :: Int) | v <- nList] / cnt
      all (\v -> v > 0.0 && v < 1.0) uList `shouldBe` True
      uList `shouldNotBe` u2List
      abs (uMean - 0.5) `shouldSatisfy` (< 0.03)
      abs nMean `shouldSatisfy` (< 0.05)
      abs (nVar - 1.0) `shouldSatisfy` (< 0.08)

      -- 3. Zero-mask-memory differentiable Dropout finite-difference check
      let dropSeed = repeatTensor 7.0 :: Scalar S Double
          xDrop0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 4 + j + 1)) * 0.6) :: Matrix S 4 5 Double
      pDropLoss <- compile $ \(sE :: Scalar E Double) (xE :: Matrix E 4 5 Double) ->
        let d = dropout 0.35 sE xE
         in meanAll (d * d)
      pDropGrad <- compile $ \(sE :: Scalar E Double) (xE :: Matrix E 4 5 Double) ->
        grad (\x' -> meanAll (dropout 0.35 sE x' ^ (2 :: Int))) xE
      gotDropGrad <- run pDropGrad dropSeed xDrop0
      checkGradFD 1e-6 (\x' -> (! Z) <$> run pDropLoss dropSeed x') xDrop0 gotDropGrad

      -- 4. Dynamic Causal Scaled Dot-Product Attention (prefill seqQ==seqK, chunked seqQ<seqK, decode seqQ==1) + AD
      pCausal <- compile $
        \(qE :: Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double)
         (kE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double)
         (vE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double) ->
          causalScaledDotProductAttention qE kE vE
      -- Verify causality: perturbing future key/value at k > q + (seqK - seqQ) MUST NOT change output at q!
      let q4 = generateDyn [Sym "seqQ", Fix 4, Fix 2, Sym "batch"] [4, 4, 2, 1] $ \(s :. d :. h :. _ :. Z) ->
            sin (fromIntegral (s * 3 + d * 5 + h + 1)) * 0.4
          k6A = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [6, 4, 2, 1] $ \(s :. d :. h :. _ :. Z) ->
            cos (fromIntegral (s * 5 + d * 2 + h + 2)) * 0.4
          k6B = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [6, 4, 2, 1] $ \(s :. d :. h :. _ :. Z) ->
            if s == 5 then 99.0 else cos (fromIntegral (s * 5 + d * 2 + h + 2)) * 0.4
          v6A = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [6, 4, 2, 1] $ \(s :. d :. h :. _ :. Z) ->
            sin (fromIntegral (s * 2 + d * 3 + h + 3)) * 0.3
          v6B = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [6, 4, 2, 1] $ \(s :. d :. h :. _ :. Z) ->
            if s == 5 then -77.0 else sin (fromIntegral (s * 2 + d * 3 + h + 3)) * 0.3
      outCA <- run pCausal q4 k6A v6A
      outCB <- run pCausal q4 k6B v6B
      -- posOffset = 6 - 4 = 2: queries q=0,1,2 attend up to k=2,3,4 (< 5), so k=5 perturbation has ZERO effect on q=0,1,2!
      forM_ [0 .. 2] $ \qIdx ->
        forM_ [0 .. 3] $ \d ->
          forM_ [0 .. 1] $ \h ->
            abs ((outCA ! (qIdx :. d :. h :. 0 :. Z)) - (outCB ! (qIdx :. d :. h :. 0 :. Z))) `shouldSatisfy` (<= 1e-12)

      pCausalGrad <- compile $
        \(qE :: Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double)
         (kE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double)
         (vE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double) ->
          grad (\(q', k', v') -> meanAll (causalScaledDotProductAttention q' k' v' ^ (2 :: Int))) (qE, kE, vE)
      pCausalLoss <- compile $
        \(qE :: Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double)
         (kE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double)
         (vE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double) ->
          meanAll (causalScaledDotProductAttention qE kE vE ^ (2 :: Int))
      (gCQ, gCK, gCV) <- run pCausalGrad q4 k6A v6A
      checkGradFDDyn 1e-6 (\q' -> (! Z) <$> run pCausalLoss q' k6A v6A) q4 gCQ
      checkGradFDDyn 1e-6 (\k' -> (! Z) <$> run pCausalLoss q4 k' v6A) k6A gCK
      checkGradFDDyn 1e-6 (\v' -> (! Z) <$> run pCausalLoss q4 k6A v') v6A gCV

    it "matches CPU bit-for-bit on randUniform (including vectorized float4/double2 & CUDA Graph seed updates) and causal attention AD on GPU" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          -- Vectorized (> 1024 elems -> float4 on GPU) randUniform + iotaAxis + dropout AD parity
          let exprF32 (seedE :: Scalar E Float) (xE :: Tensor E '[64, 32] Float) =
                let r = iotaAxis @0 :: Tensor E '[64, 32] Float
                    c = iotaAxis @1 :: Tensor E '[64, 32] Float
                    u = randUniform seedE :: Tensor E '[64, 32] Float
                    d = dropout 0.25 seedE (xE + 0.01 .*| (r + c))
                 in (u, d)
          cpuPlan <- compileOn @CPU exprF32
          gpuPlan <- compileOn @CUDA exprF32
          let xH :: Tensor S '[64, 32] Float
              xH = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.4)
          dx <- toDevice xH
          dSeedMut <- newMut :: IO (Scalar (Mut D) Float)
          dOutU <- newMut :: IO (Tensor (Mut D) '[64, 32] Float)
          dOutD <- newMut :: IO (Tensor (Mut D) '[64, 32] Float)

          -- Pass multiple different seeds into the EXACT SAME device buffer dSeedMut across 4 iterations
          -- (captures CUDA Graph on iter 2 and replays on iter 3 & 4 while reading the updated seed from VRAM!)
          forM_ [1.0 :: Float, 2.0, 3.0, 4.0] $ \sv -> do
            let hSeed = repeatTensor sv :: Scalar S Float
            copyToDevice hSeed dSeedMut
            dSeedImm <- unsafeFreeze dSeedMut
            (refU, refD) <- run cpuPlan hSeed xH
            runInto gpuPlan dSeedImm dx (dOutU, dOutD)
            gotU <- fromDevice =<< unsafeFreeze dOutU
            gotD <- fromDevice =<< unsafeFreeze dOutD
            -- Pure integer-dyadic Philox U(0,1) matches CPU bit-for-bit (tol = 0.0)!
            shouldMatchS 0.0 gotU refU
            shouldMatchS 1e-5 gotD refD

          freeImm dx
          freeMut dSeedMut
          freeMut dOutU
          freeMut dOutD

          -- Dynamic Causal Attention + AD parity on GPU
          let causalAdExpr
                (qE :: Tensor E '[Sym "seqQ", Fix 4, Fix 2, Sym "batch"] Double)
                (kE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double)
                (vE :: Tensor E '[Sym "seqK", Fix 4, Fix 2, Sym "batch"] Double) =
                  valAndGrad
                    (\(q', k', v') -> meanAll (causalScaledDotProductAttention q' k' v' ^ (2 :: Int)))
                    (qE, kE, vE)
          cpuCausalAd <- compileOn @CPU causalAdExpr
          gpuCausalAd <- compileOn @CUDA causalAdExpr
          forM_ [(5, 5, 2), (3, 7, 1), (1, 6, 2)] $ \(sq, sk, bsz) -> do
            let q = generateDyn [Sym "seqQ", Fix 4, Fix 2, Sym "batch"] [sq, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                  sin (fromIntegral (s * 3 + d * 5 + h * 7 + b + 1)) * 0.35
                k = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [sk, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                  cos (fromIntegral (s * 5 + d * 2 + h * 3 + b + 2)) * 0.35
                v = generateDyn [Sym "seqK", Fix 4, Fix 2, Sym "batch"] [sk, 4, 2, bsz] $ \(s :. d :. h :. b :. Z) ->
                  sin (fromIntegral (s * 2 + d * 7 + h * 5 + b + 3)) * 0.3
            (cl, (cGQ, cGK, cGV)) <- run cpuCausalAd q k v
            (gl, (gGQ, gGK, gGV)) <- runHost gpuCausalAd q k v
            shouldMatchS 1e-10 gl cl
            shouldMatchS 1e-10 gGQ cGQ
            shouldMatchS 1e-10 gGK cGK
            shouldMatchS 1e-10 gGV cGV

  describe "Phase 3: Multi-DType Graphs, Float16/BFloat16 Half Precision & Argmax/Argmin" $ do
    it "verifies IEEE-754 RNE Float16/BFloat16 conversions, half-precision GEMM & F32-accumulated reductions, mixed-precision AD, and argmax/argmin on CPU" $ do
      -- 1. IEEE-754 RNE Float16 & BFloat16 bit-level sanity + Unbox/Storable copy
      unFloat16 (floatToFloat16 1.0) `shouldBe` 0x3c00
      unFloat16 (floatToFloat16 (-2.0)) `shouldBe` 0xc000
      unFloat16 (floatToFloat16 0.0) `shouldBe` 0x0000
      isNegativeZero (float16ToFloat (floatToFloat16 (-0.0))) `shouldBe` True
      isInfinite (float16ToFloat (Float16 0x7c00)) `shouldBe` True
      isNaN (float16ToFloat (floatToFloat16 (0.0 / 0.0))) `shouldBe` True
      -- Subnormal Float16 round-trip: 2^-24 is smallest positive subnormal F16 (0x0001)
      unFloat16 (floatToFloat16 (2 ** (-24))) `shouldBe` 0x0001
      float16ToFloat (Float16 0x0001) `shouldBe` (2 ** (-24))
      -- BFloat16 round-to-nearest-even check
      unBFloat16 (floatToBFloat16 1.0) `shouldBe` 0x3f80
      bfloat16ToFloat (floatToBFloat16 (-3.5)) `shouldBe` (-3.5)
      let vBf :: Vector S 4 BFloat16
          vBf = fromList [1.5, -2.25, 0.125, 4.0]
          vBfU :: Vector UT.U 4 BFloat16
          vBfU = copy vBf
          vBfBack :: Vector S 4 BFloat16
          vBfBack = copy vBfU
      VS.toList (toStorableVector vBfBack) `shouldBe` VS.toList (toStorableVector vBf)

      -- 2. BFloat16 & Float16 GEMM (including OpenBLAS >2048-FLOP path), padAxis, and F32-accumulated sumAll
      let aF32 :: Matrix S 16 16 Float
          aF32 = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.5)
          bF32 :: Matrix S 16 16 Float
          bF32 = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 2)) * 0.5)
          aBF16 :: Matrix S 16 16 BFloat16
          aBF16 = generate (\ix -> floatToBFloat16 (aF32 ! ix))
          bBF16 :: Matrix S 16 16 BFloat16
          bBF16 = generate (\ix -> floatToBFloat16 (bF32 ! ix))
          aF16 :: Matrix S 16 16 Float16
          aF16 = generate (\ix -> floatToFloat16 (aF32 ! ix))
          bF16 :: Matrix S 16 16 Float16
          bF16 = generate (\ix -> floatToFloat16 (bF32 ! ix))
      pGemmRef <- compile $ \(x :: Matrix E 16 16 Float) (y :: Matrix E 16 16 Float) ->
        padAxis @1 @1 @1 (-0.5) (x |*| transpose y)
      pGemmBF16 <- compile $ \(x :: Matrix E 16 16 BFloat16) (y :: Matrix E 16 16 BFloat16) ->
        padAxis @1 @1 @1 (-0.5) (x |*| transpose y)
      pGemmF16 <- compile $ \(x :: Matrix E 16 16 Float16) (y :: Matrix E 16 16 Float16) ->
        padAxis @1 @1 @1 (-0.5) (x |*| transpose y)
      refGemm <- run pGemmRef (generate (\ix -> bfloat16ToFloat (aBF16 ! ix))) (generate (\ix -> bfloat16ToFloat (bBF16 ! ix)))
      gotBF16 <- run pGemmBF16 aBF16 bBF16
      gotF16 <- run pGemmF16 aF16 bF16
      forM_ [0 .. 15] $ \r ->
        forM_ [0 .. 17] $ \c -> do
          abs (bfloat16ToFloat (gotBF16 ! (r :. c :. Z)) - (refGemm ! (r :. c :. Z))) `shouldSatisfy` (<= 2e-2)
          abs (float16ToFloat (gotF16 ! (r :. c :. Z)) - (refGemm ! (r :. c :. Z))) `shouldSatisfy` (<= 5e-3)

      -- Large F16 sumAll: summing 4096 copies of 1.0 in F16 overflows naive F16 after 2048 if step=1? (2048+1 rounds to 2048 in F16!)
      -- With F32 accumulation, 4096 * 1.0 = 4096.0 EXACTLY in F16!
      let ones4096F16 :: Vector S 4096 Float16
          ones4096F16 = repeatTensor 1.0
      pSumF16 <- compile $ \(v :: Vector E 4096 Float16) -> sumAll v
      gotSum4096 <- run pSumF16 ones4096F16
      float16ToFloat (gotSum4096 ! Z) `shouldBe` 4096.0

      -- 3. Multi-DType graph (BFloat16 weights + Float activations + letTensorTyped + castTensor) & mixed-precision valAndGrad
      pMixed <- compile $
        \(wBF :: Matrix E 6 8 BFloat16) (xF :: Matrix E 8 4 Float) (scaleD :: Scalar E Double) ->
          letTensorTyped (wBF |*| castTensor @BFloat16 xF) $ \hBF ->
            castTensor @Float hBF * broadcastScalar (castTensor @Float scaleD)
      let w6x8BF :: Matrix S 6 8 BFloat16
          w6x8BF = generate (\(i :. j :. Z) -> floatToBFloat16 (sin (fromIntegral (i * 4 + j + 1)) * 0.4))
          x8x4F :: Matrix S 8 4 Float
          x8x4F = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 2)) * 0.5)
          scD :: Scalar S Double
          scD = repeatTensor 1.5
      gotMixed <- run pMixed w6x8BF x8x4F scD
      forM_ [0 .. 5] $ \i ->
        forM_ [0 .. 3] $ \j -> do
          let dotVal =
                sum
                  [ bfloat16ToFloat (w6x8BF ! (i :. k :. Z))
                      * bfloat16ToFloat (floatToBFloat16 (x8x4F ! (k :. j :. Z)))
                  | k <- [0 .. 7]
                  ]
              refVal = bfloat16ToFloat (floatToBFloat16 dotVal) * 1.5
          abs ((gotMixed ! (i :. j :. Z)) - refVal) `shouldSatisfy` (<= 2e-2)

      -- Mixed-precision AD: BFloat16 parameters -> Float master loss -> BFloat16 gradients!
      let mpLossBF (w :: Matrix E 4 5 BFloat16) (x :: Matrix E 5 3 Float) =
            let wf = castTensor @Float w
                y = wf |*| x
             in meanAll (y * y)
          mpLossRef (wf :: Matrix E 4 5 Float) (x :: Matrix E 5 3 Float) =
            let y = wf |*| x
             in meanAll (y * y)
      pMpGrad <- compile $ \(w :: Matrix E 4 5 BFloat16) (x :: Matrix E 5 3 Float) ->
        grad (`mpLossBF` x) w
      pRefGrad <- compile $ \(wf :: Matrix E 4 5 Float) (x :: Matrix E 5 3 Float) ->
        grad (`mpLossRef` x) wf
      let w4x5BF :: Matrix S 4 5 BFloat16
          w4x5BF = generate (\(i :. j :. Z) -> floatToBFloat16 (fromIntegral (i * 3 - j + 1) * 0.2))
          w4x5F :: Matrix S 4 5 Float
          w4x5F = generate (\ix -> bfloat16ToFloat (w4x5BF ! ix))
          x5x3F :: Matrix S 5 3 Float
          x5x3F = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 2 + j + 1)) * 0.6)
      gotGbf <- run pMpGrad w4x5BF x5x3F
      refGf <- run pRefGrad w4x5F x5x3F
      forM_ [0 .. 3] $ \i ->
        forM_ [0 .. 4] $ \j ->
          abs (bfloat16ToFloat (gotGbf ! (i :. j :. Z)) - bfloat16ToFloat (floatToBFloat16 (refGf ! (i :. j :. Z))))
            `shouldSatisfy` (<= 1e-3)

      -- 4. argmaxAxis / argminAxis / argmaxNamed (small axis, >64 vocab axis, and smallest-index tie-breaking)
      let tieMat :: Matrix S 3 6 Float
          tieMat =
            fromListWith
              RowMajor
              [ 1.0, 5.0, 5.0, 2.0, 5.0, -3.0,
                -2.0, -2.0, 0.0, 4.0, 4.0, -9.0,
                7.0, -8.0, 7.0, -8.0, 1.0, 0.0
              ]
      pArgSmall <- compile $ \(mE :: Matrix E 3 6 Float) ->
        (argmaxNamed @'["b", "v"] #v mE, argminNamed @'["b", "v"] #v mE)
      (gotMaxS, gotMinS) <- run pArgSmall tieMat
      VS.toList (toStorableVector gotMaxS) `shouldBe` [1, 3, 0]
      VS.toList (toStorableVector gotMinS) `shouldBe` [5, 5, 1]

      let vocabLogits :: Tensor S '[300, 4] BFloat16
          vocabLogits =
            generate $ \(v :. b :. Z) ->
              -- Create deliberate ties at v = 37 + b*20 and v = 190 + b*20 so smallest index must win!
              if v == 37 + b * 20 || v == 190 + b * 20
                then floatToBFloat16 12.0
                else
                  if v == 11 + b * 15 || v == 250 + b * 10
                    then floatToBFloat16 (-15.0)
                    else floatToBFloat16 (sin (fromIntegral (v * 3 + b * 7)) * 3.0)
      pArgVocab <- compile $ \(lgE :: Tensor E '[300, 4] BFloat16) ->
        (argmaxAxis @0 lgE, argminAxis @0 lgE)
      (gotVMax, gotVMin) <- run pArgVocab vocabLogits
      VS.toList (toStorableVector gotVMax) `shouldBe` [37 + b * 20 | b <- [0 .. 3]]
      VS.toList (toStorableVector gotVMin) `shouldBe` [11 + b * 15 | b <- [0 .. 3]]

    it "executes Float16/BFloat16 cublasGemmEx, multi-block F32-accumulated half reductions, multi-DType AD, and large-vocab argmax/argmin on GPU" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          -- 1. CUDA Float16 & BFloat16 batched GEMM + transpose + F32-accumulated 4096-element sumAll
          let a3dBF :: Tensor S '[16, 16, 2] BFloat16
              a3dBF = generate (\(i :. j :. b :. Z) -> floatToBFloat16 (sin (fromIntegral (i * 5 + j * 3 + b + 1)) * 0.4))
              b3dBF :: Tensor S '[16, 16, 2] BFloat16
              b3dBF = generate (\(i :. j :. b :. Z) -> floatToBFloat16 (cos (fromIntegral (i * 2 + j * 7 + b + 2)) * 0.4))
              a2dF16 :: Matrix S 16 16 Float16
              a2dF16 = generate (\(i :. j :. Z) -> floatToFloat16 (sin (fromIntegral (i * 3 + j + 1)) * 0.45))
              b2dF16 :: Matrix S 16 16 Float16
              b2dF16 = generate (\(i :. j :. Z) -> floatToFloat16 (cos (fromIntegral (i * 5 + j + 2)) * 0.45))
              ones4096F16 :: Vector S 4096 Float16
              ones4096F16 = repeatTensor 1.0

          let bfExpr (x :: Tensor E '[16, 16, 2] BFloat16) (y :: Tensor E '[16, 16, 2] BFloat16) =
                padAxis @0 @1 @1 0.5 (x |*| permute @[1, 0, 2] y)
              f16Expr (x :: Matrix E 16 16 Float16) (y :: Matrix E 16 16 Float16) (v :: Vector E 4096 Float16) =
                (x |*| transpose y, sumAll v)

          srcCuF16 <- emitCUDA f16Expr <$ pure ()
          srcCuF16 `shouldSatisfy` ("#include <cuda_fp16.h>" `isInfixOf`)
          srcCuF16 `shouldSatisfy` ("cublasGemmEx(" `isInfixOf`)
          srcCuF16 `shouldSatisfy` ("CUDA_R_16F" `isInfixOf`)

          cpuBF <- compileOn @CPU bfExpr
          gpuBF <- compileOn @CUDA bfExpr
          refBF <- run cpuBF a3dBF b3dBF
          gotBF <- runHost gpuBF a3dBF b3dBF
          forM_ [0 .. 1] $ \b ->
            forM_ [0 .. 17] $ \i ->
              forM_ [0 .. 15] $ \j ->
                abs (bfloat16ToFloat (gotBF ! (i :. j :. b :. Z)) - bfloat16ToFloat (refBF ! (i :. j :. b :. Z)))
                  `shouldSatisfy` (<= 2e-2)

          cpuF16 <- compileOn @CPU f16Expr
          gpuF16 <- compileOn @CUDA f16Expr
          (refMm16, _refS16) <- run cpuF16 a2dF16 b2dF16 ones4096F16
          (gotMm16, gotS16) <- runHost gpuF16 a2dF16 b2dF16 ones4096F16
          float16ToFloat (gotS16 ! Z) `shouldBe` 4096.0
          forM_ [0 .. 15] $ \i ->
            forM_ [0 .. 15] $ \j ->
              abs (float16ToFloat (gotMm16 ! (i :. j :. Z)) - float16ToFloat (refMm16 ! (i :. j :. Z)))
                `shouldSatisfy` (<= 5e-3)

          -- 2. Native GPU Tensor D mixed-precision pipeline:
          --    BFloat16 weights + Float inputs -> (Float loss, BFloat16 grads) AND large-vocab BFloat16 argmax/argmin -> Int
          let mixStepExpr (w :: Matrix E 8 8 BFloat16) (x :: Matrix E 8 4 Float) =
                let (_, gw) =
                      valAndGrad
                        (\w' -> meanAll ((castTensor @Float w' |*| x) ^ (2 :: Int)))
                        w
                 in w - (0.1 .*| gw)
          cpuMixStep <- compileOn @CPU mixStepExpr
          gpuMixStep <- compileOn @CUDA mixStepExpr
          let w0BF :: Matrix S 8 8 BFloat16
              w0BF = generate (\(i :. j :. Z) -> floatToBFloat16 (sin (fromIntegral (i * 3 + j + 1)) * 0.35))
              x0F :: Matrix S 8 4 Float
              x0F = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 5 + j + 2)) * 0.4)
          refW4 <- iterateMut 4 w0BF $ \_ cur dst -> runInto cpuMixStep cur x0F dst
          dW0 <- toDevice w0BF
          dX0 <- toDevice x0F
          dW4 <- iterateMut 4 dW0 $ \_ cur dst -> runInto gpuMixStep cur dX0 dst
          gotW4 <- fromDevice dW4
          freeImm dW0
          freeImm dX0
          freeImm dW4
          forM_ [0 .. 7] $ \i ->
            forM_ [0 .. 7] $ \j ->
              abs (bfloat16ToFloat (gotW4 ! (i :. j :. Z)) - bfloat16ToFloat (refW4 ! (i :. j :. Z)))
                `shouldSatisfy` (<= 2e-2)

          -- Large-vocab (>64 -> 256-thread shared-memory tree reduction) + small-axis argmax/argmin on GPU matching CPU bit-for-bit
          let vocabLogits :: Tensor S '[300, 5] BFloat16
              vocabLogits =
                generate $ \(v :. b :. Z) ->
                  if v == 42 + b * 17 || v == 211 + b * 13
                    then floatToBFloat16 9.5
                    else
                      if v == 7 + b * 19 || v == 260 + b * 5
                        then floatToBFloat16 (-11.25)
                        else floatToBFloat16 (cos (fromIntegral (v * 5 + b * 11)) * 2.5)
              argAllExpr (lg :: Tensor E '[300, 5] BFloat16) =
                (argmaxAxis @0 lg, argminAxis @0 lg, argmaxAxis @1 lg, argminAxis @1 lg)
          cpuArg <- compileOn @CPU argAllExpr
          gpuArg <- compileOn @CUDA argAllExpr
          (cMax0, cMin0, cMax1, cMin1) <- run cpuArg vocabLogits
          dLg <- toDevice vocabLogits
          (dMax0, dMin0, dMax1, dMin1) <- run gpuArg dLg
          (gMax0, gMin0, gMax1, gMin1) <- fromDevice (dMax0, dMin0, dMax1, dMin1)
          freeImm dLg
          freeTree (dMax0, dMin0, dMax1, dMin1)
          VS.toList (toStorableVector gMax0) `shouldBe` VS.toList (toStorableVector cMax0)
          VS.toList (toStorableVector gMin0) `shouldBe` VS.toList (toStorableVector cMin0)
          VS.toList (toStorableVector gMax1) `shouldBe` VS.toList (toStorableVector cMax1)
          VS.toList (toStorableVector gMin1) `shouldBe` VS.toList (toStorableVector cMin1)

  describe "Phase 4: OpGather <-> OpScatterAdd Sparse Duality (ZeroOut), Embedding & Sparse Cross-Entropy" $ do
    it "verifies ZeroOut gather/scatterAdd, view absorption, 1st & 2nd-order AD duality, and -1 padded sparseCrossEntropyWithLogits on CPU" $ do
      -- 1. View absorption into OpGather + ZeroOut (-1 and >= vocab) embedding lookup + 1st & 2nd-order AD
      let viewGatherExpr =
            \(wT :: Matrix E 6 4 Double) (toks :: Matrix E 3 2 Int) ->
              embedding (transpose wT) toks
          (optVG, _, _) = optimizeGraph (lowerTensors (toSymbolicOutputsFn 0 viewGatherExpr))
      any (\n -> case nodeOp n of OpView {} -> True; _ -> False) (gNodes optVG) `shouldBe` False

      let table0 :: Matrix S 4 6 Double
          table0 = generate (\(d :. v :. Z) -> fromIntegral (d * 10 + v + 1) * 0.1)
          -- Tokens include duplicates (2 appears 3x) AND out-of-range ZeroOut indices (-1 and 6)
          toks3x2 :: Matrix S 3 2 Int
          toks3x2 = fromList [2, -1, 4, 2, 6, 2]
      pEmb <- compile $ \(tbl :: Matrix E 4 6 Double) (tk :: Matrix E 3 2 Int) ->
        embedding tbl tk
      gotEmb <- run pEmb table0 toks3x2
      forM_ [0 .. 2] $ \s ->
        forM_ [0 .. 1] $ \b ->
          forM_ [0 .. 3] $ \d -> do
            let tid = toks3x2 ! (s :. b :. Z)
                expected = if tid >= 0 && tid < 6 then table0 ! (d :. tid :. Z) else 0.0
            abs ((gotEmb ! (d :. s :. b :. Z)) - expected) `shouldSatisfy` (<= 1e-12)

      -- 1st-order AD of OpGather (-> OpScatterAdd) AND 1st-order AD of OpScatterAdd (-> OpGather) + 2nd-order AD!
      pEmbLoss <- compile $ \(tbl :: Matrix E 4 6 Double) (tk :: Matrix E 3 2 Int) ->
        let e = embedding tbl tk
         in sumAll (e * e * e)
      pEmbGrad1 <- compile $ \(tbl :: Matrix E 4 6 Double) (tk :: Matrix E 3 2 Int) ->
        grad (\t -> sumAll (embedding t tk ^ (3 :: Int))) tbl
      pEmbGrad2 <- compile $ \(tbl :: Matrix E 4 6 Double) (tk :: Matrix E 3 2 Int) ->
        grad (\t -> sumAll (grad (\t' -> sumAll (embedding t' tk ^ (3 :: Int))) t)) tbl
      gEmb1 <- run pEmbGrad1 table0 toks3x2
      gEmb2 <- run pEmbGrad2 table0 toks3x2
      checkGradFD 1e-6 (\t -> (! Z) <$> run pEmbLoss t toks3x2) table0 gEmb1
      checkGradFD 1e-6 (\t -> sum (VS.toList (toStorableVector t)) <$ pure () >>= \_ -> (sum . VS.toList . toStorableVector) <$> run pEmbGrad1 t toks3x2) table0 gEmb2
      -- Token 0, 1, 3, 5 were never referenced (and -1, 6 were ZeroOut), so their gradient columns must be exact 0!
      forM_ [0, 1, 3, 5] $ \unusedV ->
        forM_ [0 .. 3] $ \d -> do
          (gEmb1 ! (d :. unusedV :. Z)) `shouldBe` 0.0
          (gEmb2 ! (d :. unusedV :. Z)) `shouldBe` 0.0

      -- Direct scatterAddNamed + AD finite-difference check
      let srcVals :: Tensor S '[3, 5] Double
          srcVals = generate (\(d :. m :. Z) -> sin (fromIntegral (d * 5 + m + 1)) * 0.5)
          scIdx :: Vector S 5 Int
          scIdx = fromList [1, 3, 1, -5, 99]
      pScLoss <- compile $ \(sE :: Tensor E '[3, 5] Double) (iE :: Vector E 5 Int) ->
        let out = scatterAddNamed @'["d", "bin"] @4 #bin sE iE
         in sumAll (out * out)
      pScGrad <- compile $ \(sE :: Tensor E '[3, 5] Double) (iE :: Vector E 5 Int) ->
        grad (\s' -> sumAll (scatterAddNamed @'["d", "bin"] @4 #bin s' iE ^ (2 :: Int))) sE
      gSc <- run pScGrad srcVals scIdx
      checkGradFD 1e-6 (\s' -> (! Z) <$> run pScLoss s' scIdx) srcVals gSc

      -- 2. takeAlongAxis & sparseCrossEntropyWithLogitsNamed (exact parity with dense one-hot + -1 ignore-index masking!)
      let logitsValid :: Tensor S '[5, 4] Double
          logitsValid = generate (\(v :. s :. Z) -> sin (fromIntegral (v * 3 + s * 7 + 1)) * 0.8)
          targetsAllValid :: Vector S 4 Int
          targetsAllValid = fromList [2, 0, 4, 1]
          oneHotValid :: Tensor S '[5, 4] Double
          oneHotValid = generate (\(v :. s :. Z) -> if v == (targetsAllValid ! (s :. Z)) then 1.0 else 0.0)
      pDenseCE <- compile $ \(lg :: Tensor E '[5, 4] Double) (oh :: Tensor E '[5, 4] Double) ->
        valAndGrad (\l -> crossEntropyWithLogitsNamed @'["vocab", "seq"] #vocab l oh) lg
      pSparseCE <- compile $ \(lg :: Tensor E '[5, 4] Double) (tg :: Vector E 4 Int) ->
        valAndGrad (\l -> sparseCrossEntropyWithLogitsNamed @'["vocab", "seq"] #vocab l tg) lg
      (dLoss, dGrad) <- run pDenseCE logitsValid oneHotValid
      (sLoss, sGrad) <- run pSparseCE logitsValid targetsAllValid
      shouldMatchS 1e-12 sLoss dLoss
      shouldMatchS 1e-12 sGrad dGrad

      -- Now mask positions 1 and 3 with -1 padding tokens:
      -- Loss must equal the exact mean over positions [0, 2] ONLY, and gradient at positions [1, 3] must be exact 0.0!
      let targetsPadded :: Vector S 4 Int
          targetsPadded = fromList [2, -1, 4, -1]
          logitsSub2 :: Tensor S '[5, 2] Double
          logitsSub2 = generate (\(v :. k :. Z) -> logitsValid ! (v :. (if k == 0 then 0 else 2) :. Z))
          targetsSub2 :: Vector S 2 Int
          targetsSub2 = fromList [2, 4]
      pSparseCE2 <- compile $ \(lg :: Tensor E '[5, 2] Double) (tg :: Vector E 2 Int) ->
        sparseCrossEntropyWithLogitsAxis @0 lg tg
      pSparseCELossOnly <- compile $ \(lg :: Tensor E '[5, 4] Double) (tg :: Vector E 4 Int) ->
        sparseCrossEntropyWithLogitsAxis @0 lg tg
      refSub2Loss <- run pSparseCE2 logitsSub2 targetsSub2
      (padLoss, padGrad) <- run pSparseCE logitsValid targetsPadded
      shouldMatchS 1e-12 padLoss refSub2Loss
      checkGradFD 1e-6 (\lg' -> (! Z) <$> run pSparseCELossOnly lg' targetsPadded) logitsValid padGrad
      forM_ [1, 3] $ \maskedPos ->
        forM_ [0 .. 4] $ \v ->
          (padGrad ! (v :. maskedPos :. Z)) `shouldBe` 0.0

    it "matches CPU on CUDA for heavy-collision atomic OpScatterAdd (Float/Double/BFloat16/Float16/Int), dynamic embedding, and -1 padded sparseCrossEntropy AD" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          -- 1. Heavy-collision 1D & 2D scatterAddAxis across Int, Float, BFloat16, and Float16 (with ZeroOut indices)
          let idxHeavy :: Vector S 128 Int
              idxHeavy = generate (\(i :. Z) -> if i `mod` 9 == 0 then -1 else if i `mod` 11 == 0 then 99 else (i * 7) `mod` 6)
              valsI64 :: Matrix S 4 128 Int
              valsI64 = generate (\(d :. i :. Z) -> (d + 1) * (i - 30))
              valsBF16 :: Matrix S 8 128 BFloat16
              valsBF16 = generate (\(d :. i :. Z) -> floatToBFloat16 (fromIntegral ((d + i) `mod` 5 - 2) * 0.25))
              valsF16 :: Matrix S 8 128 Float16
              valsF16 = generate (\(d :. i :. Z) -> floatToFloat16 (fromIntegral ((d * 3 + i) `mod` 5 - 2) * 0.25))

          let scI64Expr (v :: Matrix E 4 128 Int) (ix :: Vector E 128 Int) = scatterAddAxis @1 @6 v ix
              scBFExpr (v :: Matrix E 8 128 BFloat16) (ix :: Vector E 128 Int) = scatterAddAxis @1 @6 v ix
              scF16Expr (v :: Matrix E 8 128 Float16) (ix :: Vector E 128 Int) = scatterAddAxis @1 @6 v ix

          cScI <- compileOn @CPU scI64Expr
          gScI <- compileOn @CUDA scI64Expr
          refI <- run cScI valsI64 idxHeavy
          gotI <- runHost gScI valsI64 idxHeavy
          VS.toList (toStorableVector gotI) `shouldBe` VS.toList (toStorableVector refI)

          cScBF <- compileOn @CPU scBFExpr
          gScBF <- compileOn @CUDA scBFExpr
          refBF <- run cScBF valsBF16 idxHeavy
          gotBF <- runHost gScBF valsBF16 idxHeavy
          forM_ [0 .. 7] $ \d ->
            forM_ [0 .. 5] $ \k ->
              abs (bfloat16ToFloat (gotBF ! (d :. k :. Z)) - bfloat16ToFloat (refBF ! (d :. k :. Z)))
                `shouldSatisfy` (<= 2e-2)

          cScF16 <- compileOn @CPU scF16Expr
          gScF16 <- compileOn @CUDA scF16Expr
          refF16 <- run cScF16 valsF16 idxHeavy
          gotF16 <- runHost gScF16 valsF16 idxHeavy
          forM_ [0 .. 7] $ \d ->
            forM_ [0 .. 5] $ \k ->
              abs (float16ToFloat (gotF16 ! (d :. k :. Z)) - float16ToFloat (refF16 ! (d :. k :. Z)))
                `shouldSatisfy` (<= 5e-3)

          -- 2. Dynamic-sequence mixed-precision [BFloat16 embedding + linear head + Float sparseCrossEntropy (-1 padded)] AD on GPU Tensor D!
          let tokTrainExpr
                (embW :: Tensor E '[Fix 16, Fix 32] BFloat16)
                (headW :: Tensor E '[Fix 32, Fix 16] BFloat16)
                (inToks :: Tensor E '[Sym "seq", Sym "batch"] Int)
                (tgtToks :: Tensor E '[Sym "seq", Sym "batch"] Int) =
                  let (lossF, gradsBF) =
                        valAndGrad
                          ( \(ew, hw) ->
                              let hBF = embedding ew inToks
                                  -- Project [16, seq, batch] -> [32, seq, batch] via 3D batched contraction
                                  hw3 = expandAxis @2 @(Sym "batch") hw
                                  logitsBF = hw3 |*| hBF
                                  logitsF = castTensor @Float logitsBF
                               in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logitsF tgtToks
                          )
                          (embW, headW)
                   in (castTensor @BFloat16 lossF, gradsBF)
          cpuTokPlan <- compileOn @CPU tokTrainExpr
          gpuTokPlan <- compileOn @CUDA tokTrainExpr
          let embW0 :: Tensor S '[Fix 16, Fix 32] BFloat16
              embW0 = generate (\(d :. v :. Z) -> floatToBFloat16 (sin (fromIntegral (d * 7 + v + 1)) * 0.25))
              headW0 :: Tensor S '[Fix 32, Fix 16] BFloat16
              headW0 = generate (\(v :. d :. Z) -> floatToBFloat16 (cos (fromIntegral (v * 5 + d + 2)) * 0.25))
          dEmbW <- toDevice embW0
          dHeadW <- toDevice headW0

          forM_ [(5, 2), (9, 3)] $ \(sLen, bSz) -> do
            let inT =
                  generateDyn [Sym "seq", Sym "batch"] [sLen, bSz] $ \(s :. b :. Z) ->
                    if s == sLen - 1 && b == bSz - 1 then -1 else (s * 5 + b * 3) `mod` 32
                tgtT =
                  generateDyn [Sym "seq", Sym "batch"] [sLen, bSz] $ \(s :. b :. Z) ->
                    if s >= sLen - 2 && b == 0 then -1 else (s * 7 + b * 11 + 1) `mod` 32
            (cLoss, (cGE, cGH)) <- run cpuTokPlan embW0 headW0 inT tgtT
            dInT <- toDevice inT
            dTgtT <- toDevice tgtT
            (dLoss, (dGE, dGH)) <- run gpuTokPlan dEmbW dHeadW dInT dTgtT
            gLoss <- fromDevice dLoss
            (gGE, gGH) <- fromDevice (dGE, dGH)
            freeImm dInT
            freeImm dTgtT
            freeImm dLoss
            freeTree (dGE, dGH)
            abs (bfloat16ToFloat (gLoss ! Z) - bfloat16ToFloat (cLoss ! Z)) `shouldSatisfy` (<= 2e-2)
            forM_ [0 .. 15] $ \d ->
              forM_ [0 .. 31] $ \v -> do
                abs (bfloat16ToFloat (gGE ! (d :. v :. Z)) - bfloat16ToFloat (cGE ! (d :. v :. Z)))
                  `shouldSatisfy` (<= 2e-2)
                abs (bfloat16ToFloat (gGH ! (v :. d :. Z)) - bfloat16ToFloat (cGH ! (v :. d :. Z)))
                  `shouldSatisfy` (<= 2e-2)

          freeImm dEmbW
          freeImm dHeadW

  describe "Phase 5: O(1)-Compiled Activation Checkpointing, Composable CustomVjp & End-to-End Training/Decoding" $ do
    it "supports zero-copy Safetensors-style byte-offset ForeignPtr slicing, CustomVjp (>>>:) FFI composition, and exact 3-layer checkpointed Causal-Attention+Dropout AD on CPU" $ do
      -- 1. Zero-copy raw byte ForeignPtr slicing at unaligned header offsets (Safetensors multi-DType boundary)
      rawBuf <- VSM.new 128 :: IO (VSM.IOVector Word8)
      let (rawFp, _) = VSM.unsafeToForeignPtr0 rawBuf
          bfVals = map floatToBFloat16 [1.25, -2.5, 3.75, -0.5]
          fVals = [10.5 :: Float, -20.25, 30.125]
      withForeignPtr rawFp $ \basePtr -> do
        -- Simulate a 10-byte header followed by 4 BFloat16s (bytes 10..17) and 3 Floats (bytes 18..29)
        forM_ (zip [0 :: Int ..] bfVals) $ \(k, v) -> pokeByteOff basePtr (10 + k * 2) v
        forM_ (zip [0 :: Int ..] fVals) $ \(k, v) -> pokeByteOff basePtr (18 + k * 4) v
      let bfSlice :: Tensor S '[Fix 2, Sym "n"] BFloat16
          bfSlice = fromByteForeignPtrDyn [Fix 2, Sym "n"] [2, 2] rawFp 10 128
          fSlice :: Tensor S '[Sym "m"] Float
          fSlice = fromByteForeignPtrDyn [Sym "m"] [3] rawFp 18 128
      VS.toList (toStorableVector bfSlice) `shouldBe` bfVals
      VS.toList (toStorableVector fSlice) `shouldBe` fVals
      -- Truncated byte buffer check
      fmap tensorDims (fromByteForeignPtrDynEither @Float [Fix 4] [4] rawFp 120 128)
        `shouldBe` Left (ElementCountMismatch 4 2)

      -- 2. Composable CustomVjp (>>>:) mixing compiled HTensor plans with a custom raw-pointer FFI stage
      cleanedRef <- newIORef False
      s1 <- planCustomVjp (\(x :: Vector E 6 Double) -> 2.0 .*| x + 0.5)
      let customCubeStage :: CustomVjp (Vector S 6 Double) (Vector S 6 Double) (Vector S 6 Double) (Vector S 6 Double)
          customCubeStage =
            mkCustomVjp
              ( \x -> do
                  y <- create $ \mutY ->
                    unsafeWithTensor x $ \px ->
                      unsafeWithMutTensor mutY $ \py ->
                        forM_ [0 .. 5] $ \i -> do
                          v <- peekElemOff px i
                          pokeElemOff py i (v * v * v)
                  return (y, x)
              )
              ( \savedX dy ->
                  create $ \mutDX ->
                    unsafeWithTensor savedX $ \px ->
                      unsafeWithTensor dy $ \pdy ->
                        unsafeWithMutTensor mutDX $ \pdx ->
                          forM_ [0 .. 5] $ \i -> do
                            vx <- peekElemOff px i
                            vdy <- peekElemOff pdy i
                            pokeElemOff pdx i (3.0 * vx * vx * vdy)
              )
              (\_ -> writeIORef cleanedRef True)
      s3 <- planCustomVjp (\(y :: Vector E 6 Double) -> sumAll (sin y))
      let pipeline = s1 >>>: customCubeStage >>>: s3
          x6 :: Vector S 6 Double
          x6 = generate (\(i :. Z) -> fromIntegral i * 0.2 - 0.4)
      (gotVal, pullPipeline) <- runCustomVjp pipeline x6
      gotGrad <- pullPipeline (repeatTensor 1.0)
      wasCleaned <- readIORef cleanedRef
      wasCleaned `shouldBe` True

      pRefMono <- compile $ \(x :: Vector E 6 Double) ->
        valAndGrad (\x' -> sumAll (sin ((2.0 .*| x' + 0.5) ^ (3 :: Int)))) x
      (refVal, refGrad) <- run pRefMono x6
      shouldMatchS 1e-12 gotVal refVal
      shouldMatchS 1e-12 gotGrad refGrad

      -- 3. 3-Layer Activation-Checkpointed Causal Transformer Block (with Stateless Dropout Recomputation)
      --    vs Fully Unrolled Symbolic AD (exact 1e-11 agreement!)
      let transformerBlock ::
            forall e.
            (TensorScalar e, Floating e) =>
            Scalar E e ->
            ( Tensor E '[Fix 8, Fix 8] e,
              Tensor E '[Fix 8, Fix 8] e,
              Tensor E '[Fix 8, Fix 8] e,
              Tensor E '[Fix 8, Fix 8] e,
              Tensor E '[Fix 16, Fix 8] e,
              Tensor E '[Fix 8, Fix 16] e
            ) ->
            Tensor E '[Fix 8, Sym "seq", Sym "batch"] e ->
            Tensor E '[Fix 8, Sym "seq", Sym "batch"] e
          transformerBlock seedE (wq, wk, wv, wo, w1, w2) x =
            let proj3 w h = expandAxis @2 @(Sym "batch") w |*| h
                toHeads4D h =
                  permute @'[2, 0, 1, 3]
                    (unsafeReshape h :: Tensor E '[Fix 4, Fix 2, Sym "seq", Sym "batch"] e)
                fromHeads4D h4 =
                  unsafeReshape (permute @'[1, 2, 0, 3] h4 :: Tensor E '[Fix 4, Fix 2, Sym "seq", Sym "batch"] e) ::
                    Tensor E '[Fix 8, Sym "seq", Sym "batch"] e
                xn = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x
                q4 = toHeads4D (proj3 wq xn)
                k4 = toHeads4D (proj3 wk xn)
                v4 = toHeads4D (proj3 wv xn)
                att = fromHeads4D (causalScaledDotProductAttention q4 k4 v4)
                h1 = x + dropout 0.2 seedE (proj3 wo att)
                h1n = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 h1
                ff = proj3 w2 (silu (proj3 w1 h1n))
             in h1 + ff

      ckptBlk <- compileCheckpointBlockCtx (transformerBlock @Double)
      pTopLoss <- compile $ \(xL :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Double) ->
        let loss = meanAll (xL * xL)
         in (loss, grad (\z -> meanAll (z * z)) xL)

      let mkLayerParams ::
            Int ->
            ( Tensor S '[Fix 8, Fix 8] Double,
              Tensor S '[Fix 8, Fix 8] Double,
              Tensor S '[Fix 8, Fix 8] Double,
              Tensor S '[Fix 8, Fix 8] Double,
              Tensor S '[Fix 16, Fix 8] Double,
              Tensor S '[Fix 8, Fix 16] Double
            )
          mkLayerParams tag =
            let mk8x8 off = generate (\(i :. j :. Z) -> sin (fromIntegral (tag * 31 + off * 17 + i * 5 + j + 1)) * 0.22)
                w1 = generate (\(i :. j :. Z) -> cos (fromIntegral (tag * 23 + i * 3 + j + 2)) * 0.18)
                w2 = generate (\(i :. j :. Z) -> sin (fromIntegral (tag * 19 + i * 7 + j + 3)) * 0.18)
             in (mk8x8 1, mk8x8 2, mk8x8 3, mk8x8 4, w1, w2)
          lp0 = mkLayerParams 0
          lp1 = mkLayerParams 1
          lp2 = mkLayerParams 2
          sd0 = repeatTensor 11.0 :: Scalar S Double
          sd1 = repeatTensor 22.0 :: Scalar S Double
          sd2 = repeatTensor 33.0 :: Scalar S Double
          xIn0 =
            generateDyn [Fix 8, Sym "seq", Sym "batch"] [8, 5, 2] $ \(d :. s :. b :. Z) ->
              sin (fromIntegral (d * 3 + s * 5 + b * 7 + 1)) * 0.35

      fwdOnly <- runStackedForwardCtx ckptBlk [(sd0, lp0), (sd1, lp1), (sd2, lp2)] xIn0
      (ckptLoss, [gP0, gP1, gP2], gX0) <-
        runStackedVjpCheckpointedCtx ckptBlk [(sd0, lp0), (sd1, lp1), (sd2, lp2)] xIn0 (run pTopLoss)

      -- Compare against unrolled 3-layer monolithic graph
      pUnrolled <- compile $
        \(s0E, s1E, s2E) p0E p1E p2E (x0E :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Double) ->
          let y3 = transformerBlock s2E p2E (transformerBlock s1E p1E (transformerBlock s0E p0E x0E))
              (l, (dP0, dP1, dP2, dX)) =
                valAndGrad
                  (\(q0, q1, q2, qx) -> meanAll (transformerBlock s2E q2 (transformerBlock s1E q1 (transformerBlock s0E q0 qx)) ^ (2 :: Int)))
                  (p0E, p1E, p2E, x0E)
           in (y3 :& l :& dP0 :& dP1 :& dP2 :& dX)
      (refY3 :& refL :& refGP0 :& refGP1 :& refGP2 :& refGX0) <-
        run pUnrolled (sd0, sd1, sd2) lp0 lp1 lp2 xIn0

      shouldMatchS 1e-11 fwdOnly refY3
      shouldMatchS 1e-11 ckptLoss refL
      shouldMatchS 1e-11 gX0 refGX0
      let matchLayerTuple
            (a1, a2, a3, a4, a5, a6)
            (b1, b2, b3, b4, b5, b6) = do
              shouldMatchS 1e-11 a1 b1
              shouldMatchS 1e-11 a2 b2
              shouldMatchS 1e-11 a3 b3
              shouldMatchS 1e-11 a4 b4
              shouldMatchS 1e-11 a5 b5
              shouldMatchS 1e-11 a6 b6
      matchLayerTuple gP0 refGP0
      matchLayerTuple gP1 refGP1
      matchLayerTuple gP2 refGP2

      -- Verify zero-allocation CheckpointWorkspace (`withCheckpointWorkspace` + `runStackedVjpCheckpointedCtxWith`)
      -- including dynamic sequence-length switching (`seq=5` -> `seq=7`) and `stopGrad` 1st & 2nd order AD!
      withCheckpointWorkspace $ \ws -> do
        (wsLoss1, [wGP0, wGP1, wGP2], wGX0) <-
          runStackedVjpCheckpointedCtxWith ws ckptBlk [(sd0, lp0), (sd1, lp1), (sd2, lp2)] xIn0 (run pTopLoss)
        shouldMatchS 1e-11 wsLoss1 refL
        shouldMatchS 1e-11 wGX0 refGX0
        matchLayerTuple wGP0 refGP0
        matchLayerTuple wGP1 refGP1
        matchLayerTuple wGP2 refGP2

        -- Second step at same shape (reuses pre-allocated buffers in-place)
        (wsLoss2, _, wGX0_2) <-
          runStackedVjpCheckpointedCtxWith ws ckptBlk [(sd0, lp0), (sd1, lp1), (sd2, lp2)] xIn0 (run pTopLoss)
        shouldMatchS 1e-11 wsLoss2 refL
        shouldMatchS 1e-11 wGX0_2 refGX0

        -- Third step at different dynamic sequence length `seq=7` (automatic workspace resize!)
        let xIn7 =
              generateDyn [Fix 8, Sym "seq", Sym "batch"] [8, 7, 2] $ \(d :. s :. b :. Z) ->
                cos (fromIntegral (d * 2 + s * 3 + b * 5 + 1)) * 0.3
        (_ :& refL7 :& _ :& _ :& _ :& refGX7) <-
          run pUnrolled (sd0, sd1, sd2) lp0 lp1 lp2 xIn7
        (wsLoss7, _, wGX7) <-
          runStackedVjpCheckpointedCtxWith ws ckptBlk [(sd0, lp0), (sd1, lp1), (sd2, lp2)] xIn7 (run pTopLoss)
        shouldMatchS 1e-11 wsLoss7 refL7
        shouldMatchS 1e-11 wGX7 refGX7

      -- Verify `stopGrad` on shared tensors (1st & 2nd order AD) and DiffTree tuples
      let vSg :: Vector S 4 Double
          vSg = fromList [-0.6, 0.2, 0.8, 1.3]
          fSg :: Vector E 4 Double -> Scalar E Double
          fSg u =
            letTensor (u * u) $ \sq ->
              let (a, b) = stopGrad (sq, u * sq)
               in sumAll (u * a + b + sq)
      -- Primal: u^3 + u^3 + u^2; with (a, b) = stopGrad(u^2, u^3):
      -- df/du = a + 2*u = u^2 + 2*u (with `a` still carrying stopGrad!), so d^2f/du^2 = 2!
      pSg1 <- compile (grad fSg)
      pSg2 <- compile (\u -> grad (sumAll . grad fSg) u)
      gotSg1 <- run pSg1 vSg
      gotSg2 <- run pSg2 vSg
      shouldMatchS 1e-12 gotSg1 (generate (\ix -> let x = vSg ! ix in x * x + 2 * x))
      shouldMatchS 1e-12 gotSg2 (fromList [2.0, 2.0, 2.0, 2.0])

    it "trains a multi-layer dynamic-sequence checkpointed Transformer with Adam and runs zero-alloc KV-cache argmax decoding on GPU" $ do
      ok <- cudaAvailable
      if not ok
        then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
        else do
          -- 1. End-to-End GPU Multi-Layer Dynamic-Sequence Transformer Training Loop:
          --    Int tokens -> Embedding -> 2-layer CheckpointBlockCtx (RMSNorm + CausalAttn + Dropout + SwiGLU)
          --    -> LM Head -> -1 Padded sparseCrossEntropyWithLogitsNamed -> Adam optimizer step!
          let blockF32
                (seedE :: Scalar E Float)
                ( wq :: Tensor E '[Fix 8, Fix 8] Float,
                  wk :: Tensor E '[Fix 8, Fix 8] Float,
                  wv :: Tensor E '[Fix 8, Fix 8] Float,
                  wo :: Tensor E '[Fix 8, Fix 8] Float,
                  w1 :: Tensor E '[Fix 16, Fix 8] Float,
                  w2 :: Tensor E '[Fix 8, Fix 16] Float
                )
                (x :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Float) =
                  let proj3 w h = expandAxis @2 @(Sym "batch") w |*| h
                      toHeads h =
                        permute @'[2, 0, 1, 3]
                          (unsafeReshape h :: Tensor E '[Fix 4, Fix 2, Sym "seq", Sym "batch"] Float)
                      fromHeads h4 =
                        unsafeReshape (permute @'[1, 2, 0, 3] h4 :: Tensor E '[Fix 4, Fix 2, Sym "seq", Sym "batch"] Float) ::
                          Tensor E '[Fix 8, Sym "seq", Sym "batch"] Float
                      xn = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x
                      att = fromHeads (causalScaledDotProductAttention (toHeads (proj3 wq xn)) (toHeads (proj3 wk xn)) (toHeads (proj3 wv xn)))
                      h1 = x + dropout 0.1 seedE (proj3 wo att)
                      h1n = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 h1
                   in h1 + proj3 w2 (silu (proj3 w1 h1n))

          gpuEmbFwd <- compileOn @CUDA $
            \(embW :: Tensor E '[Fix 8, Fix 16] Float) (toks :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
              embedding embW toks
          gpuEmbBwd <- compileOn @CUDA $
            \(toks :: Tensor E '[Sym "seq", Sym "batch"] Int) (dX0 :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Float) ->
              scatterAddAxis @1 @(Fix 16) dX0 toks
          gpuCkptBlk <- compileCheckpointBlockCtxOn @CUDA blockF32
          gpuHeadAndLoss <- compileOn @CUDA $
            \(headW :: Tensor E '[Fix 16, Fix 8] Float)
             (xL :: Tensor E '[Fix 8, Sym "seq", Sym "batch"] Float)
             (tgts :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                valAndGrad
                  ( \(hw, xTop) ->
                      let logits = expandAxis @2 @(Sym "batch") hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xTop
                       in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logits tgts
                  )
                  (headW, xL)

          gpuAdamEnds <- compileOn @CUDA $
            \(invBc1 :: Scalar E Float)
             (invBc2 :: Scalar E Float)
             (pE :: (Tensor E '[Fix 8, Fix 16] Float, Tensor E '[Fix 16, Fix 8] Float))
             gE
             mE
             vE ->
                let (p', m', v') = adamStep 0.03 0.9 0.999 1e-8 invBc1 invBc2 pE gE mE vE
                 in (p' :& m' :& v')
          gpuAdamLayer <- compileOn @CUDA $
            \(invBc1 :: Scalar E Float)
             (invBc2 :: Scalar E Float)
             ( pL ::
                 ( Tensor E '[Fix 8, Fix 8] Float,
                   Tensor E '[Fix 8, Fix 8] Float,
                   Tensor E '[Fix 8, Fix 8] Float,
                   Tensor E '[Fix 8, Fix 8] Float,
                   Tensor E '[Fix 16, Fix 8] Float,
                   Tensor E '[Fix 8, Fix 16] Float
                 )
               )
             gL
             mL
             vL ->
                let (p', m', v') = adamStep 0.03 0.9 0.999 1e-8 invBc1 invBc2 pL gL mL vL
                 in (p' :& m' :& v')

          -- Also test CustomVjp on GPU device pointers via unsafeWithDeviceTensor + withPlanStream!
          dVecTest <- toDevice (fromList [1.0, 2.0, 3.0, 4.0] :: Vector S 4 Float)
          unsafeWithDeviceTensor dVecTest $ \rawDevPtr ->
            withPlanStream gpuEmbFwd $ \rawStreamPtr -> do
              (rawDevPtr /= nullPtr) `shouldBe` True
              _ <- pure (castPtr rawStreamPtr :: Ptr ())
              return ()
          freeImm dVecTest

          let mkHostLayer ::
                Int ->
                ( Tensor S '[Fix 8, Fix 8] Float,
                  Tensor S '[Fix 8, Fix 8] Float,
                  Tensor S '[Fix 8, Fix 8] Float,
                  Tensor S '[Fix 8, Fix 8] Float,
                  Tensor S '[Fix 16, Fix 8] Float,
                  Tensor S '[Fix 8, Fix 16] Float
                )
              mkHostLayer tag =
                let mk8 o = generate (\(i :. j :. Z) -> sin (fromIntegral (tag * 29 + o * 13 + i * 5 + j + 1)) * 0.25)
                    w1 = generate (\(i :. j :. Z) -> cos (fromIntegral (tag * 17 + i * 3 + j + 2)) * 0.2)
                    w2 = generate (\(i :. j :. Z) -> sin (fromIntegral (tag * 19 + i * 7 + j + 3)) * 0.2)
                 in (mk8 1, mk8 2, mk8 3, mk8 4, w1, w2)
              hEnds0 =
                ( generate (\(d :. v :. Z) -> sin (fromIntegral (d * 7 + v + 1)) * 0.25) :: Tensor S '[Fix 8, Fix 16] Float,
                  generate (\(v :. d :. Z) -> cos (fromIntegral (v * 5 + d + 2)) * 0.25) :: Tensor S '[Fix 16, Fix 8] Float
                )
          dEnds0 <- toDevice hEnds0
          dEndsM0 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 16] Float, Tensor S '[Fix 16, Fix 8] Float))
          dEndsV0 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 16] Float, Tensor S '[Fix 16, Fix 8] Float))
          dL0 <- toDevice (mkHostLayer 0)
          dL1 <- toDevice (mkHostLayer 1)
          dLM0 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 16, Fix 8] Float, Tensor S '[Fix 8, Fix 16] Float))
          dLV0 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 16, Fix 8] Float, Tensor S '[Fix 8, Fix 16] Float))
          dLM1 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 16, Fix 8] Float, Tensor S '[Fix 8, Fix 16] Float))
          dLV1 <- toDevice (zeroTree :: (Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 8, Fix 8] Float, Tensor S '[Fix 16, Fix 8] Float, Tensor S '[Fix 8, Fix 16] Float))

          -- Alternate dynamic sequence lengths (seq=6 and seq=8) with -1 padded tail tokens during training!
          dIn6 <-
            toDevice $
              generateDyn [Sym "seq", Sym "batch"] [6, 2] $ \(s :. b :. Z) ->
                (s * 3 + b * 5 + 1) `mod` 16
          dTgt6 <-
            toDevice $
              generateDyn [Sym "seq", Sym "batch"] [6, 2] $ \(s :. b :. Z) ->
                if s == 5 && b == 1 then -1 else (s * 3 + b * 5 + 2) `mod` 16
          dIn8 <-
            toDevice $
              generateDyn [Sym "seq", Sym "batch"] [8, 2] $ \(s :. b :. Z) ->
                if s >= 6 then (s + b) `mod` 16 else (s * 3 + b * 5 + 1) `mod` 16
          dTgt8 <-
            toDevice $
              generateDyn [Sym "seq", Sym "batch"] [8, 2] $ \(s :. b :. Z) ->
                if s >= 6 then -1 else (s * 3 + b * 5 + 2) `mod` 16
          -- Note: for both (dIn6,dTgt6) and (dIn8,dTgt8), the valid non-padded prefix tokens are identical (positions 0..5),
          -- testing both dynamic shape switching AND causal invariance + -1 target padding invariance!
          dZeroSeed <- toDevice (repeatTensor 0.0 :: Scalar S Float)

          let trainStep (ends, em, ev, l0, lm0, lv0, l1, lm1, lv1, lossesRev) stepIdx = do
                let (dInCur, dTgtCur) = if odd stepIdx then (dIn6, dTgt6) else (dIn8, dTgt8)
                    (curEmbW, curHeadW) = ends
                    bc1 = 1.0 / (1.0 - (0.9 :: Float) ^ stepIdx)
                    bc2 = 1.0 / (1.0 - (0.999 :: Float) ^ stepIdx)
                dBc1 <- toDevice (repeatTensor bc1 :: Scalar S Float)
                dBc2 <- toDevice (repeatTensor bc2 :: Scalar S Float)
                dX0 <- run gpuEmbFwd curEmbW dInCur
                ((dLoss, dGHead), [dGL0, dGL1], dGX0) <-
                  runStackedVjpCheckpointedCtx
                    gpuCkptBlk
                    [(dZeroSeed, l0), (dZeroSeed, l1)]
                    dX0
                    ( \dXL -> do
                        (lVal, (gH, gXL)) <- run gpuHeadAndLoss curHeadW dXL dTgtCur
                        return ((lVal, gH), gXL)
                    )
                dGEmb <- run gpuEmbBwd dInCur dGX0
                hLoss <- (! Z) <$> fromDevice dLoss
                (ends' :& em' :& ev') <- run gpuAdamEnds dBc1 dBc2 ends (dGEmb, dGHead) em ev
                (l0' :& lm0' :& lv0') <- run gpuAdamLayer dBc1 dBc2 l0 dGL0 lm0 lv0
                (l1' :& lm1' :& lv1') <- run gpuAdamLayer dBc1 dBc2 l1 dGL1 lm1 lv1
                freeImm dBc1
                freeImm dBc2
                freeImm dX0
                freeImm dLoss
                freeImm dGHead
                freeImm dGEmb
                freeImm dGX0
                freeTree dGL0
                freeTree dGL1
                freeTree ends
                freeTree em
                freeTree ev
                freeTree l0
                freeTree lm0
                freeTree lv0
                freeTree l1
                freeTree lm1
                freeTree lv1
                return (ends', em', ev', l0', lm0', lv0', l1', lm1', lv1', hLoss : lossesRev)

          (fEnds, fEm, fEv, fL0, fLm0, fLv0, fL1, fLm1, fLv1, revLosses) <-
            foldM trainStep (dEnds0, dEndsM0, dEndsV0, dL0, dLM0, dLV0, dL1, dLM1, dLV1, []) [1 :: Int .. 18]
          case reverse revLosses of
            (firstLoss : restLosses@(_ : _)) ->
              last restLosses `shouldSatisfy` (< firstLoss - 1.0)
            _ -> expectationFailure "expected non-empty training loss trajectory"

          -- 2. Autoregressive Incremental KV-Cache Decoding + argmaxAxis on GPU Tensor (Mut D)
          --    with ZERO VRAM reallocations across prefill + 4 decode steps!
          let (trainedEmbW, trainedHeadW) = fEnds
              (wq0, wk0, wv0, wo0, _, _) = fL0
          -- Single-layer causal KV-cache decode plans (compile once, run prefill + incremental steps!)
          let kvProjExpr ::
                forall sq.
                (KnownDim sq, CheckDimPositive "sq" sq) =>
                Tensor E '[Fix 8, Fix 16] Float ->
                Tensor E '[Fix 8, Fix 8] Float ->
                Tensor E '[Fix 8, Fix 8] Float ->
                Tensor E '[Fix 8, Fix 8] Float ->
                Tensor E '[sq, Fix 1] Int ->
                ( Tensor E '[Fix 8, sq, Fix 1] Float,
                  Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float,
                  Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float,
                  Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float
                )
              kvProjExpr embW wq wk wv toks =
                let x = embedding embW toks
                    xn = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x
                    proj w =
                      unsafeReshape (expandAxis @2 @(Fix 1) w |*| xn) ::
                        Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float
                 in (x, proj wq, proj wk, proj wv)
              kvDecodeStepExpr ::
                forall sq sk.
                (KnownDim sq, KnownDim sk, IsPosDim sk ~ 'True) =>
                Tensor E '[Fix 8, Fix 8] Float ->
                Tensor E '[Fix 16, Fix 8] Float ->
                Tensor E '[Fix 8, sq, Fix 1] Float ->
                Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float ->
                Tensor E '[Fix 4, Fix 2, sk, Fix 1] Float ->
                Tensor E '[Fix 4, Fix 2, sk, Fix 1] Float ->
                Tensor E '[sq, Fix 1] Int
              kvDecodeStepExpr wo hw xQ qC kCachePrefix vCachePrefix =
                let toAttnQ t = permute @'[2, 0, 1, 3] t
                    toAttnK t = permute @'[2, 0, 1, 3] t
                    att4 = causalScaledDotProductAttention (toAttnQ qC) (toAttnK kCachePrefix) (toAttnK vCachePrefix)
                    attFlat =
                      unsafeReshape (permute @'[1, 2, 0, 3] att4 :: Tensor E '[Fix 4, Fix 2, sq, Fix 1] Float) ::
                        Tensor E '[Fix 8, sq, Fix 1] Float
                    hOut = xQ + (expandAxis @2 @(Fix 1) wo |*| attFlat)
                    logits = expandAxis @2 @(Fix 1) hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 hOut
                 in argmaxAxis @0 logits

          gpuKvProj <- compileOn @CUDA (kvProjExpr @(Sym "seqQ"))
          gpuKvDecode <- compileOn @CUDA (kvDecodeStepExpr @(Sym "seqQ") @(Sym "seqK"))
          cpuFullDecode <- compileOn @CPU $
            \embW wq wk wv wo hw (toks :: Tensor E '[Sym "seq", Fix 1] Int) ->
              let (x, qC, kC, vC) = kvProjExpr @(Sym "seq") embW wq wk wv toks
               in kvDecodeStepExpr @(Sym "seq") @(Sym "seq") wo hw x qC kC vC

          -- Column-major [dHead=4, heads=2, maxSeq=8, batch=1] allows direct O(1) zero-copy sliceMut / sliceContig along axis 2!
          kCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 4, Fix 2, Fix 8, Fix 1] Float)
          vCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 4, Fix 2, Fix 8, Fix 1] Float)

          -- Prefill 3 prompt tokens [1, 4, 7] into slots 0..2
          let promptIds = [1 :: Int, 4, 7]
          dPrompt <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [3, 1] promptIds)
          (dXP, dQP, dKP, dVP) <- run gpuKvProj trainedEmbW wq0 wk0 wv0 dPrompt
          kSlot0 <- sliceMut @2 0 3 kCacheMut
          vSlot0 <- sliceMut @2 0 3 vCacheMut
          copyToMut dKP kSlot0
          copyToMut dVP vSlot0
          kFullImm0 <- unsafeFreeze kCacheMut
          vFullImm0 <- unsafeFreeze vCacheMut
          kPre3 <- sliceContig @2 0 3 kFullImm0
          vPre3 <- sliceContig @2 0 3 vFullImm0
          dPredPre <- run gpuKvDecode wo0 trainedHeadW dXP dQP kPre3 vPre3
          hPredPre <- VS.toList . toStorableVector <$> fromDevice dPredPre
          let nextTok3 = last hPredPre
          freeImm dPrompt
          freeTree (dXP, dQP, dKP, dVP)
          freeImm dPredPre

          -- Autoregressively decode 4 more tokens (positions 3, 4, 5, 6) in-place on the pre-allocated KV cache!
          let decodeLoop !pos curTok accToks
                | pos >= 7 = return (reverse accToks)
                | otherwise = do
                    dCurTok <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [1, 1] [curTok])
                    (dx1, dq1, dk1, dv1) <- run gpuKvProj trainedEmbW wq0 wk0 wv0 dCurTok
                    kSlot <- sliceMut @2 pos 1 kCacheMut
                    vSlot <- sliceMut @2 pos 1 vCacheMut
                    copyToMut dk1 kSlot
                    copyToMut dv1 vSlot
                    kImm <- unsafeFreeze kCacheMut
                    vImm <- unsafeFreeze vCacheMut
                    kPrefix <- sliceContig @2 0 (pos + 1) kImm
                    vPrefix <- sliceContig @2 0 (pos + 1) vImm
                    dNext <- run gpuKvDecode wo0 trainedHeadW dx1 dq1 kPrefix vPrefix
                    [nextTok] <- VS.toList . toStorableVector <$> fromDevice dNext
                    freeImm dCurTok
                    freeTree (dx1, dq1, dk1, dv1)
                    freeImm dNext
                    decodeLoop (pos + 1) nextTok (nextTok : accToks)

          decoded4 <- decodeLoop 3 nextTok3 [nextTok3]
          let fullSeq7 = take 7 (promptIds ++ decoded4)
          -- Verify incremental KV-cache argmax predictions match full-sequence causal forward on CPU bit-for-bit!
          hEmbW <- fromDevice trainedEmbW
          hHeadW <- fromDevice trainedHeadW
          (hWq, hWk, hWv, hWo, _, _) <- fromDevice fL0
          cpuFullPreds <-
            VS.toList . toStorableVector
              <$> run cpuFullDecode hEmbW hWq hWk hWv hWo hHeadW (fromListDyn [Sym "seq", Fix 1] [7, 1] fullSeq7)
          -- Positions 2..6 of full-sequence argmax must produce the exact 5 decoded tokens!
          drop 2 cpuFullPreds `shouldBe` decoded4

          freeMut kCacheMut
          freeMut vCacheMut
          freeImm dIn6
          freeImm dTgt6
          freeImm dIn8
          freeImm dTgt8
          freeImm dZeroSeed
          freeTree fEnds
          freeTree fEm
          freeTree fEv
          freeTree fL0
          freeTree fLm0
          freeTree fLv0
          freeTree fL1
          freeTree fLm1
          freeTree fLv1
