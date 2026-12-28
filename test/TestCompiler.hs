{-# LANGUAGE RequiredTypeArguments #-}

module TestCompiler
  ( testCompiler,
  )
where

import Control.Concurrent (forkIO)
import Control.Concurrent.MVar (newEmptyMVar, putMVar, takeMVar)
import Control.Exception (evaluate)
import Control.Monad (forM, forM_, replicateM, unless)
import qualified Data.IntMap.Strict as IM
import Data.List (isInfixOf)
import Data.Tensor
import Data.Tensor.Compiler
import Data.Tensor.Shape (staticDimsU)
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Tensor.Source.Vector as VT
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import GHC.Float (castDoubleToWord64, castFloatToWord32)
import GHC.TypeLits (KnownNat)
import Test.Hspec

input :: (Shape sh) => Int -> Tensor E sh e
input k = fst (mkSymbolicInputs k)

input0, input1, input2, input3 :: (Shape sh) => Tensor E sh e
input0 = input 0
input1 = input 1
input2 = input 2
input3 = input 3

refMatMul ::
  forall m p n e.
  (KnownNat m, KnownNat p, KnownNat n, Num e, VS.Storable e) =>
  Matrix S m p e ->
  Matrix S p n e ->
  Matrix S m n e
refMatMul a b =
  let pVal = natInt p
   in generate $ \(i :. j :. Z) ->
        sum [(a ! (i :. k :. Z)) * (b ! (k :. j :. Z)) | k <- [0 .. pVal - 1]]

refTranspose ::
  (KnownNat m, KnownNat n, VS.Storable e) =>
  Matrix S m n e ->
  Matrix S n m e
refTranspose m = generate $ \(i :. j :. Z) -> m ! (j :. i :. Z)

shouldMatchS ::
  (Shape sh, VS.Storable e, Real e, Show e) =>
  Double ->
  Tensor S sh e ->
  Tensor S sh e ->
  Expectation
shouldMatchS tol got expected = do
  let gList = VS.toList (toStorableVector got)
      eList = VS.toList (toStorableVector expected)
  length gList `shouldBe` length eList
  let maxDiff = maximum (0 : zipWith (\a b -> abs (realToFrac a - realToFrac b)) gList eList)
  maxDiff `shouldSatisfy` (<= tol)

sigmoid :: Floating a => a -> a
sigmoid x = 1 / (1 + exp (-x))

sigmoid' :: Floating a => a -> a
sigmoid' x =
  let s = sigmoid x
   in s * (1 - s)

countSubstr :: String -> String -> Int
countSubstr needle = go
  where
    nLen = length needle
    go [] = 0
    go s@(_ : xs)
      | take nLen s == needle = 1 + go (drop nLen s)
      | otherwise = go xs

testCompiler :: Spec
testCompiler = do
  describe "Symbolic (Tensor E) & Optimizer" $ do
    it "eliminates double transpose" $ do
      let expr :: Matrix E 8 6 Float
          expr = transpose (transpose input0)
          (optG, _, stats) = optimizeGraph (lowerTensor expr)
      statsAlgebraicRewrites stats `shouldSatisfy` (>= 1)
      statsOptNodes stats `shouldBe` 1
      length (gNodes optG) `shouldBe` 1

    it "fuses transpose into MatMul BLAS flags" $ do
      let expr :: Matrix E 16 12 Float
          expr = transpose (input0 :: Matrix E 8 16 Float) |*| transpose (input1 :: Matrix E 12 8 Float)
          (optG, _, stats) = optimizeGraph (lowerTensor expr)
      statsTransposeGemmFusions stats `shouldBe` 2
      length (gNodes optG) `shouldBe` 3
      let hasView = any (\n -> case nodeOp n of OpView {} -> True; _ -> False) (gNodes optG)
      hasView `shouldBe` False

    it "fuses multi-operator elementwise chain (including 25-step deep chain)" $ do
      let a = input0 :: Matrix E 32 32 Float
          b = input1 :: Matrix E 32 32 Float
          c = input2 :: Matrix E 32 32 Float
          expr :: Matrix E 32 32 Float
          expr = mapTensor sigmoid (((a |-| b) |⊙| (2.5 .*| c)) |+| oneTensor)
          (optG, plan, stats) = optimizeGraph (lowerTensor expr)
      statsElementwiseFusions stats `shouldSatisfy` (>= 4)
      length (gNodes optG) `shouldBe` 4
      mpSlotSizes plan `shouldBe` []
      mpOutputNeedsCopy plan `shouldBe` False

      let deepExpr :: Vector E 16 Float
          deepExpr = iterate (mapTensor (\v -> v * 1.01 + 0.5)) input0 !! 25
          (optDeep, _, _) = optimizeGraph (lowerTensor deepExpr)
      length (gNodes optDeep) `shouldBe` 2

    it "fuses 15-step multi-use sigmoid' chain linearly via ANF ScalarBlock (no exponential blowup)" $ do
      let deepSig :: Vector E 16 Double
          deepSig = iterate (mapTensor sigmoid') input0 !! 15
          (optG, plan, _) = optimizeGraph (lowerTensor deepSig)
      length (gNodes optG) `shouldBe` 2
      mpSlotSizes plan `shouldBe` []
      let srcC = emitCGraph optG plan
      countSubstr "exp(" srcC `shouldBe` 15

      let v :: Vector S 16 Double
          v = generate (\(i :. Z) -> fromIntegral i * 0.1 - 0.7)
          ref :: Vector S 16 Double
          ref = generate (\ix -> iterate sigmoid' (v ! ix) !! 15)
      planRun <- compile (\x -> iterate (mapTensor sigmoid') x !! 15)
      got <- run planRun v
      shouldMatchS 1e-12 got ref

    it "fuses broadcastRow, broadcastCol, and broadcastScalar with zero broadcast scratch buffers" $ do
      let expr :: Matrix E 17 12 Float
          expr =
            mapTensor sigmoid $
              ((input0 :: Matrix E 17 8 Float) |*| transpose (input1 :: Matrix E 12 8 Float))
                |+| broadcastRow (input2 :: Vector E 12 Float)
          (optG, plan, _) = optimizeGraph (lowerTensor expr)
      let hasView = any (\n -> case nodeOp n of OpView {} -> True; _ -> False) (gNodes optG)
      hasView `shouldBe` False
      -- Only 1 scratch slot needed (for the MatMul output); broadcastRow adds 0 scratch slots
      length (mpSlotSizes plan) `shouldBe` 1

      let normExpr :: Vector E 8 Double -> Vector E 8 Double
          normExpr v = v |/| broadcastScalar (sumAll v)
      planNorm <- compile normExpr
      let vIn :: Vector S 8 Double
          vIn = fromList [1 .. 8]
          s = sum [1 .. 8 :: Double]
          refNorm :: Vector S 8 Double
          refNorm = generate (\(i :. Z) -> fromIntegral (i + 1) / s)
      gotNorm <- run planNorm vIn
      shouldMatchS 1e-12 gotNorm refNorm

    it "prunes dead constants during DCE and deduplicates shared constTensor for CSE" $ do
      let deadConst = repeatTensor 42 :: Vector S 8 Float
          exprFloat :: Vector E 8 Float
          exprFloat = (0 .*| constTensor deadConst) |+| (input0 :: Vector E 8 Float)
          (optDefault, _, _) = optimizeGraph (lowerTensor exprFloat)
          (optStrict, _, _) = optimizeGraphWith strictConfig (lowerTensor exprFloat)
          (optFast, _, _) = optimizeGraphWith fastConfig (lowerTensor exprFloat)
          -- Orthogonal MathFlags: enabling only ignoreSignedZeros folds x + 0 but NOT 0 * x
          noSzCfg = setMath strictMath {ignoreSignedZeros = True} strictConfig
          (optNoSz, _, _) = optimizeGraphWith noSzCfg (lowerTensor exprFloat)
      -- Both defaultConfig (balancedMath) and strictConfig preserve float 0 * x (NaN/Inf/-0.0)
      length (gConsts optDefault) `shouldBe` 1
      length (gConsts optStrict) `shouldBe` 1
      length (gConsts optNoSz) `shouldBe` 1
      -- Only fastConfig (all of ignoreNaNs && ignoreInfs && ignoreSignedZeros) folds 0 * x -> 0
      gConsts optFast `shouldBe` []
      length (gNodes optFast) `shouldBe` 1

      -- Verify orthogonal ignoreSignedZeros folds x + 0 -> x even without ignoreNaNs/ignoreInfs
      let addZeroExpr :: Vector E 8 Float
          addZeroExpr = mapTensor (\x -> x + lit 0) (input0 :: Vector E 8 Float)
          (optAddDefault, _, _) = optimizeGraph (lowerTensor addZeroExpr)
          (optAddNoSz, _, _) = optimizeGraphWith noSzCfg (lowerTensor addZeroExpr)
      length (gNodes optAddDefault) `shouldBe` 2
      length (gNodes optAddNoSz) `shouldBe` 1

      -- Integer (I64) 0 * x -> 0 and 0 + x -> x are exact even in strictConfig
      let deadConstInt = repeatTensor 42 :: Vector S 8 Int
          exprInt :: Vector E 8 Int
          exprInt = (0 .*| constTensor deadConstInt) |+| (input0 :: Vector E 8 Int)
          (optInt, _, _) = optimizeGraphWith strictConfig (lowerTensor exprInt)
      gConsts optInt `shouldBe` []
      length (gNodes optInt) `shouldBe` 1

      -- Unused let-bound constant is always pruned by DCE in strictConfig
      let unusedLet :: Vector E 8 Float
          unusedLet = letTensor (constTensor deadConst) (\_ -> input0)
          (optUnused, _, _) = optimizeGraphWith strictConfig (lowerTensor unusedLet)
      gConsts optUnused `shouldBe` []
      length (gNodes optUnused) `shouldBe` 1

      let wMat = repeatTensor 0.25 :: Matrix S 16 16 Float
          x = input0 :: Matrix E 16 16 Float
          w = constTensor wMat
          sharedConstExpr :: Matrix E 16 16 Float
          sharedConstExpr = (x |*| w) |+| mapTensor sigmoid (x |*| w)
          (optShared, _, _) = optimizeGraph (lowerTensor sharedConstExpr)
          contracts = length [n | n <- gNodes optShared, case nodeOp n of OpContract {} -> True; _ -> False]
      length (gConsts optShared) `shouldBe` 1
      contracts `shouldBe` 1

    it "preserves sharing via letTensor and CSE" $ do
      let x = input0 :: Matrix E 16 16 Float
          w = input1 :: Matrix E 16 16 Float
          exprCse :: Matrix E 16 16 Float
          exprCse = (x |*| w) |+| mapTensor sigmoid (x |*| w)
          (optCse, _, _) = optimizeGraph (lowerTensor exprCse)
          contracts = length [n | n <- gNodes optCse, case nodeOp n of OpContract {} -> True; _ -> False]
      contracts `shouldBe` 1

      let exprLet :: Matrix E 16 16 Float
          exprLet = letTensor (x |*| w) $ \z -> (z |⊙| mapTensor sigmoid' z) |+| z
          (optLet, _, _) = optimizeGraph (lowerTensor exprLet)
          contractsLet = length [n | n <- gNodes optLet, case nodeOp n of OpContract {} -> True; _ -> False]
      contractsLet `shouldBe` 1

      -- Local CSE shares sigmoid(z) across both (sigmoid z - y) and sigmoid' z -> 1 expf call!
      let bwdExpr :: Matrix E 16 16 Float
          bwdExpr =
            letTensor (input0 :: Matrix E 16 16 Float) $ \z ->
              (mapTensor sigmoid z |-| (input1 :: Matrix E 16 16 Float)) |⊙| mapTensor sigmoid' z
          srcBwd = emitC bwdExpr
      countSubstr "expf(" srcBwd `shouldBe` 1

    it "reuses static scratch buffer slots across deep sequential pipelines" $ do
      let x = input0 :: Matrix E 16 16 Float
          w1 = input1 :: Matrix E 16 16 Float
          w2 = input2 :: Matrix E 16 16 Float
          w3 = input3 :: Matrix E 16 16 Float
          h1 = mapTensor sigmoid (x |*| w1)
          h2 = mapTensor sigmoid (h1 |*| w2)
          h3 = mapTensor sigmoid (h2 |*| w3)
          (_, plan, stats) = optimizeGraph (lowerTensor h3)
      statsScratchSlots stats `shouldSatisfy` (< statsNaiveScratchSlots stats)
      length (mpSlotSizes plan) `shouldSatisfy` (<= 2)

    it "verifies IndexLayout algebra composition laws exhaustively against evalLayout" $ do
      -- Verify Data.Tensor.Source.Layout and Data.Tensor.Compiler.Layout.IndexLayout coexist cleanly
      let _srcOrder :: Layout
          _srcOrder = RowMajor
          checkCompose :: String -> IndexLayout -> IndexLayout -> Expectation
          checkCompose label innerLay outerLay =
            case composeLayout innerLay outerLay of
              Nothing -> expectationFailure (label ++ ": expected Just composition")
              Just comp ->
                forM_ [0 .. layoutSize outerLay - 1] $ \i ->
                  evalLayout comp i `shouldBe` evalLayout innerLay (evalLayout outerLay i)
      checkCompose "transpose.transpose" (transposeLayout 5 7) (transposeLayout 7 5)
      checkCompose "row.transpose" (transposeLayout 5 7) (rowLayout 3 7 5)
      checkCompose "col.transpose" (transposeLayout 5 7) (colLayout 2 7 5)
      checkCompose "diag.transpose" (transposeLayout 6 6) (diagLayout 6)
      checkCompose "diag.broadcastRow" (broadcastRowLayout 6 6) (diagLayout 6)
      checkCompose "diag.broadcastCol" (broadcastColLayout 6 6) (diagLayout 6)
      checkCompose "transpose.broadcastRow" (broadcastRowLayout 4 6) (transposeLayout 4 6)
      checkCompose "reshape.broadcastRow" (broadcastRowLayout 3 5) (idLayout [15])
      checkCompose "slice2D" (sliceAxisLayout [8, 9] 0 2 4) (sliceAxisLayout [4, 9] 1 3 5)
      checkCompose "transpose.slice2D" (sliceAxisLayout [8, 9] 0 2 4) (transposeLayout 4 9)
      checkCompose "permute3D.inv" (permuteLayout [2, 3, 4] [2, 0, 1]) (permuteLayout [4, 2, 3] [1, 2, 0])

      -- Algebraic identities collapse to single-node / zero-scratch graphs
      let diagBcast :: Vector E 6 Float
          diagBcast = diagonal (broadcastRow (input0 :: Vector E 6 Float))
          (optDiagB, _, _) = optimizeGraph (lowerTensor diagBcast)
      length (gNodes optDiagB) `shouldBe` 1

      -- reshape over broadcastRow fuses directly into downstream mapTensor with 0 scratch!
      let bcastReshape :: Vector E 15 Double
          bcastReshape = mapTensor (* 2) (reshape (broadcastRow (input0 :: Vector E 5 Double) :: Matrix E 3 5 Double))
          (optBR, planBR, _) = optimizeGraph (lowerTensor bcastReshape)
      length (gNodes optBR) `shouldBe` 2
      mpSlotSizes planBR `shouldBe` []

      -- transpose + elementwise fuses with 0 scratch
      let transAdd :: Matrix E 6 4 Float
          transAdd = transpose (input0 :: Matrix E 4 6 Float) |+| (input1 :: Matrix E 6 4 Float)
          (optTA, planTA, _) = optimizeGraph (lowerTensor transAdd)
      length (gNodes optTA) `shouldBe` 3
      mpSlotSizes planTA `shouldBe` []

      -- Map-View-Reduce fusion: trace, normSq, dot, and sumAxis(map) all need 0 scratch!
      let (optTr, planTr, _) = optimizeGraph (lowerTensor (trace (input0 :: Matrix E 8 8 Float)))
          (optNs, planNs, _) = optimizeGraph (lowerTensor (normSq (input0 :: Vector E 16 Float)))
          (optDt, planDt, _) = optimizeGraph (lowerTensor ((input0 :: Vector E 16 Float) |⋅| (input1 :: Vector E 16 Float)))
          (optAx, planAx, _) = optimizeGraph (lowerTensor (sumAxis @0 (mapTensor (\x -> x * x) (input0 :: Matrix E 8 6 Float))))
      length (gNodes optTr) `shouldBe` 2
      mpSlotSizes planTr `shouldBe` []
      length (gNodes optNs) `shouldBe` 2
      mpSlotSizes planNs `shouldBe` []
      length (gNodes optDt) `shouldBe` 3
      mpSlotSizes planDt `shouldBe` []
      length (gNodes optAx) `shouldBe` 2
      mpSlotSizes planAx `shouldBe` []

      -- Contract epilogue fusion (w - rate * (e^T * a)) and in-place (A*B + C*D): 0 scratch!
      let updW :: Matrix E 8 6 Float
          updW = (input0 :: Matrix E 8 6 Float) |-| (0.1 .*| (transpose (input1 :: Matrix E 12 8 Float) |*| (input2 :: Matrix E 12 6 Float)))
          (optUpdW, planUpdW, _) = optimizeGraph (lowerTensor updW)
      length (gNodes optUpdW) `shouldBe` 4
      mpSlotSizes planUpdW `shouldBe` []

      let sumGemm :: Matrix E 8 8 Float
          sumGemm = ((input0 :: Matrix E 8 6 Float) |*| (input1 :: Matrix E 6 8 Float)) |+| ((input2 :: Matrix E 8 6 Float) |*| (input3 :: Matrix E 6 8 Float))
          (optSG, planSG, _) = optimizeGraph (lowerTensor sumGemm)
      length (gNodes optSG) `shouldBe` 6
      mpSlotSizes planSG `shouldBe` []

      -- Outer product (K == 1) degenerates to fused OpMapReduce with 0 scratch and 0 OpContract!
      let outerAdd :: Matrix E 8 6 Float
          outerAdd = outer (input0 :: Vector E 8 Float) (input1 :: Vector E 6 Float) |+| (input2 :: Matrix E 8 6 Float)
          (optOA, planOA, _) = optimizeGraph (lowerTensor outerAdd)
      length (gNodes optOA) `shouldBe` 4
      mpSlotSizes planOA `shouldBe` []
      any (\n -> case nodeOp n of OpContract {} -> True; _ -> False) (gNodes optOA) `shouldBe` False

      -- Zero-copy 2D submatrix slice directly into GEMM: 0 scratch!
      let sliceGemm :: Matrix E 4 5 Float
          sliceGemm = slice2D @2 @4 @1 @6 (input0 :: Matrix E 10 10 Float) |*| slice2D @1 @6 @2 @5 (input1 :: Matrix E 9 9 Float)
          (optSlG, planSlG, _) = optimizeGraph (lowerTensor sliceGemm)
      length (gNodes optSlG) `shouldBe` 3
      mpSlotSizes planSlG `shouldBe` []

    it "applies MathFlags-guarded E-Graph equality saturation and Backend CostModel extraction" $ do
      -- 1. Matrix chain reassociation: (64x64 * 64x64) * 64x4 -> 64x64 * (64x64 * 64x4)
      --    Reduces scratch from 4096 -> 256 and FLOPs by 8.5x in balancedConfig, strictly preserved in strictConfig!
      let chainR :: Matrix E 64 4 Float
          chainR = ((input0 :: Matrix E 64 64 Float) |*| (input1 :: Matrix E 64 64 Float)) |*| (input2 :: Matrix E 64 4 Float)
          (_, planRBal, statsRBal) = optimizeGraphWith balancedConfig (lowerTensor chainR)
          (_, planRStrict, statsRStrict) = optimizeGraphWith strictConfig (lowerTensor chainR)
      statsEGraphRewrites statsRBal `shouldSatisfy` (>= 1)
      mpSlotSizes planRBal `shouldBe` [256]
      statsEGraphRewrites statsRStrict `shouldBe` 0
      mpSlotSizes planRStrict `shouldBe` [4096]

      -- Symmetric left reassociation: 4x64 * (64x64 * 64x64) -> (4x64 * 64x64) * 64x64
      let chainL :: Matrix E 4 64 Float
          chainL = (input0 :: Matrix E 4 64 Float) |*| ((input1 :: Matrix E 64 64 Float) |*| (input2 :: Matrix E 64 64 Float))
          (_, planLBal, statsLBal) = optimizeGraphWith balancedConfig (lowerTensor chainL)
      statsEGraphRewrites statsLBal `shouldSatisfy` (>= 1)
      mpSlotSizes planLBal `shouldBe` [256]

      -- 2. Horizontal GEMM factoring: (A*B) + (A*C) -> A*(B + C) (2 GEMMs -> 1 GEMM!)
      let distL :: Matrix E 32 32 Float
          distL =
            ((input0 :: Matrix E 32 32 Float) |*| (input1 :: Matrix E 32 32 Float))
              |+| ((input0 :: Matrix E 32 32 Float) |*| (input2 :: Matrix E 32 32 Float))
          (optDistL, _, statsDistL) = optimizeGraphWith balancedConfig (lowerTensor distL)
          (optDistLStrict, _, _) = optimizeGraphWith strictConfig (lowerTensor distL)
      statsEGraphRewrites statsDistL `shouldSatisfy` (>= 1)
      length [n | n <- gNodes optDistL, case nodeOp n of OpContract {} -> True; _ -> False] `shouldBe` 1
      length [n | n <- gNodes optDistLStrict, case nodeOp n of OpContract {} -> True; _ -> False] `shouldBe` 2

      let distR :: Matrix E 32 32 Float
          distR =
            ((input0 :: Matrix E 32 32 Float) |*| (input2 :: Matrix E 32 32 Float))
              |-| ((input1 :: Matrix E 32 32 Float) |*| (input2 :: Matrix E 32 32 Float))
          (optDistR, _, _) = optimizeGraphWith balancedConfig (lowerTensor distR)
      length [n | n <- gNodes optDistR, case nodeOp n of OpContract {} -> True; _ -> False] `shouldBe` 1

      -- 3. Attention scale hoisting: (0.125 .*| Q) |*| transpose K -> 1 OpContract with ctAlpha=0.125, 0 scratch!
      let attnScale :: Matrix E 32 32 Float
          attnScale = (0.125 .*| (input0 :: Matrix E 32 16 Float)) |*| transpose (input1 :: Matrix E 32 16 Float)
          (optAttn, planAttn, statsAttn) = optimizeGraphWith balancedConfig (lowerTensor attnScale)
      statsEGraphRewrites statsAttn `shouldSatisfy` (>= 1)
      length (gNodes optAttn) `shouldBe` 3
      mpSlotSizes planAttn `shouldBe` []

      -- 4. IEEE-754 exact power-of-two division -> multiply even in strictConfig; exp(a)*exp(b) in fastConfig
      let divPow2 :: Vector E 8 Float
          divPow2 = mapTensor (\x -> x / lit 4.0) input0
          srcDivPow2 = emitCWith strictConfig divPow2
      srcDivPow2 `shouldSatisfy` ("* 0.25f" `isInfixOf`)
      srcDivPow2 `shouldSatisfy` (not . ("/ 4.0f" `isInfixOf`))

      let expMul :: Vector E 8 Float
          expMul = mapTensor exp (input0 :: Vector E 8 Float) |⊙| mapTensor exp (input1 :: Vector E 8 Float)
      countSubstr "expf(" (emitCWith fastConfig expMul) `shouldBe` 1
      countSubstr "expf(" (emitCWith balancedConfig expMul) `shouldBe` 2

      -- 5. Backend-differentiated CostModel extraction on Softmax diamond:
      --    CPU keeps CSE (caches exp vector in scratch); CUDA recomputes exp in registers to drop full-vector scratch!
      let smDiamond :: Vector E 256 Double
          smDiamond =
            letTensor (mapTensor exp (input0 :: Vector E 256 Double)) $ \ex ->
              ex |/| broadcastScalar (sumAll ex)
          (_, mpCpu, _) = optimizeGraphWithCost balancedConfig cpuCostModel (lowerTensor smDiamond)
          (_, mpCuda, _) = optimizeGraphWithCost balancedConfig cudaCostModel (lowerTensor smDiamond)
      maximum (0 : mpSlotSizes mpCpu) `shouldBe` 256
      maximum (0 : mpSlotSizes mpCuda) `shouldBe` 1

  describe "CPU JIT + OpenBLAS Correctness & Safety" $ do
    it "enforces exact fromList lengths across S/U/V and supports fromListWith (ColMajor/RowMajor) and fromLists" $ do
      evaluate (fromList [1, 2] :: Vector S 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 .. 6] :: Vector S 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 ..] :: Vector S 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1, 2] :: Vector UT.U 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 .. 6] :: Vector UT.U 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 ..] :: Vector UT.U 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1, 2] :: Vector VT.V 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 .. 6] :: Vector VT.V 4 Float) `shouldThrow` anyErrorCall
      evaluate (fromList [1 ..] :: Vector VT.V 4 Float) `shouldThrow` anyErrorCall

      let rm :: Matrix S 2 3 Int
          rm = fromListWith RowMajor [1, 2, 3, 4, 5, 6]
          nested :: Matrix S 2 3 Int
          nested = fromLists [[1, 2, 3], [4, 5, 6]]
          cm :: Matrix S 2 3 Int
          cm = fromListWith ColMajor [1, 4, 2, 5, 3, 6]
      (rm ! (0 :. 0 :. Z)) `shouldBe` 1
      (rm ! (0 :. 2 :. Z)) `shouldBe` 3
      (rm ! (1 :. 0 :. Z)) `shouldBe` 4
      (rm ! (1 :. 2 :. Z)) `shouldBe` 6
      VS.toList (toStorableVector nested) `shouldBe` VS.toList (toStorableVector rm)
      VS.toList (toStorableVector cm) `shouldBe` VS.toList (toStorableVector rm)

      -- N-dimensional RowMajor support (3D: 2 x 3 x 4)
      let rm3d :: Tensor S '[2, 3, 4] Int
          rm3d = fromListWith RowMajor [0 .. 23]
      (rm3d ! (0 :. 0 :. 0 :. Z)) `shouldBe` 0
      (rm3d ! (0 :. 1 :. 2 :. Z)) `shouldBe` 6
      (rm3d ! (1 :. 2 :. 3 :. Z)) `shouldBe` 23

    it "computes exact Int (I64) MatMul, maxScalar, signum, and >2^53 literals" $ do
      let m :: Matrix S 3 4 Int
          m = fromList [0 .. 11]
          ref = refMatMul m (refTranspose m)
      got <- compute (constTensor m |*| transpose (constTensor m))
      shouldMatchS 0 got ref

      let big1 = 100000000000000001 :: Int
          big2 = 100000000000000003 :: Int
          v :: Vector S 2 Int
          v = fromList [big1, big2]
      planMax <- compile $ \x -> mapTensor (\a -> maxScalar a (lit big1 + 1)) x
      gotMax <- run planMax v
      VS.toList (toStorableVector gotMax) `shouldBe` [big1 + 1, big2]

      let vs :: Vector S 3 Double
          vs = fromList [-2.5, 0.0, 3.5]
      planSig <- compile $ \x -> mapTensor (\a -> signum (exp a - 1)) x
      countSubstr "exp(" (planSource planSig) `shouldBe` 1
      gotSig <- run planSig vs
      shouldMatchS 1e-12 gotSig (fromList [-1.0, 0.0, 1.0])

    it "folds Float vs Double constants at native precision and preserves NaN/Inf/-0.0 in balancedMath & strictMath" $ do
      -- Float precision: (2^24 + 1) - 2^24 == 0 in Float, == 1 in Double
      let f32Expr :: Vector E 1 Float
          f32Expr = mapTensor (\_ -> (lit 16777216 + lit 1) - lit 16777216) (zeroTensor :: Vector E 1 Float)
          f64Expr :: Vector E 1 Double
          f64Expr = mapTensor (\_ -> (lit 16777216 + lit 1) - lit 16777216) (zeroTensor :: Vector E 1 Double)
      gotF32 <- compute f32Expr
      gotF64 <- compute f64Expr
      VS.toList (toStorableVector gotF32) `shouldBe` [0.0 :: Float]
      VS.toList (toStorableVector gotF64) `shouldBe` [1.0 :: Double]

      -- Both defaultConfig (balancedMath) and strictConfig preserve NaN, Infinity, and signed zero for x * 0
      let specialIn :: Vector S 5 Float
          specialIn = fromList [0 / 0, 1 / 0, -(1 / 0), -3.0, 3.0]
      forM_ [strictConfig, balancedConfig] $ \cfg -> do
        planMulZero <- compileWith cfg (\x -> mapTensor (\a -> a * lit 0) (x :: Vector E 5 Float))
        got <- run planMulZero specialIn
        case VS.toList (toStorableVector got) of
          [rNan, rPosInf, rNegInf, rNeg, rPos] -> do
            isNaN rNan `shouldBe` True
            isNaN rPosInf `shouldBe` True
            isNaN rNegInf `shouldBe` True
            (rNeg == 0 && isNegativeZero rNeg) `shouldBe` True
            (rPos == 0 && not (isNegativeZero rPos)) `shouldBe` True
          other -> expectationFailure ("unexpected result length: " ++ show (length other))

      -- Both strictConfig and balancedConfig preserve signed-zero semantics for x + 0 and 0 - x
      let zeroIn :: Vector S 2 Float
          zeroIn = fromList [-0.0, 0.0]
      forM_ [strictConfig, balancedConfig] $ \cfg -> do
        planAddZero <- compileWith cfg (\x -> mapTensor (\a -> a + lit 0) (x :: Vector E 2 Float))
        gotAddZero <- run planAddZero zeroIn
        map isNegativeZero (VS.toList (toStorableVector gotAddZero)) `shouldBe` [False, False]

        planSubFromZero <- compileWith cfg (\x -> mapTensor (\a -> lit 0 - a) (x :: Vector E 2 Float))
        gotSubFromZero <- run planSubFromZero zeroIn
        map isNegativeZero (VS.toList (toStorableVector gotSubFromZero)) `shouldBe` [False, False]

      -- fastConfig explicitly enables algebraic zero folding
      planMulZeroFast <- compileWith fastConfig (\x -> mapTensor (\a -> a * lit 0) (x :: Vector E 5 Float))
      length (gNodes (planGraph planMulZeroFast)) `shouldBe` 1
      gotFast <- run planMulZeroFast specialIn
      VS.toList (toStorableVector gotFast) `shouldBe` [0, 0, 0, 0, 0]

    it "prevents FMA contraction in strictConfig for Float and Double" $ do
      let a32 :: Float
          a32 = 1.0 + 2 ** (-23)
          c32 = -(a32 * a32)
      planFma32 <-
        compileWith strictConfig $ \(x :: Vector E 4 Float) y z ->
          (x |⊙| y) |+| z
      gotFma32 <- run planFma32 (repeatTensor a32) (repeatTensor a32) (repeatTensor c32)
      VS.toList (toStorableVector gotFma32) `shouldBe` replicate 4 0.0

      let a64 :: Double
          a64 = 1.0 + 2 ** (-52)
          c64 = -(a64 * a64)
      planFma64 <-
        compileWith strictConfig $ \(x :: Vector E 4 Double) y z ->
          (x |⊙| y) |+| z
      gotFma64 <- run planFma64 (repeatTensor a64) (repeatTensor a64) (repeatTensor c64)
      VS.toList (toStorableVector gotFma64) `shouldBe` replicate 4 0.0

    it "supports strict sequential sumAll (strictConfig) and deterministic parallel pairwise sumAll (balancedMath)" $ do
      -- Left-to-right in Float under strictConfig: ((((16777216 + 1) + ...) - 16777216) == 0.0
      let cancelVec :: Vector S 9 Float
          cancelVec = fromList [16777216, 1, 1, 1, 1, 1, 1, 1, -16777216]
      planSumStrict <- compileWith strictConfig (\(x :: Vector E 9 Float) -> sumAll x)
      gotSumStrict <- run planSumStrict cancelVec
      VS.toList (toStorableVector gotSumStrict) `shouldBe` [0.0 :: Float]

      -- Balanced default uses deterministic fixed-block + fixed-8-way + pairwise tree:
      -- preserves NaN, handles odd sizes (> BLK = 1024), and handles large parallel arrays (>= 16 blocks)
      planSumOdd <- compileWith balancedConfig (\(x :: Vector E 2053 Float) -> sumAll x)
      planSource planSumOdd `shouldSatisfy` ("htensor_sum_det_f32" `isInfixOf`)
      let oddVec :: Vector S 2053 Float
          oddVec = generate (\(i :. Z) -> fromIntegral ((i `mod` 7) + 1) * 0.25)
          oddRef :: Float
          oddRef = sum [fromIntegral ((i `mod` 7) + 1) * 0.25 | i <- [0 :: Int .. 2052]]
      gotOdd1 <- run planSumOdd oddVec
      gotOdd2 <- run planSumOdd oddVec
      castFloatToWord32 (gotOdd1 ! Z) `shouldBe` castFloatToWord32 (gotOdd2 ! Z)
      abs (gotOdd1 ! Z - oddRef) `shouldSatisfy` (<= 1e-4)

      -- Large 65536-element array (64 blocks -> triggers OpenMP parallel block loop + pairwise merge)
      planSumBig <- compileWith balancedConfig (\(x :: Vector E 65536 Float) -> sumAll x)
      let bigVec :: Vector S 65536 Float
          bigVec = repeatTensor 0.1
      gotBig1 <- run planSumBig bigVec
      gotBig2 <- run planSumBig bigVec
      -- Exact bit-level determinism across runs
      castFloatToWord32 (gotBig1 ! Z) `shouldBe` castFloatToWord32 (gotBig2 ! Z)
      -- Pairwise summation accuracy is dramatically better than naive sequential O(N*eps) drift!
      abs (realToFrac (gotBig1 ! Z) - (6553.6 :: Double)) `shouldSatisfy` (<= 1e-2)

      -- NaN propagation in deterministic pairwise sumAll
      let nanVec :: Vector S 2053 Float
          nanVec = generate (\(i :. Z) -> if i == 1500 then 0 / 0 else 1.0)
      gotNanSum <- run planSumOdd nanVec
      isNaN (gotNanSum ! Z) `shouldBe` True

    it "preserves Float overflow/underflow, NaN/Inf/-0.0 signum, fmax/fmin, and signed-zero CSE" $ do
      -- Float overflow/underflow must happen in Float, not Double
      gotOv <- compute (mapTensor (\_ -> (lit (1e20 :: Float) * lit 1e20) * lit 1e-20) (zeroTensor :: Vector E 1 Float))
      let ovVal = case VS.toList (toStorableVector gotOv) of
            [v] -> v
            other -> error ("expected 1 element, got " ++ show (length other))
      (isInfinite ovVal && ovVal > 0) `shouldBe` True

      gotUn <- compute (mapTensor (\_ -> (lit (1e-30 :: Float) * lit 1e-20) * lit 1e30) (zeroTensor :: Vector E 1 Float))
      VS.toList (toStorableVector gotUn) `shouldBe` [0.0 :: Float]

      -- signum on NaN, -0.0, +0.0, -Inf, +Inf, -2.5, 3.5 (runtime and constant-folded)
      let sigInputs32 :: [Float]
          sigInputs32 = [0 / 0, -0.0, 0.0, -(1 / 0), 1 / 0, -2.5, 3.5]
      planSig32 <- compileWith balancedConfig (\(x :: Vector E 7 Float) -> mapTensor signum x)
      gotSig32 <- run planSig32 (fromList sigInputs32)
      case VS.toList (toStorableVector gotSig32) of
        [sNan, sNegZ, sPosZ, sNegInf, sPosInf, sNeg, sPos] -> do
          isNaN sNan `shouldBe` True
          (sNegZ == 0 && isNegativeZero sNegZ) `shouldBe` True
          (sPosZ == 0 && not (isNegativeZero sPosZ)) `shouldBe` True
          sNegInf `shouldBe` (-1.0)
          sPosInf `shouldBe` 1.0
          sNeg `shouldBe` (-1.0)
          sPos `shouldBe` 1.0
        other -> expectationFailure ("unexpected signum result: " ++ show other)

      -- Constant-folded signum must match runtime signum for NaN and -0.0
      gotFoldNanSig <- compute (mapTensor (\_ -> signum (lit (0 / 0 :: Float))) (zeroTensor :: Vector E 1 Float))
      isNaN (gotFoldNanSig ! (0 :. Z)) `shouldBe` True
      gotFoldNegZeroSig <- compute (mapTensor (\_ -> signum (lit (-0.0 :: Float))) (zeroTensor :: Vector E 1 Float))
      let fnz = case VS.toList (toStorableVector gotFoldNegZeroSig) of
            [v] -> v
            other -> error ("expected 1 element, got " ++ show (length other))
      (fnz == 0 && isNegativeZero fnz) `shouldBe` True

      -- Constant-folded vs runtime maxScalar/minScalar on NaN and signed zeros
      let mmA :: Vector S 4 Float
          mmA = fromList [0 / 0, 1.0, -0.0, 0 / 0]
          mmB :: Vector S 4 Float
          mmB = fromList [1.0, 0 / 0, 0.0, 0 / 0]
      planMaxRt <- compileWith balancedConfig (\(x :: Vector E 4 Float) y -> zipWithTensor maxScalar x y)
      planMinRt <- compileWith balancedConfig (\(x :: Vector E 4 Float) y -> zipWithTensor minScalar x y)
      gotMaxRt <- run planMaxRt mmA mmB
      gotMinRt <- run planMinRt mmA mmB
      gotFoldMaxZ <- compute (mapTensor (\_ -> maxScalar (lit (-0.0 :: Float)) (lit 0.0)) (zeroTensor :: Vector E 1 Float))
      gotFoldMinZ <- compute (mapTensor (\_ -> minScalar (lit (-0.0 :: Float)) (lit 0.0)) (zeroTensor :: Vector E 1 Float))
      isNegativeZero (gotFoldMaxZ ! (0 :. Z)) `shouldBe` False
      isNegativeZero (gotFoldMinZ ! (0 :. Z)) `shouldBe` True
      case VS.toList (toStorableVector gotMaxRt) of
        [m0, m1, m2, m3] -> do
          m0 `shouldBe` 1.0
          m1 `shouldBe` 1.0
          (m2 == 0 && not (isNegativeZero m2)) `shouldBe` True
          isNaN m3 `shouldBe` True
        other -> expectationFailure ("unexpected max result: " ++ show other)
      case VS.toList (toStorableVector gotMinRt) of
        [m0, m1, m2, m3] -> do
          m0 `shouldBe` 1.0
          m1 `shouldBe` 1.0
          (m2 == 0 && isNegativeZero m2) `shouldBe` True
          isNaN m3 `shouldBe` True
        other -> expectationFailure ("unexpected min result: " ++ show other)

      -- ConstVec CSE must NOT merge [-0.0] and [+0.0]
      let negZVec = fromList [-0.0] :: Vector S 1 Float
          posZVec = fromList [0.0] :: Vector S 1 Float
          bothZeroExpr :: Vector E 1 Float
          bothZeroExpr = (constTensor negZVec |+| constTensor negZVec) |⊙| (constTensor posZVec |+| constTensor negZVec)
          (optBothZ, _, _) = optimizeGraph (lowerTensor bothZeroExpr)
      length (gConsts optBothZ) `shouldBe` 2
      gotNegSum <- computeWith balancedConfig (constTensor negZVec |+| constTensor negZVec)
      isNegativeZero (gotNegSum ! (0 :. Z)) `shouldBe` True
      gotPosSum <- computeWith balancedConfig (constTensor posZVec |+| constTensor negZVec)
      isNegativeZero (gotPosSum ! (0 :. Z)) `shouldBe` False

      -- ScalarLit CSE must NOT merge -0.0 and +0.0, and must handle NaN literals safely
      planLitSign <- compileWith balancedConfig $ \(x :: Vector E 1 Float) ->
        mapTensor (\a -> (lit 1 / (a + lit (-0.0))) + (lit 1 / (a + lit 0.0))) x
      gotLitSign <- run planLitSign negZVec
      -- (-0.0) + (-0.0) = -0.0 -> 1/(-0.0) = -Inf; (-0.0) + (+0.0) = +0.0 -> 1/(+0.0) = +Inf; -Inf + Inf = NaN
      isNaN (gotLitSign ! (0 :. Z)) `shouldBe` True

      let nanLitExpr :: Vector E 2 Float
          nanLitExpr = mapTensor (\x -> (x + lit (0 / 0)) * (x + lit (0 / 0))) (input0 :: Vector E 2 Float)
      gotNanLit <- compute (mapTensor (\_ -> lit (0 / 0) + lit (0 / 0)) (zeroTensor :: Vector E 2 Float))
      all isNaN (VS.toList (toStorableVector gotNanLit)) `shouldBe` True
      length (gNodes ((\(g, _, _) -> g) (optimizeGraph (lowerTensor nanLitExpr)))) `shouldBe` 2

    it "matches exact IEEE-754 bits for all strictConfig algebraic identities on special values" $ do
      let vals :: [Float]
          vals = [0 / 0, 1 / 0, -(1 / 0), -0.0, 0.0, -3.5, 3.5]
          vIn :: Vector S 7 Float
          vIn = fromList vals
          sameBits :: Float -> Float -> Bool
          sameBits a b = (isNaN a && isNaN b) || castFloatToWord32 a == castFloatToWord32 b
          checkOp :: String -> (Exp Float -> Exp Float) -> (Float -> Float) -> Expectation
          checkOp label fExp fRef = do
            plan <- compileWith strictConfig (\(x :: Vector E 7 Float) -> mapTensor fExp x)
            got <- run plan vIn
            let gs = VS.toList (toStorableVector got)
                rs = map fRef vals
            forM_ (zip3 vals gs rs) $ \(inp, g, r) ->
              unless (sameBits g r) $
                expectationFailure (label ++ " mismatch for input " ++ show inp ++ ": got=" ++ show g ++ ", ref=" ++ show r)
      checkOp "x*1" (\x -> x * lit 1) (* 1)
      checkOp "1*x" (\x -> lit 1 * x) (1 *)
      checkOp "x*(-1)" (\x -> x * lit (-1)) (* (-1))
      checkOp "(-1)*x" (\x -> lit (-1) * x) ((-1) *)
      checkOp "x/1" (\x -> x / lit 1) (/ 1)
      checkOp "x/(-1)" (\x -> x / lit (-1)) (/ (-1))
      checkOp "--x" (negate . negate) (negate . negate)
      checkOp "abs(abs x)" (abs . abs) (abs . abs)
      checkOp "x - 0.0" (\x -> x - lit 0.0) (\x -> x - 0.0)
      checkOp "x + (-0.0)" (\x -> x + lit (-0.0)) (\x -> x + (-0.0))
      checkOp "(-0.0) - x" (\x -> lit (-0.0) - x) (\x -> (-0.0) - x)
      checkOp "x - (-0.0)" (\x -> x - lit (-0.0)) (\x -> x - (-0.0))
      checkOp "x ** 1" (\x -> x ** lit 1) (** 1)
      checkOp "x ** 0" (\x -> x ** lit 0) (** 0)
      checkOp "x ** 2" (\x -> x ** lit 2) (** 2)
      -- Verify Double bit helper is exercised too
      castDoubleToWord64 (-0.0) `shouldNotBe` castDoubleToWord64 0.0

    it "matches oracle across all 4 MatMul transpose combinations (NN, NT, TN, TT) for small, BLAS, and I64" $ do
      -- Small non-square Float (inline GEMM, flops < 2048)
      let aNN :: Matrix S 5 7 Float
          aNN = generate (\(i :. j :. Z) -> fromIntegral (i * 7 + j - 10) * 0.125)
          bNN :: Matrix S 7 4 Float
          bNN = generate (\(i :. j :. Z) -> fromIntegral (i - 2 * j + 3) * 0.25)
          aTN = refTranspose aNN
          bNT = refTranspose bNN
          refS = refMatMul aNN bNN
      pNN <- compile (\x y -> x |*| y)
      pNT <- compile (\x y -> x |*| transpose y)
      pTN <- compile (\x y -> transpose x |*| y)
      pTT <- compile (\x y -> transpose x |*| transpose y)
      run pNN aNN bNN >>= \g -> shouldMatchS 1e-5 g refS
      run pNT aNN bNT >>= \g -> shouldMatchS 1e-5 g refS
      run pTN aTN bNN >>= \g -> shouldMatchS 1e-5 g refS
      run pTT aTN bNT >>= \g -> shouldMatchS 1e-5 g refS

      -- Large non-square Float (OpenBLAS sgemm, flops >= 2048)
      let laNN :: Matrix S 23 19 Float
          laNN = generate (\(i :. j :. Z) -> sin (fromIntegral (i + 1)) * 0.4 + cos (fromIntegral (j + 2)) * 0.2)
          lbNN :: Matrix S 19 17 Float
          lbNN = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 2 + j)) * 0.3)
          laTN = refTranspose laNN
          lbNT = refTranspose lbNN
          refLF = refMatMul laNN lbNN
      lpNN <- compile (\x y -> x |*| y)
      lpNT <- compile (\x y -> x |*| transpose y)
      lpTN <- compile (\x y -> transpose x |*| y)
      lpTT <- compile (\x y -> transpose x |*| transpose y)
      run lpNN laNN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
      run lpNT laNN lbNT >>= \g -> shouldMatchS 1e-4 g refLF
      run lpTN laTN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
      run lpTT laTN lbNT >>= \g -> shouldMatchS 1e-4 g refLF

      -- Large non-square Double (OpenBLAS dgemm)
      let daNN :: Matrix S 18 22 Double
          daNN = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j)) * 0.5)
          dbNN :: Matrix S 22 15 Double
          dbNN = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2)) * 0.4)
          daTN = refTranspose daNN
          dbNT = refTranspose dbNN
          refLD = refMatMul daNN dbNN
      dpTN <- compile (\x y -> transpose x |*| y)
      dpTT <- compile (\x y -> transpose x |*| transpose y)
      run dpTN daTN dbNN >>= \g -> shouldMatchS 1e-10 g refLD
      run dpTT daTN dbNT >>= \g -> shouldMatchS 1e-10 g refLD

      -- Exact Int (I64) across all 4 transpose combinations
      let iaNN :: Matrix S 5 6 Int
          iaNN = generate (\(i :. j :. Z) -> i * 7 - j * 3 + 2)
          ibNN :: Matrix S 6 4 Int
          ibNN = generate (\(i :. j :. Z) -> i * 2 + j * 5 - 4)
          iaTN = refTranspose iaNN
          ibNT = refTranspose ibNN
          refI = refMatMul iaNN ibNN
      ipNN <- compile (\x y -> x |*| y)
      ipNT <- compile (\x y -> x |*| transpose y)
      ipTN <- compile (\x y -> transpose x |*| y)
      ipTT <- compile (\x y -> transpose x |*| transpose y)
      run ipNN iaNN ibNN >>= \g -> shouldMatchS 0 g refI
      run ipNT iaNN ibNT >>= \g -> shouldMatchS 0 g refI
      run ipTN iaTN ibNN >>= \g -> shouldMatchS 0 g refI
      run ipTT iaTN ibNT >>= \g -> shouldMatchS 0 g refI

    it "handles zero-sized tensors, direct/copy-out plans, 4-mode fused broadcast, 150-step chains, 3D tensors, and Int64 bounds" $ do
      -- Zero-sized operations on CPU JIT
      let zVec0 :: Vector S 0 Float
          zVec0 = fromList []
          zMat04 :: Matrix S 0 4 Float
          zMat04 = fromList []
          zMat40 :: Matrix S 4 0 Float
          zMat40 = fromList []
          zMat00 :: Matrix S 0 0 Float
          zMat00 = fromList []
          v4 :: Vector S 4 Float
          v4 = fromList [1, 2, 3, 4]
      compute (mapTensor (+ 1) (constTensor zVec0)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (transpose (constTensor zMat04)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (broadcastRow (constTensor v4) :: Matrix E 0 4 Float) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (broadcastCol (constTensor v4) :: Matrix E 4 0 Float) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (diagonal (constTensor zMat00)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (sumAll (constTensor zVec0)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` [0.0]
      compute (rowAt @0 (constTensor zMat40)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (colAt @0 (constTensor zMat04)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor zMat04 |*| constTensor (repeatTensor 1 :: Matrix S 4 3 Float)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor (repeatTensor 1 :: Matrix S 3 4 Float) |*| constTensor zMat40) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor zMat00 |*| constTensor zMat00) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (transpose (constTensor zMat04) |*| transpose (constTensor (fromList [] :: Matrix S 3 0 Float))) >>= \g ->
        shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Float)
      compute (constTensor (fromList [] :: Matrix S 4 0 Int) |*| constTensor (fromList [] :: Matrix S 0 3 Int)) >>= \g ->
        shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Int)

      -- Direct copy-out plans (id, const, reshape input, reshape transpose)
      pId <- compile (\(x :: Vector E 4 Float) -> x)
      mpOutputNeedsCopy (planMemoryPlan pId) `shouldBe` True
      run pId v4 >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

      pConst <- compile (constTensor v4)
      mpOutputNeedsCopy (planMemoryPlan pConst) `shouldBe` True
      run pConst >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

      pReshapeIn <- compile (\(x :: Vector E 4 Float) -> reshape x :: Matrix E 2 2 Float)
      mpOutputNeedsCopy (planMemoryPlan pReshapeIn) `shouldBe` True
      run pReshapeIn v4 >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

      -- All 4 AccessModes fused simultaneously in a single non-square 2D kernel
      let mat13x7 :: Matrix S 13 7 Double
          mat13x7 = generate (\(i :. j :. Z) -> fromIntegral (i * 7 + j) * 0.1)
          row7 :: Vector S 7 Double
          row7 = generate (\(j :. Z) -> fromIntegral (j + 1) * 0.2)
          col13 :: Vector S 13 Double
          col13 = generate (\(i :. Z) -> fromIntegral (i + 1) * 0.3)
          scD :: Scalar S Double
          scD = repeatTensor 1.5
          ref4Mode :: Matrix S 13 7 Double
          ref4Mode =
            generate $ \(i :. j :. Z) ->
              1.5 * ((mat13x7 ! (i :. j :. Z)) + (row7 ! (j :. Z)) - (col13 ! (i :. Z)))
      plan4Mode <- compile $ \mE rE cE sE ->
        scaleTensor sE ((mE |+| broadcastRow rE) |-| broadcastCol cE)
      run plan4Mode mat13x7 row7 col13 scD >>= \g -> shouldMatchS 1e-12 g ref4Mode

      -- Chain exceeding maxFusedBindings (150-step sigmoid') splits cleanly and matches oracle
      let vSmall :: Vector S 8 Double
          vSmall = generate (\(i :. Z) -> fromIntegral i * 0.1 - 0.3)
          ref150 :: Vector S 8 Double
          ref150 = generate (\ix -> iterate sigmoid' (vSmall ! ix) !! 150)
      plan150 <- compile (\x -> iterate (mapTensor sigmoid') x !! 150)
      run plan150 vSmall >>= \g -> shouldMatchS 1e-12 g ref150

      -- 3D tensor support + toIndex/fromIndex round-trip + reshape + sumAll
      let t3d :: Tensor S '[2, 3, 4] Double
          t3d = generate (\(i :. j :. k :. Z) -> fromIntegral (i * 100 + j * 10 + k))
      forM_ [0 .. 23] $ \lin ->
        toIndex @'[2, 3, 4] (fromIndex @'[2, 3, 4] lin) `shouldBe` lin
      inShape @'[2, 3, 4] (1 :. 2 :. 3 :. Z) `shouldBe` True
      inShape @'[2, 3, 4] (2 :. 0 :. 0 :. Z) `shouldBe` False
      inShape @'[2, 3, 4] (-1 :. 0 :. 0 :. Z) `shouldBe` False
      got3d <- compute (mapTensor (\x -> x * 2 + 1) (constTensor t3d))
      let ref3d :: Tensor S '[2, 3, 4] Double
          ref3d = generate (\ix -> (t3d ! ix) * 2 + 1)
      shouldMatchS 1e-12 got3d ref3d

      -- Broadcast followed by reshape and downstream elementwise
      let brV :: Vector S 5 Double
          brV = fromList [1, 2, 3, 4, 5]
          brReshaped :: Vector E 15 Double
          brReshaped = mapTensor (* 2) (reshape (broadcastRow (constTensor brV) :: Matrix E 3 5 Double))
      gotBrReshaped <- compute brReshaped
      VS.toList (toStorableVector gotBrReshaped) `shouldBe` concatMap (replicate 3 . (* 2)) [1, 2, 3, 4, 5]

      -- Diamond graph (softmax-like: exp(x) / sumAll(exp(x))) verifies scratch liveness
      let smIn :: Vector S 12 Double
          smIn = generate (\(i :. Z) -> fromIntegral i * 0.25 - 1.5)
          smRef :: Vector S 12 Double
          smRef =
            let exps = [exp (smIn ! (i :. Z)) | i <- [0 .. 11]]
                s = sum exps
             in fromList (map (/ s) exps)
      planSm <- compile $ \(x :: Vector E 12 Double) ->
        letTensor (mapTensor exp x) $ \ex -> ex |/| broadcastScalar (sumAll ex)
      run planSm smIn >>= \g -> shouldMatchS 1e-12 g smRef

      -- Non-contiguous InputId slots (input1 + input3 without input0/input2)
      let sparseExpr :: Vector E 4 Float
          sparseExpr = (input 1 :: Vector E 4 Float) |+| (input 3 :: Vector E 4 Float)
      planSparse <- compileRaw sparseExpr :: IO (Plan CPU '[Sh '[4], Sh '[4], Sh '[4], Sh '[4]] (Sh '[4]) Float)
      let d0 = repeatTensor 0 :: Vector S 1 Float -- dummy unused slot 0
          d1 = fromList [1, 2, 3, 4] :: Vector S 4 Float
          d2 = repeatTensor 0 :: Vector S 1 Float -- dummy unused slot 2
          d3 = fromList [10, 20, 30, 40] :: Vector S 4 Float
      gotSparse <- runN planSparse [SomeTensor d0, SomeTensor d1, SomeTensor d2, SomeTensor d3]
      VS.toList (toStorableVector gotSparse) `shouldBe` [11, 22, 33, 44]

      -- Int64 minBound / maxBound literals
      let boundsIn :: Vector S 2 Int
          boundsIn = fromList [minBound + 1, maxBound - 1]
      planBounds <- compile $ \x ->
        mapTensor (\a -> minScalar (maxScalar a (lit minBound)) (lit maxBound)) x
      run planBounds boundsIn >>= \g -> VS.toList (toStorableVector g) `shouldBe` [minBound + 1, maxBound - 1]

    it "matches oracle on small and large MatMul (Float & Double) and zero-k MatMul" $ do
      let a :: Matrix S 3 4 Float
          a = generate (\(i :. j :. Z) -> fromIntegral (i * 4 + j + 1) * 0.25)
          b :: Matrix S 4 5 Float
          b = generate (\(i :. j :. Z) -> fromIntegral (i - j + 2) * 0.3)
          refSmall = refMatMul a b
      planSmall <- compile (\x y -> x |*| y)
      gotSmall <- run planSmall a b
      shouldMatchS 1e-5 gotSmall refSmall

      let c :: Matrix S 32 24 Double
          c = generate (\(i :. j :. Z) -> sin (fromIntegral (i + 1)) * 0.5 + cos (fromIntegral (j + 1)) * 0.3)
          d :: Matrix S 20 24 Double
          d = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j)) * 0.4)
          refBig = refMatMul c (refTranspose d)
      planBig <- compile (\x y -> x |*| transpose y)
      gotBig <- run planBig c d
      shouldMatchS 1e-10 gotBig refBig

      let zA :: Matrix S 4 0 Float
          zA = fromList []
          zB :: Matrix S 0 3 Float
          zB = fromList []
      planZeroK <- compile (\x y -> x |*| y)
      gotZeroK <- run planZeroK zA zB
      shouldMatchS 0 gotZeroK (zeroTensor :: Matrix S 4 3 Float)

    it "matches oracle on neural forward pass with broadcastRow, broadcastCol, scaleTensor, and MTensor" $ do
      let x :: Matrix S 17 8 Float
          x = generate (\(i :. j :. Z) -> fromIntegral ((i * 7 + j * 3) `mod` 13) * 0.1 - 0.5)
          w :: Matrix S 12 8 Float
          w = generate (\(i :. j :. Z) -> fromIntegral ((i * 5 - j * 2) `mod` 11) * 0.08)
          b :: Vector S 12 Float
          b = generate (\(i :. Z) -> fromIntegral i * 0.05 - 0.2)
          xw = refMatMul x (refTranspose w)
          refOut :: Matrix S 17 12 Float
          refOut = generate (\(i :. j :. Z) -> sigmoid ((xw ! (i :. j :. Z)) + (b ! (j :. Z))))
      plan <- compile $ \xE wE bE ->
        mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
      outMut <- newMut :: IO (Matrix (Mut S) 17 12 Float)
      runInto plan x w b outMut
      gotMut <- freeze outMut
      gotAlloc <- run plan x w b
      shouldMatchS 1e-5 gotAlloc refOut
      shouldMatchS 1e-5 gotMut refOut

      let cVec :: Vector S 17 Float
          cVec = generate (\(i :. Z) -> fromIntegral i * 0.03)
          sc :: Scalar S Float
          sc = repeatTensor 0.75
          refComb :: Matrix S 17 12 Float
          refComb = generate (\(i :. j :. Z) -> 0.75 * ((b ! (j :. Z)) + (cVec ! (i :. Z))))
      planComb <- compile $ \bE cE sE ->
        scaleTensor sE (broadcastRow bE |+| broadcastCol cE)
      gotComb <- run planComb b cVec sc
      shouldMatchS 1e-5 gotComb refComb

    it "matches oracle on reshape, asRow, asCol, fromRow, fromCol, rowAt/colAt, broadcastCol, diagonal, sumAll, dot, matVec, vecMat" $ do
      let m :: Matrix S 6 6 Double
          m = generate (\(i :. j :. Z) -> fromIntegral (i * 6 + j + 1) * 0.1)
          v :: Vector S 6 Double
          v = generate (\(i :. Z) -> fromIntegral (i + 1) * 0.5)

      gotT <- compute (transpose (constTensor m))
      shouldMatchS 1e-12 gotT (refTranspose m)

      gotBCol <- compute (broadcastCol (constTensor v) :: Matrix E 6 4 Double)
      let refBCol :: Matrix S 6 4 Double
          refBCol = generate (\(i :. _ :. Z) -> v ! (i :. Z))
      shouldMatchS 1e-12 gotBCol refBCol

      gotRow <- compute (rowAt @3 (constTensor m))
      let refRow :: Vector S 6 Double
          refRow = generate (\(j :. Z) -> m ! (3 :. j :. Z))
      shouldMatchS 1e-12 gotRow refRow

      gotCol <- compute (colAt @4 (constTensor m))
      let refCol :: Vector S 6 Double
          refCol = generate (\(i :. Z) -> m ! (i :. 4 :. Z))
      shouldMatchS 1e-12 gotCol refCol

      gotDiag <- compute (diagonal (constTensor m))
      let refDiag :: Vector S 6 Double
          refDiag = generate (\(i :. Z) -> m ! (i :. i :. Z))
      shouldMatchS 1e-12 gotDiag refDiag

      let reshapedS :: Matrix S 4 9 Double
          reshapedS = reshape m
          reshapedE :: Matrix E 4 9 Double
          reshapedE = reshape (constTensor m)
      gotReshaped <- compute reshapedE
      VS.toList (toStorableVector gotReshaped) `shouldBe` VS.toList (toStorableVector reshapedS)

      gotRoundTrip <- compute (fromRow (asRow (constTensor v)) |+| fromCol (asCol (constTensor v)))
      shouldMatchS 1e-12 gotRoundTrip (generate (\(i :. Z) -> 2 * (v ! (i :. Z))))

      gotSum <- compute (sumAll (constTensor m))
      abs (gotSum ! Z - VS.sum (toStorableVector m)) `shouldSatisfy` (<= 1e-10)

      let v2 :: Vector S 6 Double
          v2 = generate (\(i :. Z) -> fromIntegral (6 - i) * 0.25)
          refDot = sum [(v ! (i :. Z)) * (v2 ! (i :. Z)) | i <- [0 .. 5]]
      gotDot <- compute (constTensor v |⋅| constTensor v2)
      abs (gotDot ! Z - refDot) `shouldSatisfy` (<= 1e-10)

      let refMv :: Vector S 6 Double
          refMv = generate (\(i :. Z) -> sum [(m ! (i :. j :. Z)) * (v ! (j :. Z)) | j <- [0 .. 5]])
          refVm :: Vector S 6 Double
          refVm = generate (\(j :. Z) -> sum [(v ! (i :. Z)) * (m ! (i :. j :. Z)) | i <- [0 .. 5]])
      compute (matVec (constTensor m) (constTensor v)) >>= \g -> shouldMatchS 1e-12 g refMv
      compute (vecMat (constTensor v) (constTensor m)) >>= \g -> shouldMatchS 1e-12 g refVm

    it "matches oracle on unified IndexLayout views, Map-View-Reduce, axis reductions, epilogue GEMM, outer products, slice2D GEMM, and batchedMatmul (CPU)" $ do
      -- Fused transpose + elementwise + slice2D + permute
      let a46 :: Matrix S 4 6 Double
          a46 = generate (\(i :. j :. Z) -> fromIntegral (i * 6 + j + 1) * 0.25)
          b64 :: Matrix S 6 4 Double
          b64 = generate (\(i :. j :. Z) -> fromIntegral (i - 2 * j) * 0.5)
          refTA :: Matrix S 6 4 Double
          refTA = generate (\(i :. j :. Z) -> (a46 ! (j :. i :. Z)) + (b64 ! (i :. j :. Z)))
      gotTA <- compute (transpose (constTensor a46) |+| constTensor b64)
      shouldMatchS 1e-12 gotTA refTA

      -- Zero-copy slice2D directly into BLAS GEMM (large enough to trigger cblas_dgemm)
      let bigA :: Matrix S 28 24 Double
          bigA = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.4)
          bigB :: Matrix S 26 22 Double
          bigB = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 3 + 2)) * 0.3)
          subA :: Matrix S 18 16 Double
          subA = generate (\(i :. j :. Z) -> bigA ! ((i + 3) :. (j + 2) :. Z))
          subB :: Matrix S 16 14 Double
          subB = generate (\(i :. j :. Z) -> bigB ! ((i + 4) :. (j + 5) :. Z))
          refSubGemm = refMatMul subA subB
      planSubGemm <- compile $ \(x :: Matrix E 28 24 Double) (y :: Matrix E 26 22 Double) ->
        slice2D @3 @18 @2 @16 x |*| slice2D @4 @16 @5 @14 y
      run planSubGemm bigA bigB >>= \g -> shouldMatchS 1e-10 g refSubGemm

      -- Fused trace, normSq, dot, sumAxis, maxAxis, minAxis (2D & 3D)
      let mSq :: Matrix S 8 8 Double
          mSq = generate (\(i :. j :. Z) -> fromIntegral (i * 8 + j - 20) * 0.25)
          refTr = sum [mSq ! (i :. i :. Z) | i <- [0 .. 7]]
      gotTr <- compute (trace (constTensor mSq))
      abs (gotTr ! Z - refTr) `shouldSatisfy` (<= 1e-12)

      let v16 :: Vector S 16 Double
          v16 = generate (\(i :. Z) -> fromIntegral i * 0.3 - 2.0)
          refNs = sum [(v16 ! (i :. Z)) ** 2 | i <- [0 .. 15]]
      gotNs <- compute (normSq (constTensor v16))
      abs (gotNs ! Z - refNs) `shouldSatisfy` (<= 1e-11)

      let refSum0 :: Vector S 8 Double
          refSum0 = generate (\(j :. Z) -> sum [mSq ! (i :. j :. Z) | i <- [0 .. 7]])
          refSum1 :: Vector S 8 Double
          refSum1 = generate (\(i :. Z) -> sum [mSq ! (i :. j :. Z) | j <- [0 .. 7]])
          refMax0 :: Vector S 8 Double
          refMax0 = generate (\(j :. Z) -> maximum [mSq ! (i :. j :. Z) | i <- [0 .. 7]])
          refMin1 :: Vector S 8 Double
          refMin1 = generate (\(i :. Z) -> minimum [mSq ! (i :. j :. Z) | j <- [0 .. 7]])
      compute (sumAxis @0 (constTensor mSq)) >>= \g -> shouldMatchS 1e-12 g refSum0
      compute (sumAxis @1 (constTensor mSq)) >>= \g -> shouldMatchS 1e-12 g refSum1
      compute (maxAxis @0 (constTensor mSq)) >>= \g -> shouldMatchS 1e-12 g refMax0
      compute (minAxis @1 (constTensor mSq)) >>= \g -> shouldMatchS 1e-12 g refMin1

      -- 3D sumAxis @1 + permute
      let t3 :: Tensor S '[2, 4, 3] Int
          t3 = generate (\(i :. j :. k :. Z) -> i * 100 + j * 10 + k)
          refT3Sum1 :: Matrix S 2 3 Int
          refT3Sum1 = generate (\(i :. k :. Z) -> sum [t3 ! (i :. j :. k :. Z) | j <- [0 .. 3]])
          refT3Perm :: Tensor S '[3, 2, 4] Int
          refT3Perm = generate (\(k :. i :. j :. Z) -> t3 ! (i :. j :. k :. Z))
      compute (sumAxis @1 (constTensor t3)) >>= \g -> shouldMatchS 0 g refT3Sum1
      compute (permute @'[2, 0, 1] (constTensor t3)) >>= \g -> shouldMatchS 0 g refT3Perm

      -- Contract epilogue (w - rate * (e^T * a)), in-place (A*B + C*D), and outer product + W
      let w0 :: Matrix S 18 16 Double
          w0 = generate (\(i :. j :. Z) -> fromIntegral (i - j) * 0.1)
          e0 :: Matrix S 20 18 Double
          e0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i + j)) * 0.2)
          a0 :: Matrix S 20 16 Double
          a0 = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 2 + j)) * 0.3)
          eTa = refMatMul (refTranspose e0) a0
          refUpdW :: Matrix S 18 16 Double
          refUpdW = generate (\ix -> (w0 ! ix) - 0.15 * (eTa ! ix))
      planUpdW <- compile $ \(wE :: Matrix E 18 16 Double) (eE :: Matrix E 20 18 Double) (aE :: Matrix E 20 16 Double) ->
        wE |-| (0.15 .*| (transpose eE |*| aE))
      run planUpdW w0 e0 a0 >>= \g -> shouldMatchS 1e-10 g refUpdW

      let refSumGemm :: Matrix S 18 14 Double
          refSumGemm =
            let m1 = refMatMul subA subB
                m2 = refMatMul subA subB
             in generate (\ix -> (m1 ! ix) + (m2 ! ix))
      planSumGemm <- compile $ \(x1 :: Matrix E 18 16 Double) (y1 :: Matrix E 16 14 Double) (x2 :: Matrix E 18 16 Double) (y2 :: Matrix E 16 14 Double) ->
        (x1 |*| y1) |+| (x2 |*| y2)
      run planSumGemm subA subB subA subB >>= \g -> shouldMatchS 1e-10 g refSumGemm

      let u6 :: Vector S 6 Double
          u6 = fromList [1 .. 6]
          v4 :: Vector S 4 Double
          v4 = fromList [2, -1, 3, 0.5]
          refOuter :: Matrix S 6 4 Double
          refOuter = generate (\(i :. j :. Z) -> (u6 ! (i :. Z)) * (v4 ! (j :. Z)) + (b64 ! (i :. j :. Z)))
      compute (outer (constTensor u6) (constTensor v4) |+| constTensor b64) >>= \g ->
        shouldMatchS 1e-12 g refOuter

      -- Strided-batched MatMul (batchedMatmul) including per-batch transpose via permute @[1, 0, 2]
      let ba :: BatchedMatrix S 16 12 4 Double
          ba = generate (\(i :. j :. b :. Z) -> sin (fromIntegral (i + j * 3 + b * 7)) * 0.4)
          bbT :: BatchedMatrix S 14 12 4 Double
          bbT = generate (\(i :. j :. b :. Z) -> cos (fromIntegral (i * 2 + j + b * 5)) * 0.3)
          refBmm :: BatchedMatrix S 16 14 4 Double
          refBmm =
            generate $ \(i :. j :. b :. Z) ->
              sum [(ba ! (i :. k :. b :. Z)) * (bbT ! (j :. k :. b :. Z)) | k <- [0 .. 11]]
      planBmm <- compile $ \(x :: BatchedMatrix E 16 12 4 Double) (y :: BatchedMatrix E 14 12 4 Double) ->
        x |*| permute @'[1, 0, 2] y
      run planBmm ba bbT >>= \g -> shouldMatchS 1e-10 g refBmm

    it "supports multi-output tuple Plans (run & runInto) sharing forward intermediates with zero redundant work (CPU)" $ do
      let x :: Matrix S 17 8 Float
          x = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
          w :: Matrix S 12 8 Float
          w = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.3)
          b :: Vector S 12 Float
          b = generate (\(i :. Z) -> fromIntegral i * 0.05 - 0.2)
          xw = refMatMul x (refTranspose w)
          refZ :: Matrix S 17 12 Float
          refZ = generate (\(i :. j :. Z) -> (xw ! (i :. j :. Z)) + (b ! (j :. Z)))
          refA :: Matrix S 17 12 Float
          refA = generate (\ix -> sigmoid (refZ ! ix))

      -- Single compiled Plan returns BOTH pre-activation z and activation a = sigmoid(z), sharing 1 GEMM!
      planZA <- compile $ \(xE :: Matrix E 17 8 Float) (wE :: Matrix E 12 8 Float) (bE :: Vector E 12 Float) ->
        let z = (xE |*| transpose wE) |+| broadcastRow bE
         in (z, mapTensor sigmoid z)
      length [n | n <- gNodes (planGraph planZA), case nodeOp n of OpContract {} -> True; _ -> False] `shouldBe` 1
      (gotZ, gotA) <- run planZA x w b
      shouldMatchS 1e-5 gotZ refZ
      shouldMatchS 1e-5 gotA refA

      -- Multi-output runInto with pre-allocated Tensor (Mut S) + aliasing check between outputs
      mZ <- newMut :: IO (Matrix (Mut S) 17 12 Float)
      mA <- newMut :: IO (Matrix (Mut S) 17 12 Float)
      runInto planZA x w b (mZ, mA)
      freeze mZ >>= \z' -> shouldMatchS 1e-5 z' refZ
      freeze mA >>= \a' -> shouldMatchS 1e-5 a' refA
      runInto planZA x w b (mZ, mZ) `shouldThrow` anyErrorCall

      -- Duplicate output (x, x) safely copies both outputs
      planDup <- compile $ \(vE :: Vector E 4 Float) -> (vE, vE)
      (d1, d2) <- run planDup (fromList [1, 2, 3, 4])
      VS.toList (toStorableVector d1) `shouldBe` [1, 2, 3, 4]
      VS.toList (toStorableVector d2) `shouldBe` [1, 2, 3, 4]

    it "computes exact Symbolic Reverse-Mode AD (diffExp, vjp, valAndGrad, 2nd-order grad, and fused whole-step MLP training) on CPU" $ do
      -- 1. diffExp on sigmoid, tanh, relu, and polynomial
      let xs :: Vector S 5 Double
          xs = fromList [-1.5, -0.25, 0.0, 0.5, 2.0]
      pDiffSig <- compile $ \(v :: Vector E 5 Double) -> mapTensor (diffExp sigmoid) v
      gotDSig <- run pDiffSig xs
      let refDSig :: Vector S 5 Double
          refDSig = generate (\ix -> sigmoid' (xs ! ix))
      shouldMatchS 1e-12 gotDSig refDSig

      pDiffRelu <- compile $ \(v :: Vector E 5 Double) -> mapTensor (diffExp relu) v
      gotDRelu <- run pDiffRelu xs
      VS.toList (toStorableVector gotDRelu) `shouldBe` [0.0, 0.0, 0.0, 1.0, 1.0]

      -- 2. Finite-difference gradient check helper for any Double tensor input
      let eps = 1e-6 :: Double
          checkGradFD ::
            forall sh.
            (Shape sh) =>
            Double ->
            (Tensor S sh Double -> IO Double) ->
            Tensor S sh Double ->
            Tensor S sh Double ->
            Expectation
          checkGradFD tol evalLoss x0 gotGrad = do
            let n = shapeSize sh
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

      -- 3. Comprehensive AD over MatMul, transpose, broadcastRow, expandAxis, sumAxis, maxAxis, permute, tanh, sigmoid, letTensor
      let xIn :: Matrix S 5 4 Double
          xIn = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 4 + j + 1)) * 0.4)
          wIn :: Matrix S 3 4 Double
          wIn = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j + 2)) * 0.35)
          bIn :: Vector S 3 Double
          bIn = generate (\(i :. Z) -> fromIntegral i * 0.1 - 0.15)
          yIn :: Matrix S 5 3 Double
          yIn = generate (\(i :. j :. Z) -> fromIntegral ((i + j) `mod` 3) * 0.25)
          lossExpr ::
            Matrix E 5 4 Double ->
            Matrix E 3 4 Double ->
            Vector E 3 Double ->
            Matrix E 5 3 Double ->
            Scalar E Double
          lossExpr xE wE bE yE =
            letTensor ((xE |*| transpose wE) |+| broadcastRow bE) $ \z ->
              let p = mapTensor sigmoid z |+| mapTensor tanh (0.5 .*| z)
                  diff = p |-| yE
                  mse = 0.5 .*| sumAll (diff |⊙| diff)
                  reg = 0.1 .*| sumAll (sumAxis @0 (wE |⊙| wE))
                  mx = 0.05 .*| sumAll (maxAxis @1 p)
               in mse |+| reg |+| mx

      pLoss <- compile lossExpr
      pVG3 <- compile $ \xE wE bE yE ->
        valAndGrad (\(x', w', b') -> lossExpr x' w' b' yE) (xE, wE, bE)
      (gotLoss, (gotDX, gotDW, gotDB)) <- run pVG3 xIn wIn bIn yIn
      refLoss <- run pLoss xIn wIn bIn yIn
      abs ((gotLoss ! Z) - (refLoss ! Z)) `shouldSatisfy` (<= 1e-12)
      checkGradFD 1e-6 (\x' -> (! Z) <$> run pLoss x' wIn bIn yIn) xIn gotDX
      checkGradFD 1e-6 (\w' -> (! Z) <$> run pLoss xIn w' bIn yIn) wIn gotDW
      checkGradFD 1e-6 (\b' -> (! Z) <$> run pLoss xIn wIn b' yIn) bIn gotDB

      -- Verify (A*B)^T = B^T*A^T pushdown eliminates transpose kernel in backward dw = (x^T * e)^T -> e^T * x!
      pSimpleGrad <- compile $ \(xE :: Matrix E 8 6 Double) (wE :: Matrix E 4 6 Double) (yE :: Matrix E 8 4 Double) ->
        let (l, (dw, _)) = valAndGrad (\(w', x') -> 0.5 .*| sumAll ((x' |*| transpose w' |-| yE) |⊙| (x' |*| transpose w' |-| yE))) (wE, xE)
         in (l, wE |-| (0.1 .*| dw))
      any (\n -> case nodeOp n of OpView {} -> True; _ -> False) (gNodes (planGraph pSimpleGrad)) `shouldBe` False

      -- 4. VJP + Batched MatMul (|*| on 3D) + permute + expandAxis AD
      let ba :: BatchedMatrix S 4 3 2 Double
          ba = generate (\(i :. j :. b :. Z) -> sin (fromIntegral (i + j * 2 + b * 5 + 1)) * 0.5)
          bb :: BatchedMatrix S 5 3 2 Double
          bb = generate (\(i :. j :. b :. Z) -> cos (fromIntegral (i * 3 + j + b * 4 + 2)) * 0.4)
          cot :: BatchedMatrix S 4 5 2 Double
          cot = generate (\(i :. j :. b :. Z) -> fromIntegral (i - j + b + 1) * 0.1)
          bmmFn :: BatchedMatrix E 4 3 2 Double -> BatchedMatrix E 5 3 2 Double -> BatchedMatrix E 4 5 2 Double
          bmmFn aE bE = aE |*| permute @'[1, 0, 2] bE
      pVjp <- compile $ \aE bE dE -> vjp (\a' -> bmmFn a' bE) aE dE
      pBmmScalar <- compile $ \aE bE dE -> sumAll (bmmFn aE bE |⊙| dE)
      (bmmOut, bmmDA) <- run pVjp ba bb cot
      bmmOutRef <- compute (bmmFn (constTensor ba) (constTensor bb))
      shouldMatchS 1e-12 bmmOut bmmOutRef
      checkGradFD 1e-6 (\a' -> (! Z) <$> run pBmmScalar a' bb cot) ba bmmDA

      -- 5. Higher-order AD: 2nd derivative of f(x) = sum(x^3 + sin(x)) -> f''(x) = 6*x - sin(x)
      let vHO :: Vector S 6 Double
          vHO = fromList [-1.2, -0.5, 0.1, 0.7, 1.3, 2.0]
          fHO :: Vector E 6 Double -> Scalar E Double
          fHO u = sumAll (mapTensor (\t -> (t ** 3) + sin t) u)
          -- d/dx (sum(grad fHO x)) == f''(x) since f is separable!
      pSecondDeriv <- compile $ \(u :: Vector E 6 Double) -> grad (\u' -> sumAll (grad fHO u')) u
      gotD2 <- run pSecondDeriv vHO
      let refD2 :: Vector S 6 Double
          refD2 = generate (\ix -> let t = vHO ! ix in 6 * t - sin t)
      shouldMatchS 1e-11 gotD2 refD2

      -- 6. End-to-end single-Plan 2-layer MLP training step via valAndGrad4 (Forward + Loss + Backward + SGD Update!)
      let mlpX :: Matrix S 8 2 Double
          mlpX = fromLists [[0, 0], [0, 1], [1, 0], [1, 1], [0.1, 0.2], [0.1, 0.9], [0.9, 0.1], [0.9, 0.8]]
          mlpY :: Matrix S 8 1 Double
          mlpY = fromLists [[0], [1], [1], [0], [0], [1], [1], [0]]
          w1Init :: Matrix S 6 2 Double
          w1Init = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.6)
          b1Init :: Vector S 6 Double
          b1Init = repeatTensor 0.0
          w2Init :: Matrix S 1 6 Double
          w2Init = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.6)
          b2Init :: Vector S 1 Double
          b2Init = repeatTensor 0.0
          mlpStepPlanExpr xE yE w1E b1E w2E b2E =
            let lr = 1.0 :: Double
                mlpLoss (w1', b1', w2', b2') =
                  let h = mapTensor sigmoid ((xE |*| transpose w1') |+| broadcastRow b1')
                      out = mapTensor sigmoid ((h |*| transpose w2') |+| broadcastRow b2')
                      diff = out |-| yE
                   in 0.5 .*| sumAll (diff |⊙| diff)
                (lVal, (dw1, db1, dw2, db2)) = valAndGrad mlpLoss (w1E, b1E, w2E, b2E)
             in ( lVal,
                  w1E |-| (lr .*| dw1),
                  b1E |-| (lr .*| db1),
                  w2E |-| (lr .*| dw2),
                  b2E |-| (lr .*| db2)
                )
      stepPlan <- compile mlpStepPlanExpr
      (l0, w1a, b1a, w2a, b2a) <- run stepPlan mlpX mlpY w1Init b1Init w2Init b2Init
      let loopStep 0 (!lCur, !w1, !b1, !w2, !b2) = return (lCur, w1, b1, w2, b2)
          loopStep k (_, !w1, !b1, !w2, !b2) = do
            st' <- run stepPlan mlpX mlpY w1 b1 w2 b2
            loopStep (k - 1) st'
      (lEnd, _, _, _, _) <- loopStep (1500 :: Int) (l0, w1a, b1a, w2a, b2a)
      (lEnd ! Z) `shouldSatisfy` (< 0.05)

    it "matches oracle on E-Graph reassociated matrix chains, factored GEMMs, and scale-hoisted contractions (CPU)" $ do
      let a :: Matrix S 24 24 Double
          a = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.25)
          b :: Matrix S 24 24 Double
          b = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 5 + 2)) * 0.2)
          c :: Matrix S 24 4 Double
          c = generate (\(i :. j :. Z) -> fromIntegral (i - j * 2 + 1) * 0.05)
          refChain = refMatMul (refMatMul a b) c
      pChain <- compile $ \(x :: Matrix E 24 24 Double) (y :: Matrix E 24 24 Double) (z :: Matrix E 24 4 Double) ->
        (x |*| y) |*| z
      run pChain a b c >>= \g -> shouldMatchS 1e-10 g refChain

      let cSq :: Matrix S 24 24 Double
          cSq = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 2 - j + 3)) * 0.15)
          refDist =
            let ab = refMatMul a b
                ac = refMatMul a cSq
             in generate (\ix -> (ab ! ix) + (ac ! ix))
      pDist <- compile $ \(x :: Matrix E 24 24 Double) (y :: Matrix E 24 24 Double) (z :: Matrix E 24 24 Double) ->
        (x |*| y) |+| (x |*| z)
      run pDist a b cSq >>= \g -> shouldMatchS 1e-10 g refDist

      let refAttn =
            let abT = refMatMul a (refTranspose b)
             in generate (\ix -> 0.125 * (abT ! ix))
      pAttn <- compile $ \(q :: Matrix E 24 24 Double) (k :: Matrix E 24 24 Double) ->
        (0.125 .*| q) |*| transpose k
      run pAttn a b >>= \g -> shouldMatchS 1e-10 g refAttn

    it "is thread-safe across concurrent threads and supports clonePlan" $ do
      plan <- compile $ \(a :: Matrix E 16 16 Float) (b :: Matrix E 16 16 Float) ->
        mapTensor sigmoid ((a |*| transpose b) |+| oneTensor)
      let inputs =
            [ ( repeatTensor (fromIntegral k * 0.05) :: Matrix S 16 16 Float,
                repeatTensor (fromIntegral k * 0.03 + 0.1) :: Matrix S 16 16 Float
              )
            | k <- [1 :: Int .. 8]
            ]
      expected <- forM inputs $ \(a, b) -> run plan a b
      dones <- replicateM 8 newEmptyMVar
      forM_ (zip3 [0 :: Int ..] inputs dones) $ \(_, (a, b), mv) ->
        forkIO $ do
          r <- run plan a b
          putMVar mv r
      gotConcurrent <- mapM takeMVar dones
      forM_ (zip gotConcurrent expected) $ \(g, e) -> shouldMatchS 1e-5 g e

      plan2 <- clonePlan plan
      let (a0, b0) = inputs !! 0
      rClone <- run plan2 a0 b0
      shouldMatchS 1e-5 rClone (expected !! 0)

    it "rejects input shape conflicts, backing-length mismatch, and output aliasing" $ do
      -- Same InputId slot with equal size (24) but conflicting dims ([4,6] vs [6,4])
      let conflictExpr :: Matrix E 6 4 Float
          conflictExpr = (input0 :: Matrix E 6 4 Float) |+| transpose (input0 :: Matrix E 4 6 Float)
      evaluate (lowerTensor conflictExpr) `shouldThrow` anyErrorCall

      rawPlan <- compileRaw ((input0 :: Matrix E 8 8 Float) |+| oneTensor) :: IO (Plan CPU '[Sh '[8, 8]] (Sh '[8, 8]) Float)
      let wrongInput :: Matrix S 2 2 Float
          wrongInput = repeatTensor 1
      runN rawPlan [SomeTensor wrongInput] `shouldThrow` anyErrorCall

      -- Unsafe-reshaped undersized buffer must be rejected at FFI boundary
      let badBuf :: Matrix S 8 8 Float
          badBuf = unsafeReshape wrongInput
      runN rawPlan [SomeTensor badBuf] `shouldThrow` anyErrorCall

      -- EView (unsafeReshape on Tensor E) with mismatched element count must be rejected
      let badViewGrow :: Vector E 100 Float
          badViewGrow = unsafeReshape (input0 :: Vector E 4 Float)
          badViewShrink :: Vector E 4 Float
          badViewShrink = unsafeReshape (input0 :: Vector E 100 Float)
      evaluate (lowerTensor badViewGrow) `shouldThrow` anyErrorCall
      evaluate (lowerTensor badViewShrink) `shouldThrow` anyErrorCall

      -- constTensor with unsafeReshape-mismatched Tensor S must be rejected
      evaluate (lowerTensor (constTensor badBuf)) `shouldThrow` anyErrorCall

      -- Undersized Tensor (Mut S) output buffer must be rejected in runInto
      badMutVec <- VSM.new 2
      let badMutOut :: Vector (Mut S) 8 Float
          badMutOut = TMStorable (staticDimsU @'[8]) badMutVec
      planVec8 <- compile (\(x :: Vector E 8 Float) -> mapTensor (+ 1) x)
      runInto planVec8 (repeatTensor 1) badMutOut `shouldThrow` anyErrorCall

      -- Aliasing output Tensor (Mut S) with an input via unsafeFreeze must be rejected
      planId <- compile (\(x :: Matrix E 4 4 Float) -> transpose x)
      buf <- newMut :: IO (Matrix (Mut S) 4 4 Float)
      aliased <- unsafeFreeze buf
      runInto planId aliased buf `shouldThrow` anyErrorCall

      -- fromListWith RowMajor, fromLists, and fromStorableVector length checks
      evaluate (fromListWith RowMajor [1, 2, 3] :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromListWith RowMajor [1 ..] :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromLists [[1, 2, 3]] :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromLists [[1, 2, 3], [4, 5]] :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromLists (repeat [1, 2, 3]) :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromLists [[1 ..], [4, 5, 6]] :: Matrix S 2 3 Float) `shouldThrow` anyErrorCall
      evaluate (fromStorableVector (VS.fromList [1, 2]) :: Vector S 4 Float) `shouldThrow` anyErrorCall

  describe "CUDA Codegen" $ do
    it "emits fused CUDA kernels with zero-copy broadcast and cuBLAS GEMM with CUBLAS_OP_T" $ do
      let expr :: Matrix E 64 32 Float
          expr =
            mapTensor sigmoid $
              ((input0 :: Matrix E 64 16 Float) |*| transpose (input1 :: Matrix E 32 16 Float))
                |+| broadcastRow (input2 :: Vector E 32 Float)
          cudaSrc = emitCUDA expr
      cudaSrc `shouldSatisfy` ("#include <cublas_v2.h>" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("cublasSgemm(" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("CUBLAS_OP_T" `isInfixOf`)
      cudaSrc `shouldSatisfy` (not . ("htensor_bcast_row_" `isInfixOf`))
      cudaSrc `shouldSatisfy` ("[i / 64ULL]" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("__global__ void htensor_fused_ew_" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("expf(" `isInfixOf`)
      cudaSrc `shouldSatisfy` (not . ("htensor_tiled_transpose" `isInfixOf`))
      let report = prettyOptReport expr
      report `shouldSatisfy` ("transpose->GEMM fused:  1" `isInfixOf`)
      let (_, mp, _) = optimizeGraph (lowerTensor expr)
      IM.size (mpNodeLoc mp) `shouldSatisfy` (> 0)
      length (mpSlotSizes mp) `shouldBe` 1
      size @'[64, 32] `shouldBe` 2048

    it "emits exact 64-bit integer helpers for I64 CUDA max/min" $ do
      let expr :: Vector E 16 Int
          expr = mapTensor (\x -> maxScalar x (lit 100000000000000001)) input0
          cudaSrc = emitCUDA expr
      cudaSrc `shouldSatisfy` ("htensor_imax64(" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("100000000000000001LL" `isInfixOf`)

    it "threads CompileConfig (strictConfig / defaultConfig / fastConfig) through CUDA codegen" $ do
      let expr :: Vector E 16 Float
          expr = mapTensor (\x -> x * lit 0) input0
          strictCuda = emitCUDAWith strictConfig expr
          balancedCuda = emitCUDAWith defaultConfig expr
          fastCuda = emitCUDAWith fastConfig expr
      strictCuda `shouldSatisfy` ("--fmad=false" `isInfixOf`)
      strictCuda `shouldSatisfy` ("* 0.0f" `isInfixOf`)
      balancedCuda `shouldSatisfy` ("--fmad=true" `isInfixOf`)
      balancedCuda `shouldSatisfy` ("* 0.0f" `isInfixOf`)
      fastCuda `shouldSatisfy` ("--use_fast_math" `isInfixOf`)
      fastCuda `shouldSatisfy` (not . ("* 0.0f" `isInfixOf`))

    it "handles zero-sized / zero-k tensors safely in CUDA codegen and uses 64-bit size_t indexing" $ do
      -- Zero-m / zero-n Int MatMul and Transpose must never emit dim3(0, ...)
      let zIntMM :: Matrix E 0 3 Int
          zIntMM = (input0 :: Matrix E 0 4 Int) |*| (input1 :: Matrix E 4 3 Int)
          cudaZIntMM = emitCUDA zIntMM
      cudaZIntMM `shouldSatisfy` (not . ("dim3(0," `isInfixOf`))
      cudaZIntMM `shouldSatisfy` (not . ("htensor_int_gemm<<<" `isInfixOf`))

      let zTrans :: Matrix E 4 0 Float
          zTrans = transpose (input0 :: Matrix E 0 4 Float)
          cudaZTrans = emitCUDA zTrans
      cudaZTrans `shouldSatisfy` (not . ("dim3(0," `isInfixOf`))
      cudaZTrans `shouldSatisfy` (not . ("htensor_tiled_transpose<<<" `isInfixOf`))

      -- Zero-k Float MatMul (including transposed) must zero-fill with cudaMemsetAsync, never call cublasSgemm with lda=0
      let zKMM :: Matrix E 4 3 Float
          zKMM = transpose (input0 :: Matrix E 0 4 Float) |*| transpose (input1 :: Matrix E 3 0 Float)
          cudaZKMM = emitCUDA zKMM
      cudaZKMM `shouldSatisfy` ("cudaMemsetAsync(" `isInfixOf`)
      cudaZKMM `shouldSatisfy` (not . ("cublasSgemm(" `isInfixOf`))

      -- Zero-sized fused broadcast elementwise must not emit division/modulo by 0
      let zBcast :: Matrix E 0 4 Float
          zBcast = mapTensor (+ 1) (broadcastRow (input0 :: Vector E 4 Float))
          cudaZBcast = emitCUDA zBcast
      cudaZBcast `shouldSatisfy` (not . ("/ 0" `isInfixOf`))
      cudaZBcast `shouldSatisfy` (not . ("% 0" `isInfixOf`))

      -- Normal CUDA kernels use size_t indexing (not 32-bit int)
      let normCuda = emitCUDA (mapTensor (+ 1) (input0 :: Matrix E 64 32 Float))
      normCuda `shouldSatisfy` ("size_t" `isInfixOf`)

      -- CUDA signum preserves NaN and -0.0 in StrictMath
      let sigCuda = emitCUDA (mapTensor signum (input0 :: Vector E 8 Float))
      sigCuda `shouldSatisfy` ("isnan(" `isInfixOf`)

    it "emits checked C ABI entrypoints, cuBLAS math mode, tiled I64 GEMM, and strict vs deterministic sumAll" $ do
      let mmExpr :: Matrix E 16 16 Float
          mmExpr = (input0 :: Matrix E 16 16 Float) |*| (input1 :: Matrix E 16 16 Float)
          strictMm = emitCUDAWith strictConfig mmExpr
          balMm = emitCUDAWith balancedConfig mmExpr
      strictMm `shouldSatisfy` ("htensor_cuda_run(" `isInfixOf`)
      strictMm `shouldSatisfy` ("htensor_cuda_entry(" `isInfixOf`)
      strictMm `shouldSatisfy` ("HTENSOR_CUDA_CHECK(" `isInfixOf`)
      strictMm `shouldSatisfy` ("HTENSOR_CUBLAS_CHECK(" `isInfixOf`)
      strictMm `shouldSatisfy` ("CUBLAS_PEDANTIC_MATH" `isInfixOf`)
      balMm `shouldSatisfy` ("CUBLAS_DEFAULT_MATH" `isInfixOf`)

      let intMmExpr :: Matrix E 24 20 Int
          intMmExpr = (input0 :: Matrix E 24 32 Int) |*| (input1 :: Matrix E 32 20 Int)
          intMmCuda = emitCUDA intMmExpr
      intMmCuda `shouldSatisfy` ("__shared__ int64_t As[16][16];" `isInfixOf`)

      let sumBigExpr :: Scalar E Float
          sumBigExpr = sumAll (input0 :: Vector E 4096 Float)
          strictSum = emitCUDAWith strictConfig sumBigExpr
          balSum = emitCUDAWith balancedConfig sumBigExpr
      strictSum `shouldSatisfy` ("htensor_sum_all_strict" `isInfixOf`)
      balSum `shouldSatisfy` ("htensor_sum_all_det" `isInfixOf`)
      balSum `shouldSatisfy` ("d_reduce_ws" `isInfixOf`)

      let sumZeroExpr :: Scalar E Float
          sumZeroExpr = sumAll (input0 :: Vector E 0 Float)
          zeroSumCuda = emitCUDA sumZeroExpr
      zeroSumCuda `shouldSatisfy` ("cudaMemsetAsync(" `isInfixOf`)
      zeroSumCuda `shouldSatisfy` (not . ("htensor_sum_all_" `isInfixOf`))

      -- Scalar access is hoisted outside the elementwise grid-stride loop
      let scExpr :: Vector E 32 Float
          scExpr = scaleTensor (input1 :: Scalar E Float) (input0 :: Vector E 32 Float)
          scCuda = emitCUDA scExpr
      scCuda `shouldSatisfy` ("const float s" `isInfixOf`)

  describe "CUDA JIT + cuBLAS Execution" $ do
    let requireCUDA :: IO () -> Expectation
        requireCUDA action = do
          ok <- cudaAvailable
          if not ok
            then pendingWith "CUDA / nvcc GPU runtime not available in this environment"
            else action

    it "matches oracle across all 4 MatMul transpose combinations (NN, NT, TN, TT) for F32, F64, I64, and zero-k" $
      requireCUDA $ do
        let laNN :: Matrix S 23 19 Float
            laNN = generate (\(i :. j :. Z) -> sin (fromIntegral (i + 1)) * 0.4 + cos (fromIntegral (j + 2)) * 0.2)
            lbNN :: Matrix S 19 17 Float
            lbNN = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 2 + j)) * 0.3)
            laTN = refTranspose laNN
            lbNT = refTranspose lbNN
            refLF = refMatMul laNN lbNN
        cpNN <- compileOn @CUDA (\x y -> x |*| y)
        cpNT <- compileOn @CUDA (\x y -> x |*| transpose y)
        cpTN <- compileOn @CUDA (\x y -> transpose x |*| y)
        cpTT <- compileOn @CUDA (\x y -> transpose x |*| transpose y)
        runHost cpNN laNN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
        runHost cpNT laNN lbNT >>= \g -> shouldMatchS 1e-4 g refLF
        runHost cpTN laTN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
        runHost cpTT laTN lbNT >>= \g -> shouldMatchS 1e-4 g refLF

        let daNN :: Matrix S 18 22 Double
            daNN = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j)) * 0.5)
            dbNN :: Matrix S 22 15 Double
            dbNN = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2)) * 0.4)
            daTN = refTranspose daNN
            dbNT = refTranspose dbNN
            refLD = refMatMul daNN dbNN
        dpTT <- compileOn @CUDA (\x y -> transpose x |*| transpose y)
        runHost dpTT daTN dbNT >>= \g -> shouldMatchS 1e-10 g refLD

        let iaNN :: Matrix S 23 37 Int
            iaNN = generate (\(i :. j :. Z) -> i * 7 - j * 3 + 2)
            ibNN :: Matrix S 37 19 Int
            ibNN = generate (\(i :. j :. Z) -> i * 2 + j * 5 - 4)
            iaTN = refTranspose iaNN
            ibNT = refTranspose ibNN
            refI = refMatMul iaNN ibNN
        ipNN <- compileOn @CUDA (\x y -> x |*| y)
        ipNT <- compileOn @CUDA (\x y -> x |*| transpose y)
        ipTN <- compileOn @CUDA (\x y -> transpose x |*| y)
        ipTT <- compileOn @CUDA (\x y -> transpose x |*| transpose y)
        runHost ipNN iaNN ibNN >>= \g -> shouldMatchS 0 g refI
        runHost ipNT iaNN ibNT >>= \g -> shouldMatchS 0 g refI
        runHost ipTN iaTN ibNN >>= \g -> shouldMatchS 0 g refI
        runHost ipTT iaTN ibNT >>= \g -> shouldMatchS 0 g refI

        let zA :: Matrix S 4 0 Float
            zA = fromList []
            zB :: Matrix S 0 3 Float
            zB = fromList []
        planZeroK <- compileOn @CUDA (\x y -> x |*| y)
        runHost planZeroK zA zB >>= \g -> shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Float)

    it "matches oracle on neural forward pass, 4-mode fused broadcast, transpose, rowAt/colAt, diagonal, copy-out, and backend-polymorphic runHost" $
      requireCUDA $ do
        let x :: Matrix S 17 8 Float
            x = generate (\(i :. j :. Z) -> fromIntegral ((i * 7 + j * 3) `mod` 13) * 0.1 - 0.5)
            w :: Matrix S 12 8 Float
            w = generate (\(i :. j :. Z) -> fromIntegral ((i * 5 - j * 2) `mod` 11) * 0.08)
            b :: Vector S 12 Float
            b = generate (\(i :. Z) -> fromIntegral i * 0.05 - 0.2)
            xw = refMatMul x (refTranspose w)
            refOut :: Matrix S 17 12 Float
            refOut = generate (\(i :. j :. Z) -> sigmoid ((xw ! (i :. j :. Z)) + (b ! (j :. Z))))
            -- Backend-polymorphic host execution helper working identically on Plan CPU and Plan CUDA
            evalLayer ::
              (Backend bk) =>
              Plan bk '[Sh '[17, 8], Sh '[12, 8], Sh '[12]] (Sh '[17, 12]) Float ->
              IO (Matrix S 17 12 Float)
            evalLayer p = runHost p x w b
        cpuPlan <- compileOn @CPU $ \xE wE bE ->
          mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
        gpuPlan <- compileOn @CUDA $ \xE wE bE ->
          mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
        gotCpu <- evalLayer cpuPlan
        gotGpu <- evalLayer gpuPlan
        outMut <- newMut :: IO (Matrix (Mut S) 17 12 Float)
        runHostInto gpuPlan x w b outMut
        gotMut <- freeze outMut
        shouldMatchS 1e-5 gotCpu refOut
        shouldMatchS 1e-5 gotGpu refOut
        shouldMatchS 1e-5 gotMut refOut

        let m :: Matrix S 6 6 Double
            m = generate (\(i :. j :. Z) -> fromIntegral (i * 6 + j + 1) * 0.1)
        computeOn @CUDA (transpose (constTensor m)) >>= \g -> shouldMatchS 1e-12 g (refTranspose m)
        computeOn @CUDA (rowAt @3 (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(j :. Z) -> m ! (3 :. j :. Z)))
        computeOn @CUDA (colAt @4 (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(i :. Z) -> m ! (i :. 4 :. Z)))
        computeOn @CUDA (diagonal (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(i :. Z) -> m ! (i :. i :. Z)))

        -- Direct copy-out plan
        pId <- compileOn @CUDA (\(vE :: Vector E 4 Float) -> vE)
        runHost pId (fromList [1, 2, 3, 4]) >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

    it "enforces strictConfig IEEE-754 (no FMA contraction, strict sumAll, NaN/-0.0) and deterministic multi-block sumAll" $
      requireCUDA $ do
        let a32 :: Float
            a32 = 1.0 + 2 ** (-23)
            c32 = -(a32 * a32)
        planFma32 <-
          compileOnWith @CUDA strictConfig $ \(x :: Vector E 4 Float) y z ->
            (x |⊙| y) |+| z
        gotFma32 <- runHost planFma32 (repeatTensor a32) (repeatTensor a32) (repeatTensor c32)
        VS.toList (toStorableVector gotFma32) `shouldBe` replicate 4 0.0

        let cancelVec :: Vector S 9 Float
            cancelVec = fromList [16777216, 1, 1, 1, 1, 1, 1, 1, -16777216]
        planSumStrict <- compileOnWith @CUDA strictConfig (\(x :: Vector E 9 Float) -> sumAll x)
        gotSumStrict <- runHost planSumStrict cancelVec
        VS.toList (toStorableVector gotSumStrict) `shouldBe` [0.0 :: Float]

        planSumBig <- compileOnWith @CUDA balancedConfig (\(x :: Vector E 65536 Float) -> sumAll x)
        let bigVec :: Vector S 65536 Float
            bigVec = repeatTensor 0.1
        gotBig1 <- runHost planSumBig bigVec
        gotBig2 <- runHost planSumBig bigVec
        castFloatToWord32 (gotBig1 ! Z) `shouldBe` castFloatToWord32 (gotBig2 ! Z)
        abs (realToFrac (gotBig1 ! Z) - (6553.6 :: Double)) `shouldSatisfy` (<= 1e-2)

        -- NaN propagation in multi-block deterministic sumAll
        let nanVec :: Vector S 2053 Float
            nanVec = generate (\(i :. Z) -> if i == 1500 then 0 / 0 else 1.0)
        planSumOdd <- compileOnWith @CUDA balancedConfig (\(x :: Vector E 2053 Float) -> sumAll x)
        gotNanSum <- runHost planSumOdd nanVec
        isNaN (gotNanSum ! Z) `shouldBe` True

    it "supports Tensor D / Tensor (Mut D) native GPU execution via run/runInto/runIntoAsync, zero-copy reshape, freeze, aliasing & use-after-free checks" $
      requireCUDA $ do
        let a :: Matrix S 16 12 Float
            a = generate (\(i :. j :. Z) -> fromIntegral (i + j) * 0.05)
            b :: Matrix S 12 10 Float
            b = generate (\(i :. j :. Z) -> fromIntegral (i - j) * 0.04)
            ref = refMatMul a b
        plan <- compileOn @CUDA (\x y -> x |*| y)
        da <- toDevice a
        db <- toDevice b
        dc <- run plan da db
        got1 <- fromDevice dc
        shouldMatchS 1e-4 got1 ref

        -- Zero-copy TensorRepr D reshape on GPU without PCIe transfer
        let dcFlat :: Vector D 160 Float
            dcFlat = reshape dc
            dcMat :: Matrix D 16 10 Float
            dcMat = reshape dcFlat
        gotReshaped <- fromDevice dcMat
        shouldMatchS 1e-4 gotReshaped ref

        -- Mutable Tensor (Mut D) + async launch + syncPlan + independent freeze snapshot
        dcMut <- newMut :: IO (Matrix (Mut D) 16 10 Float)
        runIntoAsync plan da db dcMut
        syncPlan plan
        dcFrozen <- freeze dcMut
        -- Overwriting dcMut must NOT mutate the freeze snapshot
        copyToDevice (zeroTensor :: Matrix S 16 10 Float) dcMut
        gotFrozen <- fromDevice dcFrozen
        shouldMatchS 1e-4 gotFrozen ref

        -- Reject device input/output aliasing via unsafeFreeze
        planT <- compileOn @CUDA (\(x :: Matrix E 4 4 Float) -> transpose x)
        dmMut <- newMut :: IO (Matrix (Mut D) 4 4 Float)
        copyToDevice (repeatTensor 1 :: Matrix S 4 4 Float) dmMut
        dmAliased <- unsafeFreeze dmMut
        runInto planT dmAliased dmMut `shouldThrow` anyErrorCall

        -- Reject use after explicit freeImm / freeMut
        freeMut dmMut
        fromDevice dmAliased `shouldThrow` anyErrorCall
        freeImm da
        freeImm db
        freeImm dc
        freeImm dcFrozen
        freeMut dcMut

    it "is thread-safe across concurrent threads and supports clonePlan on CUDA" $
      requireCUDA $ do
        plan <- compileOn @CUDA $ \(a :: Matrix E 16 16 Float) (b :: Matrix E 16 16 Float) ->
          mapTensor sigmoid ((a |*| transpose b) |+| oneTensor)
        let inputs =
              [ ( repeatTensor (fromIntegral k * 0.05) :: Matrix S 16 16 Float,
                  repeatTensor (fromIntegral k * 0.03 + 0.1) :: Matrix S 16 16 Float
                )
              | k <- [1 :: Int .. 8]
              ]
        expected <- forM inputs $ \(a, b) -> runHost plan a b
        dones <- replicateM 8 newEmptyMVar
        forM_ (zip inputs dones) $ \((a, b), mv) ->
          forkIO $ do
            r <- runHost plan a b
            putMVar mv r
        gotConcurrent <- mapM takeMVar dones
        forM_ (zip gotConcurrent expected) $ \(g, e) -> shouldMatchS 1e-5 g e

        plan2 <- clonePlan plan
        let (a0, b0) = inputs !! 0
        rClone <- runHost plan2 a0 b0
        shouldMatchS 1e-5 rClone (expected !! 0)

    it "matches oracle on unified IndexLayout views, Map-View-Reduce, axis reductions, epilogue GEMM, slice2D GEMM, and batched matmul on CUDA" $
      requireCUDA $ do
        -- Zero-copy slice2D directly into cuBLAS GEMM
        let bigA :: Matrix S 28 24 Double
            bigA = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 5 + j + 1)) * 0.4)
            bigB :: Matrix S 26 22 Double
            bigB = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 3 + 2)) * 0.3)
            subA :: Matrix S 18 16 Double
            subA = generate (\(i :. j :. Z) -> bigA ! ((i + 3) :. (j + 2) :. Z))
            subB :: Matrix S 16 14 Double
            subB = generate (\(i :. j :. Z) -> bigB ! ((i + 4) :. (j + 5) :. Z))
            refSubGemm = refMatMul subA subB
        planSubGemm <- compileOn @CUDA $ \(x :: Matrix E 28 24 Double) (y :: Matrix E 26 22 Double) ->
          slice2D @3 @18 @2 @16 x |*| slice2D @4 @16 @5 @14 y
        runHost planSubGemm bigA bigB >>= \g -> shouldMatchS 1e-10 g refSubGemm

        -- Fused trace, normSq, dot, sumAxis (small & large block-reduce), maxAxis, minAxis
        let mBig :: Matrix S 64 40 Float
            mBig = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 7 + j + 1)) * 0.5)
            refSum0 :: Vector S 40 Float
            refSum0 = generate (\(j :. Z) -> sum [mBig ! (i :. j :. Z) | i <- [0 .. 63]])
            refMax1 :: Vector S 64 Float
            refMax1 = generate (\(i :. Z) -> maximum [mBig ! (i :. j :. Z) | j <- [0 .. 39]])
            refMin0 :: Vector S 40 Float
            refMin0 = generate (\(j :. Z) -> minimum [mBig ! (i :. j :. Z) | i <- [0 .. 63]])
        computeOn @CUDA (sumAxis @0 (constTensor mBig)) >>= \g -> shouldMatchS 1e-4 g refSum0
        computeOn @CUDA (maxAxis @1 (constTensor mBig)) >>= \g -> shouldMatchS 1e-5 g refMax1
        computeOn @CUDA (minAxis @0 (constTensor mBig)) >>= \g -> shouldMatchS 1e-5 g refMin0

        let v64 :: Vector S 64 Double
            v64 = generate (\(i :. Z) -> fromIntegral i * 0.1 - 3.0)
            refNs = sum [(v64 ! (i :. Z)) ** 2 | i <- [0 .. 63]]
        gotNs <- computeOn @CUDA (normSq (constTensor v64))
        abs (gotNs ! Z - refNs) `shouldSatisfy` (<= 1e-10)

        -- Contract epilogue (w - rate * (e^T * a)) and in-place (A*B + C*D) on CUDA
        let w0 :: Matrix S 18 16 Double
            w0 = generate (\(i :. j :. Z) -> fromIntegral (i - j) * 0.1)
            e0 :: Matrix S 20 18 Double
            e0 = generate (\(i :. j :. Z) -> sin (fromIntegral (i + j)) * 0.2)
            a0 :: Matrix S 20 16 Double
            a0 = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 2 + j)) * 0.3)
            eTa = refMatMul (refTranspose e0) a0
            refUpdW :: Matrix S 18 16 Double
            refUpdW = generate (\ix -> (w0 ! ix) - 0.15 * (eTa ! ix))
        planUpdW <- compileOn @CUDA $ \(wE :: Matrix E 18 16 Double) (eE :: Matrix E 20 18 Double) (aE :: Matrix E 20 16 Double) ->
          wE |-| (0.15 .*| (transpose eE |*| aE))
        runHost planUpdW w0 e0 a0 >>= \g -> shouldMatchS 1e-10 g refUpdW

        let refSumGemm :: Matrix S 18 14 Double
            refSumGemm =
              let m1 = refMatMul subA subB
               in generate (\ix -> 2 * (m1 ! ix))
        planSumGemm <- compileOn @CUDA $ \(x1 :: Matrix E 18 16 Double) (y1 :: Matrix E 16 14 Double) (x2 :: Matrix E 18 16 Double) (y2 :: Matrix E 16 14 Double) ->
          (x1 |*| y1) |+| (x2 |*| y2)
        runHost planSumGemm subA subB subA subB >>= \g -> shouldMatchS 1e-10 g refSumGemm

        -- Strided-batched cuBLAS matmul (Double & Int64) with per-batch transpose via permute @[1, 0, 2]
        let ba :: BatchedMatrix S 16 12 4 Double
            ba = generate (\(i :. j :. b :. Z) -> sin (fromIntegral (i + j * 3 + b * 7)) * 0.4)
            bbT :: BatchedMatrix S 14 12 4 Double
            bbT = generate (\(i :. j :. b :. Z) -> cos (fromIntegral (i * 2 + j + b * 5)) * 0.3)
            refBmm :: BatchedMatrix S 16 14 4 Double
            refBmm =
              generate $ \(i :. j :. b :. Z) ->
                sum [(ba ! (i :. k :. b :. Z)) * (bbT ! (j :. k :. b :. Z)) | k <- [0 .. 11]]
        planBmm <- compileOn @CUDA $ \(x :: BatchedMatrix E 16 12 4 Double) (y :: BatchedMatrix E 14 12 4 Double) ->
          x |*| permute @'[1, 0, 2] y
        runHost planBmm ba bbT >>= \g -> shouldMatchS 1e-10 g refBmm

        let baI :: BatchedMatrix S 12 10 3 Int
            baI = generate (\(i :. j :. b :. Z) -> i * 3 - j * 2 + b * 5)
            bbI :: BatchedMatrix S 10 8 3 Int
            bbI = generate (\(i :. j :. b :. Z) -> i + j * 4 - b * 3)
            refBmmI :: BatchedMatrix S 12 8 3 Int
            refBmmI =
              generate $ \(i :. j :. b :. Z) ->
                sum [(baI ! (i :. k :. b :. Z)) * (bbI ! (k :. j :. b :. Z)) | k <- [0 .. 9]]
        planBmmI <- compileOn @CUDA $ \(x :: BatchedMatrix E 12 10 3 Int) (y :: BatchedMatrix E 10 8 3 Int) ->
          x |*| y
        runHost planBmmI baI bbI >>= \g -> shouldMatchS 0 g refBmmI

    it "supports multi-output Plans (host & GPU-resident Tensor D) and fused whole-step Symbolic AD on CUDA" $
      requireCUDA $ do
        let x :: Matrix S 17 8 Float
            x = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.4)
            w :: Matrix S 12 8 Float
            w = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.3)
            b :: Vector S 12 Float
            b = generate (\(i :. Z) -> fromIntegral i * 0.05 - 0.2)
            xw = refMatMul x (refTranspose w)
            refZ :: Matrix S 17 12 Float
            refZ = generate (\(i :. j :. Z) -> (xw ! (i :. j :. Z)) + (b ! (j :. Z)))
            refA :: Matrix S 17 12 Float
            refA = generate (\ix -> sigmoid (refZ ! ix))

        gpuZA <- compileOn @CUDA $ \(xE :: Matrix E 17 8 Float) (wE :: Matrix E 12 8 Float) (bE :: Vector E 12 Float) ->
          let z = (xE |*| transpose wE) |+| broadcastRow bE
           in (z, mapTensor sigmoid z)
        -- Explicit cross-bus host multi-output runHost
        (gotZ, gotA) <- runHost gpuZA x w b
        shouldMatchS 1e-4 gotZ refZ
        shouldMatchS 1e-4 gotA refA

        -- Native zero-copy GPU-resident multi-output run
        dx <- toDevice x
        dw <- toDevice w
        db <- toDevice b
        (dz, da) <- run gpuZA dx dw db
        fromDevice dz >>= \z' -> shouldMatchS 1e-4 z' refZ
        fromDevice da >>= \a' -> shouldMatchS 1e-4 a' refA
        freeImm dx
        freeImm dw
        freeImm db
        freeImm dz
        freeImm da

        -- Single-Plan Symbolic AD training step on CUDA matching CPU oracle bit-accurately
        let mlpX :: Matrix S 8 2 Double
            mlpX = fromLists [[0, 0], [0, 1], [1, 0], [1, 1], [0.1, 0.2], [0.1, 0.9], [0.9, 0.1], [0.9, 0.8]]
            mlpY :: Matrix S 8 1 Double
            mlpY = fromLists [[0], [1], [1], [0], [0], [1], [1], [0]]
            w1Init :: Matrix S 6 2 Double
            w1Init = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.6)
            b1Init :: Vector S 6 Double
            b1Init = repeatTensor 0.0
            w2Init :: Matrix S 1 6 Double
            w2Init = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.6)
            b2Init :: Vector S 1 Double
            b2Init = repeatTensor 0.0
            stepExpr xE yE w1E b1E w2E b2E =
              let lr = 0.5 :: Double
                  mlpLoss (w1', b1', w2', b2') =
                    let h = mapTensor sigmoid ((xE |*| transpose w1') |+| broadcastRow b1')
                        out = mapTensor sigmoid ((h |*| transpose w2') |+| broadcastRow b2')
                        diff = out |-| yE
                     in 0.5 .*| sumAll (diff |⊙| diff)
                  (lVal, (dw1, db1, dw2, db2)) = valAndGrad mlpLoss (w1E, b1E, w2E, b2E)
               in ( lVal,
                    w1E |-| (lr .*| dw1),
                    b1E |-| (lr .*| db1),
                    w2E |-| (lr .*| dw2),
                    b2E |-| (lr .*| db2)
                  )
        cpuStep <- compileOn @CPU stepExpr
        gpuStep <- compileOn @CUDA stepExpr
        (cl, cw1, cb1, cw2, cb2) <- run cpuStep mlpX mlpY w1Init b1Init w2Init b2Init
        (gl, gw1, gb1, gw2, gb2) <- runHost gpuStep mlpX mlpY w1Init b1Init w2Init b2Init
        shouldMatchS 1e-10 gl cl
        shouldMatchS 1e-10 gw1 cw1
        shouldMatchS 1e-10 gb1 cb1
        shouldMatchS 1e-10 gw2 cw2
        shouldMatchS 1e-10 gb2 cb2

        -- E-Graph optimized chain, factored GEMM, scale-hoisted contraction, and CUDA CostModel Softmax
        let egA :: Matrix S 24 24 Double
            egA = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.25)
            egB :: Matrix S 24 24 Double
            egB = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 5 + 2)) * 0.2)
            egC :: Matrix S 24 4 Double
            egC = generate (\(i :. j :. Z) -> fromIntegral (i - j * 2 + 1) * 0.05)
            egCSq :: Matrix S 24 24 Double
            egCSq = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 2 - j + 3)) * 0.15)
            refChain = refMatMul (refMatMul egA egB) egC
            refDist =
              let ab = refMatMul egA egB
                  ac = refMatMul egA egCSq
               in generate (\ix -> (ab ! ix) + (ac ! ix))
            refAttn =
              let abT = refMatMul egA (refTranspose egB)
               in generate (\ix -> 0.125 * (abT ! ix))
        gpChain <- compileOn @CUDA $ \(mA :: Matrix E 24 24 Double) (mB :: Matrix E 24 24 Double) (mC :: Matrix E 24 4 Double) ->
          (mA |*| mB) |*| mC
        gpDist <- compileOn @CUDA $ \(mA :: Matrix E 24 24 Double) (mB :: Matrix E 24 24 Double) (mC :: Matrix E 24 24 Double) ->
          (mA |*| mB) |+| (mA |*| mC)
        gpAttn <- compileOn @CUDA $ \(q :: Matrix E 24 24 Double) (k :: Matrix E 24 24 Double) ->
          (0.125 .*| q) |*| transpose k
        runHost gpChain egA egB egC >>= \g -> shouldMatchS 1e-10 g refChain
        runHost gpDist egA egB egCSq >>= \g -> shouldMatchS 1e-10 g refDist
        runHost gpAttn egA egB >>= \g -> shouldMatchS 1e-10 g refAttn

        let smIn :: Vector S 64 Double
            smIn = generate (\(i :. Z) -> fromIntegral i * 0.05 - 1.5)
            smRef :: Vector S 64 Double
            smRef =
              let exps = [exp (smIn ! (i :. Z)) | i <- [0 .. 63]]
                  s = sum exps
               in fromList (map (/ s) exps)
        gpSm <- compileOn @CUDA $ \(v :: Vector E 64 Double) ->
          letTensor (mapTensor exp v) $ \ex -> ex |/| broadcastScalar (sumAll ex)
        maximum (0 : mpSlotSizes (planMemoryPlan gpSm)) `shouldBe` 1
        runHost gpSm smIn >>= \g -> shouldMatchS 1e-12 g smRef
