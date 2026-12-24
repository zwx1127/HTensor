{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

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
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Tensor.Source.Vector as VT
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import GHC.Float (castDoubleToWord64, castFloatToWord32)
import GHC.TypeLits (KnownNat, natVal)
import Test.Hspec

refMatMul ::
  forall m p n e.
  (KnownNat m, KnownNat p, KnownNat n, Num e, VS.Storable e) =>
  Matrix S m p e ->
  Matrix S p n e ->
  Matrix S m n e
refMatMul a b =
  let pVal = fromIntegral (natVal (Proxy @p))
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
      let hasTranspose = any (\n -> case nodeOp n of OpTranspose {} -> True; _ -> False) (gNodes optG)
      hasTranspose `shouldBe` False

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
      let hasBcast = any (\n -> case nodeOp n of OpBroadcastRow {} -> True; _ -> False) (gNodes optG)
      hasBcast `shouldBe` False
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
          noSzCfg = withMath strictMath {ignoreSignedZeros = True}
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
          matmuls = length [n | n <- gNodes optShared, case nodeOp n of OpMatMul {} -> True; _ -> False]
      length (gConsts optShared) `shouldBe` 1
      matmuls `shouldBe` 1

    it "preserves sharing via letTensor and CSE" $ do
      let x = input0 :: Matrix E 16 16 Float
          w = input1 :: Matrix E 16 16 Float
          exprCse :: Matrix E 16 16 Float
          exprCse = (x |*| w) |+| mapTensor sigmoid (x |*| w)
          (optCse, _, _) = optimizeGraph (lowerTensor exprCse)
          matmuls = length [n | n <- gNodes optCse, case nodeOp n of OpMatMul {} -> True; _ -> False]
      matmuls `shouldBe` 1

      let exprLet :: Matrix E 16 16 Float
          exprLet = letTensor (x |*| w) $ \z -> (z |⊙| mapTensor sigmoid' z) |+| z
          (optLet, _, _) = optimizeGraph (lowerTensor exprLet)
          matmulsLet = length [n | n <- gNodes optLet, case nodeOp n of OpMatMul {} -> True; _ -> False]
      matmulsLet `shouldBe` 1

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
      let rm3d :: Tensor S (2 >< 3 >< 4 >< Z) Int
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
      countSubstr "exp(" (cpSourceC planSig) `shouldBe` 1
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
      length (gNodes (cpGraph planMulZeroFast)) `shouldBe` 1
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
      cpSourceC planSumOdd `shouldSatisfy` ("htensor_sum_det_f32" `isInfixOf`)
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
      isNaN (head (VS.toList (toStorableVector gotFoldNanSig))) `shouldBe` True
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
      isNegativeZero (head (VS.toList (toStorableVector gotFoldMaxZ))) `shouldBe` False
      isNegativeZero (head (VS.toList (toStorableVector gotFoldMinZ))) `shouldBe` True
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
      isNegativeZero (head (VS.toList (toStorableVector gotNegSum))) `shouldBe` True
      gotPosSum <- computeWith balancedConfig (constTensor posZVec |+| constTensor negZVec)
      isNegativeZero (head (VS.toList (toStorableVector gotPosSum))) `shouldBe` False

      -- ScalarLit CSE must NOT merge -0.0 and +0.0, and must handle NaN literals safely
      planLitSign <- compileWith balancedConfig $ \(x :: Vector E 1 Float) ->
        mapTensor (\a -> (lit 1 / (a + lit (-0.0))) + (lit 1 / (a + lit 0.0))) x
      gotLitSign <- run planLitSign negZVec
      -- (-0.0) + (-0.0) = -0.0 -> 1/(-0.0) = -Inf; (-0.0) + (+0.0) = +0.0 -> 1/(+0.0) = +Inf; -Inf + Inf = NaN
      isNaN (head (VS.toList (toStorableVector gotLitSign))) `shouldBe` True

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
      compute (columnAt @0 (constTensor zMat04)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor zMat04 |*| constTensor (repeatTensor 1 :: Matrix S 4 3 Float)) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor (repeatTensor 1 :: Matrix S 3 4 Float) |*| constTensor zMat40) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (constTensor zMat00 |*| constTensor zMat00) >>= \g -> VS.toList (toStorableVector g) `shouldBe` []
      compute (transpose (constTensor zMat04) |*| transpose (constTensor (fromList [] :: Matrix S 3 0 Float))) >>= \g ->
        shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Float)
      compute (constTensor (fromList [] :: Matrix S 4 0 Int) |*| constTensor (fromList [] :: Matrix S 0 3 Int)) >>= \g ->
        shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Int)

      -- Direct copy-out plans (id, const, reshape input, reshape transpose)
      pId <- compile (\(x :: Vector E 4 Float) -> x)
      mpOutputNeedsCopy (cpMemoryPlan pId) `shouldBe` True
      run pId v4 >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

      pConst <- compile (constTensor v4)
      mpOutputNeedsCopy (cpMemoryPlan pConst) `shouldBe` True
      run pConst >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

      pReshapeIn <- compile (\(x :: Vector E 4 Float) -> reshape x :: Matrix E 2 2 Float)
      mpOutputNeedsCopy (cpMemoryPlan pReshapeIn) `shouldBe` True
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
      let t3d :: Tensor S (2 >< 3 >< 4 >< Z) Double
          t3d = generate (\(i :. j :. k :. Z) -> fromIntegral (i * 100 + j * 10 + k))
      forM_ [0 .. 23] $ \lin ->
        toIndex (Proxy @(2 >< 3 >< 4 >< Z)) (fromIndex (Proxy @(2 >< 3 >< 4 >< Z)) lin) `shouldBe` lin
      inShape (Proxy @(2 >< 3 >< 4 >< Z)) (1 :. 2 :. 3 :. Z) `shouldBe` True
      inShape (Proxy @(2 >< 3 >< 4 >< Z)) (2 :. 0 :. 0 :. Z) `shouldBe` False
      inShape (Proxy @(2 >< 3 >< 4 >< Z)) (-1 :. 0 :. 0 :. Z) `shouldBe` False
      got3d <- compute (mapTensor (\x -> x * 2 + 1) (constTensor t3d))
      let ref3d :: Tensor S (2 >< 3 >< 4 >< Z) Double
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
      planSparse <- compileRaw sparseExpr :: IO (CompiledPlan '[4 >< Z, 4 >< Z, 4 >< Z, 4 >< Z] (4 >< Z) Float)
      let d0 = repeatTensor 0 :: Vector S 1 Float -- dummy unused slot 0
          d1 = fromList [1, 2, 3, 4] :: Vector S 4 Float
          d2 = repeatTensor 0 :: Vector S 1 Float -- dummy unused slot 2
          d3 = fromList [10, 20, 30, 40] :: Vector S 4 Float
      gotSparse <- runN planSparse [SomeTensorS d0, SomeTensorS d1, SomeTensorS d2, SomeTensorS d3]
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
      outMut <- newTensor :: IO (MMatrix 17 12 Float)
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

    it "matches oracle on reshape, rv, cv, rv2v, cv2v, rowAt/columnAt, broadcastCol, diagonal, sumAll, dot" $ do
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

      gotCol <- compute (columnAt @4 (constTensor m))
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

      gotRoundTrip <- compute (rv2v (rv (constTensor v)) |+| cv2v (cv (constTensor v)))
      shouldMatchS 1e-12 gotRoundTrip (generate (\(i :. Z) -> 2 * (v ! (i :. Z))))

      gotSum <- compute (sumAll (constTensor m))
      abs (gotSum ! Z - VS.sum (toStorableVector m)) `shouldSatisfy` (<= 1e-10)

      let v2 :: Vector S 6 Double
          v2 = generate (\(i :. Z) -> fromIntegral (6 - i) * 0.25)
          refDot = sum [(v ! (i :. Z)) * (v2 ! (i :. Z)) | i <- [0 .. 5]]
      gotDot <- compute (rv (constTensor v) |⋅| cv (constTensor v2))
      abs (gotDot ! Z - refDot) `shouldSatisfy` (<= 1e-10)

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
      let (a0, b0) = head inputs
      rClone <- run plan2 a0 b0
      shouldMatchS 1e-5 rClone (head expected)

    it "rejects out-of-bounds row/col, input shape conflicts, backing-length mismatch, and output aliasing" $ do
      let m :: Matrix S 4 4 Float
          m = repeatTensor 1
      evaluate (lowerTensor (row (constTensor m) 4)) `shouldThrow` anyErrorCall
      evaluate (lowerTensor (column (constTensor m) (-1))) `shouldThrow` anyErrorCall

      -- Same InputId slot with equal size (24) but conflicting dims ([4,6] vs [6,4])
      let conflictExpr :: Matrix E 6 4 Float
          conflictExpr = (input0 :: Matrix E 6 4 Float) |+| transpose (input0 :: Matrix E 4 6 Float)
      evaluate (lowerTensor conflictExpr) `shouldThrow` anyErrorCall

      rawPlan <- compileRaw ((input0 :: Matrix E 8 8 Float) |+| oneTensor) :: IO (CompiledPlan '[8 >< 8 >< Z] (8 >< 8 >< Z) Float)
      let wrongInput :: Matrix S 2 2 Float
          wrongInput = repeatTensor 1
      runN rawPlan [SomeTensorS wrongInput] `shouldThrow` anyErrorCall

      -- Unsafe-reshaped undersized buffer must be rejected at FFI boundary
      let badBuf :: Matrix S 8 8 Float
          badBuf = unsafeReshape wrongInput
      runN rawPlan [SomeTensorS badBuf] `shouldThrow` anyErrorCall

      -- EView (unsafeReshape on Tensor E) with mismatched element count must be rejected
      let badViewGrow :: Vector E 100 Float
          badViewGrow = unsafeReshape (input0 :: Vector E 4 Float)
          badViewShrink :: Vector E 4 Float
          badViewShrink = unsafeReshape (input0 :: Vector E 100 Float)
      evaluate (lowerTensor badViewGrow) `shouldThrow` anyErrorCall
      evaluate (lowerTensor badViewShrink) `shouldThrow` anyErrorCall

      -- constTensor with unsafeReshape-mismatched Tensor S must be rejected
      evaluate (lowerTensor (constTensor badBuf)) `shouldThrow` anyErrorCall

      -- Undersized MTensor output buffer must be rejected in runNInto
      badMutVec <- VSM.new 2
      let badMutOut :: MVector 8 Float
          badMutOut = MTensor badMutVec
      planVec8 <- compile (\(x :: Vector E 8 Float) -> mapTensor (+ 1) x)
      runInto planVec8 (repeatTensor 1) badMutOut `shouldThrow` anyErrorCall

      -- Aliasing output MTensor with an input via unsafeFreeze must be rejected
      planId <- compile (\(x :: Matrix E 4 4 Float) -> transpose x)
      buf <- newTensor :: IO (MMatrix 4 4 Float)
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
      size (Proxy @(64 >< 32 >< Z)) `shouldBe` 2048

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
        run cpNN laNN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
        run cpNT laNN lbNT >>= \g -> shouldMatchS 1e-4 g refLF
        run cpTN laTN lbNN >>= \g -> shouldMatchS 1e-4 g refLF
        run cpTT laTN lbNT >>= \g -> shouldMatchS 1e-4 g refLF

        let daNN :: Matrix S 18 22 Double
            daNN = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j)) * 0.5)
            dbNN :: Matrix S 22 15 Double
            dbNN = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2)) * 0.4)
            daTN = refTranspose daNN
            dbNT = refTranspose dbNN
            refLD = refMatMul daNN dbNN
        dpTT <- compileOn @CUDA (\x y -> transpose x |*| transpose y)
        run dpTT daTN dbNT >>= \g -> shouldMatchS 1e-10 g refLD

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
        run ipNN iaNN ibNN >>= \g -> shouldMatchS 0 g refI
        run ipNT iaNN ibNT >>= \g -> shouldMatchS 0 g refI
        run ipTN iaTN ibNN >>= \g -> shouldMatchS 0 g refI
        run ipTT iaTN ibNT >>= \g -> shouldMatchS 0 g refI

        let zA :: Matrix S 4 0 Float
            zA = fromList []
            zB :: Matrix S 0 3 Float
            zB = fromList []
        planZeroK <- compileOn @CUDA (\x y -> x |*| y)
        run planZeroK zA zB >>= \g -> shouldMatchS 0 g (zeroTensor :: Matrix S 4 3 Float)

    it "matches oracle on neural forward pass, 4-mode fused broadcast, transpose, rowAt/columnAt, diagonal, copy-out, and backend-polymorphic run" $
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
            -- Backend-polymorphic execution helper working identically on Plan CPU and Plan CUDA
            evalLayer ::
              (Backend bk) =>
              Plan bk '[17 >< 8 >< Z, 12 >< 8 >< Z, 12 >< Z] (17 >< 12 >< Z) Float ->
              IO (Matrix S 17 12 Float)
            evalLayer p = run p x w b
        cpuPlan <- compileOn @CPU $ \xE wE bE ->
          mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
        gpuPlan <- compileOn @CUDA $ \xE wE bE ->
          mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
        gotCpu <- evalLayer cpuPlan
        gotGpu <- evalLayer gpuPlan
        outMut <- newTensor :: IO (MMatrix 17 12 Float)
        runInto gpuPlan x w b outMut
        gotMut <- freeze outMut
        shouldMatchS 1e-5 gotCpu refOut
        shouldMatchS 1e-5 gotGpu refOut
        shouldMatchS 1e-5 gotMut refOut

        let m :: Matrix S 6 6 Double
            m = generate (\(i :. j :. Z) -> fromIntegral (i * 6 + j + 1) * 0.1)
        computeOn @CUDA (transpose (constTensor m)) >>= \g -> shouldMatchS 1e-12 g (refTranspose m)
        computeOn @CUDA (rowAt @3 (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(j :. Z) -> m ! (3 :. j :. Z)))
        computeOn @CUDA (columnAt @4 (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(i :. Z) -> m ! (i :. 4 :. Z)))
        computeOn @CUDA (diagonal (constTensor m)) >>= \g ->
          shouldMatchS 1e-12 g (generate (\(i :. Z) -> m ! (i :. i :. Z)))

        -- Direct copy-out plan
        pId <- compileOn @CUDA (\(vE :: Vector E 4 Float) -> vE)
        run pId (fromList [1, 2, 3, 4]) >>= \g -> VS.toList (toStorableVector g) `shouldBe` [1, 2, 3, 4]

    it "enforces strictConfig IEEE-754 (no FMA contraction, strict sumAll, NaN/-0.0) and deterministic multi-block sumAll" $
      requireCUDA $ do
        let a32 :: Float
            a32 = 1.0 + 2 ** (-23)
            c32 = -(a32 * a32)
        planFma32 <-
          compileOnWith @CUDA strictConfig $ \(x :: Vector E 4 Float) y z ->
            (x |⊙| y) |+| z
        gotFma32 <- run planFma32 (repeatTensor a32) (repeatTensor a32) (repeatTensor c32)
        VS.toList (toStorableVector gotFma32) `shouldBe` replicate 4 0.0

        let cancelVec :: Vector S 9 Float
            cancelVec = fromList [16777216, 1, 1, 1, 1, 1, 1, 1, -16777216]
        planSumStrict <- compileOnWith @CUDA strictConfig (\(x :: Vector E 9 Float) -> sumAll x)
        gotSumStrict <- run planSumStrict cancelVec
        VS.toList (toStorableVector gotSumStrict) `shouldBe` [0.0 :: Float]

        planSumBig <- compileOnWith @CUDA balancedConfig (\(x :: Vector E 65536 Float) -> sumAll x)
        let bigVec :: Vector S 65536 Float
            bigVec = repeatTensor 0.1
        gotBig1 <- run planSumBig bigVec
        gotBig2 <- run planSumBig bigVec
        castFloatToWord32 (gotBig1 ! Z) `shouldBe` castFloatToWord32 (gotBig2 ! Z)
        abs (realToFrac (gotBig1 ! Z) - (6553.6 :: Double)) `shouldSatisfy` (<= 1e-2)

        -- NaN propagation in multi-block deterministic sumAll
        let nanVec :: Vector S 2053 Float
            nanVec = generate (\(i :. Z) -> if i == 1500 then 0 / 0 else 1.0)
        planSumOdd <- compileOnWith @CUDA balancedConfig (\(x :: Vector E 2053 Float) -> sumAll x)
        gotNanSum <- run planSumOdd nanVec
        isNaN (gotNanSum ! Z) `shouldBe` True

    it "supports Tensor D / MDTensor GPU-resident execution, zero-copy reshape, freezeDevice, async+sync, aliasing & use-after-free checks" $
      requireCUDA $ do
        let a :: Matrix S 16 12 Float
            a = generate (\(i :. j :. Z) -> fromIntegral (i + j) * 0.05)
            b :: Matrix S 12 10 Float
            b = generate (\(i :. j :. Z) -> fromIntegral (i - j) * 0.04)
            ref = refMatMul a b
        plan <- compileOn @CUDA (\x y -> x |*| y)
        da <- toDevice a
        db <- toDevice b
        dc <- runDevice plan da db
        got1 <- fromDevice dc
        shouldMatchS 1e-4 got1 ref

        -- Zero-copy TensorRepr D reshape on GPU without PCIe transfer
        let dcFlat :: Vector D 160 Float
            dcFlat = reshape dc
            dcMat :: Matrix D 16 10 Float
            dcMat = reshape dcFlat
        gotReshaped <- fromDevice dcMat
        shouldMatchS 1e-4 gotReshaped ref

        -- Mutable MDTensor + async launch + syncPlan + independent freezeDevice snapshot
        dcMut <- newDeviceTensor :: IO (MDMatrix 16 10 Float)
        runDeviceIntoAsync plan da db dcMut
        syncPlan plan
        dcFrozen <- freezeDevice dcMut
        -- Overwriting dcMut must NOT mutate the freezeDevice snapshot
        copyToDevice (zeroTensor :: Matrix S 16 10 Float) dcMut
        gotFrozen <- fromDevice dcFrozen
        shouldMatchS 1e-4 gotFrozen ref

        -- Reject device input/output aliasing via unsafeFreezeDevice
        planT <- compileOn @CUDA (\(x :: Matrix E 4 4 Float) -> transpose x)
        dmMut <- newDeviceTensor :: IO (MDMatrix 4 4 Float)
        copyToDevice (repeatTensor 1 :: Matrix S 4 4 Float) dmMut
        dmAliased <- unsafeFreezeDevice dmMut
        runDeviceInto planT dmAliased dmMut `shouldThrow` anyErrorCall

        -- Reject use after explicit freeDevice / freeMDevice
        freeMDevice dmMut
        fromDevice dmAliased `shouldThrow` anyErrorCall
        freeDevice da
        freeDevice db
        freeDevice dc
        freeDevice dcFrozen
        freeMDevice dcMut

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
        expected <- forM inputs $ \(a, b) -> run plan a b
        dones <- replicateM 8 newEmptyMVar
        forM_ (zip inputs dones) $ \((a, b), mv) ->
          forkIO $ do
            r <- run plan a b
            putMVar mv r
        gotConcurrent <- mapM takeMVar dones
        forM_ (zip gotConcurrent expected) $ \(g, e) -> shouldMatchS 1e-5 g e

        plan2 <- clonePlan plan
        let (a0, b0) = head inputs
        rClone <- run plan2 a0 b0
        shouldMatchS 1e-5 rClone (head expected)
