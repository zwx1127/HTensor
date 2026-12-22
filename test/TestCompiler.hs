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
import Control.Monad (forM, forM_, replicateM)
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
      planRun <- compile1 (\x -> iterate (mapTensor sigmoid') x !! 15)
      got <- run1 planRun v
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
      planNorm <- compile1 normExpr
      let vIn :: Vector S 8 Double
          vIn = fromList [1 .. 8]
          s = sum [1 .. 8 :: Double]
          refNorm :: Vector S 8 Double
          refNorm = generate (\(i :. Z) -> fromIntegral (i + 1) / s)
      gotNorm <- run1 planNorm vIn
      shouldMatchS 1e-12 gotNorm refNorm

    it "prunes dead constants during DCE and deduplicates shared constTensor for CSE" $ do
      let deadConst = repeatTensor 42 :: Vector S 8 Float
          expr :: Vector E 8 Float
          expr = (0 .*| constTensor deadConst) |+| (input0 :: Vector E 8 Float)
          (optG, _, _) = optimizeGraph (lowerTensor expr)
      gConsts optG `shouldBe` []
      length (gNodes optG) `shouldBe` 1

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
    it "enforces exact fromList lengths across S/U/V and supports fromRowMajor" $ do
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
          rm = fromRowMajor [1, 2, 3, 4, 5, 6]
      (rm ! (0 :. 0 :. Z)) `shouldBe` 1
      (rm ! (0 :. 2 :. Z)) `shouldBe` 3
      (rm ! (1 :. 0 :. Z)) `shouldBe` 4
      (rm ! (1 :. 2 :. Z)) `shouldBe` 6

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
      planMax <- compile1 $ \x -> mapTensor (\a -> maxScalar a (lit big1 + 1)) x
      gotMax <- run1 planMax v
      VS.toList (toStorableVector gotMax) `shouldBe` [big1 + 1, big2]

      let vs :: Vector S 3 Double
          vs = fromList [-2.5, 0.0, 3.5]
      planSig <- compile1 $ \x -> mapTensor (\a -> signum (exp a - 1)) x
      countSubstr "exp(" (cpSourceC planSig) `shouldBe` 1
      gotSig <- run1 planSig vs
      shouldMatchS 1e-12 gotSig (fromList [-1.0, 0.0, 1.0])

    it "matches oracle on small and large MatMul (Float & Double) and zero-k MatMul" $ do
      let a :: Matrix S 3 4 Float
          a = generate (\(i :. j :. Z) -> fromIntegral (i * 4 + j + 1) * 0.25)
          b :: Matrix S 4 5 Float
          b = generate (\(i :. j :. Z) -> fromIntegral (i - j + 2) * 0.3)
          refSmall = refMatMul a b
      planSmall <- compile2 (\x y -> x |*| y)
      gotSmall <- run2 planSmall a b
      shouldMatchS 1e-5 gotSmall refSmall

      let c :: Matrix S 32 24 Double
          c = generate (\(i :. j :. Z) -> sin (fromIntegral (i + 1)) * 0.5 + cos (fromIntegral (j + 1)) * 0.3)
          d :: Matrix S 20 24 Double
          d = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j)) * 0.4)
          refBig = refMatMul c (refTranspose d)
      planBig <- compile2 (\x y -> x |*| transpose y)
      gotBig <- run2 planBig c d
      shouldMatchS 1e-10 gotBig refBig

      let zA :: Matrix S 4 0 Float
          zA = fromList []
          zB :: Matrix S 0 3 Float
          zB = fromList []
      planZeroK <- compile2 (\x y -> x |*| y)
      gotZeroK <- run2 planZeroK zA zB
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
      plan <- compile3 $ \xE wE bE ->
        mapTensor sigmoid ((xE |*| transpose wE) |+| broadcastRow bE)
      outMut <- newTensor :: IO (MMatrix 17 12 Float)
      run3Into plan x w b outMut
      gotMut <- freeze outMut
      gotAlloc <- run3 plan x w b
      shouldMatchS 1e-5 gotAlloc refOut
      shouldMatchS 1e-5 gotMut refOut

      let cVec :: Vector S 17 Float
          cVec = generate (\(i :. Z) -> fromIntegral i * 0.03)
          sc :: Scalar S Float
          sc = repeatTensor 0.75
          refComb :: Matrix S 17 12 Float
          refComb = generate (\(i :. j :. Z) -> 0.75 * ((b ! (j :. Z)) + (cVec ! (i :. Z))))
      planComb <- compile3 $ \bE cE sE ->
        scaleTensor sE (broadcastRow bE |+| broadcastCol cE)
      gotComb <- run3 planComb b cVec sc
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
      plan <- compile2 $ \(a :: Matrix E 16 16 Float) (b :: Matrix E 16 16 Float) ->
        mapTensor sigmoid ((a |*| transpose b) |+| oneTensor)
      let inputs =
            [ ( repeatTensor (fromIntegral k * 0.05) :: Matrix S 16 16 Float,
                repeatTensor (fromIntegral k * 0.03 + 0.1) :: Matrix S 16 16 Float
              )
            | k <- [1 :: Int .. 8]
            ]
      expected <- forM inputs $ \(a, b) -> run2 plan a b
      dones <- replicateM 8 newEmptyMVar
      forM_ (zip3 [0 :: Int ..] inputs dones) $ \(_, (a, b), mv) ->
        forkIO $ do
          r <- run2 plan a b
          putMVar mv r
      gotConcurrent <- mapM takeMVar dones
      forM_ (zip gotConcurrent expected) $ \(g, e) -> shouldMatchS 1e-5 g e

      plan2 <- clonePlan plan
      let (a0, b0) = head inputs
      rClone <- run2 plan2 a0 b0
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

      -- Aliasing output MTensor with an input via unsafeFreeze must be rejected
      planId <- compile1 (\(x :: Matrix E 4 4 Float) -> transpose x)
      buf <- newTensor :: IO (MMatrix 4 4 Float)
      aliased <- unsafeFreeze buf
      run1Into planId aliased buf `shouldThrow` anyErrorCall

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
      cudaSrc `shouldSatisfy` ("[i / 64]" `isInfixOf`)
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
