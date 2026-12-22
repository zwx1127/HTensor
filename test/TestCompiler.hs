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

    it "prunes dead constants during DCE" $ do
      let deadConst = repeatTensor 42 :: Vector S 8 Float
          expr :: Vector E 8 Float
          expr = (0 .*| constTensor deadConst) |+| (input0 :: Vector E 8 Float)
          (optG, _, _) = optimizeGraph (lowerTensor expr)
      gConsts optG `shouldBe` []
      length (gNodes optG) `shouldBe` 1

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
    it "computes exact Int (I64) MatMul, maxScalar, and >2^53 literals" $ do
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

    it "matches oracle on small and large MatMul (Float & Double)" $ do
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

    it "matches oracle on neural forward pass with broadcastRow and MTensor" $ do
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

    it "rejects out-of-bounds dynamic row/column and mismatched raw runN input sizes" $ do
      let m :: Matrix S 4 4 Float
          m = repeatTensor 1
      evaluate (lowerTensor (row (constTensor m) 4)) `shouldThrow` anyErrorCall
      evaluate (lowerTensor (column (constTensor m) (-1))) `shouldThrow` anyErrorCall

      rawPlan <- compileRaw ((input0 :: Matrix E 8 8 Float) |+| oneTensor) :: IO (CompiledPlan '[8 >< 8 >< Z] (8 >< 8 >< Z) Float)
      let wrongInput :: Matrix S 2 2 Float
          wrongInput = repeatTensor 1
      runN rawPlan [SomeTensorS wrongInput] `shouldThrow` anyErrorCall

  describe "CUDA Codegen" $ do
    it "emits fused CUDA kernels, broadcast, and cuBLAS GEMM with CUBLAS_OP_T" $ do
      let expr :: Matrix E 64 32 Float
          expr =
            mapTensor sigmoid $
              ((input0 :: Matrix E 64 16 Float) |*| transpose (input1 :: Matrix E 32 16 Float))
                |+| broadcastRow (input2 :: Vector E 32 Float)
          cudaSrc = emitCUDA expr
      cudaSrc `shouldSatisfy` ("#include <cublas_v2.h>" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("cublasSgemm(" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("CUBLAS_OP_T" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("htensor_bcast_row_" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("__global__ void htensor_fused_ew_" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("expf(" `isInfixOf`)
      cudaSrc `shouldSatisfy` (not . ("htensor_tiled_transpose" `isInfixOf`))
      let report = prettyOptReport expr
      report `shouldSatisfy` ("transpose->GEMM fused:  1" `isInfixOf`)
      let (_, mp, _) = optimizeGraph (lowerTensor expr)
      IM.size (mpNodeLoc mp) `shouldSatisfy` (> 0)
      size (Proxy @(64 >< 32 >< Z)) `shouldBe` 2048

    it "emits exact 64-bit integer helpers for I64 CUDA max/min" $ do
      let expr :: Vector E 16 Int
          expr = mapTensor (\x -> maxScalar x (lit 100000000000000001)) input0
          cudaSrc = emitCUDA expr
      cudaSrc `shouldSatisfy` ("htensor_imax64(" `isInfixOf`)
      cudaSrc `shouldSatisfy` ("100000000000000001LL" `isInfixOf`)
