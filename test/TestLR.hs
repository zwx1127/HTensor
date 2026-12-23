{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module TestLR (testLR) where

import Data.Tensor.Linear
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import GHC.TypeLits (KnownNat)
import Test.Hspec

sigmoid :: Floating a => a -> a
sigmoid x = 1 / (1 + exp (-x))

-- | Logistic Regression prediction (compile-time input & output shape checked).
predict ::
  forall m n e.
  (KnownNat m, KnownNat n, TensorScalar e, Floating e) =>
  Vector S m e ->
  Matrix S n m e ->
  IO (Matrix S n 1 e)
predict wb x' = do
  plan <- compile $ \xE wbE -> mapTensor sigmoid (xE |*| cv wbE)
  run plan x' wb

-- | Logistic Regression negative log-likelihood loss (compiled, shared z via letTensor).
loss ::
  forall m n e.
  (KnownNat m, KnownNat n, TensorScalar e, Floating e) =>
  Vector S m e ->
  Matrix S n m e ->
  Vector S n e ->
  IO e
loss wb x' y = do
  plan <- compile $ \xE wbE yE ->
    letTensor (xE |*| cv wbE) $ \z ->
      sumAll $
        mapTensor negate (cv yE |⊙| z)
          |+| mapTensor (\z' -> log (1 + exp z')) z
  s <- run plan x' wb y
  return (s ! Z)

-- | Compiled gradient descent training loop (single compile, N zero-overhead runs).
train ::
  forall m n e.
  (KnownNat m, KnownNat n, TensorScalar e, Floating e) =>
  Int ->
  e ->
  Vector S m e ->
  Matrix S n m e ->
  Vector S n e ->
  IO (Vector S m e)
train iters rate wb0 x' y = do
  gdPlan <- compile $ \wbE xE yE ->
    let grad = cv2v $ transpose xE |*| (cv yE |-| mapTensor sigmoid (xE |*| cv wbE))
     in wbE |+| (rate .*| grad)
  go iters wb0 gdPlan
  where
    go 0 !wb _ = return wb
    go k !wb plan = do
      wb' <- run plan wb x' y
      go (k - 1) wb' plan

-- Watermelon 3.0a dataset (17 samples x 3 features: density, sugar_rate, bias=1)
trainX :: [Double]
trainX =
  [ 0.697, 0.460, 1,
    0.774, 0.376, 1,
    0.634, 0.264, 1,
    0.608, 0.318, 1,
    0.556, 0.215, 1,
    0.403, 0.237, 1,
    0.481, 0.149, 1,
    0.437, 0.211, 1,
    0.666, 0.091, 1,
    0.243, 0.267, 1,
    0.245, 0.057, 1,
    0.343, 0.099, 1,
    0.639, 0.161, 1,
    0.657, 0.198, 1,
    0.360, 0.370, 1,
    0.593, 0.042, 1,
    0.719, 0.103, 1
  ]

trainY :: [Double]
trainY = replicate 8 1.0 <> replicate 9 0.0

trainWB :: [Double]
trainWB = [0, 0, 0]

testLR :: IO ()
testLR = do
  let trainX' = fromListWith RowMajor trainX :: Matrix S 17 3 Double
      trainY' = fromList trainY :: Vector S 17 Double
      wb0 = fromList trainWB :: Vector S 3 Double
  loss0 <- loss wb0 trainX' trainY'
  r <- train 20000 0.05 wb0 trainX' trainY'
  lossr <- loss r trainX' trainY'
  pr <- predict r trainX'
  lossr `shouldSatisfy` (< loss0 - 2.0)
  let correct =
        length
          [ ()
          | i <- [0 .. 16],
            let predLabel = if pr ! (i :. 0 :. Z) >= 0.5 then 1.0 else 0.0,
            predLabel == (trainY' ! (i :. Z))
          ]
  correct `shouldSatisfy` (>= 11)
