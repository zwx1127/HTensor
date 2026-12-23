{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module SVM (testSVM) where

import Data.List (nub)
import Data.Proxy (Proxy (..))
import Data.Tensor.Linear
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import qualified Data.Vector.Storable as VS
import GHC.TypeLits (KnownNat, Nat, natVal)
import System.Random
import Test.Hspec

-- Compute full m x m RBF kernel matrix K_{i,j} = exp(-gamma * ||x_i - x_j||^2)
computeKernelMatrix ::
  forall m n a.
  (KnownNat m, KnownNat n, Floating a, VS.Storable a) =>
  a ->
  Matrix S m n a ->
  Matrix S m m a
computeKernelMatrix gamma x =
  let m = fromIntegral (natVal (Proxy @m))
      n = fromIntegral (natVal (Proxy @n))
      vx = toStorableVector x
   in generate $ \(i :. j :. Z) ->
        let sqDist =
              sum
                [ let d = (vx `VS.unsafeIndex` (i + m * k)) - (vx `VS.unsafeIndex` (j + m * k))
                   in d * d
                | k <- [0 .. n - 1]
                ]
         in exp (-gamma * sqDist)

-- Compute cross kernel matrix p x m between test X (p x n) and train X (m x n)
computeCrossKernel ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, Floating a, VS.Storable a) =>
  a ->
  Matrix S p n a ->
  Matrix S m n a ->
  Matrix S p m a
computeCrossKernel gamma xTest xTrain =
  let p = fromIntegral (natVal (Proxy @p))
      m = fromIntegral (natVal (Proxy @m))
      n = fromIntegral (natVal (Proxy @n))
      vT = toStorableVector xTest
      vX = toStorableVector xTrain
   in generate $ \(i :. j :. Z) ->
        let sqDist =
              sum
                [ let d = (vT `VS.unsafeIndex` (i + p * k)) - (vX `VS.unsafeIndex` (j + m * k))
                   in d * d
                | k <- [0 .. n - 1]
                ]
         in exp (-gamma * sqDist)

data SMOST (m :: Nat) a = SMOST
  { a :: !(Vector S m a),
    b :: !a
  }

-- | Compiled SVM prediction: f(X_test) = K_cross * (alpha ⊙ y) + broadcastScalar b.
-- Passing @b@ as a runtime 'Scalar S' input avoids recompiling C kernels for new bias values.
svm ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  a ->
  Matrix S p n a ->
  Matrix S m n a ->
  Vector S m a ->
  Vector S m a ->
  a ->
  IO (Vector S p a)
svm gamma xTest xTrain yTrain alpha bVal = do
  let kCross = computeCrossKernel gamma xTest xTrain
      bScalar = repeatTensor bVal :: Scalar S a
  plan <- compile $ \alphaE yE kE bE ->
    let scores = cv2v (kE |*| cv (alphaE |⊙| yE))
     in scores |+| broadcastScalar bE
  run plan alpha yTrain kCross bScalar

-- | SMO optimizer using precomputed kernel matrix and compiled decision score.
smo ::
  forall m n a.
  (KnownNat m, KnownNat n, Ord a, TensorScalar a, Floating a) =>
  StdGen ->
  Int ->
  Matrix S m n a ->
  Vector S m a ->
  a ->
  a ->
  IO (SMOST m a)
smo g0 steps trainX trainY gamma c = do
  let kMat = computeKernelMatrix gamma trainX
      a0 = repeatTensor 0 :: Vector S m a
      mLen = fromIntegral (natVal (Proxy @m))
  -- Compile decision-score vector: scores = K * (a ⊙ y)
  scorePlan <- compile $ \kE aE yE ->
    cv2v (kE |*| cv (aE |⊙| yE))
  go steps mLen kMat scorePlan g0 (SMOST a0 0)
  where
    clip l h v
      | v > h = h
      | v < l = l
      | otherwise = v

    go 0 _ _ _ _ !st = return st
    go k mLen kMat scorePlan g !st@(SMOST aVec bVal) = do
      let (g1, g2) = split g
          pair = take 2 . nub $ randomRs (0, mLen - 1) g1
          i = head pair
          j = pair !! 1
      scores <- run scorePlan kMat aVec trainY
      let pi' = (scores !? (i :. Z)) + bVal
          pj' = (scores !? (j :. Z)) + bVal
          yi = trainY !? (i :. Z)
          yj = trainY !? (j :. Z)
          ei = pi' - yi
          ej = pj' - yj
          ai = aVec !? (i :. Z)
          aj = aVec !? (j :. Z)
          kii = kMat !? (i :. i :. Z)
          kjj = kMat !? (j :. j :. Z)
          kij = kMat !? (i :. j :. Z)
          eta = kii + kjj - 2 * kij
      if eta <= 0
        then go (k - 1) mLen kMat scorePlan g2 st
        else do
          let ajNU = aj + (yj * (ei - ej)) / eta
              l = if yi /= yj then max 0 (aj - ai) else max 0 (ai + aj - c)
              h = if yi /= yj then min c (c + aj - ai) else min c (ai + aj)
              ajN = clip l h ajNU
              aiN = ai + yi * yj * (aj - ajN)
          if abs (ajN - aj) < 1e-6
            then go (k - 1) mLen kMat scorePlan g2 st
            else do
              let aNew =
                    fromStorableVector $
                      VS.imap
                        (\ix old -> if ix == i then aiN else if ix == j then ajN else old)
                        (toStorableVector aVec)
                  biN = -ei - yi * kii * (aiN - ai) - yj * kij * (ajN - aj) + bVal
                  bjN = -ej - yi * kij * (aiN - ai) - yj * kjj * (ajN - aj) + bVal
                  bNew
                    | aiN > 0 && aiN < c = biN
                    | ajN > 0 && ajN < c = bjN
                    | otherwise = (biN + bjN) / 2
              go (k - 1) mLen kMat scorePlan g2 (SMOST aNew bNew)

trainX' :: Matrix S 17 2 Float
trainX' =
  fromLists
    [ [0.697, 0.460],
      [0.774, 0.376],
      [0.634, 0.264],
      [0.608, 0.318],
      [0.556, 0.215],
      [0.403, 0.237],
      [0.481, 0.149],
      [0.437, 0.211],
      [0.666, 0.091],
      [0.243, 0.267],
      [0.245, 0.057],
      [0.343, 0.099],
      [0.639, 0.161],
      [0.657, 0.198],
      [0.360, 0.370],
      [0.593, 0.042],
      [0.719, 0.103]
    ]

trainY' :: Vector S 17 Float
trainY' = fromList (replicate 8 1.0 <> replicate 9 (-1.0))

testSVM :: IO ()
testSVM = do
  let gamma = 5 :: Float
      c = 20 :: Float
  SMOST {a = aN, b = bN} <- smo (mkStdGen 42) 15000 trainX' trainY' gamma c
  result <- svm gamma trainX' trainX' trainY' aN bN
  let correct =
        length
          [ ()
          | i <- [0 .. 16],
            let predLabel = if result ! (i :. Z) >= 0 then 1.0 else -1.0,
            predLabel == (trainY' ! (i :. Z))
          ]
  correct `shouldSatisfy` (>= 14)
