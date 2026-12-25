{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeOperators #-}

module TestBP
  ( testBP,
  )
where

import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Neural
import Test.Hspec

sigmoid :: (Floating a) => a -> a
sigmoid x = 1 / (1 + exp (-x))

sigmoid' :: (Floating a) => a -> a
sigmoid' x =
  let s = sigmoid x
   in s * (1 - s)

l0 :: Layer 2 10 Float
l0 =
  Layer
    { w = generate (\(i :. j :. Z) -> sin (fromIntegral (i * 3 + j + 1)) * 0.5),
      b = generate (\(i :. Z) -> cos (fromIntegral (i + 1)) * 0.1),
      f = sigmoid,
      f' = sigmoid'
    }

l1 :: Layer 10 1 Float
l1 =
  Layer
    { w = generate (\(i :. j :. Z) -> cos (fromIntegral (i + j * 2 + 1)) * 0.5),
      b = repeatTensor 0.0,
      f = sigmoid,
      f' = sigmoid'
    }

model :: Neural 2 1 Float
model = Neural l0 :~: Neural l1

trainX :: [Float]
trainX =
  [ 0.697, 0.460,
    0.774, 0.376,
    0.634, 0.264,
    0.608, 0.318,
    0.556, 0.215,
    0.403, 0.237,
    0.481, 0.149,
    0.437, 0.211,
    0.666, 0.091,
    0.243, 0.267,
    0.245, 0.057,
    0.343, 0.099,
    0.639, 0.161,
    0.657, 0.198,
    0.360, 0.370,
    0.593, 0.042,
    0.719, 0.103
  ]

trainY :: [Float]
trainY = replicate 8 1.0 <> replicate 9 0.0

testBP :: IO ()
testBP = do
  let x' = fromListWith RowMajor trainX :: Matrix S 17 2 Float
      y' = fromList trainY :: Matrix S 17 1 Float
  r <- trainLoop 20000 0.2 x' y' model
  pr <- predict x' r
  let correct =
        length
          [ ()
          | i <- [0 .. 16],
            let predLabel = if pr ! (i :. 0 :. Z) >= 0.5 then 1.0 else 0.0,
            predLabel == (y' ! (i :. 0 :. Z))
          ]
  correct `shouldSatisfy` (>= 14)
