{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeOperators #-}

module TestEF
  ( testEF,
  )
where

import Data.Tensor.Linear
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import qualified Data.Vector.Storable as VS
import Test.Hspec

t :: Matrix S 3 4 Int
t = fromList [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

testEF :: IO ()
testEF = do
  plan <- compile1 (\m -> m |*| transpose m)
  tt'' <- run1 plan t
  VS.toList (toStorableVector tt'')
    `shouldBe` [126, 144, 162, 144, 166, 188, 162, 188, 214]
