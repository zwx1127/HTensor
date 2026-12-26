module Main where

import SVM
import Test.Hspec
import TestBP
import TestCompiler
import TestEF
import TestLR
import TestNewFeatures

spec :: Spec
spec = do
  testCompiler
  testNewFeatures
  it "LR" $ do
    testLR
  it "BP" $ do
    testBP
  it "EF" $ do
    testEF
  it "SVM" $ do
    testSVM

main :: IO ()
main = hspec spec
