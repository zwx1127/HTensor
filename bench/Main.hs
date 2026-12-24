{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Main where

import Data.Tensor.Compiler
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Time.Clock (diffUTCTime, getCurrentTime)
import Text.Printf (printf)

sigmoid :: Floating a => a -> a
sigmoid x = 1 / (1 + exp (-x))

sigmoid' :: Floating a => a -> a
sigmoid' x =
  let s = sigmoid x
   in s * (1 - s)

timeAction :: Int -> IO a -> IO Double
timeAction iters act = do
  _ <- act
  t0 <- getCurrentTime
  go iters
  t1 <- getCurrentTime
  return (realToFrac (diffUTCTime t1 t0) / fromIntegral iters)
  where
    go 0 = return ()
    go k = do
      x <- act
      x `seq` go (k - 1)

forceS :: Tensor S sh e -> IO ()
forceS (TStorable v) = v `seq` return ()

main :: IO ()
main = do
  putStrLn "======================================================================"
  putStrLn "  HTensor Symbolic eDSL + CPU (OpenBLAS + SIMD/OpenMP) Benchmark"
  putStrLn "======================================================================"
  putStrLn ""

  -- 1. MatMul + Transpose Fusion across sizes (128, 512, 1024 Float)
  do
    let a :: Matrix S 128 128 Float
        a = generate (\(i :. j :. Z) -> sin (fromIntegral (i + 1)) * 0.5 + cos (fromIntegral (j + 1)) * 0.25)
        b :: Matrix S 128 128 Float
        b = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 3 + j)) * 0.4)
    plan <- compile (\x y -> x |*| transpose y)
    out <- newTensor :: IO (MMatrix 128 128 Float)
    tAlloc <- timeAction 1000 (run plan a b >>= forceS)
    tReuse <- timeAction 1000 (runInto plan a b out)
    let flops = 2.0 * 128 * 128 * 128
    printf "[1a] GEMM+Transpose 128x128 Float\n"
    printf "     run (fresh output)     : %8.4f ms/iter  (%6.1f GFLOPS)\n" (tAlloc * 1e3) (flops / (tAlloc * 1e9))
    printf "     runInto (MTensor)      : %8.4f ms/iter  (%6.1f GFLOPS)\n\n" (tReuse * 1e3) (flops / (tReuse * 1e9))

  do
    let a :: Matrix S 512 512 Float
        a = generate (\(i :. j :. Z) -> 0.01 * fromIntegral ((i + j) `mod` 17))
        b :: Matrix S 512 512 Float
        b = generate (\(i :. j :. Z) -> 0.02 * fromIntegral ((i + j) `mod` 13))
    plan <- compile (\x y -> x |*| transpose y)
    out <- newTensor :: IO (MMatrix 512 512 Float)
    tAlloc <- timeAction 100 (run plan a b >>= forceS)
    tReuse <- timeAction 100 (runInto plan a b out)
    let flops = 2.0 * 512 * 512 * 512
    printf "[1b] GEMM+Transpose 512x512 Float\n"
    printf "     run (fresh output)     : %8.4f ms/iter  (%6.1f GFLOPS)\n" (tAlloc * 1e3) (flops / (tAlloc * 1e9))
    printf "     runInto (MTensor)      : %8.4f ms/iter  (%6.1f GFLOPS)\n\n" (tReuse * 1e3) (flops / (tReuse * 1e9))

  do
    let a :: Matrix S 1024 1024 Float
        a = generate (\(i :. j :. Z) -> 0.01 * fromIntegral ((i + j) `mod` 17))
        b :: Matrix S 1024 1024 Float
        b = generate (\(i :. j :. Z) -> 0.02 * fromIntegral ((i + j) `mod` 13))
    plan <- compile (\x y -> x |*| transpose y)
    out <- newTensor :: IO (MMatrix 1024 1024 Float)
    tAlloc <- timeAction 20 (run plan a b >>= forceS)
    tReuse <- timeAction 20 (runInto plan a b out)
    let flops = 2.0 * 1024 * 1024 * 1024
    printf "[1c] GEMM+Transpose 1024x1024 Float\n"
    printf "     run (fresh output)     : %8.4f ms/iter  (%6.1f GFLOPS)\n" (tAlloc * 1e3) (flops / (tAlloc * 1e9))
    printf "     runInto (MTensor)      : %8.4f ms/iter  (%6.1f GFLOPS)\n\n" (tReuse * 1e3) (flops / (tReuse * 1e9))

  -- 2. Fused Elementwise Chain on 1024 x 1024 Double (5 ops -> 1 SIMD/OMP kernel)
  do
    let a :: Matrix S 1024 1024 Double
        a = generate (\(i :. j :. Z) -> fromIntegral ((i + j) `mod` 17) * 0.05)
        b :: Matrix S 1024 1024 Double
        b = generate (\(i :. j :. Z) -> fromIntegral ((i * 3 + j) `mod` 19) * 0.04)
        c :: Matrix S 1024 1024 Double
        c = generate (\(i :. j :. Z) -> fromIntegral ((i + j * 2) `mod` 13) * 0.03 + 0.1)
    plan <- compile $ \aE bE cE ->
      mapTensor sigmoid (((aE |-| bE) |⊙| (2.5 .*| cE)) |+| oneTensor)
    out <- newTensor :: IO (MMatrix 1024 1024 Double)
    tAlloc <- timeAction 50 (run plan a b c >>= forceS)
    tReuse <- timeAction 100 (runInto plan a b c out)
    -- 3 input reads + 1 output write = 4 * 8 MB = 32 MB traffic
    let bytes = 4.0 * 1024 * 1024 * 8
    printf "[2] Fused 5-op Elementwise Chain 1024x1024 Double (32 MB working set)\n"
    printf "     run (fresh output)     : %8.4f ms/iter  (%5.1f GB/s)\n" (tAlloc * 1e3) (bytes / (tAlloc * 1e9))
    printf "     runInto (MTensor)      : %8.4f ms/iter  (%5.1f GB/s)\n\n" (tReuse * 1e3) (bytes / (tReuse * 1e9))

  -- 3. Neural Layer Forward + Error Grad with Native BroadcastRow (128x64 -> 64 Float)
  do
    let x :: Matrix S 128 64 Float
        x = generate (\(i :. j :. Z) -> sin (fromIntegral (i + j)) * 0.3)
        w :: Matrix S 64 64 Float
        w = generate (\(i :. j :. Z) -> cos (fromIntegral (i * 2 + j)) * 0.2)
        b :: Vector S 64 Float
        b = generate (\(i :. Z) -> fromIntegral i * 0.01)
        y :: Matrix S 128 64 Float
        y = generate (\(i :. j :. Z) -> if (i + j) `mod` 2 == 0 then 1 else 0)
        expr :: Matrix E 128 64 Float
        expr =
          letTensor
            (((input0 :: Matrix E 128 64 Float) |*| transpose (input1 :: Matrix E 64 64 Float))
              |+| broadcastRow (input2 :: Vector E 64 Float))
            $ \z -> (mapTensor sigmoid z |-| (input3 :: Matrix E 128 64 Float)) |⊙| mapTensor sigmoid' z
    plan <- compile $ \xE wE bE yE ->
      letTensor ((xE |*| transpose wE) |+| broadcastRow bE) $ \z ->
        (mapTensor sigmoid z |-| yE) |⊙| mapTensor sigmoid' z
    out <- newTensor :: IO (MMatrix 128 64 Float)
    tAlloc <- timeAction 1000 (run plan x w b y >>= forceS)
    tReuse <- timeAction 1000 (runInto plan x w b y out)
    printf "[3] Neural Forward + Error Grad (128x64 -> 64 Float, BroadcastRow + BLAS + Fusion)\n"
    printf "     run (fresh output)     : %8.4f ms/iter\n" (tAlloc * 1e3)
    printf "     runInto (MTensor)      : %8.4f ms/iter\n\n" (tReuse * 1e3)
    putStrLn (prettyOptReport expr)

  hasCuda <- cudaAvailable
  if not hasCuda
    then putStrLn "CUDA GPU not detected; skipping CUDA benchmarks."
    else do
      putStrLn "======================================================================"
      putStrLn "  HTensor Symbolic eDSL + CUDA (cuBLAS + Fused Kernels) Benchmark"
      putStrLn "======================================================================"
      putStrLn ""

      do
        let a :: Matrix S 512 512 Float
            a = generate (\(i :. j :. Z) -> 0.01 * fromIntegral ((i + j) `mod` 17))
            b :: Matrix S 512 512 Float
            b = generate (\(i :. j :. Z) -> 0.02 * fromIntegral ((i + j) `mod` 13))
        plan <- compileOn @CUDA (\x y -> x |*| transpose y)
        out <- newTensor :: IO (MMatrix 512 512 Float)
        da <- toDevice a
        db <- toDevice b
        dout <- newDeviceTensor :: IO (MDMatrix 512 512 Float)
        tHost <- timeAction 100 (runInto plan a b out)
        tDev <- timeAction 500 (runDeviceInto plan da db dout)
        freeDevice da
        freeDevice db
        freeMDevice dout
        let flops = 2.0 * 512 * 512 * 512
        printf "[CUDA 1a] GEMM+Transpose 512x512 Float\n"
        printf "     runInto (H2D+GPU+D2H)    : %8.4f ms/iter  (%6.1f GFLOPS)\n" (tHost * 1e3) (flops / (tHost * 1e9))
        printf "     runDeviceInto (GPU)      : %8.4f ms/iter  (%6.1f GFLOPS)\n\n" (tDev * 1e3) (flops / (tDev * 1e9))

      do
        let a :: Matrix S 1024 1024 Float
            a = generate (\(i :. j :. Z) -> 0.01 * fromIntegral ((i + j) `mod` 17))
            b :: Matrix S 1024 1024 Float
            b = generate (\(i :. j :. Z) -> 0.02 * fromIntegral ((i + j) `mod` 13))
        plan <- compileOn @CUDA (\x y -> x |*| transpose y)
        out <- newTensor :: IO (MMatrix 1024 1024 Float)
        da <- toDevice a
        db <- toDevice b
        dout <- newDeviceTensor :: IO (MDMatrix 1024 1024 Float)
        tHost <- timeAction 50 (runInto plan a b out)
        tDev <- timeAction 200 (runDeviceInto plan da db dout)
        freeDevice da
        freeDevice db
        freeMDevice dout
        let flops = 2.0 * 1024 * 1024 * 1024
        printf "[CUDA 1b] GEMM+Transpose 1024x1024 Float\n"
        printf "     runInto (H2D+GPU+D2H)    : %8.4f ms/iter  (%6.1f GFLOPS)\n" (tHost * 1e3) (flops / (tHost * 1e9))
        printf "     runDeviceInto (GPU)      : %8.4f ms/iter  (%6.1f GFLOPS)\n\n" (tDev * 1e3) (flops / (tDev * 1e9))

      do
        let a :: Matrix S 1024 1024 Double
            a = generate (\(i :. j :. Z) -> fromIntegral ((i + j) `mod` 17) * 0.05)
            b :: Matrix S 1024 1024 Double
            b = generate (\(i :. j :. Z) -> fromIntegral ((i * 3 + j) `mod` 19) * 0.04)
            c :: Matrix S 1024 1024 Double
            c = generate (\(i :. j :. Z) -> fromIntegral ((i + j * 2) `mod` 13) * 0.03 + 0.1)
        plan <- compileOn @CUDA $ \aE bE cE ->
          mapTensor sigmoid (((aE |-| bE) |⊙| (2.5 .*| cE)) |+| oneTensor)
        out <- newTensor :: IO (MMatrix 1024 1024 Double)
        da <- toDevice a
        db <- toDevice b
        dc <- toDevice c
        dout <- newDeviceTensor :: IO (MDMatrix 1024 1024 Double)
        tHost <- timeAction 50 (runInto plan a b c out)
        tDev <- timeAction 500 (runDeviceInto plan da db dc dout)
        freeDevice da
        freeDevice db
        freeDevice dc
        freeMDevice dout
        let bytes = 4.0 * 1024 * 1024 * 8
        printf "[CUDA 2] Fused 5-op Elementwise Chain 1024x1024 Double (32 MB working set)\n"
        printf "     runInto (H2D+GPU+D2H)    : %8.4f ms/iter  (%5.1f GB/s)\n" (tHost * 1e3) (bytes / (tHost * 1e9))
        printf "     runDeviceInto (GPU)      : %8.4f ms/iter  (%5.1f GB/s)\n\n" (tDev * 1e3) (bytes / (tDev * 1e9))
