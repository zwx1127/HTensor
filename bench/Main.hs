{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Main where

import Control.Monad (unless, when)
import Data.List (sort)
import Data.Proxy (Proxy (..))
import Data.Tensor.Compiler
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Vector.Storable as VS
import Foreign.Storable (Storable)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.TypeLits (KnownNat)
import Text.Printf (printf)

-- ============================================================================
-- Monotonic High-Resolution Benchmark Harness (Warmup + Median / IQR)
-- ============================================================================

data BenchStats = BenchStats
  { bsMedianSec :: !Double,
    bsIqrSec :: !Double,
    bsMinSec :: !Double,
    bsSamples :: !Int,
    bsBatchIters :: !Int
  }

nowSec :: IO Double
nowSec = (\ns -> fromIntegral ns * 1e-9) <$> getMonotonicTimeNSec

-- | Run adaptive warmup (>= 150 ms and >= 5 iters), auto-calibrate batch size
-- (~40 ms per sample to eliminate timer quantization), and collect 9 samples
-- reporting robust median and interquartile range (IQR = Q3 - Q1).
benchAction :: IO a -> IO BenchStats
benchAction act = do
  -- Adaptive warmup
  tW0 <- nowSec
  warmCount <- warmup tW0 (0 :: Int)
  tW1 <- nowSec
  let estPerIter = max 1e-7 ((tW1 - tW0) / fromIntegral (max 1 warmCount))
      batchIters = max 1 (min 4000 (ceiling (0.040 / estPerIter)))
      numSamples = 9
  samples <- collectSamples numSamples batchIters []
  return (summarizeSamples numSamples batchIters samples)
  where
    warmup t0 !k = do
      x <- act
      x `seq` return ()
      t <- nowSec
      let k' = k + 1
      if k' >= 5 && (t - t0 >= 0.15 || k' >= 2000)
        then return k'
        else warmup t0 k'

    collectSamples 0 _ acc = return acc
    collectSamples !s !n acc = do
      t0 <- nowSec
      runBatch n
      t1 <- nowSec
      let dt = (t1 - t0) / fromIntegral n
      collectSamples (s - 1) n (dt : acc)

    runBatch 0 = return ()
    runBatch !k = do
      x <- act
      x `seq` runBatch (k - 1)

-- | Pipelined async GPU benchmark: launches @batchIters@ async kernels on the
-- plan's stream followed by one 'syncPlan' strictly inside the timed window.
benchAsync :: IO () -> IO () -> IO BenchStats
benchAsync launch sync = do
  -- Adaptive warmup (always synced)
  tW0 <- nowSec
  warmCount <- warmup tW0 (0 :: Int)
  tW1 <- nowSec
  let estPerIter = max 1e-7 ((tW1 - tW0) / fromIntegral (max 1 warmCount))
      batchIters = max 4 (min 2000 (ceiling (0.040 / estPerIter)))
      numSamples = 9
  samples <- collectSamples numSamples batchIters []
  return (summarizeSamples numSamples batchIters samples)
  where
    warmup t0 !k = do
      launch
      sync
      t <- nowSec
      let k' = k + 1
      if k' >= 5 && (t - t0 >= 0.15 || k' >= 500)
        then return k'
        else warmup t0 k'

    collectSamples 0 _ acc = return acc
    collectSamples !s !n acc = do
      t0 <- nowSec
      launchBatch n
      sync
      t1 <- nowSec
      let dt = (t1 - t0) / fromIntegral n
      collectSamples (s - 1) n (dt : acc)

    launchBatch 0 = return ()
    launchBatch !k = launch >> launchBatch (k - 1)

summarizeSamples :: Int -> Int -> [Double] -> BenchStats
summarizeSamples nSamples batchIters xs =
  let sorted = sort xs
      at i = sorted !! i
      med = at (nSamples `div` 2)
      q1 = at (nSamples `div` 4)
      q3 = at ((3 * nSamples) `div` 4)
   in BenchStats
        { bsMedianSec = med,
          bsIqrSec = q3 - q1,
          bsMinSec = head sorted,
          bsSamples = nSamples,
          bsBatchIters = batchIters
        }

timeOnce :: IO a -> IO (Double, a)
timeOnce act = do
  t0 <- nowSec
  r <- act
  r `seq` return ()
  t1 <- nowSec
  return (t1 - t0, r)

forceS :: Tensor S sh e -> IO ()
forceS (TStorable v) = v `seq` return ()

-- ============================================================================
-- Correctness & Formatting Helpers
-- ============================================================================

maxAbsDiff :: (Storable e, Real e) => Tensor S sh e -> Tensor S sh e -> Double
maxAbsDiff a b =
  let va = toStorableVector a
      vb = toStorableVector b
   in VS.foldl' max 0.0 (VS.zipWith (\x y -> abs (realToFrac x - realToFrac y)) va vb)

assertClose :: (Storable e, Real e) => String -> Double -> Tensor S sh e -> Tensor S sh e -> IO ()
assertClose label tol a b = do
  let d = maxAbsDiff a b
  unless (d <= tol && not (isNaN d)) $
    error (printf "Benchmark verification FAILED [%s]: maxAbsDiff = %.3e > tol %.3e" label d tol)

assertFiniteTensor :: (Storable e, RealFloat e) => String -> Tensor S sh e -> IO ()
assertFiniteTensor label t = do
  let v = toStorableVector t
      bad = VS.any (\x -> isNaN x || isInfinite x) v
  when bad $
    error ("Benchmark verification FAILED [" ++ label ++ "]: non-finite output detected")

fastFill :: forall sh e. (Shape sh, Storable e) => (Int -> e) -> Tensor S sh e
fastFill f = fromStorableVector (VS.generate (size (Proxy @sh)) f)

sigmoid :: Floating a => a -> a
sigmoid x = 1 / (1 + exp (-x))

printLatency :: String -> BenchStats -> IO ()
printLatency label s =
  printf
    "     %-32s : %8.4f ms (IQR %6.4f ms, n=%dx%d)\n"
    label
    (bsMedianSec s * 1e3)
    (bsIqrSec s * 1e3)
    (bsSamples s)
    (bsBatchIters s)

printFlops :: String -> Double -> BenchStats -> IO ()
printFlops label flops s =
  printf
    "     %-32s : %8.4f ms (IQR %6.4f ms)  | %8.1f GFLOPS\n"
    label
    (bsMedianSec s * 1e3)
    (bsIqrSec s * 1e3)
    (flops / (bsMedianSec s * 1e9))

printBandwidth :: String -> Double -> BenchStats -> IO ()
printBandwidth label bytes s =
  printf
    "     %-32s : %8.4f ms (IQR %6.4f ms)  | %7.1f GB/s\n"
    label
    (bsMedianSec s * 1e3)
    (bsIqrSec s * 1e3)
    (bytes / (bsMedianSec s * 1e9))

-- ============================================================================
-- Shared 2-Layer MLP Reverse-Mode AD Training Step (Forward + Loss + AD + SGD)
-- ============================================================================

mlpTrainStep ::
  forall b inD hidD outD.
  (KnownNat b, KnownNat inD, KnownNat hidD, KnownNat outD) =>
  Float ->
  Matrix E b inD Float ->
  Matrix E hidD inD Float ->
  Vector E hidD Float ->
  Matrix E outD hidD Float ->
  Vector E outD Float ->
  Matrix E b outD Float ->
  ( Scalar E Float,
    Matrix E hidD inD Float,
    Vector E hidD Float,
    Matrix E outD hidD Float,
    Vector E outD Float
  )
mlpTrainStep lr xE w1E b1E w2E b2E yE =
  let loss w1' b1' w2' b2' =
        letTensor (mapTensor tanh ((xE |*| transpose w1') |+| broadcastRow b1')) $ \h ->
          letTensor (((h |*| transpose w2') |+| broadcastRow b2') |-| yE) $ \err ->
            (0.5 / fromIntegral (size (Proxy @(b >< Z)))) .*| sumAll (err |⊙| err)
      (lVal, (dw1, db1, dw2, db2)) = valAndGrad4 loss w1E b1E w2E b2E
   in ( lVal,
        w1E |-| (lr .*| dw1),
        b1E |-| (lr .*| db1),
        w2E |-| (lr .*| dw2),
        b2E |-| (lr .*| db2)
      )

-- ============================================================================
-- Main Benchmark Suite
-- ============================================================================

main :: IO ()
main = do
  putStrLn "============================================================================"
  putStrLn "  HTensor Benchmark Suite (Monotonic Clock | Adaptive Warmup | Median/IQR)"
  putStrLn "============================================================================"
  putStrLn "  Note: GEMM kernels lower to OpenBLAS (CPU) / cuBLAS (CUDA)."
  putStrLn "  All timings measure steady-state execution of pre-compiled Plans;"
  putStrLn "  compile/cache-load latencies are reported separately."
  putStrLn ""

  -- ==========================================================================
  -- PART 1: CPU BACKEND (C99 + OpenMP/SIMD + OpenBLAS)
  -- ==========================================================================
  putStrLn "----------------------------------------------------------------------------"
  putStrLn "  [CPU] C99 + OpenMP/SIMD + OpenBLAS (balanced math mode)"
  putStrLn "----------------------------------------------------------------------------"
  putStrLn ""

  -- [CPU-1] Kernel Fusion Speedup: Fused vs. Unfused 5-op Elementwise Chain
  do
    let a :: Matrix S 1024 1024 Double
        a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.05)
        b :: Matrix S 1024 1024 Double
        b = fastFill (\k -> fromIntegral ((k * 3) `mod` 19) * 0.04)
        c :: Matrix S 1024 1024 Double
        c = fastFill (\k -> fromIntegral ((k * 7) `mod` 13) * 0.03 + 0.1)

    pFused <- compile $ \(aE :: Matrix E 1024 1024 Double) bE cE ->
      mapTensor sigmoid (((aE |-| bE) |⊙| (2.5 .*| cE)) |+| oneTensor)
    pSub <- compile $ \(xE :: Matrix E 1024 1024 Double) yE -> xE |-| yE
    pScale <- compile $ \(xE :: Matrix E 1024 1024 Double) -> 2.5 .*| xE
    pMul <- compile $ \(xE :: Matrix E 1024 1024 Double) yE -> xE |⊙| yE
    pAdd1 <- compile $ \(xE :: Matrix E 1024 1024 Double) -> xE |+| oneTensor
    pSig <- compile $ \(xE :: Matrix E 1024 1024 Double) -> mapTensor sigmoid xE

    t1 <- newTensor :: IO (MMatrix 1024 1024 Double)
    t2 <- newTensor :: IO (MMatrix 1024 1024 Double)
    t3 <- newTensor :: IO (MMatrix 1024 1024 Double)
    t4 <- newTensor :: IO (MMatrix 1024 1024 Double)
    outUnfused <- newTensor :: IO (MMatrix 1024 1024 Double)
    outFused <- newTensor :: IO (MMatrix 1024 1024 Double)

    let runUnfused = do
          runInto pSub a b t1
          v1 <- unsafeFreeze t1
          runInto pScale c t2
          v2 <- unsafeFreeze t2
          runInto pMul v1 v2 t3
          v3 <- unsafeFreeze t3
          runInto pAdd1 v3 t4
          v4 <- unsafeFreeze t4
          runInto pSig v4 outUnfused

    runUnfused
    runInto pFused a b c outFused
    refU <- freeze outUnfused
    refF <- freeze outFused
    assertClose "CPU-1 fused vs unfused" 1e-12 refU refF

    sUnfused <- benchAction runUnfused
    sFused <- benchAction (runInto pFused a b c outFused)
    let logicalBytes = 4.0 * 1024 * 1024 * 8 -- 3 inputs read + 1 output written = 32 MB
        speedup = bsMedianSec sUnfused / bsMedianSec sFused
    printf "[CPU-1] Kernel Fusion: 5-op Elementwise Chain (1024x1024 Double, 32 MB logical I/O)\n"
    printBandwidth "unfused (5 plans, 4 tmp bufs)" logicalBytes sUnfused
    printBandwidth "fused (1 plan, 0 scratch)" logicalBytes sFused
    printf "     fusion speedup                   : %.2fx (verified maxDiff < 1e-12)\n\n" speedup

  -- [CPU-2] E-Graph Optimization: Matrix Chain Reassociation (A * B) * C
  do
    let a :: Matrix S 1024 1024 Float
        a = fastFill (\k -> fromIntegral ((k `mod` 23) - 11) * 0.01)
        b :: Matrix S 1024 1024 Float
        b = fastFill (\k -> fromIntegral (((k * 5) `mod` 19) - 9) * 0.01)
        c :: Matrix S 1024 16 Float
        c = fastFill (\k -> fromIntegral (((k * 3) `mod` 13) - 6) * 0.02)
        chainExpr :: Matrix E 1024 1024 Float -> Matrix E 1024 1024 Float -> Matrix E 1024 16 Float -> Matrix E 1024 16 Float
        chainExpr aE bE cE = (aE |*| bE) |*| cE

    pStrict <- compileWith strictConfig chainExpr
    pBalanced <- compileWith balancedConfig chainExpr
    outS <- newTensor :: IO (MMatrix 1024 16 Float)
    outB <- newTensor :: IO (MMatrix 1024 16 Float)

    runInto pStrict a b c outS
    runInto pBalanced a b c outB
    resS <- freeze outS
    resB <- freeze outB
    assertClose "CPU-2 E-Graph assoc" 1e-2 resS resB
    unless (statsEGraphRewrites (planStats pBalanced) > 0) $
      error "Expected E-Graph matrix chain reassociation to fire on balancedConfig"

    sStrict <- benchAction (runInto pStrict a b c outS)
    sBalanced <- benchAction (runInto pBalanced a b c outB)
    let speedup = bsMedianSec sStrict / bsMedianSec sBalanced
    printf "[CPU-2] E-Graph Reassociation: (A*B)*C -> A*(B*C) (1024x1024 * 1024x1024 * 1024x16 Float)\n"
    printLatency "strictConfig   ((A*B)*C, 2.18 GFLOPs)" sStrict
    printLatency "balancedConfig (A*(B*C), 0.07 GFLOPs)" sBalanced
    printf
      "     e-graph speedup                  : %.2fx (e-graph rewrites: %d, verified maxDiff < 1e-2)\n\n"
      speedup
      (statsEGraphRewrites (planStats pBalanced))

  -- [CPU-3] Zero-Copy Layout Algebra & BLAS Lowering
  do
    let a512 :: Matrix S 512 512 Float
        a512 = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        b512 :: Matrix S 512 512 Float
        b512 = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    p512 <- compile $ \(x :: Matrix E 512 512 Float) y -> x |*| transpose y
    out512 <- newTensor :: IO (MMatrix 512 512 Float)
    s512Alloc <- benchAction (run p512 a512 b512 >>= forceS)
    s512Reuse <- benchAction (runInto p512 a512 b512 out512)
    assertFiniteTensor "CPU-3a" =<< freeze out512

    let a1024 :: Matrix S 1024 1024 Float
        a1024 = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        b1024 :: Matrix S 1024 1024 Float
        b1024 = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    p1024 <- compile $ \(x :: Matrix E 1024 1024 Float) y -> x |*| transpose y
    out1024 <- newTensor :: IO (MMatrix 1024 1024 Float)
    s1024Alloc <- benchAction (run p1024 a1024 b1024 >>= forceS)
    s1024Reuse <- benchAction (runInto p1024 a1024 b1024 out1024)
    assertFiniteTensor "CPU-3b" =<< freeze out1024

    let bigA :: Matrix S 640 640 Float
        bigA = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        bigB :: Matrix S 640 640 Float
        bigB = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    pSlice <- compile $ \(x :: Matrix E 640 640 Float) (y :: Matrix E 640 640 Float) ->
      slice2D @64 @512 @64 @512 x |*| slice2D @64 @512 @64 @512 y
    unless (statsScratchSlots (planStats pSlice) == 0) $
      error "Expected zero scratch slots for slice2D GEMM"
    outSlice <- newTensor :: IO (MMatrix 512 512 Float)
    sSlice <- benchAction (runInto pSlice bigA bigB outSlice)
    assertFiniteTensor "CPU-3c" =<< freeze outSlice

    let ba :: BatchedMatrix S 128 128 16 Float
        ba = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        bb :: BatchedMatrix S 128 128 16 Float
        bb = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    pBmm <- compile $ \(x :: BatchedMatrix E 128 128 16 Float) (y :: BatchedMatrix E 128 128 16 Float) ->
      batchedMatmul x (permute @'[1, 0, 2] y)
    outBmm <- newTensor :: IO (MTensor (128 >< 128 >< 16 >< Z) Float)
    sBmm <- benchAction (runInto pBmm ba bb outBmm)
    assertFiniteTensor "CPU-3d" =<< freeze outBmm

    let flops512 = 2.0 * 512 * 512 * 512
        flops1024 = 2.0 * 1024 * 1024 * 1024
        flopsBmm = 16.0 * 2.0 * 128 * 128 * 128
    printf "[CPU-3] Zero-Copy Layout Algebra & OpenBLAS GEMM (Float)\n"
    printFlops "GEMM+T  512x512  run (alloc)" flops512 s512Alloc
    printFlops "GEMM+T  512x512  runInto" flops512 s512Reuse
    printFlops "GEMM+T 1024x1024 run (alloc)" flops1024 s1024Alloc
    printFlops "GEMM+T 1024x1024 runInto" flops1024 s1024Reuse
    printFlops "slice2D 512x512 (0 scratch)" flops512 sSlice
    printFlops "batchedMatmul+perm 128x128x16" flopsBmm sBmm
    putStrLn ""

  -- [CPU-4] End-to-End Single-Plan Reverse-Mode AD Training Step (2-Layer MLP)
  do
    let x :: Matrix S 128 64 Float
        x = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
        w1 :: Matrix S 128 64 Float
        w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.1)
        b1 :: Vector S 128 Float
        b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
        w2 :: Matrix S 32 128 Float
        w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.1)
        b2 :: Vector S 32 Float
        b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
        y :: Matrix S 128 32 Float
        y = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

    (tCompile1, pMlp) <- timeOnce $ compile (mlpTrainStep @128 @64 @128 @32 0.01)
    (tCompile2, _) <- timeOnce $ compile (mlpTrainStep @128 @64 @128 @32 0.01)
    mLoss <- newTensor :: IO (MTensor Z Float)
    mW1 <- newTensor :: IO (MMatrix 128 64 Float)
    mB1 <- newTensor :: IO (MVector 128 Float)
    mW2 <- newTensor :: IO (MMatrix 32 128 Float)
    mB2 <- newTensor :: IO (MVector 32 Float)

    runInto pMlp x w1 b1 w2 b2 y (mLoss, mW1, mB1, mW2, mB2)
    lossS <- freeze mLoss
    assertFiniteTensor "CPU-4 MLP loss" lossS

    sMlp <- benchAction (runInto pMlp x w1 b1 w2 b2 y (mLoss, mW1, mB1, mW2, mB2))
    let st = planStats pMlp
    printf "[CPU-4] Single-Plan Reverse-Mode AD Step: 2-Layer MLP (128x64 -> 128 -> 32 Float)\n"
    printf
      "     compile latency (first / mem)    : %.2f ms / %.3f ms\n"
      (tCompile1 * 1e3)
      (tCompile2 * 1e3)
    printf
      "     graph optimization               : %d -> %d nodes, %d -> %d scratch slots\n"
      (statsRawNodes st)
      (statsOptNodes st)
      (statsNaiveScratchSlots st)
      (statsScratchSlots st)
    printLatency "runInto (Fwd+Loss+AD+SGD)" sMlp
    printf
      "     throughput                       : %.0f samples/sec (loss=%.4f)\n\n"
      (128.0 / bsMedianSec sMlp)
      (lossS ! Z)

  -- ==========================================================================
  -- PART 2: CUDA BACKEND (NVCC + cuBLAS + Fused Kernels)
  -- ==========================================================================
  hasCuda <- cudaAvailable
  if not hasCuda
    then putStrLn "CUDA GPU not detected; skipping CUDA benchmarks."
    else do
      putStrLn "----------------------------------------------------------------------------"
      putStrLn "  [CUDA] NVCC + cuBLAS + Fused Kernels (balanced math mode)"
      putStrLn "----------------------------------------------------------------------------"
      putStrLn ""

      -- [CUDA-1] Kernel Fusion Speedup on 256 MB Working Set (> 64 MB L2 Cache)
      do
        let a :: Matrix S 4096 2048 Double
            a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.05)
            b :: Matrix S 4096 2048 Double
            b = fastFill (\k -> fromIntegral ((k * 3) `mod` 19) * 0.04)
            c :: Matrix S 4096 2048 Double
            c = fastFill (\k -> fromIntegral ((k * 7) `mod` 13) * 0.03 + 0.1)

        pFused <- compileOn @CUDA $ \(aE :: Matrix E 4096 2048 Double) bE cE ->
          mapTensor sigmoid (((aE |-| bE) |⊙| (2.5 .*| cE)) |+| oneTensor)
        pSub <- compileOn @CUDA $ \(xE :: Matrix E 4096 2048 Double) yE -> xE |-| yE
        pScale <- compileOn @CUDA $ \(xE :: Matrix E 4096 2048 Double) -> 2.5 .*| xE
        pMul <- compileOn @CUDA $ \(xE :: Matrix E 4096 2048 Double) yE -> xE |⊙| yE
        pAdd1 <- compileOn @CUDA $ \(xE :: Matrix E 4096 2048 Double) -> xE |+| oneTensor
        pSig <- compileOn @CUDA $ \(xE :: Matrix E 4096 2048 Double) -> mapTensor sigmoid xE

        da <- toDevice a
        db <- toDevice b
        dc <- toDevice c
        t1 <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)
        t2 <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)
        t3 <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)
        t4 <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)
        outUnfused <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)
        outFused <- newDeviceTensor :: IO (MDMatrix 4096 2048 Double)

        v1 <- unsafeFreezeDevice t1
        v2 <- unsafeFreezeDevice t2
        v3 <- unsafeFreezeDevice t3
        v4 <- unsafeFreezeDevice t4

        let runUnfused = do
              runDeviceInto pSub da db t1
              runDeviceInto pScale dc t2
              runDeviceInto pMul v1 v2 t3
              runDeviceInto pAdd1 v3 t4
              runDeviceInto pSig v4 outUnfused

        runUnfused
        runDeviceInto pFused da db dc outFused
        refU <- fromDevice =<< unsafeFreezeDevice outUnfused
        refF <- fromDevice =<< unsafeFreezeDevice outFused
        assertClose "CUDA-1 fused vs unfused" 1e-12 refU refF

        sUnfused <- benchAction runUnfused
        sFusedSync <- benchAction (runDeviceInto pFused da db dc outFused)
        sFusedAsync <- benchAsync (runDeviceIntoAsync pFused da db dc outFused) (syncPlan pFused)

        freeDevice da
        freeDevice db
        freeDevice dc
        freeMDevice t1
        freeMDevice t2
        freeMDevice t3
        freeMDevice t4
        freeMDevice outUnfused
        freeMDevice outFused

        let logicalBytes = 4.0 * 4096 * 2048 * 8 -- 256 MiB logical I/O (> 64 MB L2)
            speedupSync = bsMedianSec sUnfused / bsMedianSec sFusedSync
            speedupAsync = bsMedianSec sUnfused / bsMedianSec sFusedAsync
        printf "[CUDA-1] Kernel Fusion: 5-op Elementwise (4096x2048 Double, 256 MB logical I/O > L2)\n"
        printBandwidth "unfused GPU (5 plans, sync)" logicalBytes sUnfused
        printBandwidth "fused GPU (runDeviceInto)" logicalBytes sFusedSync
        printBandwidth "fused GPU (Async + syncPlan)" logicalBytes sFusedAsync
        printf
          "     fusion speedup                   : %.2fx (sync) / %.2fx (pipelined, verified maxDiff < 1e-12)\n\n"
          speedupSync
          speedupAsync

      -- [CUDA-2] E-Graph Optimization: Matrix Chain Reassociation (A * B) * C
      do
        let a :: Matrix S 2048 2048 Float
            a = fastFill (\k -> fromIntegral ((k `mod` 23) - 11) * 0.01)
            b :: Matrix S 2048 2048 Float
            b = fastFill (\k -> fromIntegral (((k * 5) `mod` 19) - 9) * 0.01)
            c :: Matrix S 2048 16 Float
            c = fastFill (\k -> fromIntegral (((k * 3) `mod` 13) - 6) * 0.02)
            chainExpr :: Matrix E 2048 2048 Float -> Matrix E 2048 2048 Float -> Matrix E 2048 16 Float -> Matrix E 2048 16 Float
            chainExpr aE bE cE = (aE |*| bE) |*| cE

        pStrict <- compileOnWith @CUDA strictConfig chainExpr
        pBalanced <- compileOnWith @CUDA balancedConfig chainExpr
        da <- toDevice a
        db <- toDevice b
        dc <- toDevice c
        outS <- newDeviceTensor :: IO (MDMatrix 2048 16 Float)
        outB <- newDeviceTensor :: IO (MDMatrix 2048 16 Float)

        runDeviceInto pStrict da db dc outS
        runDeviceInto pBalanced da db dc outB
        resS <- fromDevice =<< unsafeFreezeDevice outS
        resB <- fromDevice =<< unsafeFreezeDevice outB
        assertClose "CUDA-2 E-Graph assoc" 5e-2 resS resB

        sStrict <- benchAction (runDeviceInto pStrict da db dc outS)
        sBalanced <- benchAction (runDeviceInto pBalanced da db dc outB)
        sStrictAsync <- benchAsync (runDeviceIntoAsync pStrict da db dc outS) (syncPlan pStrict)
        sBalancedAsync <- benchAsync (runDeviceIntoAsync pBalanced da db dc outB) (syncPlan pBalanced)

        freeDevice da
        freeDevice db
        freeDevice dc
        freeMDevice outS
        freeMDevice outB

        printf "[CUDA-2] E-Graph Reassociation: (A*B)*C -> A*(B*C) (2048x2048 * 2048x2048 * 2048x16 Float)\n"
        printLatency "strictConfig   (sync,  17.3 GFLOPs)" sStrict
        printLatency "balancedConfig (sync,  0.27 GFLOPs)" sBalanced
        printLatency "strictConfig   (async, 17.3 GFLOPs)" sStrictAsync
        printLatency "balancedConfig (async, 0.27 GFLOPs)" sBalancedAsync
        printf
          "     e-graph speedup                  : %.2fx (sync) / %.2fx (pipelined, rewrites: %d)\n\n"
          (bsMedianSec sStrict / bsMedianSec sBalanced)
          (bsMedianSec sStrictAsync / bsMedianSec sBalancedAsync)
          (statsEGraphRewrites (planStats pBalanced))

      -- [CUDA-3] Zero-Copy GEMM+Transpose & Batched MatMul (cuBLAS)
      do
        printf "[CUDA-3] Zero-Copy Layout Algebra & cuBLAS GEMM (Float)\n"

        -- 1024x1024 (includes host round-trip comparison)
        do
          let a :: Matrix S 1024 1024 Float
              a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
              b :: Matrix S 1024 1024 Float
              b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
          plan <- compileOn @CUDA $ \(x :: Matrix E 1024 1024 Float) y -> x |*| transpose y
          outH <- newTensor :: IO (MMatrix 1024 1024 Float)
          da <- toDevice a
          db <- toDevice b
          dout <- newDeviceTensor :: IO (MDMatrix 1024 1024 Float)
          sHost <- benchAction (runInto plan a b outH)
          sSync <- benchAction (runDeviceInto plan da db dout)
          sAsync <- benchAsync (runDeviceIntoAsync plan da db dout) (syncPlan plan)
          freeDevice da
          freeDevice db
          freeMDevice dout
          let flops = 2.0 * 1024 * 1024 * 1024
          printFlops "GEMM+T 1024x1024 H2D+GPU+D2H" flops sHost
          printFlops "GEMM+T 1024x1024 GPU sync" flops sSync
          printFlops "GEMM+T 1024x1024 GPU pipelined" flops sAsync

        -- 2048x2048
        do
          let a :: Matrix S 2048 2048 Float
              a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
              b :: Matrix S 2048 2048 Float
              b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
          plan <- compileOn @CUDA $ \(x :: Matrix E 2048 2048 Float) y -> x |*| transpose y
          da <- toDevice a
          db <- toDevice b
          dout <- newDeviceTensor :: IO (MDMatrix 2048 2048 Float)
          sSync <- benchAction (runDeviceInto plan da db dout)
          sAsync <- benchAsync (runDeviceIntoAsync plan da db dout) (syncPlan plan)
          freeDevice da
          freeDevice db
          freeMDevice dout
          let flops = 2.0 * 2048 * 2048 * 2048
          printFlops "GEMM+T 2048x2048 GPU sync" flops sSync
          printFlops "GEMM+T 2048x2048 GPU pipelined" flops sAsync

        -- 4096x4096
        do
          let a :: Matrix S 4096 4096 Float
              a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
              b :: Matrix S 4096 4096 Float
              b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
          plan <- compileOn @CUDA $ \(x :: Matrix E 4096 4096 Float) y -> x |*| transpose y
          da <- toDevice a
          db <- toDevice b
          dout <- newDeviceTensor :: IO (MDMatrix 4096 4096 Float)
          sSync <- benchAction (runDeviceInto plan da db dout)
          sAsync <- benchAsync (runDeviceIntoAsync plan da db dout) (syncPlan plan)
          freeDevice da
          freeDevice db
          freeMDevice dout
          let flops = 2.0 * 4096 * 4096 * 4096
          printFlops "GEMM+T 4096x4096 GPU sync" flops sSync
          printFlops "GEMM+T 4096x4096 GPU pipelined" flops sAsync

        -- Batched MatMul + 3D Permute (256x256x16)
        do
          let ba :: BatchedMatrix S 256 256 16 Float
              ba = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
              bb :: BatchedMatrix S 256 256 16 Float
              bb = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
          pBmm <- compileOn @CUDA $ \(x :: BatchedMatrix E 256 256 16 Float) (y :: BatchedMatrix E 256 256 16 Float) ->
            batchedMatmul x (permute @'[1, 0, 2] y)
          dba <- toDevice ba
          dbb <- toDevice bb
          dbout <- newDeviceTensor :: IO (MDTensor (256 >< 256 >< 16 >< Z) Float)
          sSync <- benchAction (runDeviceInto pBmm dba dbb dbout)
          sAsync <- benchAsync (runDeviceIntoAsync pBmm dba dbb dbout) (syncPlan pBmm)
          freeDevice dba
          freeDevice dbb
          freeMDevice dbout
          let flops = 16.0 * 2.0 * 256 * 256 * 256
          printFlops "BMM+perm 256x256x16 GPU sync" flops sSync
          printFlops "BMM+perm 256x256x16 pipelined" flops sAsync
        putStrLn ""

      -- [CUDA-4] End-to-End Single-Plan Reverse-Mode AD Training Step (2-Layer MLP)
      do
        -- (4a) Direct comparison with CPU-4: 128x64 -> 128 -> 32
        do
          let x :: Matrix S 128 64 Float
              x = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
              w1 :: Matrix S 128 64 Float
              w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.1)
              b1 :: Vector S 128 Float
              b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
              w2 :: Matrix S 32 128 Float
              w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.1)
              b2 :: Vector S 32 Float
              b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
              y :: Matrix S 128 32 Float
              y = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

          (tCompile1, pMlp) <- timeOnce $ compileOn @CUDA (mlpTrainStep @128 @64 @128 @32 0.01)
          (tCompile2, _) <- timeOnce $ compileOn @CUDA (mlpTrainStep @128 @64 @128 @32 0.01)

          dx <- toDevice x
          dw1 <- toDevice w1
          db1 <- toDevice b1
          dw2 <- toDevice w2
          db2 <- toDevice b2
          dy <- toDevice y
          mLoss <- newDeviceTensor :: IO (MDTensor Z Float)
          mW1 <- newDeviceTensor :: IO (MDMatrix 128 64 Float)
          mB1 <- newDeviceTensor :: IO (MDVector 128 Float)
          mW2 <- newDeviceTensor :: IO (MDMatrix 32 128 Float)
          mB2 <- newDeviceTensor :: IO (MDVector 32 Float)

          runDeviceInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2)
          lossS <- fromDevice =<< unsafeFreezeDevice mLoss
          assertFiniteTensor "CUDA-4a MLP loss" lossS

          sSync <- benchAction (runDeviceInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
          sAsync <-
            benchAsync
              (runDeviceIntoAsync pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
              (syncPlan pMlp)

          freeDevice dx
          freeDevice dw1
          freeDevice db1
          freeDevice dw2
          freeDevice db2
          freeDevice dy
          freeMDevice mLoss
          freeMDevice mW1
          freeMDevice mB1
          freeMDevice mW2
          freeMDevice mB2

          printf "[CUDA-4a] Single-Plan AD Step: 2-Layer MLP (128x64 -> 128 -> 32 Float, same as CPU-4)\n"
          printf
            "     compile latency (first / mem)    : %.2f ms / %.3f ms\n"
            (tCompile1 * 1e3)
            (tCompile2 * 1e3)
          printLatency "runDeviceInto (GPU sync)" sSync
          printLatency "runDeviceIntoAsync + syncPlan" sAsync
          printf
            "     throughput (pipelined)           : %.0f samples/sec (loss=%.4f)\n\n"
            (128.0 / bsMedianSec sAsync)
            (lossS ! Z)

        -- (4b) GPU-scale 2-Layer MLP: 512x256 -> 512 -> 64
        do
          let x :: Matrix S 512 256 Float
              x = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
              w1 :: Matrix S 512 256 Float
              w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.05)
              b1 :: Vector S 512 Float
              b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
              w2 :: Matrix S 64 512 Float
              w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.05)
              b2 :: Vector S 64 Float
              b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
              y :: Matrix S 512 64 Float
              y = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

          pMlp <- compileOn @CUDA (mlpTrainStep @512 @256 @512 @64 0.01)
          dx <- toDevice x
          dw1 <- toDevice w1
          db1 <- toDevice b1
          dw2 <- toDevice w2
          db2 <- toDevice b2
          dy <- toDevice y
          mLoss <- newDeviceTensor :: IO (MDTensor Z Float)
          mW1 <- newDeviceTensor :: IO (MDMatrix 512 256 Float)
          mB1 <- newDeviceTensor :: IO (MDVector 512 Float)
          mW2 <- newDeviceTensor :: IO (MDMatrix 64 512 Float)
          mB2 <- newDeviceTensor :: IO (MDVector 64 Float)

          runDeviceInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2)
          lossS <- fromDevice =<< unsafeFreezeDevice mLoss
          assertFiniteTensor "CUDA-4b MLP loss" lossS

          sSync <- benchAction (runDeviceInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
          sAsync <-
            benchAsync
              (runDeviceIntoAsync pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
              (syncPlan pMlp)

          freeDevice dx
          freeDevice dw1
          freeDevice db1
          freeDevice dw2
          freeDevice db2
          freeDevice dy
          freeMDevice mLoss
          freeMDevice mW1
          freeMDevice mB1
          freeMDevice mW2
          freeMDevice mB2

          let st = planStats pMlp
          printf "[CUDA-4b] Single-Plan AD Step: 2-Layer MLP (512x256 -> 512 -> 64 Float, GPU-scale)\n"
          printf
            "     graph optimization               : %d -> %d nodes, %d -> %d scratch slots\n"
            (statsRawNodes st)
            (statsOptNodes st)
            (statsNaiveScratchSlots st)
            (statsScratchSlots st)
          printLatency "runDeviceInto (GPU sync)" sSync
          printLatency "runDeviceIntoAsync + syncPlan" sAsync
          printf
            "     throughput (pipelined)           : %.0f samples/sec (loss=%.4f)\n\n"
            (512.0 / bsMedianSec sAsync)
            (lossS ! Z)
