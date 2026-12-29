{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}

module Main where

import Control.Monad (forM, forM_, unless, when)
import Data.List (sort)
import Data.Tensor
import Data.Tensor.Compiler
import Data.Tensor.NN
import qualified Data.Vector.Storable as VS
import Foreign.Storable (Storable)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.TypeLits (KnownNat)
import System.IO (BufferMode (..), hSetBuffering, stdout)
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
          bsMinSec = at 0,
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
forceS (TStorable d v) = d `seq` v `seq` return ()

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
fastFill f = fromStorableVector (VS.generate (shapeSize sh) f)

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
  let loss (w1', b1', w2', b2') =
        letTensor (tanh ((xE |*| transpose w1') + broadcastRow b1')) $ \h ->
          letTensor (((h |*| transpose w2') + broadcastRow b2') - yE) $ \err ->
            (0.5 / fromIntegral (shapeSize [b])) .*| sumAll (err * err)
      (lVal, (dw1, db1, dw2, db2)) = valAndGrad loss (w1E, b1E, w2E, b2E)
   in ( lVal,
        w1E - (lr .*| dw1),
        b1E - (lr .*| db1),
        w2E - (lr .*| dw2),
        b2E - (lr .*| db2)
      )

-- ============================================================================
-- Main Benchmark Suite
-- ============================================================================

main :: IO ()
main = do
  hSetBuffering stdout LineBuffering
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

    t1 <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)
    t2 <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)
    t3 <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)
    t4 <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)
    outUnfused <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)
    outFused <- newMut :: IO (Matrix (Mut S) 1024 1024 Double)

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
    outS <- newMut :: IO (Matrix (Mut S) 1024 16 Float)
    outB <- newMut :: IO (Matrix (Mut S) 1024 16 Float)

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
    out512 <- newMut :: IO (Matrix (Mut S) 512 512 Float)
    s512Alloc <- benchAction (run p512 a512 b512 >>= forceS)
    s512Reuse <- benchAction (runInto p512 a512 b512 out512)
    assertFiniteTensor "CPU-3a" =<< freeze out512

    let a1024 :: Matrix S 1024 1024 Float
        a1024 = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        b1024 :: Matrix S 1024 1024 Float
        b1024 = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    p1024 <- compile $ \(x :: Matrix E 1024 1024 Float) y -> x |*| transpose y
    out1024 <- newMut :: IO (Matrix (Mut S) 1024 1024 Float)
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
    outSlice <- newMut :: IO (Matrix (Mut S) 512 512 Float)
    sSlice <- benchAction (runInto pSlice bigA bigB outSlice)
    assertFiniteTensor "CPU-3c" =<< freeze outSlice

    let ba :: BatchedMatrix S 128 128 16 Float
        ba = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
        bb :: BatchedMatrix S 128 128 16 Float
        bb = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
    pBmm <- compile $ \(x :: BatchedMatrix E 128 128 16 Float) (y :: BatchedMatrix E 128 128 16 Float) ->
      x |*| permute @'[1, 0, 2] y
    outBmm <- newMut :: IO (BatchedMatrix (Mut S) 128 128 16 Float)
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
    mLoss <- newMut :: IO (Scalar (Mut S) Float)
    mW1 <- newMut :: IO (Matrix (Mut S) 128 64 Float)
    mB1 <- newMut :: IO (Vector (Mut S) 128 Float)
    mW2 <- newMut :: IO (Matrix (Mut S) 32 128 Float)
    mB2 <- newMut :: IO (Vector (Mut S) 32 Float)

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

  -- [CPU-5] Phase 4 Sparse Gather/ScatterAdd Cross-Entropy vs Dense One-Hot (Vocab=16384, Tokens=512)
  do
    let logits :: Tensor S '[Fix 16384, Fix 512] Float
        logits =
          fromStorableVector
            (VS.generate (16384 * 512) (\k -> sin (fromIntegral (k `mod` 251)) * 0.4))
        tgtsInt :: Tensor S '[Fix 512] Int
        tgtsInt =
          fromStorableVector
            (VS.generate 512 (\t -> (t * 73 + 19) `mod` 16384))
        tgtVec = toStorableVector tgtsInt
        tgtsOneHot :: Tensor S '[Fix 16384, Fix 512] Float
        tgtsOneHot =
          fromStorableVector
            ( VS.generate (16384 * 512) $ \idx ->
                let v = idx `mod` 16384
                    t = idx `div` 16384
                 in if v == (tgtVec VS.! t) then 1.0 else 0.0
            )

    pDenseCE <- compile $
      \(lg :: Tensor E '[Fix 16384, Fix 512] Float) (oh :: Tensor E '[Fix 16384, Fix 512] Float) ->
        valAndGrad (\z -> crossEntropyWithLogitsAxis @0 z oh) lg
    pSparseCE <- compile $
      \(lg :: Tensor E '[Fix 16384, Fix 512] Float) (tg :: Tensor E '[Fix 512] Int) ->
        valAndGrad (\z -> sparseCrossEntropyWithLogitsAxis @0 z tg) lg

    mLossD <- newMut :: IO (Scalar (Mut S) Float)
    mGradD <- newMut :: IO (Tensor (Mut S) '[Fix 16384, Fix 512] Float)
    mLossS <- newMut :: IO (Scalar (Mut S) Float)
    mGradS <- newMut :: IO (Tensor (Mut S) '[Fix 16384, Fix 512] Float)

    runInto pDenseCE logits tgtsOneHot (mLossD, mGradD)
    runInto pSparseCE logits tgtsInt (mLossS, mGradS)
    refLD <- freeze mLossD
    refGD <- freeze mGradD
    gotLS <- freeze mLossS
    gotGS <- freeze mGradS
    assertClose "CPU-5 sparse vs dense CE loss" 1e-4 refLD gotLS
    assertClose "CPU-5 sparse vs dense CE grad" 1e-5 refGD gotGS

    sDense <- benchAction (runInto pDenseCE logits tgtsOneHot (mLossD, mGradD))
    sSparse <- benchAction (runInto pSparseCE logits tgtsInt (mLossS, mGradS))
    printf "[CPU-5] Phase 4 Sparse Cross-Entropy vs Dense One-Hot (Vocab=16384, Tokens=512, Fwd+Bwd)\n"
    printLatency "dense One-Hot CE (32 MB target)" sDense
    printLatency "sparse Token  CE ( 4 KB target)" sSparse
    printf
      "     sparse speedup & target memory   : %.2fx faster | 8192x smaller target buffer (verified maxDiff < 1e-5)\n\n"
      (bsMedianSec sDense / bsMedianSec sSparse)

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
        t1 <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)
        t2 <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)
        t3 <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)
        t4 <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)
        outUnfused <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)
        outFused <- newMut :: IO (Matrix (Mut D) 4096 2048 Double)

        v1 <- unsafeFreeze t1
        v2 <- unsafeFreeze t2
        v3 <- unsafeFreeze t3
        v4 <- unsafeFreeze t4

        let runUnfused = do
              runInto pSub da db t1
              runInto pScale dc t2
              runInto pMul v1 v2 t3
              runInto pAdd1 v3 t4
              runInto pSig v4 outUnfused

        runUnfused
        runInto pFused da db dc outFused
        refU <- fromDevice =<< unsafeFreeze outUnfused
        refF <- fromDevice =<< unsafeFreeze outFused
        assertClose "CUDA-1 fused vs unfused" 1e-12 refU refF

        sUnfused <- benchAction runUnfused
        sFusedSync <- benchAction (runInto pFused da db dc outFused)
        sFusedAsync <- benchAsync (runIntoAsync pFused da db dc outFused) (syncPlan pFused)

        freeImm da
        freeImm db
        freeImm dc
        freeMut t1
        freeMut t2
        freeMut t3
        freeMut t4
        freeMut outUnfused
        freeMut outFused

        let logicalBytes = 4.0 * 4096 * 2048 * 8 -- 256 MiB logical I/O (> 64 MB L2)
            speedupSync = bsMedianSec sUnfused / bsMedianSec sFusedSync
            speedupAsync = bsMedianSec sUnfused / bsMedianSec sFusedAsync
        printf "[CUDA-1] Kernel Fusion: 5-op Elementwise (4096x2048 Double, 256 MB logical I/O > L2)\n"
        printBandwidth "unfused GPU (5 plans, sync)" logicalBytes sUnfused
        printBandwidth "fused GPU (runInto)" logicalBytes sFusedSync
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
        outS <- newMut :: IO (Matrix (Mut D) 2048 16 Float)
        outB <- newMut :: IO (Matrix (Mut D) 2048 16 Float)

        runInto pStrict da db dc outS
        runInto pBalanced da db dc outB
        resS <- fromDevice =<< unsafeFreeze outS
        resB <- fromDevice =<< unsafeFreeze outB
        assertClose "CUDA-2 E-Graph assoc" 5e-2 resS resB

        sStrict <- benchAction (runInto pStrict da db dc outS)
        sBalanced <- benchAction (runInto pBalanced da db dc outB)
        sStrictAsync <- benchAsync (runIntoAsync pStrict da db dc outS) (syncPlan pStrict)
        sBalancedAsync <- benchAsync (runIntoAsync pBalanced da db dc outB) (syncPlan pBalanced)

        freeImm da
        freeImm db
        freeImm dc
        freeMut outS
        freeMut outB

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
          outH <- newMut :: IO (Matrix (Mut S) 1024 1024 Float)
          da <- toDevice a
          db <- toDevice b
          dout <- newMut :: IO (Matrix (Mut D) 1024 1024 Float)
          sHost <- benchAction (runHostInto plan a b outH)
          sSync <- benchAction (runInto plan da db dout)
          sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
          freeImm da
          freeImm db
          freeMut dout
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
          dout <- newMut :: IO (Matrix (Mut D) 2048 2048 Float)
          sSync <- benchAction (runInto plan da db dout)
          sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
          freeImm da
          freeImm db
          freeMut dout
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
          dout <- newMut :: IO (Matrix (Mut D) 4096 4096 Float)
          sSync <- benchAction (runInto plan da db dout)
          sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
          freeImm da
          freeImm db
          freeMut dout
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
            x |*| permute @'[1, 0, 2] y
          dba <- toDevice ba
          dbb <- toDevice bb
          dbout <- newMut :: IO (BatchedMatrix (Mut D) 256 256 16 Float)
          sSync <- benchAction (runInto pBmm dba dbb dbout)
          sAsync <- benchAsync (runIntoAsync pBmm dba dbb dbout) (syncPlan pBmm)
          freeImm dba
          freeImm dbb
          freeMut dbout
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
          pMlpNoGraph <-
            compileOnWith @CUDA (setMaxCudaGraphs 0 balancedConfig) (mlpTrainStep @128 @64 @128 @32 0.01)

          dx <- toDevice x
          dw1 <- toDevice w1
          db1 <- toDevice b1
          dw2 <- toDevice w2
          db2 <- toDevice b2
          dy <- toDevice y
          mLoss <- newMut :: IO (Scalar (Mut D) Float)
          mW1 <- newMut :: IO (Matrix (Mut D) 128 64 Float)
          mB1 <- newMut :: IO (Vector (Mut D) 128 Float)
          mW2 <- newMut :: IO (Matrix (Mut D) 32 128 Float)
          mB2 <- newMut :: IO (Vector (Mut D) 32 Float)

          runInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2)
          lossS <- fromDevice =<< unsafeFreeze mLoss
          assertFiniteTensor "CUDA-4a MLP loss" lossS

          sNoGraphAsync <-
            benchAsync
              (runIntoAsync pMlpNoGraph dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
              (syncPlan pMlpNoGraph)
          sSync <- benchAction (runInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
          sAsync <-
            benchAsync
              (runIntoAsync pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
              (syncPlan pMlp)

          freeImm dx
          freeImm dw1
          freeImm db1
          freeImm dw2
          freeImm db2
          freeImm dy
          freeMut mLoss
          freeMut mW1
          freeMut mB1
          freeMut mW2
          freeMut mB2

          printf "[CUDA-4a] Single-Plan AD Step: 2-Layer MLP (128x64 -> 128 -> 32 Float, same as CPU-4)\n"
          printf
            "     compile latency (first / mem)    : %.2f ms / %.3f ms\n"
            (tCompile1 * 1e3)
            (tCompile2 * 1e3)
          printLatency "direct launch (no CUDA Graph)" sNoGraphAsync
          printLatency "CUDA Graph replay (sync)" sSync
          printLatency "CUDA Graph replay (pipelined)" sAsync
          printf
            "     CUDA Graph launch speedup        : %.2fx | %.0f samples/sec (loss=%.4f)\n\n"
            (bsMedianSec sNoGraphAsync / bsMedianSec sAsync)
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
          mLoss <- newMut :: IO (Scalar (Mut D) Float)
          mW1 <- newMut :: IO (Matrix (Mut D) 512 256 Float)
          mB1 <- newMut :: IO (Vector (Mut D) 512 Float)
          mW2 <- newMut :: IO (Matrix (Mut D) 64 512 Float)
          mB2 <- newMut :: IO (Vector (Mut D) 64 Float)

          runInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2)
          lossS <- fromDevice =<< unsafeFreeze mLoss
          assertFiniteTensor "CUDA-4b MLP loss" lossS

          sSync <- benchAction (runInto pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
          sAsync <-
            benchAsync
              (runIntoAsync pMlp dx dw1 db1 dw2 db2 dy (mLoss, mW1, mB1, mW2, mB2))
              (syncPlan pMlp)

          freeImm dx
          freeImm dw1
          freeImm db1
          freeImm dw2
          freeImm db2
          freeImm dy
          freeMut mLoss
          freeMut mW1
          freeMut mB1
          freeMut mW2
          freeMut mB2

          let st = planStats pMlp
          printf "[CUDA-4b] Single-Plan AD Step: 2-Layer MLP (512x256 -> 512 -> 64 Float, GPU-scale)\n"
          printf
            "     graph optimization               : %d -> %d nodes, %d -> %d scratch slots\n"
            (statsRawNodes st)
            (statsOptNodes st)
            (statsNaiveScratchSlots st)
            (statsScratchSlots st)
          printLatency "runInto (GPU sync)" sSync
          printLatency "runIntoAsync + syncPlan" sAsync
          printf
            "     throughput (pipelined)           : %.0f samples/sec (loss=%.4f)\n\n"
            (512.0 / bsMedianSec sAsync)
            (lossS ! Z)

      -- [CUDA-5] Phase 3 Multi-Precision Tensor Core GEMM (FP32 / TF32 / FP16 / BF16, 4096x4096)
      do
        printf "[CUDA-5] Phase 3 Multi-Precision & Tensor Core GEMM (4096x4096, 137.44 GFLOPs/op)\n"
        let flops4k = 2.0 * 4096 * 4096 * 4096
            printTFlops label s =
              printf
                "     %-32s : %8.4f ms (IQR %6.4f ms)  | %7.2f TFLOPS\n"
                label
                (bsMedianSec s * 1e3)
                (bsIqrSec s * 1e3)
                (flops4k / (bsMedianSec s * 1e12))

        -- FP32 (strict IEEE-754) & TF32 Tensor Core
        sFp32 <- do
          let a :: Matrix S 4096 4096 Float
              a = fastFill (\k -> fromIntegral ((k `mod` 17) - 8) * 0.02)
              b :: Matrix S 4096 4096 Float
              b = fastFill (\k -> fromIntegral (((k * 3) `mod` 13) - 6) * 0.02)
          pFp32 <- compileOnWith @CUDA (setTF32 False balancedConfig) $
            \(x :: Matrix E 4096 4096 Float) y -> x |*| transpose y
          pTf32 <- compileOnWith @CUDA tf32Config $
            \(x :: Matrix E 4096 4096 Float) y -> x |*| transpose y
          da <- toDevice a
          db <- toDevice b
          dout <- newMut :: IO (Matrix (Mut D) 4096 4096 Float)
          s32 <- benchAsync (runIntoAsync pFp32 da db dout) (syncPlan pFp32)
          sTf <- benchAsync (runIntoAsync pTf32 da db dout) (syncPlan pTf32)
          freeImm da
          freeImm db
          freeMut dout
          printTFlops "FP32 (Float, IEEE-754 sgemm)" s32
          printTFlops "TF32 (Float, Tensor Core)" sTf
          return s32

        -- FP16 (Float16, CUDA_R_16F + CUBLAS_COMPUTE_32F Tensor Core)
        sFp16 <- do
          let a16 :: Matrix S 4096 4096 Float16
              a16 = fastFill (\k -> floatToFloat16 (fromIntegral ((k `mod` 17) - 8) * 0.02))
              b16 :: Matrix S 4096 4096 Float16
              b16 = fastFill (\k -> floatToFloat16 (fromIntegral (((k * 3) `mod` 13) - 6) * 0.02))
          pFp16 <- compileOn @CUDA $
            \(x :: Matrix E 4096 4096 Float16) y -> x |*| transpose y
          da <- toDevice a16
          db <- toDevice b16
          dout <- newMut :: IO (Matrix (Mut D) 4096 4096 Float16)
          s16 <- benchAsync (runIntoAsync pFp16 da db dout) (syncPlan pFp16)
          freeImm da
          freeImm db
          freeMut dout
          printTFlops "FP16 (Float16, Tensor Core)" s16
          return s16

        -- BF16 (BFloat16, CUDA_R_16BF + CUBLAS_COMPUTE_32F Tensor Core)
        sBf16 <- do
          let aBf :: Matrix S 4096 4096 BFloat16
              aBf = fastFill (\k -> floatToBFloat16 (fromIntegral ((k `mod` 17) - 8) * 0.02))
              bBf :: Matrix S 4096 4096 BFloat16
              bBf = fastFill (\k -> floatToBFloat16 (fromIntegral (((k * 3) `mod` 13) - 6) * 0.02))
          pBf16 <- compileOn @CUDA $
            \(x :: Matrix E 4096 4096 BFloat16) y -> x |*| transpose y
          da <- toDevice aBf
          db <- toDevice bBf
          dout <- newMut :: IO (Matrix (Mut D) 4096 4096 BFloat16)
          sBf <- benchAsync (runIntoAsync pBf16 da db dout) (syncPlan pBf16)
          freeImm da
          freeImm db
          freeMut dout
          printTFlops "BF16 (BFloat16, Tensor Core)" sBf
          return sBf

        printf
          "     Tensor Core speedup vs FP32      : %.2fx (FP16) / %.2fx (BF16) + 2x VRAM bandwidth savings\n\n"
          (bsMedianSec sFp32 / bsMedianSec sFp16)
          (bsMedianSec sFp32 / bsMedianSec sBf16)

      -- [CUDA-6] Phase 4 Sparse OpGather/OpScatterAdd: LLM Vocab Cross-Entropy & Embedding
      do
        -- (6a) Vocab=32000 x Tokens=2048 Sparse Cross-Entropy vs Dense One-Hot (250 MiB logits)
        do
          let nVocab = 32000 :: Int
              nToks = 2048 :: Int
              hLogits :: Tensor S '[Fix 32000, Fix 2048] Float
              hLogits =
                fromStorableVector
                  (VS.generate (nVocab * nToks) (\k -> sin (fromIntegral (k `mod` 251)) * 0.4))
              hTgtsInt :: Tensor S '[Fix 2048] Int
              hTgtsInt =
                fromStorableVector
                  (VS.generate nToks (\t -> if t `mod` 64 == 63 then -1 else (t * 131 + 17) `mod` nVocab))
              -- Dense baseline uses valid targets (without -1 padding, which dense one-hot cannot ignore natively without extra mask tensor)
              hTgtsValidInt :: Tensor S '[Fix 2048] Int
              hTgtsValidInt =
                fromStorableVector
                  (VS.generate nToks (\t -> (t * 131 + 17) `mod` nVocab))
              validVec = toStorableVector hTgtsValidInt
              hOneHot :: Tensor S '[Fix 32000, Fix 2048] Float
              hOneHot =
                fromStorableVector
                  ( VS.generate (nVocab * nToks) $ \idx ->
                      let v = idx `mod` nVocab
                          t = idx `div` nVocab
                       in if v == (validVec VS.! t) then 1.0 else 0.0
                  )

          pDenseCE <- compileOn @CUDA $
            \(lg :: Tensor E '[Fix 32000, Fix 2048] Float) (oh :: Tensor E '[Fix 32000, Fix 2048] Float) ->
              valAndGrad (\z -> crossEntropyWithLogitsAxis @0 z oh) lg
          pSparseCE <- compileOn @CUDA $
            \(lg :: Tensor E '[Fix 32000, Fix 2048] Float) (tg :: Tensor E '[Fix 2048] Int) ->
              valAndGrad (\z -> sparseCrossEntropyWithLogitsAxis @0 z tg) lg

          dLogits <- toDevice hLogits
          dOneHot <- toDevice hOneHot
          dTgtsValid <- toDevice hTgtsValidInt
          dTgtsPadded <- toDevice hTgtsInt
          mLossD <- newMut :: IO (Scalar (Mut D) Float)
          mGradD <- newMut :: IO (Tensor (Mut D) '[Fix 32000, Fix 2048] Float)
          mLossS <- newMut :: IO (Scalar (Mut D) Float)
          mGradS <- newMut :: IO (Tensor (Mut D) '[Fix 32000, Fix 2048] Float)

          runInto pDenseCE dLogits dOneHot (mLossD, mGradD)
          runInto pSparseCE dLogits dTgtsValid (mLossS, mGradS)
          hLD <- fromDevice =<< unsafeFreeze mLossD
          hLS <- fromDevice =<< unsafeFreeze mLossS
          hGD <- fromDevice =<< unsafeFreeze mGradD
          hGS <- fromDevice =<< unsafeFreeze mGradS
          assertClose "CUDA-6a sparse vs dense CE loss" 1e-4 hLD hLS
          assertClose "CUDA-6a sparse vs dense CE grad" 1e-5 hGD hGS

          sDense <- benchAsync (runIntoAsync pDenseCE dLogits dOneHot (mLossD, mGradD)) (syncPlan pDenseCE)
          sSparse <- benchAsync (runIntoAsync pSparseCE dLogits dTgtsPadded (mLossS, mGradS)) (syncPlan pSparseCE)

          freeImm dLogits
          freeImm dOneHot
          freeImm dTgtsValid
          freeImm dTgtsPadded
          freeMut mLossD
          freeMut mGradD
          freeMut mLossS
          freeMut mGradS

          printf "[CUDA-6a] Phase 4 LLM Vocab Cross-Entropy Fwd+Bwd (Vocab=32000, Tokens=2048, 250 MiB Logits)\n"
          printLatency "dense One-Hot CE (250 MB target)" sDense
          printLatency "sparse Token  CE ( 16 KB target)" sSparse
          printf
            "     sparse speedup & VRAM savings    : %.2fx faster | 16000x smaller target VRAM (verified maxDiff < 1e-5)\n\n"
            (bsMedianSec sDense / bsMedianSec sSparse)

        -- (6b) Sparse Embedding Fwd (OpGather) + Bwd (OpScatterAdd GPU atomicAdd)
        do
          let hEmb :: Tensor S '[Fix 512, Fix 32000] Float
              hEmb =
                fromStorableVector
                  (VS.generate (512 * 32000) (\k -> sin (fromIntegral (k `mod` 197)) * 0.05))
              hToks :: Tensor S '[Fix 512, Fix 8] Int
              hToks =
                fromStorableVector
                  (VS.generate (512 * 8) (\k -> (k * 97 + 13) `mod` 32000))
              hCot :: Tensor S '[Fix 512, Fix 512, Fix 8] Float
              hCot =
                fromStorableVector
                  (VS.generate (512 * 512 * 8) (\k -> cos (fromIntegral (k `mod` 179)) * 0.02))

          pEmbFwd <- compileOn @CUDA $
            \(w :: Tensor E '[Fix 512, Fix 32000] Float) (toks :: Tensor E '[Fix 512, Fix 8] Int) ->
              embedding w toks
          pEmbBwd <- compileOn @CUDA $
            \(cot :: Tensor E '[Fix 512, Fix 512, Fix 8] Float) (toks :: Tensor E '[Fix 512, Fix 8] Int) ->
              scatterAddAxis @1 @(Fix 32000) cot toks

          dEmb <- toDevice hEmb
          dToks <- toDevice hToks
          dCot <- toDevice hCot
          mOut <- newMut :: IO (Tensor (Mut D) '[Fix 512, Fix 512, Fix 8] Float)
          mGEmb <- newMut :: IO (Tensor (Mut D) '[Fix 512, Fix 32000] Float)

          sFwd <- benchAsync (runIntoAsync pEmbFwd dEmb dToks mOut) (syncPlan pEmbFwd)
          sBwd <- benchAsync (runIntoAsync pEmbBwd dCot dToks mGEmb) (syncPlan pEmbBwd)

          freeImm dEmb
          freeImm dToks
          freeImm dCot
          freeMut mOut
          freeMut mGEmb

          printf "[CUDA-6b] Phase 4 Sparse Embedding Lookup & ScatterAdd Adjoint (d=512, Vocab=32000, 4096 tokens)\n"
          printLatency "embedding Fwd (OpGather)" sFwd
          printLatency "embedding Bwd (OpScatterAdd)" sBwd
          printf
            "     lookup / scatter throughput      : %.1f M tok/s (Fwd) | %.1f M tok/s (Bwd atomicAdd)\n\n"
            (4096.0 / (bsMedianSec sFwd * 1e6))
            (4096.0 / (bsMedianSec sBwd * 1e6))

      -- [CUDA-7] Phase 2-5 End-to-End Checkpointed Causal Transformer Training (O(1) Compile + FP32 vs BF16)
      do
        let tfBlock ::
              forall e.
              (TensorScalar e, Floating e, Ord e) =>
              Scalar E e ->
              ( Tensor E '[Fix 256, Fix 256] e,
                Tensor E '[Fix 256, Fix 256] e,
                Tensor E '[Fix 256, Fix 256] e,
                Tensor E '[Fix 256, Fix 256] e,
                Tensor E '[Fix 1024, Fix 256] e,
                Tensor E '[Fix 256, Fix 1024] e
              ) ->
              Tensor E '[Fix 256, Sym "seq", Sym "batch"] e ->
              Tensor E '[Fix 256, Sym "seq", Sym "batch"] e
            tfBlock seedE (wq, wk, wv, wo, w1, w2) x =
              let proj3 w h = expandAxis @2 @(Sym "batch") w |*| h
                  toHeads h =
                    permute @'[2, 0, 1, 3]
                      (unsafeReshape h :: Tensor E '[Fix 32, Fix 8, Sym "seq", Sym "batch"] e)
                  fromHeads h4 =
                    unsafeReshape
                      (permute @'[1, 2, 0, 3] h4 :: Tensor E '[Fix 32, Fix 8, Sym "seq", Sym "batch"] e) ::
                      Tensor E '[Fix 256, Sym "seq", Sym "batch"] e
               in letTensor (rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x) $ \xn ->
                    let att =
                          fromHeads
                            ( causalScaledDotProductAttention
                                (toHeads (proj3 wq xn))
                                (toHeads (proj3 wk xn))
                                (toHeads (proj3 wv xn))
                            )
                     in letTensor (x + dropout 0.1 seedE (proj3 wo att)) $ \h1 ->
                          let h1n = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 h1
                           in h1 + proj3 w2 (silu (proj3 w1 h1n))

        -- Compare O(1) CheckpointBlockCtx compile latency vs 3-layer unrolled monolithic AD compile latency
        (tCkptF32, ckptF32) <- timeOnce $ compileCheckpointBlockCtxOn @CUDA (tfBlock @Float)
        (tCkptBF16, ckptBF16) <- timeOnce $ compileCheckpointBlockCtxOn @CUDA (tfBlock @BFloat16)
        (tUnrolled3, _) <-
          timeOnce $
            compileOn @CUDA $
              \(s0 :: Scalar E Float, s1, s2) p0 p1 p2 (x0 :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] Float) ->
                let (l, (dP0, dP1, dP2, dX)) =
                      valAndGrad
                        ( \(q0, q1, q2, qx) ->
                            meanAll
                              ( tfBlock s2 q2 (tfBlock s1 q1 (tfBlock s0 q0 qx))
                                  ^ (2 :: Int)
                              )
                        )
                        (p0, p1, p2, x0)
                 in (l :& dP0 :& dP1 :& dP2 :& dX)

        printf "[CUDA-7] Phase 2-5 Checkpointed Causal Transformer Training (d=256, h=8, ff=1024, V=8192, seq=256, B=8)\n"
        printf
          "     compile scaling (O(1) vs O(L))   : CheckpointBlock %.2f ms (FP32) / %.2f ms (BF16, serves any L) vs 3-layer unrolled %.2f ms\n"
          (tCkptF32 * 1e3)
          (tCkptBF16 * 1e3)
          (tUnrolled3 * 1e3)

        let seqLen = 256 :: Int
            batchSz = 8 :: Int
            toksPerStep = fromIntegral (seqLen * batchSz) :: Double
            hToks =
              fromStorableVectorDyn
                [Sym "seq", Sym "batch"]
                [seqLen, batchSz]
                (VS.generate (seqLen * batchSz) (\k -> (k * 37 + 11) `mod` 8192))
            hTgts =
              fromStorableVectorDyn
                [Sym "seq", Sym "batch"]
                [seqLen, batchSz]
                (VS.generate (seqLen * batchSz) (\k -> if k `mod` 128 == 127 then -1 else (k * 37 + 12) `mod` 8192))

            benchTransformerStack ::
              forall e tokParam.
              ( TensorScalar e,
                Floating e,
                RealFloat e,
                CompiledInputs (Tensor E '[Sym "seq", Sym "batch"] Int -> Scalar E e) ~ '[tokParam],
                RunParam tokParam,
                RunParamVal D tokParam e ~ Tensor D '[Sym "seq", Sym "batch"] Int
              ) =>
              String ->
              (Float -> e) ->
              CheckpointBlockCtx
                CUDA
                (SymOutTree (Scalar E e))
                ( Sh '[Fix 256, Fix 256],
                  Sh '[Fix 256, Fix 256],
                  Sh '[Fix 256, Fix 256],
                  Sh '[Fix 256, Fix 256],
                  Sh '[Fix 1024, Fix 256],
                  Sh '[Fix 256, Fix 1024]
                )
                (Sh '[Fix 256, Sym "seq", Sym "batch"])
                e ->
              Int ->
              IO BenchStats
            benchTransformerStack precLabel fromF ckptBlk nLayers = do
              pEmbFwd <- compileOn @CUDA $
                \(embW :: Tensor E '[Fix 256, Fix 8192] e) (toks :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                  embedding embW toks
              pEmbBwd <- compileOn @CUDA $
                \(toks :: Tensor E '[Sym "seq", Sym "batch"] Int) (dX0 :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] e) ->
                  scatterAddAxis @1 @(Fix 8192) dX0 toks
              pHeadLoss <- compileOn @CUDA $
                \(headW :: Tensor E '[Fix 8192, Fix 256] e)
                 (xL :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] e)
                 (tgts :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                    valAndGrad
                      ( \(hw, xTop) ->
                          let logits = expandAxis @2 @(Sym "batch") hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xTop
                           in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logits tgts
                      )
                      (headW, xL)
              pAdamEnds <- compileOn @CUDA $
                \(invBc1 :: Scalar E e)
                 (invBc2 :: Scalar E e)
                 (pE :: (Tensor E '[Fix 256, Fix 8192] e, Tensor E '[Fix 8192, Fix 256] e))
                 gE
                 mE
                 vE ->
                    let (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pE gE mE vE
                     in (p' :& m' :& v')
              pAdamLayer <- compileOn @CUDA $
                \(invBc1 :: Scalar E e)
                 (invBc2 :: Scalar E e)
                 ( pL ::
                     ( Tensor E '[Fix 256, Fix 256] e,
                       Tensor E '[Fix 256, Fix 256] e,
                       Tensor E '[Fix 256, Fix 256] e,
                       Tensor E '[Fix 256, Fix 256] e,
                       Tensor E '[Fix 1024, Fix 256] e,
                       Tensor E '[Fix 256, Fix 1024] e
                     )
                   )
                 gL
                 mL
                 vL ->
                    let (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pL gL mL vL
                     in (p' :& m' :& v')

              let mkMat :: forall r c. (KnownNat r, KnownNat c) => Int -> Tensor S '[Fix r, Fix c] e
                  mkMat salt =
                    fromStorableVector
                      (VS.generate (natInt r * natInt c) (\k -> fromF (sin (fromIntegral ((k + salt) `mod` 257)) * 0.03)))
                  hEnds = (mkMat @256 @8192 1, mkMat @8192 @256 2)
                  mkLayer tag =
                    ( mkMat @256 @256 (tag * 10 + 1),
                      mkMat @256 @256 (tag * 10 + 2),
                      mkMat @256 @256 (tag * 10 + 3),
                      mkMat @256 @256 (tag * 10 + 4),
                      mkMat @1024 @256 (tag * 10 + 5),
                      mkMat @256 @1024 (tag * 10 + 6)
                    )

              dToks <- toDevice hToks
              dTgts <- toDevice hTgts
              dSeed <- toDevice (repeatTensor (fromF 42.0) :: Scalar S e)
              dBc1 <- toDevice (repeatTensor (fromF (1.0 / (1.0 - 0.9))) :: Scalar S e)
              dBc2 <- toDevice (repeatTensor (fromF (1.0 / (1.0 - 0.999))) :: Scalar S e)
              dEnds@(dEmbW, dHeadW) <- toDevice hEnds
              dEndsM <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] e, Tensor S '[Fix 8192, Fix 256] e))
              dEndsV <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] e, Tensor S '[Fix 8192, Fix 256] e))

              dLayers <-
                forM [0 .. nLayers - 1] $ \idx -> do
                  p <- toDevice (mkLayer idx)
                  m <-
                    toDevice
                      ( zeroTree ::
                          ( Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 1024, Fix 256] e,
                            Tensor S '[Fix 256, Fix 1024] e
                          )
                      )
                  v <-
                    toDevice
                      ( zeroTree ::
                          ( Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 256, Fix 256] e,
                            Tensor S '[Fix 1024, Fix 256] e,
                            Tensor S '[Fix 256, Fix 1024] e
                          )
                      )
                  mOut <-
                    newMutTree @D
                      @( ( Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 1024, Fix 256],
                           Sh '[Fix 256, Fix 1024]
                         )
                           :& ( Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 1024, Fix 256],
                                Sh '[Fix 256, Fix 1024]
                              )
                           :& ( Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 256, Fix 256],
                                Sh '[Fix 1024, Fix 256],
                                Sh '[Fix 256, Fix 1024]
                              )
                       )
                      @e
                  return (p, m, v, mOut)

              mX0 <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] e)
              mLoss <- newMut :: IO (Scalar (Mut D) e)
              mGHead <- newMut :: IO (Tensor (Mut D) '[Fix 8192, Fix 256] e)
              mGXL <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] e)
              mGEmb <- newMut :: IO (Tensor (Mut D) '[Fix 256, Fix 8192] e)
              mEndsOut <-
                newMutTree @D
                  @( (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                       :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                       :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                   )
                  @e

              vX0 <- unsafeFreeze mX0
              vGHead <- unsafeFreeze mGHead
              vGXL <- unsafeFreeze mGXL
              vGEmb <- unsafeFreeze mGEmb
              let layerCtxs = [(dSeed, p) | (p, _, _, _) <- dLayers]
              stats <- withCheckpointWorkspace $ \ws -> do
                let stepOnce = do
                      runInto pEmbFwd dEmbW dToks mX0
                      (_, dGLayers, dGX0) <-
                        runStackedVjpCheckpointedCtxWith ws ckptBlk layerCtxs vX0 $ \dXL -> do
                          runInto pHeadLoss dHeadW dXL dTgts (mLoss, (mGHead, mGXL))
                          return ((), vGXL)
                      runInto pEmbBwd dToks dGX0 mGEmb
                      runIntoAsync pAdamEnds dBc1 dBc2 dEnds (vGEmb, vGHead) dEndsM dEndsV mEndsOut
                      forM_ (zip dLayers dGLayers) $ \((p, m, v, mOut), gL) ->
                        runIntoAsync pAdamLayer dBc1 dBc2 p gL m v mOut
                      syncPlan pAdamEnds
                      syncPlan pAdamLayer

                stepOnce
                hLossCheck <- fromDevice =<< unsafeFreeze mLoss
                assertFiniteTensor ("CUDA-7 " ++ precLabel ++ " loss") hLossCheck
                benchAction stepOnce

              freeImm dToks
              freeImm dTgts
              freeImm dSeed
              freeImm dBc1
              freeImm dBc2
              freeTree dEnds
              freeTree dEndsM
              freeTree dEndsV
              freeMut mX0
              freeMut mLoss
              freeMut mGHead
              freeMut mGXL
              freeMut mGEmb
              freeMutTree mEndsOut
              forM_ dLayers $ \(p, m, v, mOut) -> do
                freeTree p
                freeTree m
                freeTree v
                freeMutTree mOut

              printf
                "     %-32s : %8.2f ms (IQR %6.2f ms)  | %7.0f tok/s\n"
                (printf "%2d-Layer Fwd+CkptBwd+Adam (%s)" nLayers precLabel :: String)
                (bsMedianSec stats * 1e3)
                (bsIqrSec stats * 1e3)
                (toksPerStep / bsMedianSec stats)
              return stats

        sL4F32 <- benchTransformerStack "FP32" id ckptF32 4
        sL4BF16 <- benchTransformerStack "BF16" floatToBFloat16 ckptBF16 4
        sL12F32 <- benchTransformerStack "FP32" id ckptF32 12
        sL12BF16 <- benchTransformerStack "BF16" floatToBFloat16 ckptBF16 12
        printf
          "     BF16 training speedup vs FP32    : %.2fx (4-Layer) / %.2fx (12-Layer)\n\n"
          (bsMedianSec sL4F32 / bsMedianSec sL4BF16)
          (bsMedianSec sL12F32 / bsMedianSec sL12BF16)

      -- [CUDA-8] Phase 1-3 Zero-Alloc Incremental KV-Cache Decoding vs Full-Sequence Recompute
      do
        printf "[CUDA-8] Phase 1-3 Autoregressive KV-Cache Decoding vs Full Recompute (d=512, h=8, V=16384, B=1)\n"
        let kvProjExpr ::
              forall sq.
              (KnownDim sq, CheckDimPositive "sq" sq) =>
              Tensor E '[Fix 512, Fix 16384] Float ->
              Tensor E '[Fix 512, Fix 512] Float ->
              Tensor E '[Fix 512, Fix 512] Float ->
              Tensor E '[Fix 512, Fix 512] Float ->
              Tensor E '[sq, Fix 1] Int ->
              ( Tensor E '[Fix 512, sq, Fix 1] Float,
                Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float,
                Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float,
                Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float
              )
            kvProjExpr embW wq wk wv toks =
              let x = embedding embW toks
                  xn = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x
                  proj w =
                    unsafeReshape (expandAxis @2 @(Fix 1) w |*| xn) ::
                      Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float
               in (x, proj wq, proj wk, proj wv)

            kvAttnHeadExpr ::
              forall sq sk.
              (KnownDim sq, KnownDim sk, IsPosDim sk ~ 'True) =>
              Tensor E '[Fix 512, Fix 512] Float ->
              Tensor E '[Fix 16384, Fix 512] Float ->
              Tensor E '[Fix 512, sq, Fix 1] Float ->
              Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float ->
              Tensor E '[Fix 64, Fix 8, sk, Fix 1] Float ->
              Tensor E '[Fix 64, Fix 8, sk, Fix 1] Float ->
              Tensor E '[sq, Fix 1] Int
            kvAttnHeadExpr wo hw xQ qC kPrefix vPrefix =
              let toAttn t = permute @'[2, 0, 1, 3] t
                  att4 = causalScaledDotProductAttention (toAttn qC) (toAttn kPrefix) (toAttn vPrefix)
                  attFlat =
                    unsafeReshape
                      (permute @'[1, 2, 0, 3] att4 :: Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float) ::
                      Tensor E '[Fix 512, sq, Fix 1] Float
                  hOut = xQ + (expandAxis @2 @(Fix 1) wo |*| attFlat)
                  logits = expandAxis @2 @(Fix 1) hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 hOut
               in argmaxAxis @0 logits

        pKvProj <- compileOn @CUDA (kvProjExpr @(Sym "seqQ"))
        pKvDecode <- compileOn @CUDA (kvAttnHeadExpr @(Sym "seqQ") @(Sym "seqK"))
        pFullDecode <- compileOn @CUDA $
          \embW wq wk wv wo hw (toks :: Tensor E '[Sym "seq", Fix 1] Int) ->
            let (x, qC, kC, vC) = kvProjExpr @(Sym "seq") embW wq wk wv toks
             in kvAttnHeadExpr @(Sym "seq") @(Sym "seq") wo hw x qC kC vC

        let mkW :: forall r c. (KnownNat r, KnownNat c) => Int -> Tensor S '[Fix r, Fix c] Float
            mkW salt =
              fromStorableVector
                (VS.generate (natInt r * natInt c) (\k -> sin (fromIntegral ((k + salt) `mod` 251)) * 0.03))
        dEmbW <- toDevice (mkW @512 @16384 1)
        dWq <- toDevice (mkW @512 @512 2)
        dWk <- toDevice (mkW @512 @512 3)
        dWv <- toDevice (mkW @512 @512 4)
        dWo <- toDevice (mkW @512 @512 5)
        dHeadW <- toDevice (mkW @16384 @512 6)

        kCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Fix 1024, Fix 1] Float)
        vCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Fix 1024, Fix 1] Float)
        mX1 <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
        mQ1 <- newMutDyn [Fix 64, Fix 8, Sym "seqQ", Fix 1] [64, 8, 1, 1] :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Sym "seqQ", Fix 1] Float)
        mNextTok <- newMutDyn [Sym "seqQ", Fix 1] [1, 1] :: IO (Tensor (Mut D) '[Sym "seqQ", Fix 1] Int)
        vX1 <- unsafeFreeze mX1
        vQ1 <- unsafeFreeze mQ1

        let allTokIds = [(i * 41 + 7) `mod` 16384 | i <- [0 .. 1023]]
        -- Prefill full 1024-token cache once so any prefix ctx <= 1024 has valid cached K/V
        do
          dAllPrompt <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [1024, 1] allTokIds)
          mXAll <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1024, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
          mQAll <- newMutDyn [Fix 64, Fix 8, Sym "seqQ", Fix 1] [64, 8, 1024, 1] :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Sym "seqQ", Fix 1] Float)
          kFullSlot <- sliceMut @2 0 1024 kCacheMut
          vFullSlot <- sliceMut @2 0 1024 vCacheMut
          runInto pKvProj dEmbW dWq dWk dWv dAllPrompt (mXAll, mQAll, kFullSlot, vFullSlot)
          freeImm dAllPrompt
          freeMut mXAll
          freeMut mQAll

        kCacheImm <- unsafeFreeze kCacheMut
        vCacheImm <- unsafeFreeze vCacheMut

        forM_ [64 :: Int, 256, 1024] $ \ctxLen -> do
          let lastPos = ctxLen - 1
              lastTok = allTokIds !! lastPos
          dOneTok <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [1, 1] [lastTok])
          dFullPrefix <- toDevice (fromListDyn [Sym "seq", Fix 1] [ctxLen, 1] (take ctxLen allTokIds))
          mFullOut <- newMutDyn [Sym "seq", Fix 1] [ctxLen, 1] :: IO (Tensor (Mut D) '[Sym "seq", Fix 1] Int)

          -- O(1) zero-copy mutable write slot at lastPos + immutable prefix view [0 .. ctxLen-1]
          kSlot <- sliceMut @2 lastPos 1 kCacheMut
          vSlot <- sliceMut @2 lastPos 1 vCacheMut
          kPrefix <- sliceContig @2 0 ctxLen kCacheImm
          vPrefix <- sliceContig @2 0 ctxLen vCacheImm

          let stepKvCache = do
                runInto pKvProj dEmbW dWq dWk dWv dOneTok (mX1, mQ1, kSlot, vSlot)
                runInto pKvDecode dWo dHeadW vX1 vQ1 kPrefix vPrefix mNextTok
              stepFullRecompute =
                runInto pFullDecode dEmbW dWq dWk dWv dWo dHeadW dFullPrefix mFullOut

          stepKvCache
          stepFullRecompute
          kvPredVec <- toStorableVector <$> (fromDevice =<< unsafeFreeze mNextTok)
          fullPredVec <- toStorableVector <$> (fromDevice =<< unsafeFreeze mFullOut)
          unless ((kvPredVec VS.! 0) == (fullPredVec VS.! lastPos)) $
            error (printf "CUDA-8 KV-cache token mismatch at ctx=%d" ctxLen)

          sKv <- benchAction stepKvCache
          sFull <- benchAction stepFullRecompute

          freeImm dOneTok
          freeImm dFullPrefix
          freeMut mFullOut

          printf
            "     ctx=%-4d full recompute          : %8.4f ms/tok (%7.0f tok/s)\n"
            ctxLen
            (bsMedianSec sFull * 1e3)
            (1.0 / bsMedianSec sFull)
          printf
            "     ctx=%-4d incremental KV-cache    : %8.4f ms/tok (%7.0f tok/s)  | %6.2fx speedup\n"
            ctxLen
            (bsMedianSec sKv * 1e3)
            (1.0 / bsMedianSec sKv)
            (bsMedianSec sFull / bsMedianSec sKv)
        putStrLn ""

        freeImm dEmbW
        freeImm dWq
        freeImm dWk
        freeImm dWv
        freeImm dWo
        freeImm dHeadW
        freeMut kCacheMut
        freeMut vCacheMut
        freeMut mX1
        freeMut mQ1
        freeMut mNextTok
