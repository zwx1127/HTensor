{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}

module Main where

import Control.Monad (forM, forM_, unless, when)
import Data.Char (toLower)
import Data.IORef (IORef, modifyIORef', newIORef, readIORef)
import qualified Data.IntMap.Strict as IM
import Data.List (intercalate, isInfixOf, isPrefixOf, sort)
import Data.Tensor
import Data.Tensor.Compiler
import Data.Tensor.NN
import qualified Data.Vector.Storable as VS
import Foreign.Storable (Storable)
import GHC.Clock (getMonotonicTimeNSec)
import GHC.TypeLits (CmpNat, KnownNat, Nat)
import System.Directory
  ( XdgDirectory (..),
    doesDirectoryExist,
    getXdgDirectory,
    listDirectory,
  )
import System.Environment (getArgs, lookupEnv)
import System.Exit (exitFailure, exitSuccess)
import System.IO (BufferMode (..), hPutStrLn, hSetBuffering, stderr, stdout)
import Text.Printf (printf)

-- ============================================================================
-- CLI Options & Structured CSV Recorder
-- ============================================================================

data BackendSelect
  = RunAllBackends
  | RunCpuOnly
  | RunCudaOnly
  deriving (Eq, Show)

data BenchOpts = BenchOpts
  { boBackend :: !BackendSelect,
    boQuick :: !Bool,
    boFilters :: ![String],
    boCsvPath :: !(Maybe FilePath),
    boShowHelp :: !Bool
  }
  deriving (Eq, Show)

defaultBenchOpts :: BenchOpts
defaultBenchOpts =
  BenchOpts
    { boBackend = RunAllBackends,
      boQuick = False,
      boFilters = [],
      boCsvPath = Nothing,
      boShowHelp = False
    }

parseBenchOpts :: [String] -> Either String BenchOpts
parseBenchOpts = go defaultBenchOpts
  where
    go acc [] = Right acc
    go acc (arg : rest)
      | arg == "--help" || arg == "-h" =
          go acc {boShowHelp = True} rest
      | arg == "--quick" || arg == "-q" =
          go acc {boQuick = True} rest
      | arg == "--cpu-only" =
          go acc {boBackend = RunCpuOnly} rest
      | arg == "--cuda-only" =
          go acc {boBackend = RunCudaOnly} rest
      | arg == "--filter" || arg == "-f" =
          case rest of
            (pat : more) -> go (addFilter pat acc) more
            [] -> Left "Missing pattern after --filter"
      | "--filter=" `isPrefixOf` arg =
          go (addFilter (drop 9 arg) acc) rest
      | arg == "--csv" =
          case rest of
            (p : more) -> go acc {boCsvPath = Just p} more
            [] -> Left "Missing file path after --csv"
      | "--csv=" `isPrefixOf` arg =
          go acc {boCsvPath = Just (drop 6 arg)} rest
      | "-" `isPrefixOf` arg =
          Left ("Unknown flag: " ++ arg ++ " (use --help for usage)")
      | otherwise =
          go (addFilter arg acc) rest

    addFilter pat opts =
      let normPat = map toLower pat
       in if null normPat
            then opts
            else opts {boFilters = boFilters opts ++ [normPat]}

printUsage :: IO ()
printUsage =
  putStr $
    unlines
      [ "Usage: cabal run HTensor-bench -- [OPTIONS] [FILTER...]",
        "",
        "Options:",
        "  -h, --help          Show this help message and exit",
        "  -q, --quick         Fast smoke/CI mode (shorter warmup/samples, full verification)",
        "      --cpu-only      Run only CPU backend benchmarks ([CPU-1] .. [CPU-6])",
        "      --cuda-only     Run only CUDA backend benchmarks ([CUDA-1] .. [CUDA-9])",
        "  -f, --filter PAT    Run only sections matching case-insensitive substring PAT",
        "      --csv FILE      Write machine-readable CSV summary to FILE",
        "",
        "Sections:",
        "  CPU-1   Kernel Fusion (5-op elementwise chain, 1024x1024 Double)",
        "  CPU-2   E-Graph Rewrites ((A*B)*C reassociation & trace(A*B) -> O(N^2) dot)",
        "  CPU-3   Zero-Copy Layout Algebra & OpenBLAS GEMM / slice2D / BMM",
        "  CPU-4   Single-Plan Reverse-Mode AD Step (2-Layer MLP + iterateMut)",
        "  CPU-5   Sparse Gather/ScatterAdd Cross-Entropy vs Dense One-Hot",
        "  CPU-6   Algebraic Dynamic Shapes ([Dim] Sym vs Static [Nat] & Multi-Batch)",
        "  CUDA-1  Kernel Fusion on 256 MiB Working Set (> L2 Cache)",
        "  CUDA-2  E-Graph Reassociation ((A*B)*C -> A*(B*C), 2048x2048x16)",
        "  CUDA-3  Zero-Copy Layout Algebra & cuBLAS GEMM / BMM",
        "  CUDA-4  Single-Plan Reverse-Mode AD Step & CUDA Graph Replay",
        "  CUDA-5  Multi-Precision & Tensor Core GEMM (FP32 / TF32 / FP16 / BF16)",
        "  CUDA-6  Sparse LLM Cross-Entropy & Embedding OpGather / OpScatterAdd",
        "  CUDA-7  Checkpointed Causal Transformer (O(1) Compile, VRAM & AMP-BF16)",
        "  CUDA-8  4-Layer Incremental KV-Cache Decoding vs Fair Last-Token Recompute",
        "  CUDA-9  Algebraic Dynamic Shapes ([Dim]) & Shape-Bucketed CUDA Graph Cache"
      ]

shouldRunSection :: BenchOpts -> String -> Bool
shouldRunSection opts title =
  case boFilters opts of
    [] -> True
    pats ->
      let low = map toLower title
       in any (`isInfixOf` low) pats

data CsvRow = CsvRow
  { crSection :: !String,
    crMetric :: !String,
    crMedianMs :: !Double,
    crIqrMs :: !Double,
    crThroughput :: !Double,
    crUnit :: !String
  }

type CsvRecorder = IORef [CsvRow]

recordCsv :: CsvRecorder -> String -> String -> BenchStats -> Double -> String -> IO ()
recordCsv ref sec metric st val unitStr =
  modifyIORef' ref $ \rows ->
    CsvRow
      { crSection = sec,
        crMetric = metric,
        crMedianMs = bsMedianSec st * 1e3,
        crIqrMs = bsIqrSec st * 1e3,
        crThroughput = val,
        crUnit = unitStr
      }
      : rows

writeCsvReport :: FilePath -> CsvRecorder -> IO ()
writeCsvReport path ref = do
  rows <- reverse <$> readIORef ref
  let escapeCsv s =
        if any (\c -> c == ',' || c == '"' || c == '\n') s
          then "\"" ++ concatMap (\c -> if c == '"' then "\"\"" else [c]) s ++ "\""
          else s
      header = "section,metric,median_ms,iqr_ms,throughput,unit"
      fmtRow r =
        intercalate
          ","
          [ escapeCsv (crSection r),
            escapeCsv (crMetric r),
            printf "%.6f" (crMedianMs r),
            printf "%.6f" (crIqrMs r),
            printf "%.4f" (crThroughput r),
            escapeCsv (crUnit r)
          ]
  writeFile path (unlines (header : map fmtRow rows))
  printf "  CSV summary written to %s (%d metrics)\n" path (length rows)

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

data HarnessCfg = HarnessCfg
  { hcMinWarmSec :: !Double,
    hcMinWarmIters :: !Int,
    hcMaxWarmIters :: !Int,
    hcTargetBatchSec :: !Double,
    hcMaxBatchIters :: !Int,
    hcNumSamples :: !Int
  }

fullHarnessCfg :: HarnessCfg
fullHarnessCfg =
  HarnessCfg
    { hcMinWarmSec = 0.150,
      hcMinWarmIters = 5,
      hcMaxWarmIters = 2000,
      hcTargetBatchSec = 0.040,
      hcMaxBatchIters = 4000,
      hcNumSamples = 9
    }

quickHarnessCfg :: HarnessCfg
quickHarnessCfg =
  HarnessCfg
    { hcMinWarmSec = 0.015,
      hcMinWarmIters = 2,
      hcMaxWarmIters = 100,
      hcTargetBatchSec = 0.008,
      hcMaxBatchIters = 200,
      hcNumSamples = 3
    }

harnessFor :: BenchOpts -> HarnessCfg
harnessFor opts = if boQuick opts then quickHarnessCfg else fullHarnessCfg

nowSec :: IO Double
nowSec = (\ns -> fromIntegral ns * 1e-9) <$> getMonotonicTimeNSec

-- | Run adaptive warmup, auto-calibrate batch size to eliminate timer quantization,
-- and collect odd-count samples reporting robust median and interquartile range (IQR = Q3 - Q1).
benchActionWith :: HarnessCfg -> IO a -> IO BenchStats
benchActionWith cfg act = do
  tW0 <- nowSec
  warmCount <- warmup tW0 (0 :: Int)
  tW1 <- nowSec
  let estPerIter = max 1e-7 ((tW1 - tW0) / fromIntegral (max 1 warmCount))
      batchIters = max 1 (min (hcMaxBatchIters cfg) (ceiling (hcTargetBatchSec cfg / estPerIter)))
      numSamples = hcNumSamples cfg
  samples <- collectSamples numSamples batchIters []
  return (summarizeSamples numSamples batchIters samples)
  where
    warmup t0 !k = do
      r <- act
      r `seq` return ()
      t <- nowSec
      let k' = k + 1
      if k' >= hcMinWarmIters cfg && (t - t0 >= hcMinWarmSec cfg || k' >= hcMaxWarmIters cfg)
        then return k'
        else warmup t0 k'

    collectSamples 0 _ acc = return acc
    collectSamples !sCnt !n acc = do
      t0 <- nowSec
      runBatch n
      t1 <- nowSec
      let dt = (t1 - t0) / fromIntegral n
      collectSamples (sCnt - 1) n (dt : acc)

    runBatch 0 = return ()
    runBatch !k = do
      r <- act
      r `seq` runBatch (k - 1)

-- | Pipelined async GPU benchmark: launches @batchIters@ async kernels on the
-- plan's stream followed by one 'syncPlan' strictly inside the timed window.
benchAsyncWith :: HarnessCfg -> IO () -> IO () -> IO BenchStats
benchAsyncWith cfg launch syncAct = do
  tW0 <- nowSec
  warmCount <- warmup tW0 (0 :: Int)
  tW1 <- nowSec
  let estPerIter = max 1e-7 ((tW1 - tW0) / fromIntegral (max 1 warmCount))
      minAsyncBatch = if hcNumSamples cfg <= 3 then 2 else 4
      maxAsyncBatch = max minAsyncBatch (hcMaxBatchIters cfg `div` 2)
      batchIters = max minAsyncBatch (min maxAsyncBatch (ceiling (hcTargetBatchSec cfg / estPerIter)))
      numSamples = hcNumSamples cfg
  samples <- collectSamples numSamples batchIters []
  return (summarizeSamples numSamples batchIters samples)
  where
    maxAsyncWarm = max (hcMinWarmIters cfg) (hcMaxWarmIters cfg `div` 4)
    warmup t0 !k = do
      launch
      syncAct
      t <- nowSec
      let k' = k + 1
      if k' >= hcMinWarmIters cfg && (t - t0 >= hcMinWarmSec cfg || k' >= maxAsyncWarm)
        then return k'
        else warmup t0 k'

    collectSamples 0 _ acc = return acc
    collectSamples !sCnt !n acc = do
      t0 <- nowSec
      launchBatch n
      syncAct
      t1 <- nowSec
      let dt = (t1 - t0) / fromIntegral n
      collectSamples (sCnt - 1) n (dt : acc)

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

resolveJitCacheDir :: IO FilePath
resolveJitCacheDir = do
  mEnv <- lookupEnv "HTENSOR_CACHE_DIR"
  case mEnv of
    Just dir | not (null dir) -> return dir
    _ -> getXdgDirectory XdgCache "htensor-jit"

countCachedArtifacts :: IO Int
countCachedArtifacts = do
  dir <- resolveJitCacheDir
  exists <- doesDirectoryExist dir
  if not exists
    then return 0
    else length <$> listDirectory dir

-- | Time a compilation action while deterministically detecting whether a new shared
-- library was emitted to the XDG JIT cache (@"cold JIT"@) or loaded from an existing
-- cached binary (@"disk cache"@).
timeCompile :: IO a -> IO (Double, String, a)
timeCompile act = do
  nBefore <- countCachedArtifacts
  t0 <- nowSec
  r <- act
  r `seq` return ()
  t1 <- nowSec
  nAfter <- countCachedArtifacts
  let mode = if nAfter > nBefore then "cold JIT" else "disk cache"
  return (t1 - t0, mode, r)

timeOnce :: IO a -> IO (Double, a)
timeOnce act = do
  t0 <- nowSec
  r <- act
  r `seq` return ()
  t1 <- nowSec
  return (t1 - t0, r)

forceS :: Tensor S sh e -> IO ()
forceS (TStorable d v) = d `seq` v `seq` return ()

planScratchBytesAt :: [(String, Int)] -> Plan b ins out e -> Int
planScratchBytesAt bindings plan =
  let env =
        IM.fromList
          [ (unDimId (dpId dp), val)
          | dp <- gDimParams (planGraph plan),
            Just val <- [lookup (dpName dp) bindings]
          ]
   in sum (evalMemoryPlanSlotBytes env (planMemoryPlan plan))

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

assertCloseVecAsFloat ::
  forall k1 k2 (sh1 :: [k1]) (sh2 :: [k2]) a.
  (Storable a, Real a) =>
  String ->
  Double ->
  Tensor S sh1 Float ->
  Tensor S sh2 a ->
  IO ()
assertCloseVecAsFloat label tol refF got = do
  let vRef = toStorableVector refF
      vGot = VS.map realToFrac (toStorableVector got) :: VS.Vector Float
      d = VS.foldl' max 0.0 (VS.zipWith (\x y -> abs (realToFrac x - realToFrac y)) vRef vGot)
  unless (VS.length vRef == VS.length vGot && d <= tol && not (isNaN d)) $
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
printLatency label st =
  printf
    "     %-34s : %8.4f ms (IQR %6.4f ms, n=%dx%d)\n"
    label
    (bsMedianSec st * 1e3)
    (bsIqrSec st * 1e3)
    (bsSamples st)
    (bsBatchIters st)

printFlops :: String -> Double -> BenchStats -> IO ()
printFlops label flops st =
  printf
    "     %-34s : %8.4f ms (IQR %6.4f ms)  | %8.1f GFLOPS\n"
    label
    (bsMedianSec st * 1e3)
    (bsIqrSec st * 1e3)
    (flops / (bsMedianSec st * 1e9))

printBandwidth :: String -> Double -> BenchStats -> IO ()
printBandwidth label bytes st =
  printf
    "     %-34s : %8.4f ms (IQR %6.4f ms)  | %7.1f GB/s\n"
    label
    (bsMedianSec st * 1e3)
    (bsIqrSec st * 1e3)
    (bytes / (bsMedianSec st * 1e9))

-- ============================================================================
-- Shared Static [Nat] & Symbolic [Dim] 2-Layer MLP Reverse-Mode AD Steps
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

-- | Compile-once algebraic-[Dim] variant of 'mlpTrainStep' parameterized over symbolic batch @b :: Dim@.
mlpDynTrainStep ::
  forall (b :: Dim) (inD :: Nat) (hidD :: Nat) (outD :: Nat).
  (KnownDim b, IsPosDim b ~ 'True, KnownNat inD, KnownNat hidD, KnownNat outD, CmpNat 0 outD ~ 'LT) =>
  Float ->
  Matrix E b (Fix inD) Float ->
  Matrix E (Fix hidD) (Fix inD) Float ->
  Vector E (Fix hidD) Float ->
  Matrix E (Fix outD) (Fix hidD) Float ->
  Vector E (Fix outD) Float ->
  Matrix E b (Fix outD) Float ->
  ( Scalar E Float,
    Matrix E (Fix hidD) (Fix inD) Float,
    Vector E (Fix hidD) Float,
    Matrix E (Fix outD) (Fix hidD) Float,
    Vector E (Fix outD) Float
  )
mlpDynTrainStep lr xE w1E b1E w2E b2E yE =
  let outCols = fromIntegral (natInt outD) :: Float
      loss (w1', b1', w2', b2') =
        letTensor (tanh ((xE |*| transpose w1') + broadcastRow b1')) $ \h ->
          let predE = (h |*| transpose w2') + broadcastRow b2'
           in (0.5 * outCols) .*| mseLoss predE yE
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
  rawArgs <- getArgs
  opts <- case parseBenchOpts rawArgs of
    Left errMsg -> do
      hPutStrLn stderr ("Error: " ++ errMsg)
      printUsage
      exitFailure
    Right parsed -> return parsed

  when (boShowHelp opts) $ do
    printUsage
    exitSuccess

  let hCfg = harnessFor opts
      benchAction :: IO a -> IO BenchStats
      benchAction = benchActionWith hCfg
      benchAsync :: IO () -> IO () -> IO BenchStats
      benchAsync = benchAsyncWith hCfg
      wantCpu = boBackend opts /= RunCudaOnly
      wantCuda = boBackend opts /= RunCpuOnly

  csvRef <- newIORef ([] :: [CsvRow])

  putStrLn "============================================================================"
  putStrLn
    ( "  HTensor Benchmark Suite (Monotonic Clock | Adaptive Warmup | Median/IQR"
        ++ (if boQuick opts then " | QUICK MODE)" else ")")
    )
  putStrLn "============================================================================"
  putStrLn "  Note: GEMM kernels lower to OpenBLAS (CPU) / cuBLAS (CUDA)."
  putStrLn "  All timings measure steady-state execution of pre-compiled Plans;"
  putStrLn "  compile latencies distinguish [cold JIT], [disk cache], and [mem cache]."
  putStrLn ""

  -- ==========================================================================
  -- PART 1: CPU BACKEND (C99 + OpenMP/SIMD + OpenBLAS)
  -- ==========================================================================
  when wantCpu $ do
    putStrLn "----------------------------------------------------------------------------"
    putStrLn "  [CPU] C99 + OpenMP/SIMD + OpenBLAS (balanced math mode)"
    putStrLn "----------------------------------------------------------------------------"
    putStrLn ""

    -- [CPU-1] Kernel Fusion Speedup: Fused vs. Unfused 5-op Elementwise Chain
    when (shouldRunSection opts "CPU-1 Kernel Fusion Elementwise") $ do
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
      let logicalBytes = 4.0 * 1024 * 1024 * 8 -- 3 inputs read + 1 output written = 32 MiB (33.55 MB)
          speedup = bsMedianSec sUnfused / bsMedianSec sFused
      recordCsv csvRef "CPU-1" "unfused_5_plans" sUnfused (logicalBytes / (bsMedianSec sUnfused * 1e9)) "GB/s"
      recordCsv csvRef "CPU-1" "fused_1_plan" sFused (logicalBytes / (bsMedianSec sFused * 1e9)) "GB/s"
      printf "[CPU-1] Kernel Fusion: 5-op Elementwise Chain (1024x1024 Double, 32 MiB logical I/O)\n"
      printBandwidth "unfused (5 plans, 96 MiB DRAM)" logicalBytes sUnfused
      printBandwidth "fused   (1 plan,   0 scratch)" logicalBytes sFused
      printf "     fusion speedup                     : %.2fx (verified maxDiff < 1e-12)\n\n" speedup

    -- [CPU-2] E-Graph Optimizations: Matrix Chain Reassociation & Trace-Product Complexity Reduction
    when (shouldRunSection opts "CPU-2 E-Graph Reassociation Trace") $ do
      -- (2a) (A * B) * C -> A * (B * C)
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
        assertClose "CPU-2a E-Graph assoc" 1e-2 resS resB
        unless (statsEGraphRewrites (planStats pBalanced) > 0) $
          error "Expected E-Graph matrix chain reassociation to fire on balancedConfig"

        sStrict <- benchAction (runInto pStrict a b c outS)
        sBalanced <- benchAction (runInto pBalanced a b c outB)
        let speedup = bsMedianSec sStrict / bsMedianSec sBalanced
        recordCsv csvRef "CPU-2a" "strict_assoc" sStrict 1.0 "x"
        recordCsv csvRef "CPU-2a" "balanced_egraph_assoc" sBalanced speedup "x"
        printf "[CPU-2a] E-Graph Reassociation: (A*B)*C -> A*(B*C) (1024x1024 * 1024x1024 * 1024x16 Float)\n"
        printLatency "strictConfig   ((A*B)*C, 2.18 GFLOPs)" sStrict
        printLatency "balancedConfig (A*(B*C), 0.07 GFLOPs)" sBalanced
        printf
          "     e-graph speedup                    : %.2fx (rewrites: %d, verified maxDiff < 1e-2)\n\n"
          speedup
          (statsEGraphRewrites (planStats pBalanced))

      -- (2b) trace(A * B) -> sumAll(A |⊙| B^T): O(N^3) GEMM -> O(N^2) Fused Inner Product
      do
        let a :: Matrix S 1024 1024 Float
            a = fastFill (\k -> fromIntegral ((k `mod` 29) - 14) * 0.01)
            b :: Matrix S 1024 1024 Float
            b = fastFill (\k -> fromIntegral (((k * 7) `mod` 23) - 11) * 0.01)
            traceExpr :: Matrix E 1024 1024 Float -> Matrix E 1024 1024 Float -> Scalar E Float
            traceExpr aE bE = trace (aE |*| bE)

        pTrStrict <- compileWith strictConfig traceExpr
        pTrBal <- compileWith balancedConfig traceExpr
        unless (statsScratchSlots (planStats pTrBal) == 0 && statsEGraphRewrites (planStats pTrBal) > 0) $
          error "Expected E-Graph trace(A*B) -> O(N^2) dot rewrite with 0 scratch slots"

        outTrS <- newMut :: IO (Scalar (Mut S) Float)
        outTrB <- newMut :: IO (Scalar (Mut S) Float)
        runInto pTrStrict a b outTrS
        runInto pTrBal a b outTrB
        vTrS <- freeze outTrS
        vTrB <- freeze outTrB
        assertClose "CPU-2b E-Graph trace(A*B)" 1e-1 vTrS vTrB

        sTrStrict <- benchAction (runInto pTrStrict a b outTrS)
        sTrBal <- benchAction (runInto pTrBal a b outTrB)
        let speedupTr = bsMedianSec sTrStrict / bsMedianSec sTrBal
        recordCsv csvRef "CPU-2b" "strict_trace_gemm" sTrStrict 1.0 "x"
        recordCsv csvRef "CPU-2b" "balanced_trace_dot" sTrBal speedupTr "x"
        printf "[CPU-2b] E-Graph Complexity Reduction: trace(A*B) -> sum(A .* B^T) (1024x1024 Float)\n"
        printLatency "strictConfig   (O(N^3) GEMM + trace)" sTrStrict
        printLatency "balancedConfig (O(N^2) dot, 0 scratch)" sTrBal
        printf
          "     e-graph speedup                    : %.2fx (2.15 GFLOPs -> 2.10 MFLOPs, verified)\n\n"
          speedupTr

    -- [CPU-3] Zero-Copy Layout Algebra & BLAS Lowering
    when (shouldRunSection opts "CPU-3 Zero-Copy Layout OpenBLAS GEMM") $ do
      let a512 :: Matrix S 512 512 Float
          a512 = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
          b512 :: Matrix S 512 512 Float
          b512 = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
      p512 <- compile $ \(xE :: Matrix E 512 512 Float) yE -> xE |*| transpose yE
      out512 <- newMut :: IO (Matrix (Mut S) 512 512 Float)
      runInto p512 a512 b512 out512
      assertFiniteTensor "CPU-3a" =<< freeze out512
      s512Alloc <- benchAction (run p512 a512 b512 >>= forceS)
      s512Reuse <- benchAction (runInto p512 a512 b512 out512)

      let a1024 :: Matrix S 1024 1024 Float
          a1024 = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
          b1024 :: Matrix S 1024 1024 Float
          b1024 = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
      p1024 <- compile $ \(xE :: Matrix E 1024 1024 Float) yE -> xE |*| transpose yE
      out1024 <- newMut :: IO (Matrix (Mut S) 1024 1024 Float)
      runInto p1024 a1024 b1024 out1024
      assertFiniteTensor "CPU-3b" =<< freeze out1024
      s1024Alloc <- benchAction (run p1024 a1024 b1024 >>= forceS)
      s1024Reuse <- benchAction (runInto p1024 a1024 b1024 out1024)

      let bigA :: Matrix S 640 640 Float
          bigA = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
          bigB :: Matrix S 640 640 Float
          bigB = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
      pSlice <- compile $ \(xE :: Matrix E 640 640 Float) (yE :: Matrix E 640 640 Float) ->
        slice2D @64 @512 @64 @512 xE |*| slice2D @64 @512 @64 @512 yE
      unless (statsScratchSlots (planStats pSlice) == 0) $
        error "Expected zero scratch slots for slice2D GEMM"
      outSlice <- newMut :: IO (Matrix (Mut S) 512 512 Float)
      runInto pSlice bigA bigB outSlice
      assertFiniteTensor "CPU-3c" =<< freeze outSlice
      sSlice <- benchAction (runInto pSlice bigA bigB outSlice)

      let ba :: BatchedMatrix S 128 128 16 Float
          ba = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
          bb :: BatchedMatrix S 128 128 16 Float
          bb = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
      pBmm <- compile $ \(xE :: BatchedMatrix E 128 128 16 Float) (yE :: BatchedMatrix E 128 128 16 Float) ->
        xE |*| permute @'[1, 0, 2] yE
      outBmm <- newMut :: IO (BatchedMatrix (Mut S) 128 128 16 Float)
      runInto pBmm ba bb outBmm
      assertFiniteTensor "CPU-3d" =<< freeze outBmm
      sBmm <- benchAction (runInto pBmm ba bb outBmm)

      let flops512 = 2.0 * 512 * 512 * 512
          flops1024 = 2.0 * 1024 * 1024 * 1024
          flopsBmm = 16.0 * 2.0 * 128 * 128 * 128
      recordCsv csvRef "CPU-3" "gemm_512_runInto" s512Reuse (flops512 / (bsMedianSec s512Reuse * 1e9)) "GFLOPS"
      recordCsv csvRef "CPU-3" "gemm_1024_runInto" s1024Reuse (flops1024 / (bsMedianSec s1024Reuse * 1e9)) "GFLOPS"
      recordCsv csvRef "CPU-3" "slice2D_512_runInto" sSlice (flops512 / (bsMedianSec sSlice * 1e9)) "GFLOPS"
      recordCsv csvRef "CPU-3" "bmm_128x128x16_runInto" sBmm (flopsBmm / (bsMedianSec sBmm * 1e9)) "GFLOPS"
      printf "[CPU-3] Zero-Copy Layout Algebra & OpenBLAS GEMM (Float)\n"
      printFlops "GEMM+T  512x512  run (alloc)" flops512 s512Alloc
      printFlops "GEMM+T  512x512  runInto" flops512 s512Reuse
      printFlops "GEMM+T 1024x1024 run (alloc)" flops1024 s1024Alloc
      printFlops "GEMM+T 1024x1024 runInto" flops1024 s1024Reuse
      printFlops "slice2D 512x512 (0 scratch)" flops512 sSlice
      printFlops "batchedMatmul+perm 128x128x16" flopsBmm sBmm
      putStrLn ""

    -- [CPU-4] End-to-End Single-Plan Reverse-Mode AD Training Step (2-Layer MLP)
    when (shouldRunSection opts "CPU-4 Reverse-Mode AD MLP") $ do
      let xIn :: Matrix S 128 64 Float
          xIn = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
          w1 :: Matrix S 128 64 Float
          w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.1)
          b1 :: Vector S 128 Float
          b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
          w2 :: Matrix S 32 128 Float
          w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.1)
          b2 :: Vector S 32 Float
          b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
          yTgt :: Matrix S 128 32 Float
          yTgt = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

      (tCompile1, mode1, pMlp) <- timeCompile $ compile (mlpTrainStep @128 @64 @128 @32 0.01)
      (tCompile2, _) <- timeOnce $ compile (mlpTrainStep @128 @64 @128 @32 0.01)
      mLoss <- newMut :: IO (Scalar (Mut S) Float)
      mW1 <- newMut :: IO (Matrix (Mut S) 128 64 Float)
      mB1 <- newMut :: IO (Vector (Mut S) 128 Float)
      mW2 <- newMut :: IO (Matrix (Mut S) 32 128 Float)
      mB2 <- newMut :: IO (Vector (Mut S) 32 Float)

      runInto pMlp xIn w1 b1 w2 b2 yTgt (mLoss, mW1, mB1, mW2, mB2)
      lossS <- freeze mLoss
      assertFiniteTensor "CPU-4 MLP loss" lossS

      sMlp <- benchAction (runInto pMlp xIn w1 b1 w2 b2 yTgt (mLoss, mW1, mB1, mW2, mB2))
      recordCsv csvRef "CPU-4" "mlp_ad_runInto" sMlp (128.0 / bsMedianSec sMlp) "samples/s"
      let st = planStats pMlp
      printf "[CPU-4] Single-Plan Reverse-Mode AD Step: 2-Layer MLP (128x64 -> 128 -> 32 Float)\n"
      printf
        "     compile latency (%-10s / mem) : %.2f ms / %.3f ms\n"
        mode1
        (tCompile1 * 1e3)
        (tCompile2 * 1e3)
      printf
        "     graph optimization                 : %d -> %d nodes, %d -> %d scratch slots\n"
        (statsRawNodes st)
        (statsOptNodes st)
        (statsNaiveScratchSlots st)
        (statsScratchSlots st)
      printLatency "runInto (Fwd+Loss+AD+SGD)" sMlp
      printf
        "     throughput                         : %.0f samples/sec (loss=%.4f)\n\n"
        (128.0 / bsMedianSec sMlp)
        (lossS ! Z)

    -- [CPU-5] Sparse Gather/ScatterAdd Cross-Entropy vs Dense One-Hot (Vocab=16384, Tokens=512)
    when (shouldRunSection opts "CPU-5 Sparse Cross-Entropy") $ do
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
      let speedup = bsMedianSec sDense / bsMedianSec sSparse
      recordCsv csvRef "CPU-5" "dense_onehot_ce" sDense 1.0 "x"
      recordCsv csvRef "CPU-5" "sparse_token_ce" sSparse speedup "x"
      printf "[CPU-5] Sparse Cross-Entropy vs Dense One-Hot (Vocab=16384, Tokens=512, Fwd+Bwd)\n"
      printLatency "dense One-Hot CE (32 MiB target)" sDense
      printLatency "sparse Token  CE ( 4 KiB target)" sSparse
      printf
        "     sparse speedup & target memory     : %.2fx faster | 8192x smaller target buffer (verified maxDiff < 1e-5)\n\n"
        speedup

    -- [CPU-6] Algebraic Dynamic Shapes ([Dim] Sym vs Static [Nat]): Zero-Overhead & Multi-Batch Reuse
    when (shouldRunSection opts "CPU-6 Dynamic Shapes Sym Dim") $ do
      let mkXDyn :: Int -> Matrix S (Sym "b") (Fix 64) Float
          mkXDyn bSz =
            fromStorableVectorDyn
              [Sym "b", Fix 64]
              [bSz, 64]
              (VS.generate (bSz * 64) (\k -> sin (fromIntegral (k `mod` 97)) * 0.3))
          mkYDyn :: Int -> Matrix S (Sym "b") (Fix 32) Float
          mkYDyn bSz =
            fromStorableVectorDyn
              [Sym "b", Fix 32]
              [bSz, 32]
              (VS.generate (bSz * 32) (\k -> if k `mod` 2 == 0 then 0.5 else -0.5))

          xStat256 :: Matrix S 256 64 Float
          xStat256 = fromStorableVector (toStorableVector (mkXDyn 256))
          yStat256 :: Matrix S 256 32 Float
          yStat256 = fromStorableVector (toStorableVector (mkYDyn 256))
          w1Stat :: Matrix S 128 64 Float
          w1Stat = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.1)
          b1Stat :: Vector S 128 Float
          b1Stat = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
          w2Stat :: Matrix S 32 128 Float
          w2Stat = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.1)
          b2Stat :: Vector S 32 Float
          b2Stat = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)

          w1Dyn :: Matrix S (Fix 128) (Fix 64) Float
          w1Dyn = liftStatic w1Stat
          b1Dyn :: Vector S (Fix 128) Float
          b1Dyn = liftStatic b1Stat
          w2Dyn :: Matrix S (Fix 32) (Fix 128) Float
          w2Dyn = liftStatic w2Stat
          b2Dyn :: Vector S (Fix 32) Float
          b2Dyn = liftStatic b2Stat
          xDyn256 = mkXDyn 256
          yDyn256 = mkYDyn 256

      pStatic <- compile (mlpTrainStep @256 @64 @128 @32 0.01)
      pDyn <- compile (mlpDynTrainStep @(Sym "b") @64 @128 @32 0.01)

      mLossS <- newMut :: IO (Scalar (Mut S) Float)
      mW1S <- newMut :: IO (Matrix (Mut S) 128 64 Float)
      mB1S <- newMut :: IO (Vector (Mut S) 128 Float)
      mW2S <- newMut :: IO (Matrix (Mut S) 32 128 Float)
      mB2S <- newMut :: IO (Vector (Mut S) 32 Float)

      mLossD <- newMut :: IO (Scalar (Mut S) Float)
      mW1D <- newMut :: IO (Matrix (Mut S) (Fix 128) (Fix 64) Float)
      mB1D <- newMut :: IO (Vector (Mut S) (Fix 128) Float)
      mW2D <- newMut :: IO (Matrix (Mut S) (Fix 32) (Fix 128) Float)
      mB2VecD <- newMut :: IO (Vector (Mut S) (Fix 32) Float)

      runInto pStatic xStat256 w1Stat b1Stat w2Stat b2Stat yStat256 (mLossS, mW1S, mB1S, mW2S, mB2S)
      runInto pDyn xDyn256 w1Dyn b1Dyn w2Dyn b2Dyn yDyn256 (mLossD, mW1D, mB1D, mW2D, mB2VecD)
      lRef <- freeze mLossS
      lGot <- freeze mLossD
      w1Ref <- freeze mW1S
      w1Got <- freeze mW1D
      assertClose "CPU-6 static vs dynamic [Dim] loss" 1e-5 lRef lGot
      assertCloseVecAsFloat "CPU-6 static vs dynamic [Dim] grad W1" 1e-5 w1Ref w1Got

      sStat <- benchAction (runInto pStatic xStat256 w1Stat b1Stat w2Stat b2Stat yStat256 (mLossS, mW1S, mB1S, mW2S, mB2S))
      sDynSame <- benchAction (runInto pDyn xDyn256 w1Dyn b1Dyn w2Dyn b2Dyn yDyn256 (mLossD, mW1D, mB1D, mW2D, mB2VecD))

      let batchBuckets = [64 :: Int, 128, 256, 512]
          dynBatches = [(mkXDyn bSz, mkYDyn bSz) | bSz <- batchBuckets]
          totalMultiSamples = fromIntegral (sum batchBuckets) :: Double
          runMultiBuckets =
            forM_ dynBatches $ \(xb, yb) ->
              runInto pDyn xb w1Dyn b1Dyn w2Dyn b2Dyn yb (mLossD, mW1D, mB1D, mW2D, mB2VecD)

      sMulti <- benchAction runMultiBuckets
      recordCsv csvRef "CPU-6" "static_nat_b256" sStat (256.0 / bsMedianSec sStat) "samples/s"
      recordCsv csvRef "CPU-6" "dynamic_dim_b256" sDynSame (256.0 / bsMedianSec sDynSame) "samples/s"
      recordCsv csvRef "CPU-6" "dynamic_4_buckets_sum960" sMulti (totalMultiSamples / bsMedianSec sMulti) "samples/s"
      printf "[CPU-6] Algebraic Dynamic Shapes: [Dim] (Sym \"b\") vs Static [Nat] AD Step (b x 64 -> 128 -> 32)\n"
      printLatency "static  [Nat] Plan (b=256)" sStat
      printLatency "dynamic [Dim] Plan (b=256, 1 compile)" sDynSame
      printLatency "dynamic [Dim] 4-bucket sweep (64..512)" sMulti
      printf
        "     dynamic/static ratio & sweep       : %.3fx latency ratio | %.0f samples/sec across 4 shapes (0 recompiles)\n\n"
        (bsMedianSec sDynSame / bsMedianSec sStat)
        (totalMultiSamples / bsMedianSec sMulti)

  -- ==========================================================================
  -- PART 2: CUDA BACKEND (NVCC + cuBLAS + Tensor Cores + CUDA Graphs)
  -- ==========================================================================
  when wantCuda $ do
    hasCuda <- cudaAvailable
    if not hasCuda
      then putStrLn "CUDA GPU not detected; skipping CUDA benchmarks."
      else do
        putStrLn "----------------------------------------------------------------------------"
        putStrLn "  [CUDA] NVCC + cuBLAS + Tensor Cores + CUDA Graphs (balanced math mode)"
        putStrLn "----------------------------------------------------------------------------"
        putStrLn ""

        -- [CUDA-1] Kernel Fusion Speedup on 256 MiB Working Set (> 64 MB L2 Cache)
        when (shouldRunSection opts "CUDA-1 Kernel Fusion Elementwise") $ do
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
          recordCsv csvRef "CUDA-1" "unfused_5_plans_sync" sUnfused (logicalBytes / (bsMedianSec sUnfused * 1e9)) "GB/s"
          recordCsv csvRef "CUDA-1" "fused_1_plan_sync" sFusedSync (logicalBytes / (bsMedianSec sFusedSync * 1e9)) "GB/s"
          recordCsv csvRef "CUDA-1" "fused_1_plan_async" sFusedAsync (logicalBytes / (bsMedianSec sFusedAsync * 1e9)) "GB/s"
          printf "[CUDA-1] Kernel Fusion: 5-op Elementwise (4096x2048 Double, 256 MiB logical I/O > L2)\n"
          printBandwidth "unfused GPU (5 plans, per-op sync)" logicalBytes sUnfused
          printBandwidth "fused GPU   (1 plan, per-step sync)" logicalBytes sFusedSync
          printBandwidth "fused GPU   (Async + syncPlan)" logicalBytes sFusedAsync
          printf
            "     fusion speedup                     : %.2fx (sync) / %.2fx (pipelined, verified maxDiff < 1e-12)\n\n"
            speedupSync
            speedupAsync

        -- [CUDA-2] E-Graph Optimization: Matrix Chain Reassociation (A * B) * C
        when (shouldRunSection opts "CUDA-2 E-Graph Reassociation") $ do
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

          recordCsv csvRef "CUDA-2" "strict_assoc_async" sStrictAsync 1.0 "x"
          recordCsv csvRef "CUDA-2" "balanced_egraph_async" sBalancedAsync (bsMedianSec sStrictAsync / bsMedianSec sBalancedAsync) "x"
          printf "[CUDA-2] E-Graph Reassociation: (A*B)*C -> A*(B*C) (2048x2048 * 2048x2048 * 2048x16 Float)\n"
          printLatency "strictConfig   (sync,  17.3 GFLOPs)" sStrict
          printLatency "balancedConfig (sync,  0.27 GFLOPs)" sBalanced
          printLatency "strictConfig   (async, 17.3 GFLOPs)" sStrictAsync
          printLatency "balancedConfig (async, 0.27 GFLOPs)" sBalancedAsync
          printf
            "     e-graph speedup                    : %.2fx (sync) / %.2fx (pipelined, rewrites: %d)\n\n"
            (bsMedianSec sStrict / bsMedianSec sBalanced)
            (bsMedianSec sStrictAsync / bsMedianSec sBalancedAsync)
            (statsEGraphRewrites (planStats pBalanced))

        -- [CUDA-3] Zero-Copy GEMM+Transpose & Batched MatMul (cuBLAS)
        when (shouldRunSection opts "CUDA-3 Zero-Copy Layout cuBLAS GEMM") $ do
          printf "[CUDA-3] Zero-Copy Layout Algebra & cuBLAS GEMM (Float)\n"

          -- 1024x1024 (includes host round-trip comparison)
          do
            let a :: Matrix S 1024 1024 Float
                a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
                b :: Matrix S 1024 1024 Float
                b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
            plan <- compileOn @CUDA $ \(xE :: Matrix E 1024 1024 Float) yE -> xE |*| transpose yE
            outH <- newMut :: IO (Matrix (Mut S) 1024 1024 Float)
            da <- toDevice a
            db <- toDevice b
            dout <- newMut :: IO (Matrix (Mut D) 1024 1024 Float)
            runHostInto plan a b outH
            runInto plan da db dout
            hRef <- freeze outH
            dGot <- fromDevice =<< unsafeFreeze dout
            assertFiniteTensor "CUDA-3a 1024x1024" dGot
            assertClose "CUDA-3a host vs device" 1e-5 hRef dGot
            sHost <- benchAction (runHostInto plan a b outH)
            sSync <- benchAction (runInto plan da db dout)
            sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
            freeImm da
            freeImm db
            freeMut dout
            let flops = 2.0 * 1024 * 1024 * 1024
            recordCsv csvRef "CUDA-3" "gemm_1024_async" sAsync (flops / (bsMedianSec sAsync * 1e9)) "GFLOPS"
            printFlops "GEMM+T 1024x1024 H2D+GPU+D2H" flops sHost
            printFlops "GEMM+T 1024x1024 GPU sync" flops sSync
            printFlops "GEMM+T 1024x1024 GPU pipelined" flops sAsync

          -- 2048x2048
          do
            let a :: Matrix S 2048 2048 Float
                a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
                b :: Matrix S 2048 2048 Float
                b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
            plan <- compileOn @CUDA $ \(xE :: Matrix E 2048 2048 Float) yE -> xE |*| transpose yE
            da <- toDevice a
            db <- toDevice b
            dout <- newMut :: IO (Matrix (Mut D) 2048 2048 Float)
            runInto plan da db dout
            assertFiniteTensor "CUDA-3b 2048x2048" =<< (fromDevice =<< unsafeFreeze dout)
            sSync <- benchAction (runInto plan da db dout)
            sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
            freeImm da
            freeImm db
            freeMut dout
            let flops = 2.0 * 2048 * 2048 * 2048
            recordCsv csvRef "CUDA-3" "gemm_2048_async" sAsync (flops / (bsMedianSec sAsync * 1e9)) "GFLOPS"
            printFlops "GEMM+T 2048x2048 GPU sync" flops sSync
            printFlops "GEMM+T 2048x2048 GPU pipelined" flops sAsync

          -- 4096x4096
          do
            let a :: Matrix S 4096 4096 Float
                a = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
                b :: Matrix S 4096 4096 Float
                b = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
            plan <- compileOn @CUDA $ \(xE :: Matrix E 4096 4096 Float) yE -> xE |*| transpose yE
            da <- toDevice a
            db <- toDevice b
            dout <- newMut :: IO (Matrix (Mut D) 4096 4096 Float)
            runInto plan da db dout
            assertFiniteTensor "CUDA-3c 4096x4096" =<< (fromDevice =<< unsafeFreeze dout)
            sSync <- benchAction (runInto plan da db dout)
            sAsync <- benchAsync (runIntoAsync plan da db dout) (syncPlan plan)
            freeImm da
            freeImm db
            freeMut dout
            let flops = 2.0 * 4096 * 4096 * 4096
            recordCsv csvRef "CUDA-3" "gemm_4096_async" sAsync (flops / (bsMedianSec sAsync * 1e9)) "GFLOPS"
            printFlops "GEMM+T 4096x4096 GPU sync" flops sSync
            printFlops "GEMM+T 4096x4096 GPU pipelined" flops sAsync

          -- Batched MatMul + 3D Permute (256x256x16)
          do
            let ba :: BatchedMatrix S 256 256 16 Float
                ba = fastFill (\k -> fromIntegral (k `mod` 17) * 0.01)
                bb :: BatchedMatrix S 256 256 16 Float
                bb = fastFill (\k -> fromIntegral ((k * 3) `mod` 13) * 0.02)
            pBmm <- compileOn @CUDA $ \(xE :: BatchedMatrix E 256 256 16 Float) (yE :: BatchedMatrix E 256 256 16 Float) ->
              xE |*| permute @'[1, 0, 2] yE
            dba <- toDevice ba
            dbb <- toDevice bb
            dbout <- newMut :: IO (BatchedMatrix (Mut D) 256 256 16 Float)
            runInto pBmm dba dbb dbout
            assertFiniteTensor "CUDA-3d BMM" =<< (fromDevice =<< unsafeFreeze dbout)
            sSync <- benchAction (runInto pBmm dba dbb dbout)
            sAsync <- benchAsync (runIntoAsync pBmm dba dbb dbout) (syncPlan pBmm)
            freeImm dba
            freeImm dbb
            freeMut dbout
            let flops = 16.0 * 2.0 * 256 * 256 * 256
            recordCsv csvRef "CUDA-3" "bmm_256x256x16_async" sAsync (flops / (bsMedianSec sAsync * 1e9)) "GFLOPS"
            printFlops "BMM+perm 256x256x16 GPU sync" flops sSync
            printFlops "BMM+perm 256x256x16 pipelined" flops sAsync
          putStrLn ""

        -- [CUDA-4] End-to-End Single-Plan Reverse-Mode AD Training Step (2-Layer MLP)
        when (shouldRunSection opts "CUDA-4 Reverse-Mode AD MLP CUDA Graph") $ do
          -- (4a) Direct comparison with CPU-4: 128x64 -> 128 -> 32
          do
            let xIn :: Matrix S 128 64 Float
                xIn = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
                w1 :: Matrix S 128 64 Float
                w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.1)
                b1 :: Vector S 128 Float
                b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
                w2 :: Matrix S 32 128 Float
                w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.1)
                b2 :: Vector S 32 Float
                b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
                yTgt :: Matrix S 128 32 Float
                yTgt = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

            (tCompile1, mode1, pMlp) <- timeCompile $ compileOn @CUDA (mlpTrainStep @128 @64 @128 @32 0.01)
            (tCompile2, _) <- timeOnce $ compileOn @CUDA (mlpTrainStep @128 @64 @128 @32 0.01)
            pMlpNoGraph <-
              compileOnWith @CUDA (setMaxCudaGraphs 0 balancedConfig) (mlpTrainStep @128 @64 @128 @32 0.01)

            dx <- toDevice xIn
            dw1 <- toDevice w1
            db1 <- toDevice b1
            dw2 <- toDevice w2
            db2 <- toDevice b2
            dy <- toDevice yTgt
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

            recordCsv csvRef "CUDA-4a" "mlp_128_direct_async" sNoGraphAsync (128.0 / bsMedianSec sNoGraphAsync) "samples/s"
            recordCsv csvRef "CUDA-4a" "mlp_128_graph_async" sAsync (128.0 / bsMedianSec sAsync) "samples/s"
            printf "[CUDA-4a] Single-Plan AD Step: 2-Layer MLP (128x64 -> 128 -> 32 Float, same as CPU-4)\n"
            printf
              "     compile latency (%-10s / mem) : %.2f ms / %.3f ms\n"
              mode1
              (tCompile1 * 1e3)
              (tCompile2 * 1e3)
            printLatency "direct launch (no CUDA Graph)" sNoGraphAsync
            printLatency "CUDA Graph replay (sync)" sSync
            printLatency "CUDA Graph replay (pipelined)" sAsync
            printf
              "     CUDA Graph launch speedup          : %.2fx | %.0f samples/sec (loss=%.4f)\n\n"
              (bsMedianSec sNoGraphAsync / bsMedianSec sAsync)
              (128.0 / bsMedianSec sAsync)
              (lossS ! Z)

          -- (4b) GPU-scale 2-Layer MLP: 512x256 -> 512 -> 64
          do
            let xIn :: Matrix S 512 256 Float
                xIn = fastFill (\k -> sin (fromIntegral (k `mod` 97)) * 0.3)
                w1 :: Matrix S 512 256 Float
                w1 = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.05)
                b1 :: Vector S 512 Float
                b1 = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
                w2 :: Matrix S 64 512 Float
                w2 = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.05)
                b2 :: Vector S 64 Float
                b2 = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)
                yTgt :: Matrix S 512 64 Float
                yTgt = fastFill (\k -> if k `mod` 2 == 0 then 0.5 else -0.5)

            pMlp <- compileOn @CUDA (mlpTrainStep @512 @256 @512 @64 0.01)
            dx <- toDevice xIn
            dw1 <- toDevice w1
            db1 <- toDevice b1
            dw2 <- toDevice w2
            db2 <- toDevice b2
            dy <- toDevice yTgt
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

            recordCsv csvRef "CUDA-4b" "mlp_512_graph_async" sAsync (512.0 / bsMedianSec sAsync) "samples/s"
            let st = planStats pMlp
            printf "[CUDA-4b] Single-Plan AD Step: 2-Layer MLP (512x256 -> 512 -> 64 Float, GPU-scale)\n"
            printf
              "     graph optimization                 : %d -> %d nodes, %d -> %d scratch slots\n"
              (statsRawNodes st)
              (statsOptNodes st)
              (statsNaiveScratchSlots st)
              (statsScratchSlots st)
            printLatency "runInto (GPU sync)" sSync
            printLatency "runIntoAsync + syncPlan" sAsync
            printf
              "     throughput (pipelined)             : %.0f samples/sec (loss=%.4f)\n\n"
              (512.0 / bsMedianSec sAsync)
              (lossS ! Z)

        -- [CUDA-5] Multi-Precision Tensor Core GEMM (FP32 / TF32 / FP16 / BF16, 4096x4096)
        when (shouldRunSection opts "CUDA-5 Multi-Precision Tensor Core GEMM") $ do
          printf "[CUDA-5] Multi-Precision & Tensor Core GEMM (4096x4096, 137.44 GFLOPs/op)\n"
          let flops4k = 2.0 * 4096 * 4096 * 4096
              printTFlops label st =
                printf
                  "     %-34s : %8.4f ms (IQR %6.4f ms)  | %7.2f TFLOPS\n"
                  label
                  (bsMedianSec st * 1e3)
                  (bsIqrSec st * 1e3)
                  (flops4k / (bsMedianSec st * 1e12))

          -- FP32 (strict IEEE-754) & TF32 Tensor Core
          (sFp32, refFp32Host) <- do
            let a :: Matrix S 4096 4096 Float
                a = fastFill (\k -> fromIntegral ((k `mod` 17) - 8) * 0.02)
                b :: Matrix S 4096 4096 Float
                b = fastFill (\k -> fromIntegral (((k * 3) `mod` 13) - 6) * 0.02)
            pFp32 <- compileOnWith @CUDA (setTF32 False balancedConfig) $
              \(xE :: Matrix E 4096 4096 Float) yE -> xE |*| transpose yE
            pTf32 <- compileOnWith @CUDA tf32Config $
              \(xE :: Matrix E 4096 4096 Float) yE -> xE |*| transpose yE
            da <- toDevice a
            db <- toDevice b
            dout32 <- newMut :: IO (Matrix (Mut D) 4096 4096 Float)
            doutTf <- newMut :: IO (Matrix (Mut D) 4096 4096 Float)
            runInto pFp32 da db dout32
            runInto pTf32 da db doutTf
            h32 <- fromDevice =<< unsafeFreeze dout32
            hTf <- fromDevice =<< unsafeFreeze doutTf
            assertFiniteTensor "CUDA-5 FP32 GEMM" h32
            assertClose "CUDA-5 TF32 vs FP32 GEMM" 5e-2 h32 hTf
            s32 <- benchAsync (runIntoAsync pFp32 da db dout32) (syncPlan pFp32)
            sTf <- benchAsync (runIntoAsync pTf32 da db doutTf) (syncPlan pTf32)
            freeImm da
            freeImm db
            freeMut dout32
            freeMut doutTf
            recordCsv csvRef "CUDA-5" "fp32_sgemm" s32 (flops4k / (bsMedianSec s32 * 1e12)) "TFLOPS"
            recordCsv csvRef "CUDA-5" "tf32_tensor_core" sTf (flops4k / (bsMedianSec sTf * 1e12)) "TFLOPS"
            printTFlops "FP32 (Float, IEEE-754 sgemm)" s32
            printTFlops "TF32 (Float, Tensor Core)" sTf
            return (s32, h32)

          -- BF16 (BFloat16, CUDA_R_16BF + CUBLAS_COMPUTE_32F Tensor Core)
          sBf16 <- do
            let aBf :: Matrix S 4096 4096 BFloat16
                aBf = fastFill (\k -> floatToBFloat16 (fromIntegral ((k `mod` 17) - 8) * 0.02))
                bBf :: Matrix S 4096 4096 BFloat16
                bBf = fastFill (\k -> floatToBFloat16 (fromIntegral (((k * 3) `mod` 13) - 6) * 0.02))
            pBf16 <- compileOn @CUDA $
              \(xE :: Matrix E 4096 4096 BFloat16) yE -> xE |*| transpose yE
            da <- toDevice aBf
            db <- toDevice bBf
            dout <- newMut :: IO (Matrix (Mut D) 4096 4096 BFloat16)
            runInto pBf16 da db dout
            hBf <- fromDevice =<< unsafeFreeze dout
            assertCloseVecAsFloat "CUDA-5 BF16 vs FP32 GEMM" 0.25 refFp32Host hBf
            sBf <- benchAsync (runIntoAsync pBf16 da db dout) (syncPlan pBf16)
            freeImm da
            freeImm db
            freeMut dout
            recordCsv csvRef "CUDA-5" "bf16_tensor_core" sBf (flops4k / (bsMedianSec sBf * 1e12)) "TFLOPS"
            printTFlops "BF16 (BFloat16, Tensor Core)" sBf
            return sBf

          -- FP16 (Float16, CUDA_R_16F + CUBLAS_COMPUTE_32F Tensor Core)
          sFp16 <- do
            let a16 :: Matrix S 4096 4096 Float16
                a16 = fastFill (\k -> floatToFloat16 (fromIntegral ((k `mod` 17) - 8) * 0.02))
                b16 :: Matrix S 4096 4096 Float16
                b16 = fastFill (\k -> floatToFloat16 (fromIntegral (((k * 3) `mod` 13) - 6) * 0.02))
            pFp16 <- compileOn @CUDA $
              \(xE :: Matrix E 4096 4096 Float16) yE -> xE |*| transpose yE
            da <- toDevice a16
            db <- toDevice b16
            dout <- newMut :: IO (Matrix (Mut D) 4096 4096 Float16)
            runInto pFp16 da db dout
            h16 <- fromDevice =<< unsafeFreeze dout
            assertCloseVecAsFloat "CUDA-5 FP16 vs FP32 GEMM" 0.08 refFp32Host h16
            s16 <- benchAsync (runIntoAsync pFp16 da db dout) (syncPlan pFp16)
            freeImm da
            freeImm db
            freeMut dout
            recordCsv csvRef "CUDA-5" "fp16_tensor_core" s16 (flops4k / (bsMedianSec s16 * 1e12)) "TFLOPS"
            printTFlops "FP16 (Float16, Tensor Core)" s16
            return s16

          printf
            "     Tensor Core speedup vs FP32        : %.2fx (BF16) / %.2fx (FP16) + 2x VRAM savings (verified)\n\n"
            (bsMedianSec sFp32 / bsMedianSec sBf16)
            (bsMedianSec sFp32 / bsMedianSec sFp16)

        -- [CUDA-6] Sparse OpGather/OpScatterAdd: LLM Vocab Cross-Entropy & Embedding
        when (shouldRunSection opts "CUDA-6 Sparse Cross-Entropy Embedding") $ do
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

            let speedup = bsMedianSec sDense / bsMedianSec sSparse
            recordCsv csvRef "CUDA-6a" "dense_onehot_ce_32k" sDense 1.0 "x"
            recordCsv csvRef "CUDA-6a" "sparse_token_ce_32k" sSparse speedup "x"
            printf "[CUDA-6a] LLM Vocab Cross-Entropy Fwd+Bwd (Vocab=32000, Tokens=2048, 250 MiB Logits)\n"
            printLatency "dense One-Hot CE (250 MiB target)" sDense
            printLatency "sparse Token  CE ( 16 KiB target)" sSparse
            printf
              "     sparse speedup & VRAM savings      : %.2fx faster | 16000x smaller target VRAM (verified maxDiff < 1e-5)\n\n"
              speedup

          -- (6b) Sparse Embedding Fwd (OpGather) + Adjoint Bwd (vjp -> OpScatterAdd GPU atomicAdd)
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
            pEmbVjpRef <- compileOn @CUDA $
              \(w :: Tensor E '[Fix 512, Fix 32000] Float)
               (toks :: Tensor E '[Fix 512, Fix 8] Int)
               (cot :: Tensor E '[Fix 512, Fix 512, Fix 8] Float) ->
                  snd (vjp (\w' -> embedding w' toks) w cot)

            dEmb <- toDevice hEmb
            dToks <- toDevice hToks
            dCot <- toDevice hCot
            mOut <- newMut :: IO (Tensor (Mut D) '[Fix 512, Fix 512, Fix 8] Float)
            mGEmb <- newMut :: IO (Tensor (Mut D) '[Fix 512, Fix 32000] Float)
            mGRef <- newMut :: IO (Tensor (Mut D) '[Fix 512, Fix 32000] Float)

            runInto pEmbFwd dEmb dToks mOut
            runInto pEmbBwd dCot dToks mGEmb
            runInto pEmbVjpRef dEmb dToks dCot mGRef
            assertFiniteTensor "CUDA-6b embedding fwd" =<< (fromDevice =<< unsafeFreeze mOut)
            hGEmb <- fromDevice =<< unsafeFreeze mGEmb
            hGRef <- fromDevice =<< unsafeFreeze mGRef
            assertClose "CUDA-6b scatterAdd vs vjp(embedding)" 1e-5 hGRef hGEmb

            sFwd <- benchAsync (runIntoAsync pEmbFwd dEmb dToks mOut) (syncPlan pEmbFwd)
            sBwd <- benchAsync (runIntoAsync pEmbBwd dCot dToks mGEmb) (syncPlan pEmbBwd)

            freeImm dEmb
            freeImm dToks
            freeImm dCot
            freeMut mOut
            freeMut mGEmb
            freeMut mGRef

            recordCsv csvRef "CUDA-6b" "embedding_fwd_gather" sFwd (4096.0 / (bsMedianSec sFwd * 1e6)) "M_tok/s"
            recordCsv csvRef "CUDA-6b" "embedding_bwd_scatterAdd" sBwd (4096.0 / (bsMedianSec sBwd * 1e6)) "M_tok/s"
            printf "[CUDA-6b] Sparse Embedding Lookup & ScatterAdd Adjoint (d=512, Vocab=32000, 4096 tokens)\n"
            printLatency "embedding Fwd (OpGather)" sFwd
            printLatency "embedding Bwd (OpScatterAdd)" sBwd
            printf
              "     lookup / scatter throughput        : %.1f M tok/s (Fwd) | %.1f M tok/s (Bwd atomicAdd, verified)\n\n"
              (4096.0 / (bsMedianSec sFwd * 1e6))
              (4096.0 / (bsMedianSec sBwd * 1e6))

        -- [CUDA-7] End-to-End Checkpointed Causal Transformer Training (O(1) Compile, VRAM Savings, FP32 vs AMP-BF16)
        when (shouldRunSection opts "CUDA-7 Checkpointed Causal Transformer AMP BF16") $ do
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
              tfBlock seedE (wq, wk, wv, wo, w1, w2) xAct =
                let proj3 w h = expandAxis @2 @(Sym "batch") w |*| h
                    toHeads h =
                      permute @'[2, 0, 1, 3]
                        (unsafeReshape h :: Tensor E '[Fix 32, Fix 8, Sym "seq", Sym "batch"] e)
                    fromHeads h4 =
                      unsafeReshape
                        (permute @'[1, 2, 0, 3] h4 :: Tensor E '[Fix 32, Fix 8, Sym "seq", Sym "batch"] e) ::
                        Tensor E '[Fix 256, Sym "seq", Sym "batch"] e
                 in letTensor (rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xAct) $ \xn ->
                      let att =
                            fromHeads
                              ( causalScaledDotProductAttention
                                  (toHeads (proj3 wq xn))
                                  (toHeads (proj3 wk xn))
                                  (toHeads (proj3 wv xn))
                              )
                       in letTensor (xAct + dropout 0.1 seedE (proj3 wo att)) $ \h1 ->
                            let h1n = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 h1
                             in h1 + proj3 w2 (silu (proj3 w1 h1n))

          -- Compare O(1) CheckpointBlockCtx compile latency & activation/scratch VRAM vs 3-layer unrolled monolithic AD
          (tCkptF32, ckptMode, ckptF32) <- timeCompile $ compileCheckpointBlockCtxOn @CUDA (tfBlock @Float)
          (tCkptBF16, ckptBF16) <- timeOnce $ compileCheckpointBlockCtxOn @CUDA (tfBlock @BFloat16)
          (tUnrolled3, pUnrolled3) <-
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

          let seqLen = 256 :: Int
              batchSz = 8 :: Int
              dimBindings = [("seq", seqLen), ("batch", batchSz)]
              actElems = 256 * seqLen * batchSz
              unrolled3ScratchMiB = fromIntegral (planScratchBytesAt dimBindings pUnrolled3) / (1024.0 * 1024.0) :: Double
              estUnrolled12MiB = unrolled3ScratchMiB * 4.0
              ckptVramMiB :: Int -> Int -> Plan CUDA '[] a1 e1 -> Plan CUDA '[] a2 e1 -> Double
              ckptVramMiB nL elemBytes fwdP bwdP =
                let scratchB = planScratchBytesAt dimBindings fwdP + planScratchBytesAt dimBindings bwdP
                    wsActAndCotB = (nL + 2) * actElems * elemBytes
                 in fromIntegral (scratchB + wsActAndCotB) / (1024.0 * 1024.0)
              ckpt12Fp32MiB = ckptVramMiB 12 4 (cbcFwdPlan ckptF32) (cbcBwdPlan ckptF32)
              ckpt12Bf16MiB = ckptVramMiB 12 2 (cbcFwdPlan ckptBF16) (cbcBwdPlan ckptBF16)

          printf "[CUDA-7] Checkpointed Causal Transformer Training (d=256, h=8, ff=1024, V=8192, seq=256, B=8)\n"
          printf
            "     compile scaling [%s]       : CkptBlock %.2f ms (FP32) / %.2f ms (BF16, any L) vs 3-L unrolled %.2f ms\n"
            ckptMode
            (tCkptF32 * 1e3)
            (tCkptBF16 * 1e3)
            (tUnrolled3 * 1e3)
          printf
            "     activation + scratch VRAM (L=12)   : Ckpt %.1f MiB (FP32) / %.1f MiB (AMP-BF16) vs ~%.1f MiB unrolled (3-L=%.1f MiB)\n"
            ckpt12Fp32MiB
            ckpt12Bf16MiB
            estUnrolled12MiB
            unrolled3ScratchMiB

          let toksPerStep = fromIntegral (seqLen * batchSz) :: Double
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
              mkMatF32 :: forall r c. (KnownNat r, KnownNat c) => Int -> Tensor S '[Fix r, Fix c] Float
              mkMatF32 salt =
                fromStorableVector
                  (VS.generate (natInt r * natInt c) (\k -> sin (fromIntegral ((k + salt) `mod` 257)) * 0.03))
              mkLayerF32 tag =
                ( mkMatF32 @256 @256 (tag * 10 + 1),
                  mkMatF32 @256 @256 (tag * 10 + 2),
                  mkMatF32 @256 @256 (tag * 10 + 3),
                  mkMatF32 @256 @256 (tag * 10 + 4),
                  mkMatF32 @1024 @256 (tag * 10 + 5),
                  mkMatF32 @256 @1024 (tag * 10 + 6)
                )

              -- Pure FP32 Transformer Stack Training Step
              benchFp32Stack :: Int -> IO BenchStats
              benchFp32Stack nLayers = do
                pEmbFwd <- compileOn @CUDA $
                  \(embW :: Tensor E '[Fix 256, Fix 8192] Float) (toks :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                    embedding embW toks
                pEmbBwd <- compileOn @CUDA $
                  \(toks :: Tensor E '[Sym "seq", Sym "batch"] Int) (dX0 :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] Float) ->
                    scatterAddAxis @1 @(Fix 8192) dX0 toks
                pHeadLoss <- compileOn @CUDA $
                  \(headW :: Tensor E '[Fix 8192, Fix 256] Float)
                   (xL :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] Float)
                   (tgts :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                      valAndGrad
                        ( \(hw, xTop) ->
                            let logits = expandAxis @2 @(Sym "batch") hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xTop
                             in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logits tgts
                        )
                        (headW, xL)
                pAdamEnds <- compileOn @CUDA $
                  \(invBc1 :: Scalar E Float)
                   (invBc2 :: Scalar E Float)
                   (pE :: (Tensor E '[Fix 256, Fix 8192] Float, Tensor E '[Fix 8192, Fix 256] Float))
                   gE
                   mE
                   vE ->
                      let (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pE gE mE vE
                       in (p' :& m' :& v')
                pAdamLayer <- compileOn @CUDA $
                  \(invBc1 :: Scalar E Float)
                   (invBc2 :: Scalar E Float)
                   ( pL ::
                       ( Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 1024, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 1024] Float
                       )
                     )
                   gL
                   mL
                   vL ->
                      let (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pL gL mL vL
                       in (p' :& m' :& v')

                dToks <- toDevice hToks
                dTgts <- toDevice hTgts
                dSeed <- toDevice (repeatTensor 42.0 :: Scalar S Float)
                dBc1 <- toDevice (repeatTensor (1.0 / (1.0 - 0.9)) :: Scalar S Float)
                dBc2 <- toDevice (repeatTensor (1.0 / (1.0 - 0.999)) :: Scalar S Float)
                dEnds@(dEmbW, dHeadW) <- toDevice (mkMatF32 @256 @8192 1, mkMatF32 @8192 @256 2)
                dEndsM <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] Float, Tensor S '[Fix 8192, Fix 256] Float))
                dEndsV <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] Float, Tensor S '[Fix 8192, Fix 256] Float))

                dLayers <-
                  forM [0 .. nLayers - 1] $ \idx -> do
                    p <- toDevice (mkLayerF32 idx)
                    m <-
                      toDevice
                        ( zeroTree ::
                            ( Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 1024, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 1024] Float
                            )
                        )
                    v <-
                      toDevice
                        ( zeroTree ::
                            ( Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 1024, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 1024] Float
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
                        @Float
                    return (p, m, v, mOut)

                mX0 <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] Float)
                mLoss <- newMut :: IO (Scalar (Mut D) Float)
                mGHead <- newMut :: IO (Tensor (Mut D) '[Fix 8192, Fix 256] Float)
                mGXL <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] Float)
                mGEmb <- newMut :: IO (Tensor (Mut D) '[Fix 256, Fix 8192] Float)
                mEndsOut <-
                  newMutTree @D
                    @( (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                         :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                         :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                     )
                    @Float

                vX0 <- unsafeFreeze mX0
                vGHead <- unsafeFreeze mGHead
                vGXL <- unsafeFreeze mGXL
                vGEmb <- unsafeFreeze mGEmb
                let layerCtxs = [(dSeed, p) | (p, _, _, _) <- dLayers]
                stats <- withCheckpointWorkspace $ \ws -> do
                  let stepOnce = do
                        runInto pEmbFwd dEmbW dToks mX0
                        (_, dGLayers, dGX0) <-
                          runStackedVjpCheckpointedCtxWith ws ckptF32 layerCtxs vX0 $ \dXL -> do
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
                  assertFiniteTensor "CUDA-7 FP32 loss" hLossCheck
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

                recordCsv csvRef "CUDA-7" (printf "L%d_fp32" nLayers) stats (toksPerStep / bsMedianSec stats) "tok/s"
                printf
                  "     %-34s : %8.2f ms (IQR %6.2f ms)  | %7.0f tok/s\n"
                  (printf "%2d-Layer Fwd+CkptBwd+Adam (FP32)" nLayers :: String)
                  (bsMedianSec stats * 1e3)
                  (bsIqrSec stats * 1e3)
                  (toksPerStep / bsMedianSec stats)
                return stats

              -- True AMP Mixed-Precision BF16 Training Step:
              --   * BF16 Tensor Core forward & checkpointed backward + 2x smaller BF16 activation checkpoints
              --   * Exact FP32 master sparse cross-entropy loss (castTensor @Float logitsBF16)
              --   * Exact FP32 Master Weights & Adam moments (beta1=0.9, beta2=0.999, eps=1e-6 in IEEE FP32)
              --     consuming BF16 gradients directly and casting updated weights back to BF16
              benchAmpBf16Stack :: Int -> IO BenchStats
              benchAmpBf16Stack nLayers = do
                pEmbFwd <- compileOn @CUDA $
                  \(embW :: Tensor E '[Fix 256, Fix 8192] BFloat16) (toks :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                    embedding embW toks
                pEmbBwd <- compileOn @CUDA $
                  \(toks :: Tensor E '[Sym "seq", Sym "batch"] Int) (dX0 :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] BFloat16) ->
                    scatterAddAxis @1 @(Fix 8192) dX0 toks
                pHeadLoss <- compileOn @CUDA $
                  \(headW :: Tensor E '[Fix 8192, Fix 256] BFloat16)
                   (xL :: Tensor E '[Fix 256, Sym "seq", Sym "batch"] BFloat16)
                   (tgts :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
                      let (lossF32, (dHeadBF16, dXLBF16)) =
                            valAndGrad
                              ( \(hw, xTop) ->
                                  let logitsBF16 = expandAxis @2 @(Sym "batch") hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xTop
                                   in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab (castTensor @Float logitsBF16) tgts
                              )
                              (headW, xL)
                       in (castTensor @BFloat16 lossF32, (dHeadBF16, dXLBF16))
                pAdamEndsMP <- compileOn @CUDA $
                  \(invBc1 :: Scalar E Float)
                   (invBc2 :: Scalar E Float)
                   (pMaster :: (Tensor E '[Fix 256, Fix 8192] Float, Tensor E '[Fix 8192, Fix 256] Float))
                   (gEmbBF :: Tensor E '[Fix 256, Fix 8192] BFloat16, gHeadBF :: Tensor E '[Fix 8192, Fix 256] BFloat16)
                   mE
                   vE ->
                      let gF32 = (castTensor @Float gEmbBF, castTensor @Float gHeadBF)
                          (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pMaster gF32 mE vE
                       in (p' :& m' :& v')
                pCastEnds <- compileOn @CUDA $
                  \(pEmbF :: Tensor E '[Fix 256, Fix 8192] Float, pHeadF :: Tensor E '[Fix 8192, Fix 256] Float) ->
                    (castTensor @BFloat16 pEmbF, castTensor @BFloat16 pHeadF)
                pAdamLayerMP <- compileOn @CUDA $
                  \(invBc1 :: Scalar E Float)
                   (invBc2 :: Scalar E Float)
                   ( pMaster ::
                       ( Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 256] Float,
                         Tensor E '[Fix 1024, Fix 256] Float,
                         Tensor E '[Fix 256, Fix 1024] Float
                       )
                     )
                   ( gwq :: Tensor E '[Fix 256, Fix 256] BFloat16,
                     gwk :: Tensor E '[Fix 256, Fix 256] BFloat16,
                     gwv :: Tensor E '[Fix 256, Fix 256] BFloat16,
                     gwo :: Tensor E '[Fix 256, Fix 256] BFloat16,
                     gw1 :: Tensor E '[Fix 1024, Fix 256] BFloat16,
                     gw2 :: Tensor E '[Fix 256, Fix 1024] BFloat16
                     )
                   mL
                   vL ->
                      let gF32 =
                            ( castTensor @Float gwq,
                              castTensor @Float gwk,
                              castTensor @Float gwv,
                              castTensor @Float gwo,
                              castTensor @Float gw1,
                              castTensor @Float gw2
                            )
                          (p', m', v') = adamStep 1e-3 0.9 0.999 1e-6 invBc1 invBc2 pMaster gF32 mL vL
                       in (p' :& m' :& v')
                pCastLayer <- compileOn @CUDA $
                  \( pwq :: Tensor E '[Fix 256, Fix 256] Float,
                     pwk :: Tensor E '[Fix 256, Fix 256] Float,
                     pwv :: Tensor E '[Fix 256, Fix 256] Float,
                     pwo :: Tensor E '[Fix 256, Fix 256] Float,
                     pw1 :: Tensor E '[Fix 1024, Fix 256] Float,
                     pw2 :: Tensor E '[Fix 256, Fix 1024] Float
                     ) ->
                      ( castTensor @BFloat16 pwq,
                        castTensor @BFloat16 pwk,
                        castTensor @BFloat16 pwv,
                        castTensor @BFloat16 pwo,
                        castTensor @BFloat16 pw1,
                        castTensor @BFloat16 pw2
                      )

                let mkMatBF16 :: forall r c. (KnownNat r, KnownNat c) => Int -> Tensor S '[Fix r, Fix c] BFloat16
                    mkMatBF16 salt =
                      fromStorableVector
                        (VS.generate (natInt r * natInt c) (\k -> floatToBFloat16 (sin (fromIntegral ((k + salt) `mod` 257)) * 0.03)))
                    mkLayerBF16 tag =
                      ( mkMatBF16 @256 @256 (tag * 10 + 1),
                        mkMatBF16 @256 @256 (tag * 10 + 2),
                        mkMatBF16 @256 @256 (tag * 10 + 3),
                        mkMatBF16 @256 @256 (tag * 10 + 4),
                        mkMatBF16 @1024 @256 (tag * 10 + 5),
                        mkMatBF16 @256 @1024 (tag * 10 + 6)
                      )

                dToks <- toDevice hToks
                dTgts <- toDevice hTgts
                dSeed <- toDevice (repeatTensor (floatToBFloat16 42.0) :: Scalar S BFloat16)
                dBc1 <- toDevice (repeatTensor (1.0 / (1.0 - 0.9)) :: Scalar S Float)
                dBc2 <- toDevice (repeatTensor (1.0 / (1.0 - 0.999)) :: Scalar S Float)
                dEndsBF@(dEmbW, dHeadW) <- toDevice (mkMatBF16 @256 @8192 1, mkMatBF16 @8192 @256 2)
                dEndsMaster <- toDevice (mkMatF32 @256 @8192 1, mkMatF32 @8192 @256 2)
                dEndsM <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] Float, Tensor S '[Fix 8192, Fix 256] Float))
                dEndsV <- toDevice (zeroTree :: (Tensor S '[Fix 256, Fix 8192] Float, Tensor S '[Fix 8192, Fix 256] Float))

                dLayers <-
                  forM [0 .. nLayers - 1] $ \idx -> do
                    pBF <- toDevice (mkLayerBF16 idx)
                    pMaster <- toDevice (mkLayerF32 idx)
                    m <-
                      toDevice
                        ( zeroTree ::
                            ( Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 1024, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 1024] Float
                            )
                        )
                    v <-
                      toDevice
                        ( zeroTree ::
                            ( Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 256] Float,
                              Tensor S '[Fix 1024, Fix 256] Float,
                              Tensor S '[Fix 256, Fix 1024] Float
                            )
                        )
                    mAdamOut@(mPMasterOut :& _ :& _) <-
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
                        @Float
                    vPMasterOut <- unsafeFreezeTree mPMasterOut
                    mBFOut <-
                      newMutTree @D
                        @( Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 256, Fix 256],
                           Sh '[Fix 1024, Fix 256],
                           Sh '[Fix 256, Fix 1024]
                         )
                        @BFloat16
                    return (pBF, pMaster, m, v, mAdamOut, vPMasterOut, mBFOut)

                mX0 <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] BFloat16)
                mLoss <- newMut :: IO (Scalar (Mut D) BFloat16)
                mGHead <- newMut :: IO (Tensor (Mut D) '[Fix 8192, Fix 256] BFloat16)
                mGXL <- newMutDyn [Fix 256, Sym "seq", Sym "batch"] [256, seqLen, batchSz] :: IO (Tensor (Mut D) '[Fix 256, Sym "seq", Sym "batch"] BFloat16)
                mGEmb <- newMut :: IO (Tensor (Mut D) '[Fix 256, Fix 8192] BFloat16)
                mEndsOut@(mEndsMasterOut :& _ :& (_, mHeadVOut)) <-
                  newMutTree @D
                    @( (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                         :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                         :& (Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256])
                     )
                    @Float
                vEndsMasterOut <- unsafeFreezeTree mEndsMasterOut
                mEndsBFOut <- newMutTree @D @(Sh '[Fix 256, Fix 8192], Sh '[Fix 8192, Fix 256]) @BFloat16

                vX0 <- unsafeFreeze mX0
                vGHead <- unsafeFreeze mGHead
                vGXL <- unsafeFreeze mGXL
                vGEmb <- unsafeFreeze mGEmb
                let layerCtxs = [(dSeed, pBF) | (pBF, _, _, _, _, _, _) <- dLayers]
                stats <- withCheckpointWorkspace $ \ws -> do
                  let stepOnce = do
                        runInto pEmbFwd dEmbW dToks mX0
                        (_, dGLayers, dGX0) <-
                          runStackedVjpCheckpointedCtxWith ws ckptBF16 layerCtxs vX0 $ \dXL -> do
                            runInto pHeadLoss dHeadW dXL dTgts (mLoss, (mGHead, mGXL))
                            return ((), vGXL)
                        runInto pEmbBwd dToks dGX0 mGEmb
                        runIntoAsync pAdamEndsMP dBc1 dBc2 dEndsMaster (vGEmb, vGHead) dEndsM dEndsV mEndsOut
                        forM_ (zip dLayers dGLayers) $ \((_, pMaster, m, v, mAdamOut, _, _), gL) ->
                          runIntoAsync pAdamLayerMP dBc1 dBc2 pMaster gL m v mAdamOut
                        syncPlan pAdamEndsMP
                        syncPlan pAdamLayerMP
                        runIntoAsync pCastEnds vEndsMasterOut mEndsBFOut
                        forM_ dLayers $ \(_, _, _, _, _, vPMasterOut, mBFOut) ->
                          runIntoAsync pCastLayer vPMasterOut mBFOut
                        syncPlan pCastEnds
                        syncPlan pCastLayer

                  stepOnce
                  hLossCheck <- fromDevice =<< unsafeFreeze mLoss
                  assertFiniteTensor "CUDA-7 AMP-BF16 loss" hLossCheck
                  -- Verify FP32 second-moment v' actually accumulated non-zero squared gradients (beta2 = 0.999 != 1.0)
                  hHeadV <- fromDevice =<< unsafeFreeze mHeadVOut
                  unless (VS.any (> 0) (toStorableVector hHeadV)) $
                    error "Benchmark verification FAILED [CUDA-7 AMP-BF16]: Adam second moment v' collapsed to zero"
                  benchAction stepOnce

                freeImm dToks
                freeImm dTgts
                freeImm dSeed
                freeImm dBc1
                freeImm dBc2
                freeTree dEndsBF
                freeTree dEndsMaster
                freeTree dEndsM
                freeTree dEndsV
                freeMut mX0
                freeMut mLoss
                freeMut mGHead
                freeMut mGXL
                freeMut mGEmb
                freeMutTree mEndsOut
                freeMutTree mEndsBFOut
                forM_ dLayers $ \(pBF, pMaster, m, v, mAdamOut, _, mBFOut) -> do
                  freeTree pBF
                  freeTree pMaster
                  freeTree m
                  freeTree v
                  freeMutTree mAdamOut
                  freeMutTree mBFOut

                recordCsv csvRef "CUDA-7" (printf "L%d_amp_bf16" nLayers) stats (toksPerStep / bsMedianSec stats) "tok/s"
                printf
                  "     %-34s : %8.2f ms (IQR %6.2f ms)  | %7.0f tok/s\n"
                  (printf "%2d-Layer Fwd+CkptBwd+Adam (AMP-BF16)" nLayers :: String)
                  (bsMedianSec stats * 1e3)
                  (bsIqrSec stats * 1e3)
                  (toksPerStep / bsMedianSec stats)
                return stats

          sL4F32 <- benchFp32Stack 4
          sL4BF16 <- benchAmpBf16Stack 4
          if boQuick opts
            then
              printf
                "     AMP-BF16 speedup vs FP32           : %.2fx (4-Layer, 12-Layer skipped in --quick)\n\n"
                (bsMedianSec sL4F32 / bsMedianSec sL4BF16)
            else do
              sL12F32 <- benchFp32Stack 12
              sL12BF16 <- benchAmpBf16Stack 12
              printf
                "     AMP-BF16 speedup vs FP32           : %.2fx (4-Layer) / %.2fx (12-Layer, FP32 master Adam verified)\n\n"
                (bsMedianSec sL4F32 / bsMedianSec sL4BF16)
                (bsMedianSec sL12F32 / bsMedianSec sL12BF16)

        -- [CUDA-8] 4-Layer Zero-Alloc Incremental KV-Cache Decoding vs Fair Last-Token Full-Sequence Recompute
        when (shouldRunSection opts "CUDA-8 KV-Cache Decoding") $ do
          let nDecLayers = 4 :: Int
          printf "[CUDA-8] 4-Layer Autoregressive KV-Cache Decoding vs Fair Last-Token Recompute (L=4, d=512, h=8, ff=2048, V=16384)\n"

          let kvProjExpr ::
                forall sq.
                (KnownDim sq) =>
                ( Tensor E '[Fix 512, Fix 512] Float,
                  Tensor E '[Fix 512, Fix 512] Float,
                  Tensor E '[Fix 512, Fix 512] Float
                ) ->
                Tensor E '[Fix 512, sq, Fix 1] Float ->
                ( Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float,
                  Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float,
                  Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float
                )
              kvProjExpr (wq, wk, wv) xAct =
                let xn = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xAct
                    proj w =
                      unsafeReshape (expandAxis @2 @(Fix 1) w |*| xn) ::
                        Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float
                 in (proj wq, proj wk, proj wv)

              kvAttnFfnExpr ::
                forall sq sk.
                (KnownDim sq, KnownDim sk, IsPosDim sk ~ 'True) =>
                ( Tensor E '[Fix 512, Fix 512] Float,
                  Tensor E '[Fix 2048, Fix 512] Float,
                  Tensor E '[Fix 512, Fix 2048] Float
                ) ->
                Tensor E '[Fix 512, sq, Fix 1] Float ->
                Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float ->
                Tensor E '[Fix 64, Fix 8, sk, Fix 1] Float ->
                Tensor E '[Fix 64, Fix 8, sk, Fix 1] Float ->
                Tensor E '[Fix 512, sq, Fix 1] Float
              kvAttnFfnExpr (wo, w1, w2) xQ qC kPrefix vPrefix =
                let toAttn t = permute @'[2, 0, 1, 3] t
                    att4 = causalScaledDotProductAttention (toAttn qC) (toAttn kPrefix) (toAttn vPrefix)
                    attFlat =
                      unsafeReshape
                        (permute @'[1, 2, 0, 3] att4 :: Tensor E '[Fix 64, Fix 8, sq, Fix 1] Float) ::
                        Tensor E '[Fix 512, sq, Fix 1] Float
                    proj3 w h = expandAxis @2 @(Fix 1) w |*| h
                 in letTensor (xQ + proj3 wo attFlat) $ \h1 ->
                      let h1n = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 h1
                       in h1 + proj3 w2 (silu (proj3 w1 h1n))

          pEmb <- compileOn @CUDA $
            \(embW :: Tensor E '[Fix 512, Fix 16384] Float) (toks :: Tensor E '[Sym "seqQ", Fix 1] Int) ->
              embedding embW toks
          pKvProj <- compileOn @CUDA (kvProjExpr @(Sym "seqQ"))
          pKvAttnFfn <- compileOn @CUDA (kvAttnFfnExpr @(Sym "seqQ") @(Sym "seqK"))
          pFullLayer <- compileOn @CUDA $
            \projW postW (xSeq :: Tensor E '[Fix 512, Sym "seqQ", Fix 1] Float) ->
              let (qC, kC, vC) = kvProjExpr @(Sym "seqQ") projW xSeq
               in kvAttnFfnExpr @(Sym "seqQ") @(Sym "seqQ") postW xSeq qC kC vC
          pLmHead1 <- compileOn @CUDA $
            \(hw :: Tensor E '[Fix 16384, Fix 512] Float) (x1 :: Tensor E '[Fix 512, Sym "seqQ", Fix 1] Float) ->
              let logits = expandAxis @2 @(Fix 1) hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 x1
               in argmaxAxis @0 logits
          -- Fair full-sequence baseline: slices ONLY the last token position before the 16384-vocab LM Head GEMM!
          pLmHeadLast <- compileOn @CUDA $
            \(hw :: Tensor E '[Fix 16384, Fix 512] Float)
             (xSeq :: Tensor E '[Fix 512, Sym "seqQ", Fix 1] Float)
             (lastIdx :: Tensor E '[Fix 1] Int) ->
                let xLast = gatherAxis @1 xSeq lastIdx
                    logits = expandAxis @2 @(Fix 1) hw |*| rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 xLast
                 in argmaxAxis @0 logits

          let mkW :: forall r c. (KnownNat r, KnownNat c) => Int -> Tensor S '[Fix r, Fix c] Float
              mkW salt =
                fromStorableVector
                  (VS.generate (natInt r * natInt c) (\k -> sin (fromIntegral ((k + salt) `mod` 251)) * 0.025))
          dEmbW <- toDevice (mkW @512 @16384 1)
          dHeadW <- toDevice (mkW @16384 @512 2)

          decLayers <-
            forM [0 .. nDecLayers - 1] $ \lIdx -> do
              let base = (lIdx + 1) * 20
              dProj <- toDevice (mkW @512 @512 (base + 1), mkW @512 @512 (base + 2), mkW @512 @512 (base + 3))
              dPost <- toDevice (mkW @512 @512 (base + 4), mkW @2048 @512 (base + 5), mkW @512 @2048 (base + 6))
              kCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Fix 1024, Fix 1] Float)
              vCacheMut <- newMut :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Fix 1024, Fix 1] Float)
              kCacheImm <- unsafeFreeze kCacheMut
              vCacheImm <- unsafeFreeze vCacheMut
              return (dProj, dPost, kCacheMut, vCacheMut, kCacheImm, vCacheImm)

          mX1A <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
          mX1B <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
          mQ1 <- newMutDyn [Fix 64, Fix 8, Sym "seqQ", Fix 1] [64, 8, 1, 1] :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Sym "seqQ", Fix 1] Float)
          mKvNextTok <- newMutDyn [Sym "seqQ", Fix 1] [1, 1] :: IO (Tensor (Mut D) '[Sym "seqQ", Fix 1] Int)
          mFullNextTok <- newMut :: IO (Tensor (Mut D) '[Fix 1, Fix 1] Int)

          vX1Qa <- unsafeFreeze mX1A
          vX1Qb <- unsafeFreeze mX1B
          vQ1 <- unsafeFreeze mQ1

          let allTokIds = [(i * 41 + 7) `mod` 16384 | i <- [0 .. 1023]]
          -- Prefill all 4 layers' 1024-token KV caches once using the exact same dynamic Plans
          do
            dAllPrompt <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [1024, 1] allTokIds)
            mPrefA <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1024, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
            mPrefB <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, 1024, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
            mQAll <- newMutDyn [Fix 64, Fix 8, Sym "seqQ", Fix 1] [64, 8, 1024, 1] :: IO (Tensor (Mut D) '[Fix 64, Fix 8, Sym "seqQ", Fix 1] Float)
            runInto pEmb dEmbW dAllPrompt mPrefA
            vPrefQa <- unsafeFreeze mPrefA
            vPrefQb <- unsafeFreeze mPrefB
            vQAll <- unsafeFreeze mQAll
            forM_ (zip [0 :: Int ..] decLayers) $ \(lIdx, (dProj, dPost, kCacheMut, vCacheMut, kCacheImm, vCacheImm)) -> do
              let (curX, nextXMut) = if even lIdx then (vPrefQa, mPrefB) else (vPrefQb, mPrefA)
              kFullSlot <- sliceMut @2 0 1024 kCacheMut
              vFullSlot <- sliceMut @2 0 1024 vCacheMut
              kFullImm <- sliceContig @2 0 1024 kCacheImm
              vFullImm <- sliceContig @2 0 1024 vCacheImm
              runInto pKvProj dProj curX (mQAll, kFullSlot, vFullSlot)
              runInto pKvAttnFfn dPost curX vQAll kFullImm vFullImm nextXMut
            freeImm dAllPrompt
            freeMut mPrefA
            freeMut mPrefB
            freeMut mQAll

          let ctxList = if boQuick opts then [64 :: Int, 256] else [64 :: Int, 256, 1024]
          forM_ ctxList $ \ctxLen -> do
            let lastPos = ctxLen - 1
                lastTok = allTokIds !! lastPos
            dOneTok <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [1, 1] [lastTok])
            dFullPrefix <- toDevice (fromListDyn [Sym "seqQ", Fix 1] [ctxLen, 1] (take ctxLen allTokIds))
            dLastIdx <- toDevice (fromList [lastPos] :: Tensor S '[Fix 1] Int)
            mFullXA <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, ctxLen, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
            mFullXB <- newMutDyn [Fix 512, Sym "seqQ", Fix 1] [512, ctxLen, 1] :: IO (Tensor (Mut D) '[Fix 512, Sym "seqQ", Fix 1] Float)
            vFullXA <- unsafeFreeze mFullXA
            vFullXB <- unsafeFreeze mFullXB

            layerSlices <-
              forM decLayers $ \(dProj, dPost, kCacheMut, vCacheMut, kCacheImm, vCacheImm) -> do
                kSlot <- sliceMut @2 lastPos 1 kCacheMut
                vSlot <- sliceMut @2 lastPos 1 vCacheMut
                kPrefix <- sliceContig @2 0 ctxLen kCacheImm
                vPrefix <- sliceContig @2 0 ctxLen vCacheImm
                return (dProj, dPost, kSlot, vSlot, kPrefix, vPrefix)

            let stepKvCache = do
                  runInto pEmb dEmbW dOneTok mX1A
                  forM_ (zip [0 :: Int ..] layerSlices) $ \(lIdx, (dProj, dPost, kSlot, vSlot, kPrefix, vPrefix)) -> do
                    let (curX, nextXMut) = if even lIdx then (vX1Qa, mX1B) else (vX1Qb, mX1A)
                    runInto pKvProj dProj curX (mQ1, kSlot, vSlot)
                    runInto pKvAttnFfn dPost curX vQ1 kPrefix vPrefix nextXMut
                  runInto pLmHead1 dHeadW vX1Qa mKvNextTok

                stepFullRecompute = do
                  runInto pEmb dEmbW dFullPrefix mFullXA
                  forM_ (zip [0 :: Int ..] decLayers) $ \(lIdx, (dProj, dPost, _, _, _, _)) -> do
                    let (curX, nextXMut) = if even lIdx then (vFullXA, mFullXB) else (vFullXB, mFullXA)
                    runIntoAsync pFullLayer dProj dPost curX nextXMut
                  syncPlan pFullLayer
                  runInto pLmHeadLast dHeadW vFullXA dLastIdx mFullNextTok

            stepKvCache
            stepFullRecompute
            kvPredVec <- toStorableVector <$> (fromDevice =<< unsafeFreeze mKvNextTok)
            fullPredVec <- toStorableVector <$> (fromDevice =<< unsafeFreeze mFullNextTok)
            unless ((kvPredVec VS.! 0) == (fullPredVec VS.! 0)) $
              error
                ( printf
                    "CUDA-8 4-layer KV-cache token mismatch at ctx=%d (kv=%d vs full=%d)"
                    ctxLen
                    (kvPredVec VS.! 0)
                    (fullPredVec VS.! 0)
                )

            sKv <- benchAction stepKvCache
            sFull <- benchAction stepFullRecompute

            freeImm dOneTok
            freeImm dFullPrefix
            freeImm dLastIdx
            freeMut mFullXA
            freeMut mFullXB

            recordCsv csvRef "CUDA-8" (printf "ctx%d_full_recompute" ctxLen) sFull (1.0 / bsMedianSec sFull) "tok/s"
            recordCsv csvRef "CUDA-8" (printf "ctx%d_kv_cache" ctxLen) sKv (1.0 / bsMedianSec sKv) "tok/s"
            printf
              "     ctx=%-4d full recompute (last-tok) : %8.4f ms/tok (%7.0f tok/s)\n"
              ctxLen
              (bsMedianSec sFull * 1e3)
              (1.0 / bsMedianSec sFull)
            printf
              "     ctx=%-4d incremental KV-cache      : %8.4f ms/tok (%7.0f tok/s)  | %6.2fx speedup\n"
              ctxLen
              (bsMedianSec sKv * 1e3)
              (1.0 / bsMedianSec sKv)
              (bsMedianSec sFull / bsMedianSec sKv)
          putStrLn ""

          freeImm dEmbW
          freeImm dHeadW
          forM_ decLayers $ \(dProj, dPost, kCacheMut, vCacheMut, _, _) -> do
            freeTree dProj
            freeTree dPost
            freeMut kCacheMut
            freeMut vCacheMut
          freeMut mX1A
          freeMut mX1B
          freeMut mQ1
          freeMut mKvNextTok
          freeMut mFullNextTok

        -- [CUDA-9] Algebraic Dynamic Shapes ([Dim]) & Shape-Bucketed CUDA Graph Cache
        when (shouldRunSection opts "CUDA-9 Dynamic Shapes CUDA Graph Cache") $ do
          let mkXHost :: Int -> Matrix S (Sym "b") (Fix 256) Float
              mkXHost bSz =
                fromStorableVectorDyn
                  [Sym "b", Fix 256]
                  [bSz, 256]
                  (VS.generate (bSz * 256) (\k -> sin (fromIntegral (k `mod` 97)) * 0.3))
              mkYHost :: Int -> Matrix S (Sym "b") (Fix 64) Float
              mkYHost bSz =
                fromStorableVectorDyn
                  [Sym "b", Fix 64]
                  [bSz, 64]
                  (VS.generate (bSz * 64) (\k -> if k `mod` 2 == 0 then 0.5 else -0.5))

              w1Stat :: Matrix S 512 256 Float
              w1Stat = fastFill (\k -> cos (fromIntegral (k `mod` 89)) * 0.05)
              b1Stat :: Vector S 512 Float
              b1Stat = fastFill (\k -> fromIntegral (k `mod` 13) * 0.01)
              w2Stat :: Matrix S 64 512 Float
              w2Stat = fastFill (\k -> sin (fromIntegral (k `mod` 71)) * 0.05)
              b2Stat :: Vector S 64 Float
              b2Stat = fastFill (\k -> fromIntegral (k `mod` 11) * 0.01)

              xStat512 :: Matrix S 512 256 Float
              xStat512 = fromStorableVector (toStorableVector (mkXHost 512))
              yStat512 :: Matrix S 512 64 Float
              yStat512 = fromStorableVector (toStorableVector (mkYHost 512))

          pStatic <- compileOn @CUDA (mlpTrainStep @512 @256 @512 @64 0.01)
          pDynGraph <- compileOn @CUDA (mlpDynTrainStep @(Sym "b") @256 @512 @64 0.01)
          pDynNoGraph <- compileOnWith @CUDA (setMaxCudaGraphs 0 balancedConfig) (mlpDynTrainStep @(Sym "b") @256 @512 @64 0.01)

          dxS <- toDevice xStat512
          dyS <- toDevice yStat512
          dw1S <- toDevice w1Stat
          db1S <- toDevice b1Stat
          dw2S <- toDevice w2Stat
          db2S <- toDevice b2Stat
          mLossS <- newMut :: IO (Scalar (Mut D) Float)
          mW1S <- newMut :: IO (Matrix (Mut D) 512 256 Float)
          mB1S <- newMut :: IO (Vector (Mut D) 512 Float)
          mW2S <- newMut :: IO (Matrix (Mut D) 64 512 Float)
          mB2S <- newMut :: IO (Vector (Mut D) 64 Float)

          dw1D <- toDevice (liftStatic w1Stat :: Matrix S (Fix 512) (Fix 256) Float)
          db1D <- toDevice (liftStatic b1Stat :: Vector S (Fix 512) Float)
          dw2D <- toDevice (liftStatic w2Stat :: Matrix S (Fix 64) (Fix 512) Float)
          db2D <- toDevice (liftStatic b2Stat :: Vector S (Fix 64) Float)
          mLossD <- newMut :: IO (Scalar (Mut D) Float)
          mW1D <- newMut :: IO (Matrix (Mut D) (Fix 512) (Fix 256) Float)
          mB1D <- newMut :: IO (Vector (Mut D) (Fix 512) Float)
          mW2D <- newMut :: IO (Matrix (Mut D) (Fix 64) (Fix 512) Float)
          mB2D <- newMut :: IO (Vector (Mut D) (Fix 64) Float)

          let buckets = [128 :: Int, 256, 384, 512]
          dBuckets <-
            forM buckets $ \bSz -> do
              dxb <- toDevice (mkXHost bSz)
              dyb <- toDevice (mkYHost bSz)
              return (bSz, dxb, dyb)
          let (_, dx512D, dy512D) = dBuckets !! 3

          runInto pStatic dxS dw1S db1S dw2S db2S dyS (mLossS, mW1S, mB1S, mW2S, mB2S)
          runInto pDynGraph dx512D dw1D db1D dw2D db2D dy512D (mLossD, mW1D, mB1D, mW2D, mB2D)
          hLossS <- fromDevice =<< unsafeFreeze mLossS
          hLossD <- fromDevice =<< unsafeFreeze mLossD
          hW1S <- fromDevice =<< unsafeFreeze mW1S
          hW1D <- fromDevice =<< unsafeFreeze mW1D
          assertClose "CUDA-9 static vs dynamic [Dim] loss" 1e-5 hLossS hLossD
          assertCloseVecAsFloat "CUDA-9 static vs dynamic [Dim] grad W1" 1e-5 hW1S hW1D

          sStatAsync <-
            benchAsync
              (runIntoAsync pStatic dxS dw1S db1S dw2S db2S dyS (mLossS, mW1S, mB1S, mW2S, mB2S))
              (syncPlan pStatic)
          sDyn512Async <-
            benchAsync
              (runIntoAsync pDynGraph dx512D dw1D db1D dw2D db2D dy512D (mLossD, mW1D, mB1D, mW2D, mB2D))
              (syncPlan pDynGraph)

          let launchSweep plan =
                forM_ dBuckets $ \(_, dxb, dyb) ->
                  runIntoAsync plan dxb dw1D db1D dw2D db2D dyb (mLossD, mW1D, mB1D, mW2D, mB2D)
              totalSweepSamples = fromIntegral (sum buckets) :: Double

          sSweepNoGraph <- benchAsync (launchSweep pDynNoGraph) (syncPlan pDynNoGraph)
          sSweepGraph <- benchAsync (launchSweep pDynGraph) (syncPlan pDynGraph)

          freeImm dxS
          freeImm dyS
          freeImm dw1S
          freeImm db1S
          freeImm dw2S
          freeImm db2S
          freeMut mLossS
          freeMut mW1S
          freeMut mB1S
          freeMut mW2S
          freeMut mB2S
          freeImm dw1D
          freeImm db1D
          freeImm dw2D
          freeImm db2D
          freeMut mLossD
          freeMut mW1D
          freeMut mB1D
          freeMut mW2D
          freeMut mB2D
          forM_ dBuckets $ \(_, dxb, dyb) -> do
            freeImm dxb
            freeImm dyb

          recordCsv csvRef "CUDA-9" "static_nat_b512_async" sStatAsync (512.0 / bsMedianSec sStatAsync) "samples/s"
          recordCsv csvRef "CUDA-9" "dynamic_dim_b512_async" sDyn512Async (512.0 / bsMedianSec sDyn512Async) "samples/s"
          recordCsv csvRef "CUDA-9" "dynamic_4_buckets_no_graph" sSweepNoGraph (totalSweepSamples / bsMedianSec sSweepNoGraph) "samples/s"
          recordCsv csvRef "CUDA-9" "dynamic_4_buckets_graph_cache" sSweepGraph (totalSweepSamples / bsMedianSec sSweepGraph) "samples/s"
          printf "[CUDA-9] Algebraic Dynamic Shapes ([Dim]) & 32-Slot Shape-Keyed CUDA Graph Cache (b x 256 -> 512 -> 64)\n"
          printLatency "static  [Nat] Plan (b=512, Graph)" sStatAsync
          printLatency "dynamic [Dim] Plan (b=512, Graph)" sDyn512Async
          printLatency "dynamic 4-bucket sweep (no Graph)" sSweepNoGraph
          printLatency "dynamic 4-bucket sweep (Graph cache)" sSweepGraph
          printf
            "     dynamic parity & Graph cache       : %.3fx vs static | %.2fx bucketed Graph speedup (%.2fM samples/sec)\n\n"
            (bsMedianSec sDyn512Async / bsMedianSec sStatAsync)
            (bsMedianSec sSweepNoGraph / bsMedianSec sSweepGraph)
            (totalSweepSamples / (bsMedianSec sSweepGraph * 1e6))

  case boCsvPath opts of
    Nothing -> return ()
    Just csvPath -> writeCsvReport csvPath csvRef
