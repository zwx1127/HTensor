{-# LANGUAGE OrPatterns #-}

module Data.Tensor.Compiler.Layout
  ( Mode (..),
    IndexLayout (..),
    LayoutMorphism (..),
    MatrixLayout (..),
    BatchedMatrixLayout (..),
    colMajorStrides,
    normalizeLayout,
    emptyLayout,
    idLayout,
    constOffsetLayout,
    scalarLayout,
    layoutMorphism,
    isIdentityIso,
    composeMorphism,
    transposeLayout,
    broadcastRowLayout,
    broadcastColLayout,
    broadcastScalarLayout,
    rowLayout,
    colLayout,
    diagLayout,
    permuteLayout,
    sliceAxisLayout,
    expandAxisLayout,
    coordAxisLayout,
    reduceAxisLayout,
    batchedTransposeLayout,
    symLayoutSize,
    layoutSize,
    isZeroSizeLayout,
    isIdentityLayout,
    isScalarLayout,
    isContiguousLayout,
    isInjectiveLayout,
    isBroadcastRow2D,
    isBroadcastCol2D,
    evalLayout,
    evalLayoutWith,
    composeLayout,
    matchTransposeLayout,
    matchMatrixLayout,
    matchBatchedMatrixLayout,
    emitLayoutIndexC,
    emitLayoutIndexWithC,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.List (intercalate, sortBy)
import Data.Tensor.Compiler.SymDim

-- | A single @(extent, stride)@ mode in a column-major hierarchical algebraic layout.
data Mode = Mode
  { modeExtent :: !SymDim,
    modeStride :: !SymDim
  }
  deriving (Eq, Ord, Show)

-- | First-class hierarchical affine index layout over the 'SymDim' polynomial ring
-- (CuTe-style Algebraic Layout System).
-- Evaluates logical linear index @lin@ in @[0 .. symLayoutSize l - 1]@ via
-- mixed-radix column-major coordinate decomposition over @layModes@:
--
-- @addr(lin) = layOffset + sum_k (coord_k * stride_k)@
data IndexLayout = IndexLayout
  { layOffset :: !SymDim,
    layModes :: ![Mode]
  }
  deriving (Eq, Ord, Show)

-- | BLAS-compatible 2D matrix view descriptor (with symbolic offset and leading dimension).
data MatrixLayout = MatrixLayout
  { mlOffset :: !SymDim,
    mlTrans :: !Bool,
    mlLD :: !SymDim
  }
  deriving (Eq, Ord, Show)

-- | Strided-batched BLAS 3D matrix view descriptor (@m x n x batch@).
data BatchedMatrixLayout = BatchedMatrixLayout
  { bmlOffset :: !SymDim,
    bmlTrans :: !Bool,
    bmlLD :: !SymDim,
    bmlBatchStride :: !SymDim
  }
  deriving (Eq, Ord, Show)

-- | Column-major symbolic strides for a shape list (e.g. @[64, seq, batch] -> [1, 64, 64*seq]@).
colMajorStrides :: [SymDim] -> [SymDim]
colMajorStrides [] = []
colMajorStrides dims = scanl (*) 1 (init dims)

emptyLayout :: IndexLayout
emptyLayout = IndexLayout 0 [Mode 0 0]

-- | Canonicalize an 'IndexLayout' via the algebraic coalescing law in @Z[DimAtom]@:
--
--   * Any zero-extent mode collapses to 'emptyLayout'.
--   * Extent-1 modes carry no index information and are dropped.
--   * Adjacent zero-stride modes merge.
--   * Adjacent contiguous modes @(d0, s0), (d1, d0 * s0)@ merge into @(d0 * d1, s0)@
--     even when @d0, d1, s0@ are symbolic polynomials!
normalizeLayout :: IndexLayout -> IndexLayout
normalizeLayout (IndexLayout off ms)
  | any (sdIsZero . modeExtent) ms = emptyLayout
  | otherwise = IndexLayout off (coalesce ms)
  where
    coalesce [] = []
    coalesce (Mode d _ : rest) | sdIsOne d = coalesce rest
    coalesce (m : rest) = case coalesce rest of
      [] -> [m]
      (m2 : rest2)
        | sdIsZero (modeStride m) && sdIsZero (modeStride m2) ->
            Mode (modeExtent m * modeExtent m2) 0 : rest2
        | modeStride m2 == modeExtent m * modeStride m ->
            Mode (modeExtent m * modeExtent m2) (modeStride m) : rest2
        | otherwise -> m : m2 : rest2

idLayout :: [SymDim] -> IndexLayout
idLayout dims =
  let sz = product dims
   in if sdIsZero sz
        then emptyLayout
        else normalizeLayout (IndexLayout 0 [Mode sz 1])

constOffsetLayout :: SymDim -> SymDim -> IndexLayout
constOffsetLayout off sz
  | sdIsZero sz = emptyLayout
  | Just c <- sdAsConst sz, c < 0 = emptyLayout
  | sdIsOne sz = IndexLayout off []
  | otherwise = IndexLayout off [Mode sz 0]

scalarLayout :: SymDim -> IndexLayout
scalarLayout = constOffsetLayout 0

transposeLayout :: SymDim -> SymDim -> IndexLayout
transposeLayout m n
  | sdIsZero m || sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout 0 [Mode n m, Mode m 1])

broadcastRowLayout :: SymDim -> SymDim -> IndexLayout
broadcastRowLayout m n
  | sdIsZero m || sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout 0 [Mode m 0, Mode n 1])

broadcastColLayout :: SymDim -> SymDim -> IndexLayout
broadcastColLayout m n
  | sdIsZero m || sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout 0 [Mode m 1, Mode n 0])

broadcastScalarLayout :: SymDim -> IndexLayout
broadcastScalarLayout = scalarLayout

rowLayout :: SymDim -> SymDim -> SymDim -> IndexLayout
rowLayout rowIdx m n
  | sdIsZero m || sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout rowIdx [Mode n m])

colLayout :: SymDim -> SymDim -> SymDim -> IndexLayout
colLayout colIdx m n
  | sdIsZero m || sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout (colIdx * m) [Mode m 1])

diagLayout :: SymDim -> IndexLayout
diagLayout n
  | sdIsZero n = emptyLayout
  | otherwise = normalizeLayout (IndexLayout 0 [Mode n (n + 1)])

-- | Layout mapping output dims @[dims !! p | p <- perm]@ into input @dims@.
permuteLayout :: [SymDim] -> [Int] -> IndexLayout
permuteLayout dims perm
  | any sdIsZero dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
       in normalizeLayout (IndexLayout 0 [Mode (dims !! p) (strides !! p) | p <- perm])

-- | Zero-copy slice along @ax@ starting at @start@ with extent @len@.
sliceAxisLayout :: [SymDim] -> Int -> SymDim -> SymDim -> IndexLayout
sliceAxisLayout dims ax start len
  | sdIsZero len || any sdIsZero dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
          off = start * (strides !! ax)
          modes =
            [ Mode (if k == ax then len else d) s
            | (k, d, s) <- zip3 [0 :: Int ..] dims strides
            ]
       in normalizeLayout (IndexLayout off modes)

-- | Insert a zero-stride broadcast mode of extent @newD@ at axis position @ax@.
expandAxisLayout :: [SymDim] -> Int -> SymDim -> IndexLayout
expandAxisLayout srcDims ax newD
  | sdIsZero newD || any sdIsZero srcDims = emptyLayout
  | otherwise =
      let strides = colMajorStrides srcDims
          srcModes = zipWith Mode srcDims strides
          (before, after) = splitAt ax srcModes
       in normalizeLayout (IndexLayout 0 (before ++ [Mode newD 0] ++ after))

-- | Zero-memory coordinate layout evaluating to the 0-based coordinate @c_ax@
-- along axis @ax@ of shape @dims@ for every column-major linear index @lin@.
coordAxisLayout :: [SymDim] -> Int -> IndexLayout
coordAxisLayout dims ax
  | any sdIsZero dims = emptyLayout
  | otherwise =
      normalizeLayout $
        IndexLayout
          0
          [ Mode d (if k == ax then 1 else 0)
          | (k, d) <- zip [0 :: Int ..] dims
          ]

-- | Move axis @ax@ to mode 0 (innermost reduction index @r@) while preserving
-- the relative order of all kept axes (outer index @o@).
reduceAxisLayout :: [SymDim] -> Int -> IndexLayout
reduceAxisLayout dims ax
  | any sdIsZero dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
          redMode = Mode (dims !! ax) (strides !! ax)
          keepModes =
            [ Mode d s
            | (k, d, s) <- zip3 [0 :: Int ..] dims strides,
              k /= ax
            ]
       in normalizeLayout (IndexLayout 0 (redMode : keepModes))

-- | Transpose axes 0 and 1 of a 2D (@batch == 1@) or 3D batched (@m x n x batch@) matrix.
batchedTransposeLayout :: SymDim -> SymDim -> SymDim -> IndexLayout
batchedTransposeLayout m n batch
  | sdIsZero m || sdIsZero n || sdIsZero batch = emptyLayout
  | sdIsOne batch = transposeLayout m n
  | otherwise = normalizeLayout (IndexLayout 0 [Mode n m, Mode m 1, Mode batch (m * n)])

-- | Symbolic element count of an 'IndexLayout'.
symLayoutSize :: IndexLayout -> SymDim
symLayoutSize (IndexLayout _ ms) = product (map modeExtent ms)

-- | Concrete static element count of a constant 'IndexLayout'.
layoutSize :: IndexLayout -> Int
layoutSize = sdToIntOrErr "Data.Tensor.Compiler.Layout.layoutSize" . symLayoutSize

isZeroSizeLayout :: IndexLayout -> Bool
isZeroSizeLayout l = sdIsZero (symLayoutSize l)

-- | True when the layout is the contiguous zero-offset identity mapping of size @sz@.
isIdentityLayout :: SymDim -> IndexLayout -> Bool
isIdentityLayout sz lay =
  let IndexLayout off ms = normalizeLayout lay
   in if sdIsZero sz
        then isZeroSizeLayout (IndexLayout off ms)
        else sdIsZero off && ((null ms && sdIsOne sz) || ms == [Mode sz 1])

-- | True when every logical coordinate maps to the exact same physical offset.
isScalarLayout :: IndexLayout -> Bool
isScalarLayout lay = case normalizeLayout lay of
  IndexLayout _ [] -> True
  IndexLayout _ [Mode _ s] | sdIsZero s -> True
  _ -> False

-- | True when the layout accesses a contiguous slice starting at @layOffset@.
isContiguousLayout :: SymDim -> IndexLayout -> Bool
isContiguousLayout sz lay =
  let IndexLayout _ ms = normalizeLayout lay
   in sdIsZero sz || (null ms && sdIsOne sz) || ms == [Mode sz 1]

cmpSymStride :: SymDim -> SymDim -> Ordering
cmpSymStride a b
  | a == b = EQ
  | sdLt a b = LT
  | sdGt a b = GT
  | otherwise =
      compare (evalSymDimHint IM.empty defaultDimHint a) (evalSymDimHint IM.empty defaultDimHint b)
        <> compare a b

-- | True when the layout maps every logical index @[0 .. symLayoutSize lay - 1]@
-- injectively (with zero collisions) and strictly in-bounds into @[0 .. dstSz - 1]@
-- universally across all valid runtime dimension assignments.
-- Guarantees scatter writes through this layout are race-free on CPU and GPU.
isInjectiveLayout :: SymDim -> IndexLayout -> Bool
isInjectiveLayout dstSz layRaw =
  let lay@(IndexLayout off ms) = normalizeLayout layRaw
   in if isZeroSizeLayout lay
        then True
        else
          sdIsNonNeg off
            && all (\m -> sdIsPos (modeExtent m) && sdIsPos (modeStride m)) ms
            && checkNoOverlap 0 (sortBy (\m1 m2 -> cmpSymStride (modeStride m1) (modeStride m2)) ms)
  where
    checkNoOverlap maxReach [] = sdLt (layOffset (normalizeLayout layRaw) + maxReach) dstSz
    checkNoOverlap maxReach (Mode d s : rest)
      | not (sdGt s maxReach) = False
      | otherwise = checkNoOverlap (maxReach + (d - 1) * s) rest

-- | Recognizes a 2D column-major row-broadcast @[Mode m 0, Mode n 1]@ (with optional offset).
isBroadcastRow2D :: SymDim -> SymDim -> IndexLayout -> Maybe SymDim
isBroadcastRow2D m n lay =
  let IndexLayout off ms = normalizeLayout lay
   in case ms of
        [Mode d0 s0, Mode d1 s1]
          | sdIsZero s0 && sdIsOne s1 && d0 == m && d1 == n -> Just off
        _ -> Nothing

-- | Recognizes a 2D column-major col-broadcast @[Mode m 1, Mode n 0]@ (with optional offset).
isBroadcastCol2D :: SymDim -> SymDim -> IndexLayout -> Maybe SymDim
isBroadcastCol2D m n lay =
  let IndexLayout off ms = normalizeLayout lay
   in case ms of
        [Mode d0 s0, Mode d1 s1]
          | sdIsOne s0 && sdIsZero s1 && d0 == m && d1 == n -> Just off
        _ -> Nothing

-- | Evaluate a constant 'IndexLayout' at logical linear index @lin@.
evalLayout :: IndexLayout -> Int -> Int
evalLayout = evalLayoutWith IM.empty

-- | Reference mathematical semantics of a symbolic 'IndexLayout' under runtime
-- dimension valuation @env@ at logical linear index @lin@.
evalLayoutWith :: IntMap Int -> IndexLayout -> Int -> Int
evalLayoutWith env (IndexLayout off ms) =
  go (evalSymDim env off) [(evalSymDim env d, evalSymDim env s) | Mode d s <- ms]
  where
    go !acc [] _ = acc
    go !acc [(_, s)] !remIdx = acc + remIdx * s
    go !acc ((d, s) : rest) !remIdx =
      let !c = remIdx `rem` d
          !q = remIdx `quot` d
       in go (acc + c * s) rest q

-- | Eval an 'IndexLayout' at a symbolic scalar index when safe (used for 0-D outer point composition).
evalLayoutSymConst :: IndexLayout -> SymDim -> Maybe SymDim
evalLayoutSymConst (IndexLayout off ms) idx0 = go off ms idx0
  where
    go acc [] _ = Just acc
    go acc [Mode _ s] remIdx = Just (acc + remIdx * s)
    go acc (Mode d s : rest) remIdx = do
      (q, r) <- quotRemSymDim remIdx d
      if sdIsNonNeg r && sdLt r d
        then go (acc + r * s) rest q
        else Nothing

-- | Bounded morphism @f : [0 .. lmDom - 1] -> [0 .. lmCod - 1]@ in the
-- Category of Symbolic Index Spaces.
data LayoutMorphism = LayoutMorphism
  { lmCod :: !SymDim,
    lmDom :: !SymDim,
    lmLayout :: !IndexLayout
  }
  deriving (Eq, Ord, Show)

layoutMorphism :: SymDim -> SymDim -> IndexLayout -> LayoutMorphism
layoutMorphism cod dom lay = LayoutMorphism cod dom (normalizeLayout lay)

-- | True iff the morphism is an exact identity isomorphism (@lmDom == lmCod@ and @f(i) == i@).
isIdentityIso :: LayoutMorphism -> Bool
isIdentityIso (LayoutMorphism cod dom lay) =
  dom == cod && isIdentityLayout dom lay

-- | Categorical composition @(g . f) : A -> C@ for @g : B -> C@ and @f : A -> B@,
-- checking @lmCod f == lmDom g@ before affine layout composition.
composeMorphism :: LayoutMorphism -> LayoutMorphism -> Maybe LayoutMorphism
composeMorphism (LayoutMorphism codG domG g) (LayoutMorphism codF domF f)
  | codF == domG,
    Just gf <- composeLayout g f =
      Just (LayoutMorphism codG domF gf)
  | otherwise = Nothing

-- | Exact algebraic composition @(inner . outer)@ in the Category of Symbolic Layouts.
composeLayout :: IndexLayout -> IndexLayout -> Maybe IndexLayout
composeLayout innerRaw outerRaw =
  let inner@(IndexLayout offIn msIn) = normalizeLayout innerRaw
      outer@(IndexLayout offOut msOut) = normalizeLayout outerRaw
   in if isZeroSizeLayout outer
        then Just emptyLayout
        else
          if isZeroSizeLayout inner
            then Nothing
            else case msOut of
              [] -> do
                pt <- evalLayoutSymConst inner offOut
                return (IndexLayout pt [])
              [Mode d sOut]
                | sdIsZero sOut -> do
                    pt <- evalLayoutSymConst inner offOut
                    return (normalizeLayout (IndexLayout pt [Mode d 0]))
              _ -> case msIn of
                [] -> Just (normalizeLayout (IndexLayout offIn [Mode (symLayoutSize outer) 0]))
                [Mode _ sIn] ->
                  Just $
                    normalizeLayout $
                      IndexLayout (offIn + sIn * offOut) [Mode d (s * sIn) | Mode d s <- msOut]
                _ -> normalizeLayout <$> composeMulti inner offOut msOut

composeMulti :: IndexLayout -> SymDim -> [Mode] -> Maybe IndexLayout
composeMulti (IndexLayout offIn msIn) offOut msOut =
  case composeNoCarry offIn msIn offOut msOut of
    Just res -> Just res
    Nothing -> composeWithSplit offIn msIn offOut msOut

-- | Exact digit-wise polynomial composition when no outer mode carries across any inner mode boundary.
composeNoCarry :: SymDim -> [Mode] -> SymDim -> [Mode] -> Maybe IndexLayout
composeNoCarry offIn msIn offOut msOut = do
  (totalOff, totalStrides) <- go msIn offOut (map modeStride msOut)
  return (IndexLayout (offIn + totalOff) (zipWith Mode (map modeExtent msOut) totalStrides))
  where
    extents = map modeExtent msOut

    go [] _ strides = Just (0, replicate (length strides) 0)
    go [Mode _ sIn] q strides = Just (q * sIn, map (* sIn) strides)
    go (Mode d0 s0 : restIn) q strides = do
      (q', r0) <- quotRemSymDim q d0
      qrList <- traverse (`quotRemSymDim` d0) strides
      let sHis = map fst qrList
          sLos = map snd qrList
          -- Strict universal no-carry condition: maximum digit across all outer coords stays in [0, d0 - 1]
          maxDigit = r0 + sum (zipWith (\d sl -> (d - 1) * sl) extents sLos)
      if sdIsNonNeg r0 && all sdIsNonNeg sLos && all sdIsPos extents && sdLt maxDigit d0
        then do
          (restOff, restStrides) <- go restIn q' sHis
          return
            ( r0 * s0 + restOff,
              zipWith (\sl sr -> sl * s0 + sr) sLos restStrides
            )
        else Nothing

-- | Handle clean symbolic mode splitting (e.g. @reshape@ over @broadcastRow@ or @transpose@).
composeWithSplit :: SymDim -> [Mode] -> SymDim -> [Mode] -> Maybe IndexLayout
composeWithSplit offIn msIn offOut msOut = case (msIn, msOut) of
  (Mode d0 s0 : restIn, Mode d s : restOut)
    | Just offQuot <- divExactSymDim offOut d0,
      sdIsPos s,
      Just q <- divExactSymDim d0 s,
      sdGt q 1,
      Just dQuotQ <- divExactSymDim d q,
      Just hiRestStrides <- traverse (\m -> divExactSymDim (modeStride m) d0) restOut -> do
        let loMode = Mode q (s * s0)
            hiMode = Mode dQuotQ 1
            hiRest = zipWith (\m sm -> Mode (modeExtent m) sm) restOut hiRestStrides
        IndexLayout restOff restModes <-
          composeMulti (IndexLayout 0 restIn) offQuot (hiMode : hiRest)
        return (IndexLayout (offIn + restOff) (loMode : restModes))
  _ -> Nothing

-- | Recognize a contiguous 2D transpose of an @origM x origN@ matrix (output shape @[origN, origM]@).
matchTransposeLayout :: SymDim -> SymDim -> IndexLayout -> Maybe (SymDim, SymDim)
matchTransposeLayout outRows outCols lay =
  case normalizeLayout lay of
    IndexLayout off [Mode d0 s0, Mode d1 s1]
      | sdIsZero off && sdIsOne s1 && d0 == outRows && d1 == outCols && s0 == outCols ->
          Just (outCols, outRows)
    _ -> Nothing

-- | Match an 'IndexLayout' for a logical @rows x cols@ matrix to a BLAS-compatible
-- @(offset, trans, ld)@ descriptor.
matchMatrixLayout :: SymDim -> SymDim -> IndexLayout -> Maybe MatrixLayout
matchMatrixLayout rows cols lay
  | sdIsZero rows || sdIsZero cols = Just (MatrixLayout 0 False (sdMax1 rows))
  | otherwise =
      let IndexLayout off ms = normalizeLayout lay
       in case ms of
            [] | sdIsOne rows && sdIsOne cols -> Just (MatrixLayout off False 1)
            [Mode d s]
              | sdIsOne s && d == rows * cols -> Just (MatrixLayout off False (sdMax1 rows))
              | sdIsOne rows && d == cols && sdGe s 1 -> Just (MatrixLayout off True s)
            [Mode d0 s0, Mode d1 lda]
              | sdIsOne s0 && d0 == rows && d1 == cols && sdGe lda rows ->
                  Just (MatrixLayout off False lda)
            [Mode d0 lda, Mode d1 s1]
              | sdIsOne s1 && d0 == rows && d1 == cols && sdGe lda cols ->
                  Just (MatrixLayout off True lda)
            _ -> Nothing

-- | Match an 'IndexLayout' for a logical @rows x cols x batch@ batched matrix to a
-- strided-batched BLAS descriptor.
matchBatchedMatrixLayout :: SymDim -> SymDim -> SymDim -> IndexLayout -> Maybe BatchedMatrixLayout
matchBatchedMatrixLayout rows cols batch lay
  | sdIsOne batch = do
      MatrixLayout off tr ld <- matchMatrixLayout rows cols lay
      return (BatchedMatrixLayout off tr ld 0)
  | sdIsZero rows || sdIsZero cols || sdIsZero batch =
      Just (BatchedMatrixLayout 0 False (sdMax1 rows) 0)
  | otherwise =
      let IndexLayout off ms = normalizeLayout lay
       in case ms of
            [Mode d s]
              | sdIsOne s && d == rows * cols * batch ->
                  Just (BatchedMatrixLayout off False (sdMax1 rows) (rows * cols))
            [Mode d s, Mode b bs]
              | sdIsOne s && sdIsZero bs && d == rows * cols && b == batch ->
                  Just (BatchedMatrixLayout off False (sdMax1 rows) 0)
              | sdIsOne s && d == rows * cols && b == batch && sdGe bs 0 ->
                  Just (BatchedMatrixLayout off False (sdMax1 rows) bs)
              | sdIsOne rows && d == cols && sdGe s 1 && b == batch && sdGe bs 0 ->
                  Just (BatchedMatrixLayout off True s bs)
              | sdIsOne cols && d == rows && sdIsOne s && b == batch && sdGe bs 0 ->
                  Just (BatchedMatrixLayout off False (sdMax1 rows) bs)
            [Mode d0 lda, Mode d1 s1, Mode b bs]
              | sdIsOne s1 && sdIsZero bs && d0 == rows && d1 == cols && sdGe lda cols && b == batch ->
                  Just (BatchedMatrixLayout off True lda 0)
              | sdIsOne s1 && d0 == rows && d1 == cols && sdGe lda cols && b == batch && sdGe bs 0 ->
                  Just (BatchedMatrixLayout off True lda bs)
            [Mode d0 s0, Mode d1 lda, Mode b bs]
              | sdIsOne s0 && d0 == rows && d1 == cols && sdGe lda rows && b == batch && sdGe bs 0 ->
                  Just (BatchedMatrixLayout off False lda bs)
            _ -> Nothing

-- | Emit a clean C99 / CUDA @size_t@ element offset expression for an 'IndexLayout'
-- indexed by loop variable @idxVar@ using default @d0, d1, ...@ dimension variables.
emitLayoutIndexC :: String -> IndexLayout -> String
emitLayoutIndexC = emitLayoutIndexWithC (\(DimId k) -> "d" ++ show k)

-- | Emit a clean C99 / CUDA @size_t@ element offset expression with custom dimension variable names.
emitLayoutIndexWithC :: (DimId -> String) -> String -> IndexLayout -> String
emitLayoutIndexWithC varExpr idxVar lay =
  let IndexLayout off ms = normalizeLayout lay
      emitSD = emitSymDimC varExpr
      offTerms = [emitSD off | not (sdIsZero off)]
      modeTerms = go 1 ms
      go _ [] = []
      go divProd [Mode _ s]
        | sdIsZero s = []
        | otherwise =
            let coord =
                  if sdIsOne divProd
                    then idxVar
                    else idxVar ++ " / " ++ emitSD divProd
             in [scaleTerm coord s]
      go divProd (Mode d s : rest) =
        let here =
              if sdIsZero s
                then []
                else
                  let base =
                        if sdIsOne divProd
                          then idxVar
                          else "(" ++ idxVar ++ " / " ++ emitSD divProd ++ ")"
                      coord = base ++ " % " ++ emitSD d
                   in [scaleTerm coord s]
         in here ++ go (divProd * d) rest
      scaleTerm coord s
        | sdIsOne s = coord
        | otherwise = "(" ++ coord ++ ") * " ++ emitSD s
   in case offTerms ++ modeTerms of
        [] -> "0ULL"
        [t] -> t
        ts -> intercalate " + " (map wrapPlus ts)
  where
    wrapPlus t
      | ' ' `elem` t && not (isWrapped t) = "(" ++ t ++ ")"
      | otherwise = t
    isWrapped ('(' : rest) | not (null rest) && last rest == ')' = checkBal (0 :: Int) (init rest)
      where
        checkBal !d [] = d == 0
        checkBal !d ('(' : cs) = checkBal (d + 1) cs
        checkBal !d (')' : cs) = d > 0 && checkBal (d - 1) cs
        checkBal !d (_ : cs) = checkBal d cs
    isWrapped _ = False
