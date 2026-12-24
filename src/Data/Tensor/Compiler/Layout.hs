{-# LANGUAGE BangPatterns #-}

module Data.Tensor.Compiler.Layout
  ( Mode (..),
    Layout (..),
    MatrixLayout (..),
    BatchedMatrixLayout (..),
    colMajorStrides,
    normalizeLayout,
    emptyLayout,
    idLayout,
    scalarLayout,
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
    reduceAxisLayout,
    batchedTransposeLayout,
    layoutSize,
    isZeroSizeLayout,
    isIdentityLayout,
    isScalarLayout,
    isContiguousLayout,
    isBroadcastRow2D,
    isBroadcastCol2D,
    evalLayout,
    composeLayout,
    matchTransposeLayout,
    matchMatrixLayout,
    matchBatchedMatrixLayout,
    emitLayoutIndexC,
  )
where

import Data.List (intercalate)

-- | A single @(extent, stride)@ mode in a column-major hierarchical layout.
data Mode = Mode
  { modeExtent :: !Int,
    modeStride :: !Int
  }
  deriving (Eq, Ord, Show)

-- | First-class hierarchical affine layout (CuTe-style Layout Algebra).
-- Evaluates logical linear index @lin@ in @[0 .. layoutSize l - 1]@ via
-- mixed-radix column-major coordinate decomposition over @layModes@:
--
-- @addr(lin) = layOffset + sum_k (coord_k * stride_k)@
data Layout = Layout
  { layOffset :: !Int,
    layModes :: ![Mode]
  }
  deriving (Eq, Ord, Show)

-- | BLAS-compatible 2D matrix view descriptor.
data MatrixLayout = MatrixLayout
  { mlOffset :: !Int,
    mlTrans :: !Bool,
    mlLD :: !Int
  }
  deriving (Eq, Ord, Show)

-- | Strided-batched BLAS 3D matrix view descriptor (@m x n x batch@).
data BatchedMatrixLayout = BatchedMatrixLayout
  { bmlOffset :: !Int,
    bmlTrans :: !Bool,
    bmlLD :: !Int,
    bmlBatchStride :: !Int
  }
  deriving (Eq, Ord, Show)

-- | Column-major strides for a shape list (e.g. @[2,3,4] -> [1,2,6]@).
colMajorStrides :: [Int] -> [Int]
colMajorStrides [] = []
colMajorStrides dims = scanl (*) 1 (init dims)

emptyLayout :: Layout
emptyLayout = Layout 0 [Mode 0 0]

-- | Canonicalize a 'Layout' via the algebraic coalescing law:
--
--   * Any zero-extent mode collapses to 'emptyLayout'.
--   * Extent-1 modes carry no index information and are dropped.
--   * Adjacent zero-stride modes merge.
--   * Adjacent contiguous modes @(d0, s0), (d1, d0 * s0)@ merge into @(d0 * d1, s0)@.
normalizeLayout :: Layout -> Layout
normalizeLayout (Layout off ms)
  | any ((== 0) . modeExtent) ms = emptyLayout
  | otherwise = Layout off (coalesce ms)
  where
    coalesce [] = []
    coalesce (Mode 1 _ : rest) = coalesce rest
    coalesce (m : rest) = case coalesce rest of
      [] -> [m]
      (m2 : rest2)
        | modeStride m == 0 && modeStride m2 == 0 ->
            Mode (modeExtent m * modeExtent m2) 0 : rest2
        | modeStride m2 == modeExtent m * modeStride m ->
            Mode (modeExtent m * modeExtent m2) (modeStride m) : rest2
        | otherwise -> m : m2 : rest2

idLayout :: [Int] -> Layout
idLayout dims =
  let sz = product dims
   in if sz == 0
        then emptyLayout
        else normalizeLayout (Layout 0 [Mode sz 1])

scalarLayout :: Int -> Layout
scalarLayout sz
  | sz == 0 = emptyLayout
  | sz == 1 = Layout 0 []
  | otherwise = Layout 0 [Mode sz 0]

transposeLayout :: Int -> Int -> Layout
transposeLayout m n
  | m == 0 || n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout 0 [Mode n m, Mode m 1])

broadcastRowLayout :: Int -> Int -> Layout
broadcastRowLayout m n
  | m == 0 || n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout 0 [Mode m 0, Mode n 1])

broadcastColLayout :: Int -> Int -> Layout
broadcastColLayout m n
  | m == 0 || n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout 0 [Mode m 1, Mode n 0])

broadcastScalarLayout :: Int -> Layout
broadcastScalarLayout = scalarLayout

rowLayout :: Int -> Int -> Int -> Layout
rowLayout rowIdx m n
  | m == 0 || n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout rowIdx [Mode n m])

colLayout :: Int -> Int -> Int -> Layout
colLayout colIdx m n
  | m == 0 || n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout (colIdx * m) [Mode m 1])

diagLayout :: Int -> Layout
diagLayout n
  | n == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout 0 [Mode n (n + 1)])

-- | Layout mapping output dims @[dims !! p | p <- perm]@ into input @dims@.
permuteLayout :: [Int] -> [Int] -> Layout
permuteLayout dims perm
  | any (== 0) dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
       in normalizeLayout (Layout 0 [Mode (dims !! p) (strides !! p) | p <- perm])

-- | Zero-copy slice along @ax@ starting at @start@ with extent @len@.
sliceAxisLayout :: [Int] -> Int -> Int -> Int -> Layout
sliceAxisLayout dims ax start len
  | len == 0 || any (== 0) dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
          off = start * (strides !! ax)
          modes =
            [ Mode (if k == ax then len else d) s
            | (k, d, s) <- zip3 [0 :: Int ..] dims strides
            ]
       in normalizeLayout (Layout off modes)

-- | Insert a zero-stride broadcast mode of extent @newD@ at axis position @ax@.
expandAxisLayout :: [Int] -> Int -> Int -> Layout
expandAxisLayout srcDims ax newD
  | newD == 0 || any (== 0) srcDims = emptyLayout
  | otherwise =
      let strides = colMajorStrides srcDims
          srcModes = zipWith Mode srcDims strides
          (before, after) = splitAt ax srcModes
       in normalizeLayout (Layout 0 (before ++ [Mode newD 0] ++ after))

-- | Move axis @ax@ to mode 0 (innermost reduction index @r@) while preserving
-- the relative order of all kept axes (outer index @o@).
reduceAxisLayout :: [Int] -> Int -> Layout
reduceAxisLayout dims ax
  | any (== 0) dims = emptyLayout
  | otherwise =
      let strides = colMajorStrides dims
          redMode = Mode (dims !! ax) (strides !! ax)
          keepModes =
            [ Mode d s
            | (k, d, s) <- zip3 [0 :: Int ..] dims strides,
              k /= ax
            ]
       in normalizeLayout (Layout 0 (redMode : keepModes))

-- | Transpose axes 0 and 1 of a 2D (@batch == 1@) or 3D batched (@m x n x batch@) matrix.
batchedTransposeLayout :: Int -> Int -> Int -> Layout
batchedTransposeLayout m n batch
  | batch <= 1 = transposeLayout m n
  | m == 0 || n == 0 || batch == 0 = emptyLayout
  | otherwise = normalizeLayout (Layout 0 [Mode n m, Mode m 1, Mode batch (m * n)])

layoutSize :: Layout -> Int
layoutSize (Layout _ ms) = product (map modeExtent ms)

isZeroSizeLayout :: Layout -> Bool
isZeroSizeLayout l = layoutSize l == 0

-- | True when the layout is the contiguous zero-offset identity mapping.
isIdentityLayout :: Int -> Layout -> Bool
isIdentityLayout sz lay =
  let Layout off ms = normalizeLayout lay
   in if sz == 0
        then isZeroSizeLayout (Layout off ms)
        else off == 0 && (ms == [] && sz == 1 || ms == [Mode sz 1])

-- | True when every logical coordinate maps to the exact same physical offset.
isScalarLayout :: Layout -> Bool
isScalarLayout lay = case normalizeLayout lay of
  Layout _ [] -> True
  Layout _ [Mode _ 0] -> True
  _ -> False

-- | True when the layout accesses a contiguous slice starting at @layOffset@.
isContiguousLayout :: Int -> Layout -> Bool
isContiguousLayout sz lay =
  let Layout _ ms = normalizeLayout lay
   in sz == 0 || (ms == [] && sz == 1) || ms == [Mode sz 1]

-- | Recognizes a 2D column-major row-broadcast @[Mode m 0, Mode n 1]@ (with optional offset).
isBroadcastRow2D :: Int -> Int -> Layout -> Maybe Int
isBroadcastRow2D m n lay =
  let Layout off ms = normalizeLayout lay
   in case ms of
        [Mode d0 0, Mode d1 1] | d0 == m && d1 == n -> Just off
        _ -> Nothing

-- | Recognizes a 2D column-major col-broadcast @[Mode m 1, Mode n 0]@ (with optional offset).
isBroadcastCol2D :: Int -> Int -> Layout -> Maybe Int
isBroadcastCol2D m n lay =
  let Layout off ms = normalizeLayout lay
   in case ms of
        [Mode d0 1, Mode d1 0] | d0 == m && d1 == n -> Just off
        _ -> Nothing

-- | Reference mathematical semantics of a 'Layout' at logical linear index @lin@.
evalLayout :: Layout -> Int -> Int
evalLayout (Layout off ms) = go off ms
  where
    go !acc [] _ = acc
    go !acc [Mode _ s] !remIdx = acc + remIdx * s
    go !acc (Mode d s : rest) !remIdx =
      let !c = remIdx `rem` d
          !q = remIdx `quot` d
       in go (acc + c * s) rest q

-- | Exact algebraic composition @(inner . outer)@ in the Category of Layouts.
-- Returns @Just composed@ iff for all @i in [0 .. layoutSize outer - 1]@,
-- @evalLayout composed i == evalLayout inner (evalLayout outer i)@.
composeLayout :: Layout -> Layout -> Maybe Layout
composeLayout innerRaw outerRaw =
  let inner@(Layout offIn msIn) = normalizeLayout innerRaw
      outer@(Layout offOut msOut) = normalizeLayout outerRaw
   in if isZeroSizeLayout outer
        then Just emptyLayout
        else
          if isZeroSizeLayout inner
            then Nothing
            else case msOut of
              -- Outer is a 0-D scalar point at offOut
              [] -> Just (Layout (evalLayout inner offOut) [])
              -- Outer is a single zero-stride broadcast of point offOut
              [Mode d 0] -> Just (normalizeLayout (Layout (evalLayout inner offOut) [Mode d 0]))
              _ -> case msIn of
                -- Inner is constant (scalar)
                [] -> Just (normalizeLayout (Layout offIn [Mode (layoutSize outer) 0]))
                -- Inner is a single linear/strided mode: strictly affine, always composes!
                [Mode _ sIn] ->
                  Just $
                    normalizeLayout $
                      Layout (offIn + sIn * offOut) [Mode d (s * sIn) | Mode d s <- msOut]
                -- Multi-mode inner: try general multi-mode no-carry composition,
                -- with clean leading-mode splitting for reshape/broadcast chains.
                _ -> normalizeLayout <$> composeMulti inner offOut msOut

-- | Compose multi-mode @inner@ with @(offOut, msOut)@.
composeMulti :: Layout -> Int -> [Mode] -> Maybe Layout
composeMulti (Layout offIn msIn) offOut msOut =
  case composeNoCarry offIn msIn offOut msOut of
    Just res -> Just res
    Nothing -> composeWithSplit offIn msIn offOut msOut

-- | Exact digit-wise composition when no outer mode carries across any inner mode boundary.
composeNoCarry :: Int -> [Mode] -> Int -> [Mode] -> Maybe Layout
composeNoCarry offIn msIn offOut msOut = do
  (totalOff, totalStrides) <- go msIn offOut (map modeStride msOut)
  return (Layout (offIn + totalOff) (zipWith Mode (map modeExtent msOut) totalStrides))
  where
    extents = map modeExtent msOut

    go [] _ strides = Just (0, replicate (length strides) 0)
    go [Mode _ sIn] q strides = Just (q * sIn, map (* sIn) strides)
    go (Mode d0 s0 : restIn) q strides =
      let r0 = q `rem` d0
          q' = q `quot` d0
          sLos = map (`rem` d0) strides
          sHis = map (`quot` d0) strides
          -- Strict no-carry condition: maximum digit across all outer coords stays in [0, d0 - 1]
          maxDigit = r0 + sum (zipWith (\d sl -> (d - 1) * sl) extents sLos)
       in if r0 >= 0 && all (>= 0) sLos && maxDigit < d0
            then do
              (restOff, restStrides) <- go restIn q' sHis
              return
                ( r0 * s0 + restOff,
                  zipWith (\sl sr -> sl * s0 + sr) sLos restStrides
                )
            else Nothing

-- | Handle clean mode splitting (e.g., @reshape@ over @broadcastRow@ or @transpose@):
-- splits an outer mode that cleanly divides the inner leading extent @d0@ while
-- all remaining outer modes are multiples of @d0@.
composeWithSplit :: Int -> [Mode] -> Int -> [Mode] -> Maybe Layout
composeWithSplit offIn msIn offOut msOut = case (msIn, msOut) of
  (Mode d0 s0 : restIn, Mode d s : restOut)
    | offOut `rem` d0 == 0,
      s > 0,
      d0 `rem` s == 0,
      let q = d0 `quot` s,
      q > 1,
      d `rem` q == 0,
      all (\m -> modeStride m `rem` d0 == 0) restOut -> do
        let loMode = Mode q (s * s0)
            hiMode = Mode (d `quot` q) 1
            hiRest = [Mode dm (sm `quot` d0) | Mode dm sm <- restOut]
        Layout restOff restModes <-
          composeMulti (Layout 0 restIn) (offOut `quot` d0) (hiMode : hiRest)
        return (Layout (offIn + restOff) (loMode : restModes))
  _ -> Nothing

-- | Recognize a contiguous 2D transpose of an @origM x origN@ matrix (output shape @[origN, origM]@).
matchTransposeLayout :: Int -> Int -> Layout -> Maybe (Int, Int)
matchTransposeLayout outRows outCols lay =
  case normalizeLayout lay of
    Layout 0 [Mode d0 s0, Mode d1 1]
      | d0 == outRows && d1 == outCols && s0 == outCols ->
          Just (outCols, outRows)
    _ -> Nothing

-- | Match a 'Layout' for a logical @rows x cols@ matrix to a BLAS-compatible
-- @(offset, trans, ld)@ descriptor.
matchMatrixLayout :: Int -> Int -> Layout -> Maybe MatrixLayout
matchMatrixLayout rows cols lay
  | rows == 0 || cols == 0 = Just (MatrixLayout 0 False (max 1 rows))
  | otherwise =
      let Layout off ms = normalizeLayout lay
       in case ms of
            -- Scalar 1x1 matrix
            [] | rows == 1 && cols == 1 -> Just (MatrixLayout off False 1)
            -- Contiguous 1D (covers full contiguous rows*cols matrix, 1xN, Mx1)
            [Mode d 1]
              | d == rows * cols -> Just (MatrixLayout off False (max 1 rows))
            -- Strided row vector (1 x cols) with stride s >= 1 -> Trans with ld = s!
            [Mode d s]
              | rows == 1 && d == cols && s >= 1 -> Just (MatrixLayout off True s)
              -- Strided column vector (rows x 1) with stride 1 already matched above;
              -- general stride > 1 on column vector cannot be represented as BLAS GEMM NoTrans
            -- General 2D column-major strided matrix (e.g. submatrix slice): [Mode rows 1, Mode cols lda]
            [Mode d0 1, Mode d1 lda]
              | d0 == rows && d1 == cols && lda >= rows ->
                  Just (MatrixLayout off False lda)
            -- General 2D transposed strided matrix: [Mode rows lda, Mode cols 1]
            [Mode d0 lda, Mode d1 1]
              | d0 == rows && d1 == cols && lda >= cols ->
                  Just (MatrixLayout off True lda)
            _ -> Nothing

-- | Match a 'Layout' for a logical @rows x cols x batch@ batched matrix to a
-- strided-batched BLAS descriptor.
matchBatchedMatrixLayout :: Int -> Int -> Int -> Layout -> Maybe BatchedMatrixLayout
matchBatchedMatrixLayout rows cols batch lay
  | batch == 1 = do
      MatrixLayout off tr ld <- matchMatrixLayout rows cols lay
      return (BatchedMatrixLayout off tr ld 0)
  | rows == 0 || cols == 0 || batch == 0 =
      Just (BatchedMatrixLayout 0 False (max 1 rows) 0)
  | otherwise =
      let Layout off ms = normalizeLayout lay
       in case ms of
            -- Fully contiguous (rows * cols * batch)
            [Mode d 1]
              | d == rows * cols * batch ->
                  Just (BatchedMatrixLayout off False (max 1 rows) (rows * cols))
            -- Broadcast across batch: contiguous matrix repeated for all batches (strideB = 0)
            [Mode d 1, Mode b 0]
              | d == rows * cols && b == batch ->
                  Just (BatchedMatrixLayout off False (max 1 rows) 0)
            -- Transposed matrix broadcast across batch
            [Mode d0 lda, Mode d1 1, Mode b 0]
              | d0 == rows && d1 == cols && lda >= cols && b == batch ->
                  Just (BatchedMatrixLayout off True lda 0)
            -- Contiguous matrix with custom batch stride
            [Mode d 1, Mode b bs]
              | d == rows * cols && b == batch && bs >= 0 ->
                  Just (BatchedMatrixLayout off False (max 1 rows) bs)
            -- Strided NoTrans matrix with batch stride
            [Mode d0 1, Mode d1 lda, Mode b bs]
              | d0 == rows && d1 == cols && lda >= rows && b == batch && bs >= 0 ->
                  Just (BatchedMatrixLayout off False lda bs)
            -- Transposed matrix per batch (e.g. permute @[1, 0, 2] on [cols, rows, batch])
            [Mode d0 lda, Mode d1 1, Mode b bs]
              | d0 == rows && d1 == cols && lda >= cols && b == batch && bs >= 0 ->
                  Just (BatchedMatrixLayout off True lda bs)
            -- Special case rows == 1: [Mode cols s, Mode batch bs] -> Trans with ld = s
            [Mode d s, Mode b bs]
              | rows == 1 && d == cols && s >= 1 && b == batch && bs >= 0 ->
                  Just (BatchedMatrixLayout off True s bs)
            -- Special case cols == 1: [Mode rows 1, Mode batch bs] -> NoTrans with ld = rows
              | cols == 1 && d == rows && s == 1 && b == batch && bs >= 0 ->
                  Just (BatchedMatrixLayout off False (max 1 rows) bs)
            _ -> Nothing

-- | Emit a clean C99 / CUDA @size_t@ element offset expression for a 'Layout'
-- indexed by loop variable @idxVar@ (of type @size_t@).
emitLayoutIndexC :: String -> Layout -> String
emitLayoutIndexC idxVar lay =
  let Layout off ms = normalizeLayout lay
      offTerms = [show off ++ "ULL" | off /= 0]
      modeTerms = go 1 ms
      go _ [] = []
      go divProd [Mode _ s]
        | s == 0 = []
        | otherwise =
            let coord =
                  if divProd == 1
                    then idxVar
                    else idxVar ++ " / " ++ show divProd ++ "ULL"
             in [scaleTerm coord s]
      go divProd (Mode d s : rest) =
        let here =
              if s == 0
                then []
                else
                  let base =
                        if divProd == 1
                          then idxVar
                          else "(" ++ idxVar ++ " / " ++ show divProd ++ "ULL)"
                      coord = base ++ " % " ++ show d ++ "ULL"
                   in [scaleTerm coord s]
         in here ++ go (divProd * d) rest
      scaleTerm coord 1 = coord
      scaleTerm coord s = "(" ++ coord ++ ") * " ++ show s ++ "ULL"
   in case offTerms ++ modeTerms of
        [] -> "0ULL"
        [t] -> t
        ts -> intercalate " + " (map wrapPlus ts)
  where
    wrapPlus t
      | ' ' `elem` t = "(" ++ t ++ ")"
      | otherwise = t
