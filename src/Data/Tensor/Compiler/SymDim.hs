{-# LANGUAGE OrPatterns #-}

-- | Algebraic Dimension System: canonical multivariate polynomial ring
-- @Z[d_0, d_1, ...]@ over runtime symbolic dimension parameters (with floor-division
-- atoms), Taylor-shift positivity solver, exact Euclidean polynomial division,
-- and @size_t@-safe C99/CUDA expression emission.
module Data.Tensor.Compiler.SymDim
  ( -- * Symbolic Dimension Identifiers & Variables
    DimId (..),
    DimVar (..),
    DimParam (..),
    DimAtom (..),
    Monomial (..),
    SymDim (..),

    -- * Smart Constructors & Queries
    sdConst,
    sdVar,
    sdParam,
    sdDiv,
    sdAsConst,
    sdToIntOrErr,
    sdIsZero,
    sdIsOne,
    sdFreeVars,
    sdFreeDimIds,

    -- * Decidable Positivity & Ordering (via Taylor Shift d_i = min_i + u_i)
    sdIsNonNeg,
    sdIsPos,
    sdGe,
    sdGt,
    sdLe,
    sdLt,
    sdMax1,

    -- * Exact Symbolic Division (for CuTe Layout Composition)
    quotRemSymDim,
    divExactSymDim,

    -- * Runtime Valuation Homomorphism & Cost-Model Hints
    defaultDimHint,
    evalSymDim,
    evalSymDimHint,

    -- * Pretty Printing & C99/CUDA Codegen
    prettySymDim,
    emitSymDimC,
    emitSymDimDefaultC,
  )
where

import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.IntSet (IntSet)
import qualified Data.IntSet as IS
import Data.List (intercalate)
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map

-- | Zero-indexed slot in a compiled 'Data.Tensor.Compiler.IR.Graph''s @dims@ parameter array.
newtype DimId = DimId {unDimId :: Int}
  deriving (Eq, Ord, Show)

-- | Declared runtime symbolic dimension parameter on a 'Data.Tensor.Compiler.IR.Graph'.
data DimParam = DimParam
  { dpId :: !DimId,
    dpName :: !String,
    -- | Minimum valid runtime extent (@1@ for positive @Sym@, @0@ for @Sym0@).
    dpMinVal :: !Int,
    -- | Optional characteristic size hint for cost-model heuristics.
    dpHint :: !(Maybe Int)
  }
  deriving (Eq, Ord, Show)

-- | Symbolic variable atom inside a @SymDim@ polynomial.
-- Equality and ordering are determined by 'dvId' (with internal
-- shifted dummy variables using negative IDs during Taylor-shift positivity checks).
data DimVar = DimVar
  { dvId :: !DimId,
    dvName :: !String,
    dvMinVal :: !Int
  }
  deriving (Show)

instance Eq DimVar where
  a == b = dvId a == dvId b

instance Ord DimVar where
  compare a b = compare (dvId a) (dvId b)

-- | Indeterminate in the polynomial ring: either a symbolic dimension variable
-- or an irreducible floor-quotient @floor(num / den)@.
data DimAtom
  = AtomVar !DimVar
  | AtomDiv !SymDim !SymDim
  deriving (Eq, Ord, Show)

-- | Product of 'DimAtom's raised to strictly positive integer exponents,
-- sorted in strictly ascending 'DimAtom' order. @Monomial []@ is @1@.
newtype Monomial = Monomial {unMonomial :: [(DimAtom, Int)]}
  deriving (Eq, Ord, Show)

-- | Canonical multivariate polynomial over 'DimAtom's with non-zero 'Int' coefficients.
-- Two @SymDim@ polynomials are algebraically identical in @Z[DimAtom]@ iff they are structurally '=='.
newtype SymDim = SymDim {unSymDim :: Map Monomial Int}
  deriving (Eq, Ord)

instance Show SymDim where
  show = prettySymDim

unitMono :: Monomial
unitMono = Monomial []

-- | Lift an 'Int' constant into @SymDim@.
{-# INLINE sdConst #-}
sdConst :: Int -> SymDim
sdConst 0 = SymDim Map.empty
sdConst c = SymDim (Map.singleton unitMono c)

-- | Construct a symbolic dimension variable polynomial.
sdVar :: DimVar -> SymDim
sdVar dv = SymDim (Map.singleton (Monomial [(AtomVar dv, 1)]) 1)

-- | Construct a @SymDim@ from a declared @DimParam@.
sdParam :: DimParam -> SymDim
sdParam dp = sdVar (DimVar (dpId dp) (dpName dp) (dpMinVal dp))

-- | Extract constant 'Int' iff the polynomial has degree 0.
{-# INLINE sdAsConst #-}
sdAsConst :: SymDim -> Maybe Int
sdAsConst (SymDim mp)
  | Map.null mp = Just 0
  | Map.size mp == 1 = Map.lookup unitMono mp
  | otherwise = Nothing

-- | Extract constant 'Int' or fail with a descriptive internal compiler error.
sdToIntOrErr :: String -> SymDim -> Int
sdToIntOrErr caller sd = case sdAsConst sd of
  Just n -> n
  Nothing -> error (caller ++ ": expected static constant SymDim, got symbolic " ++ prettySymDim sd)

-- | True iff the polynomial is identically @0@.
{-# INLINE sdIsZero #-}
sdIsZero :: SymDim -> Bool
sdIsZero (SymDim mp) = Map.null mp

-- | True iff the polynomial is identically @1@.
{-# INLINE sdIsOne #-}
sdIsOne :: SymDim -> Bool
sdIsOne sd = sdAsConst sd == Just 1

mulMonomial :: Monomial -> Monomial -> Monomial
mulMonomial (Monomial as0) (Monomial bs0) = Monomial (merge as0 bs0)
  where
    merge [] ys = ys
    merge xs [] = xs
    merge ((a, ea) : xs) ((b, eb) : ys) = case compare a b of
      LT -> (a, ea) : merge xs ((b, eb) : ys)
      GT -> (b, eb) : merge ((a, ea) : xs) ys
      EQ ->
        let e = ea + eb
         in if e == 0 then merge xs ys else (a, e) : merge xs ys

addSymDim :: SymDim -> SymDim -> SymDim
addSymDim (SymDim a) (SymDim b) =
  SymDim (Map.filter (/= 0) (Map.unionWith (+) a b))

negSymDim :: SymDim -> SymDim
negSymDim (SymDim a) = SymDim (Map.map negate a)

mulSymDim :: SymDim -> SymDim -> SymDim
mulSymDim (SymDim a) (SymDim b)
  | Map.null a || Map.null b = SymDim Map.empty
  | otherwise =
      SymDim $
        Map.filter (/= 0) $
          Map.fromListWith
            (+)
            [ (mulMonomial ma mb, ca * cb)
            | (ma, ca) <- Map.toList a,
              (mb, cb) <- Map.toList b
            ]

instance Num SymDim where
  (+) = addSymDim
  (-) a b = addSymDim a (negSymDim b)
  (*) = mulSymDim
  negate = negSymDim
  abs s
    | sdIsNonNeg s = s
    | sdIsNonNeg (negSymDim s) = negSymDim s
    | otherwise = s
  signum s
    | sdIsZero s = 0
    | sdIsPos s = 1
    | sdIsPos (negSymDim s) = -1
    | otherwise = 1
  fromInteger = sdConst . fromInteger

-- | Symbolic floor division @floor(a / b)@ with constant folding and exact factor cancellation.
sdDiv :: SymDim -> SymDim -> SymDim
sdDiv a b
  | sdIsZero b = error "SymDim.sdDiv: division by zero"
  | sdIsZero a = 0
  | sdIsOne b = a
  | a == b = 1
  | Just ca <- sdAsConst a,
    Just cb <- sdAsConst b =
      sdConst (ca `div` cb)
  | Just (q, r) <- quotRemSymDim a b,
    sdIsZero r =
      q
  | otherwise = SymDim (Map.singleton (Monomial [(AtomDiv a b, 1)]) 1)

-- | Collect all symbolic @DimVar@ variables referenced in a @SymDim@ (including inside 'AtomDiv').
sdFreeVars :: SymDim -> [DimVar]
sdFreeVars = IM.elems . go IM.empty
  where
    go acc (SymDim mp) =
      foldl'
        ( \m (Monomial atoms, _) ->
            foldl' collectAtom m atoms
        )
        acc
        (Map.toList mp)
    collectAtom m (AtomVar dv, _)
      | unDimId (dvId dv) >= 0 = IM.insert (unDimId (dvId dv)) dv m
      | otherwise = m
    collectAtom m (AtomDiv p q, _) = go (go m p) q

-- | Set of raw 'DimId' slot indices referenced in a @SymDim@.
sdFreeDimIds :: SymDim -> IntSet
sdFreeDimIds = IS.fromList . map (unDimId . dvId) . sdFreeVars

-- ============================================================================
-- Decidable Positivity & Ordering via Taylor Shift (d_i = minVal_i + u_i)
-- ============================================================================

atomMinVal :: DimAtom -> Int
atomMinVal (AtomVar dv) = max 0 (dvMinVal dv)
atomMinVal (AtomDiv num den)
  | sdIsPos den && sdIsNonNeg (num - den) = 1
  | otherwise = 0

-- | Substitute every indeterminate @x@ with @minVal(x) + x'@ where @x' >= 0@.
-- If all resulting polynomial coefficients are @>= 0@, the original polynomial
-- is guaranteed @>= 0@ for all valid runtime dimension assignments.
shiftToNonNeg :: SymDim -> SymDim
shiftToNonNeg (SymDim mp) =
  Map.foldlWithKey'
    ( \acc (Monomial factors) coeff ->
        let shiftedTerm =
              foldl'
                (\prod (atom, expo) -> prod * powSymDim (shiftAtom atom) expo)
                (sdConst coeff)
                factors
         in acc + shiftedTerm
    )
    0
    mp
  where
    shiftAtom atom =
      let lo = atomMinVal atom
          zeroBasedAtom = case atom of
            AtomVar dv
              | unDimId (dvId dv) < 0 -> AtomVar dv
              | otherwise -> AtomVar (DimVar (DimId (-1 - unDimId (dvId dv))) (dvName dv ++ "'") 0)
            AtomDiv _ _ -> atom
          uPoly = SymDim (Map.singleton (Monomial [(zeroBasedAtom, 1)]) 1)
       in sdConst lo + uPoly

    powSymDim _ 0 = 1
    powSymDim base 1 = base
    powSymDim base k =
      let half = powSymDim base (k `quot` 2)
          sq = half * half
       in if even k then sq else sq * base

-- | True when @p >= 0@ holds universally across all valid runtime dimensions.
sdIsNonNeg :: SymDim -> Bool
sdIsNonNeg p = case sdAsConst p of
  Just c -> c >= 0
  Nothing ->
    let SymDim q = shiftToNonNeg p
     in all (> 0) (Map.elems q)

-- | True when @p > 0@ holds universally across all valid runtime dimensions.
sdIsPos :: SymDim -> Bool
sdIsPos p = case sdAsConst p of
  Just c -> c > 0
  Nothing ->
    let SymDim q = shiftToNonNeg p
     in Map.findWithDefault 0 unitMono q > 0 && all (> 0) (Map.elems q)

-- | True when @a >= b@ holds universally across all valid runtime dimensions.
{-# INLINE sdGe #-}
sdGe :: SymDim -> SymDim -> Bool
sdGe a b = sdIsNonNeg (a - b)

-- | True when @a > b@ holds universally across all valid runtime dimensions.
{-# INLINE sdGt #-}
sdGt :: SymDim -> SymDim -> Bool
sdGt a b = sdIsPos (a - b)

-- | True when @a <= b@ holds universally across all valid runtime dimensions.
{-# INLINE sdLe #-}
sdLe :: SymDim -> SymDim -> Bool
sdLe a b = sdIsNonNeg (b - a)

-- | True when @a < b@ holds universally across all valid runtime dimensions.
{-# INLINE sdLt #-}
sdLt :: SymDim -> SymDim -> Bool
sdLt a b = sdIsPos (b - a)

-- | Symbolic @max(1, x)@ used for BLAS leading dimensions (@lda >= max(1, rows)@).
sdMax1 :: SymDim -> SymDim
sdMax1 x
  | sdGe x 1 = x
  | sdIsZero x = 1
  | otherwise = x

-- ============================================================================
-- Exact Symbolic Polynomial Division (Supporting CuTe Layout Composition)
-- ============================================================================

divideMonomial :: Monomial -> Monomial -> Maybe Monomial
divideMonomial (Monomial num0) (Monomial den0) = Monomial <$> go num0 den0
  where
    go xs [] = Just xs
    go [] (_ : _) = Nothing
    go ((a, ea) : xs) ((b, eb) : ys) = case compare a b of
      LT -> ((a, ea) :) <$> go xs ((b, eb) : ys)
      GT -> Nothing
      EQ
        | ea < eb -> Nothing
        | ea == eb -> go xs ys
        | otherwise -> ((a, ea - eb) :) <$> go xs ys

-- | Decompose @p = q * d + r@ in @Z[DimAtom]@ for @d > 0@ such that the identity
-- holds for every runtime assignment.
quotRemSymDim :: SymDim -> SymDim -> Maybe (SymDim, SymDim)
quotRemSymDim p d
  | not (sdIsPos d) = Nothing
  | sdIsZero p = Just (0, 0)
  | sdIsOne d = Just (p, 0)
  | p == d = Just (1, 0)
  | Just cp <- sdAsConst p,
    Just cd <- sdAsConst d =
      Just (sdConst (cp `quot` cd), sdConst (cp `rem` cd))
  -- Single-monomial divisor: c_d * M_d (covers Fix n, Sym "s", 64 * Sym "s", Sym "a" * Sym "b")
  | SymDim dMap <- d,
    [(mDen, cDen)] <- Map.toList dMap,
    cDen > 0 =
      let step (qAcc, rAcc) (mNum, cNum) =
            case divideMonomial mNum mDen of
              Just mQuot ->
                let qc = cNum `quot` cDen
                    rc = cNum `rem` cDen
                    qTerm = SymDim (if qc == 0 then Map.empty else Map.singleton mQuot qc)
                    rTerm = SymDim (if rc == 0 then Map.empty else Map.singleton mNum rc)
                 in (qAcc + qTerm, rAcc + rTerm)
              Nothing ->
                (qAcc, rAcc + SymDim (Map.singleton mNum cNum))
       in Just (foldl' step (0, 0) (Map.toList (unSymDim p)))
  -- Multi-term polynomial divisor (e.g. d_seq + 2 from padAxis/concatAxis):
  -- perform bounded leading-monomial reduction steps.
  | otherwise = polyPseudoDiv (16 :: Int) 0 p d
  where
    leadTerm (SymDim mp) = Map.lookupMax mp
    polyPseudoDiv 0 qAcc rCur _ = Just (qAcc, rCur)
    polyPseudoDiv fuel qAcc rCur divPoly
      | sdIsZero rCur = Just (qAcc, 0)
      | Just (mR, cR) <- leadTerm rCur,
        Just (mD, cD) <- leadTerm divPoly,
        cD /= 0,
        Just mQ <- divideMonomial mR mD,
        cR `rem` cD == 0 =
          let qc = cR `quot` cD
              qStep = SymDim (Map.singleton mQ qc)
              rNext = rCur - qStep * divPoly
           in polyPseudoDiv (fuel - 1) (qAcc + qStep) rNext divPoly
      | otherwise = Just (qAcc, rCur)

-- | Exact symbolic quotient @p / d@ when the remainder is identically zero.
divExactSymDim :: SymDim -> SymDim -> Maybe SymDim
divExactSymDim p d = case quotRemSymDim p d of
  Just (q, r) | sdIsZero r -> Just q
  _ -> Nothing

-- ============================================================================
-- Runtime Valuation Homomorphism
-- ============================================================================

-- | Default characteristic extent (@128@) used by cost models when no explicit hint is configured.
defaultDimHint :: Int
defaultDimHint = 128

evalWithLookup :: (DimVar -> Int) -> SymDim -> Int
evalWithLookup lookupVar = evalPoly
  where
    evalPoly (SymDim mp) =
      Map.foldlWithKey'
        (\acc (Monomial atoms) coeff -> acc + coeff * product [evalAtom a ^ e | (a, e) <- atoms])
        0
        mp
    evalAtom (AtomVar dv) = lookupVar dv
    evalAtom (AtomDiv num den) =
      let dVal = evalPoly den
       in if dVal == 0
            then error "SymDim.evalAtom: runtime division by zero"
            else evalPoly num `div` dVal

-- | Evaluate a @SymDim@ under a concrete runtime dimension binding @DimId -> Int@.
evalSymDim :: IntMap Int -> SymDim -> Int
evalSymDim env =
  evalWithLookup $ \dv ->
    case IM.lookup (unDimId (dvId dv)) env of
      Just v -> v
      Nothing ->
        error $
          "SymDim.evalSymDim: unbound symbolic dimension "
            ++ dvName dv
            ++ " (slot d"
            ++ show (unDimId (dvId dv))
            ++ ")"

-- | Evaluate a @SymDim@ for cost-model / display estimation using hints or fallback.
evalSymDimHint :: IntMap Int -> Int -> SymDim -> Int
evalSymDimHint hints fallback =
  evalWithLookup $ \dv ->
    max (dvMinVal dv) (IM.findWithDefault fallback (unDimId (dvId dv)) hints)

-- ============================================================================
-- Human-Readable Pretty Printing & Safe Unsigned C99/CUDA Emission
-- ============================================================================

-- | Render a @SymDim@ polynomial as a compact human-readable algebraic string.
prettySymDim :: SymDim -> String
prettySymDim sd
  | Just c <- sdAsConst sd = show c
  | otherwise =
      let terms = Map.toAscList (unSymDim sd)
          (posTerms, negTerms) =
            ( [(m, c) | (m, c) <- terms, c > 0],
              [(m, negate c) | (m, c) <- terms, c < 0]
            )
          fmtTerm (Monomial [], c) = show c
          fmtTerm (Monomial fs, 1) = intercalate "*" (map fmtFactor fs)
          fmtTerm (Monomial fs, c) = show c ++ "*" ++ intercalate "*" (map fmtFactor fs)
          fmtFactor (a, 1) = fmtAtom a
          fmtFactor (a, e) = fmtAtom a ++ "^" ++ show e
          fmtAtom (AtomVar dv) = dvName dv
          fmtAtom (AtomDiv p q) = "(" ++ prettySymDim p ++ "/" ++ prettySymDim q ++ ")"
          posStr = intercalate " + " (map fmtTerm posTerms)
          negStr = concatMap (\t -> " - " ++ fmtTerm t) negTerms
       in if null posTerms
            then "-" ++ intercalate " - " (map fmtTerm negTerms)
            else posStr ++ negStr

-- | Emit a parenthesized C99/CUDA @size_t@ expression for a non-negative 'SymDim',
-- ordering positive terms before subtracted terms to prevent unsigned @size_t@ underflow.
emitSymDimC :: (DimId -> String) -> SymDim -> String
emitSymDimC varExpr sd
  | Just c <- sdAsConst sd =
      if c >= 0
        then show c ++ "ULL"
        else "((size_t)(" ++ show c ++ "LL))"
  | otherwise =
      let terms = Map.toAscList (unSymDim sd)
          posTerms = [(m, c) | (m, c) <- terms, c > 0]
          negTerms = [(m, negate c) | (m, c) <- terms, c < 0]
          emitTerm (Monomial [], c) = show c ++ "ULL"
          emitTerm (Monomial fs, 1) = joinMul (map emitFactor fs)
          emitTerm (Monomial fs, c) = joinMul ((show c ++ "ULL") : map emitFactor fs)
          joinMul [x] = x
          joinMul xs = "(" ++ intercalate " * " xs ++ ")"
          emitFactor (a, e) = joinMul (replicate e (emitAtom a))
          emitAtom (AtomVar dv) = varExpr (dvId dv)
          emitAtom (AtomDiv p q) = "(" ++ emitSymDimC varExpr p ++ " / " ++ emitSymDimC varExpr q ++ ")"
          posExpr = case map emitTerm posTerms of
            [] -> "0ULL"
            [p] -> p
            ps -> "(" ++ intercalate " + " ps ++ ")"
       in case map emitTerm negTerms of
            [] -> posExpr
            [n] -> "(" ++ posExpr ++ " - " ++ n ++ ")"
            ns -> "(" ++ posExpr ++ " - (" ++ intercalate " + " ns ++ "))"

-- | Default C variable naming @d0, d1, ...@ matching local @const size_t dK = dims[K];@ bindings.
emitSymDimDefaultC :: SymDim -> String
emitSymDimDefaultC = emitSymDimC (\(DimId k) -> "d" ++ show k)
