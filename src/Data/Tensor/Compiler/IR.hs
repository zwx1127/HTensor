{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Compiler.IR
  ( DType (..),
    MathFlags (..),
    strictMath,
    balancedMath,
    fastMath,
    mathFlagsLabel,
    CompileConfig (..),
    strictConfig,
    balancedConfig,
    fastConfig,
    defaultConfig,
    withMath,
    ScalarLit (..),
    TensorScalar (..),
    NodeId,
    ConstVec (..),
    constVecLength,
    AccessMode (..),
    ScalarOp (..),
    ScalarBlock (..),
    scalarBlock,
    NodeOp (..),
    IRNode (..),
    Graph (..),
    findOutputNode,
    lowerTensor,
    simplifyScalar,
    simplifyScalarBlock,
    scalarCost,
    blockCost,
    blockHasTranscendental,
    substScalar,
    substScalarWithLocals,
    collectArgs,
    collectBlockArgs,
    nodeInputs,
    remapNodeInputs,
    ScalarFeatures (..),
    graphScalarFeatures,
    cTypeName,
    cMathFn,
    cLiteral,
    cZeroLit,
    cOneLit,
    cMathHelpers,
    emitScalarCExpr,
  )
where

import Control.Monad (foldM, when)
import Control.Monad.State.Strict
import Data.Int (Int64)
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.IntSet (IntSet)
import qualified Data.IntSet as IS
import Data.List (foldl')
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic.Internal
import qualified Data.Vector.Storable as VS
import Data.Word (Word32, Word64)
import Foreign.ForeignPtr.Unsafe (unsafeForeignPtrToPtr)
import Foreign.Ptr (Ptr, castPtr)
import Foreign.Storable (Storable, sizeOf)
import GHC.Float (castDoubleToWord64, castFloatToWord32)
import GHC.TypeLits (natVal)

data DType = F32 | F64 | I64
  deriving (Eq, Ord, Show)

-- | Orthogonal floating-point optimization flags (modeled after LLVM fast-math flags).
-- All flags are @False@ in 'strictMath' and @True@ in 'fastMath'.
data MathFlags = MathFlags
  { -- | Assume floating-point arguments and results are never NaN.
    ignoreNaNs :: !Bool,
    -- | Assume floating-point arguments and results are never ±Infinity.
    ignoreInfs :: !Bool,
    -- | Treat the sign of zero (@+0.0@ vs @-0.0@) as insignificant.
    ignoreSignedZeros :: !Bool,
    -- | Allow floating-point reassociation (e.g., deterministic parallel/pairwise reductions).
    allowReassoc :: !Bool,
    -- | Allow FMA contraction (@a * b + c@).
    allowFMA :: !Bool,
    -- | Allow approximate transcendental / reciprocal math (e.g., @-freciprocal-math@ / @--use_fast_math@).
    allowApproxMath :: !Bool
  }
  deriving (Eq, Ord, Show)

-- | Strict IEEE-754 semantics: preserves NaN, Infinity, signed zero, sequential reductions, and forbids FMA contraction.
strictMath :: MathFlags
strictMath =
  MathFlags
    { ignoreNaNs = False,
      ignoreInfs = False,
      ignoreSignedZeros = False,
      allowReassoc = False,
      allowFMA = False,
      allowApproxMath = False
    }

-- | Balanced default for tensor computing: preserves NaN, Infinity, and signed zero,
-- while permitting FMA contraction and deterministic parallel/pairwise reductions.
balancedMath :: MathFlags
balancedMath =
  strictMath
    { allowReassoc = True,
      allowFMA = True
    }

-- | Maximum-throughput fast-math preset (corresponds to @-ffast-math@).
fastMath :: MathFlags
fastMath =
  MathFlags
    { ignoreNaNs = True,
      ignoreInfs = True,
      ignoreSignedZeros = True,
      allowReassoc = True,
      allowFMA = True,
      allowApproxMath = True
    }

mathFlagsLabel :: MathFlags -> String
mathFlagsLabel mf
  | mf == strictMath = "strict"
  | mf == balancedMath = "balanced"
  | mf == fastMath = "fast"
  | otherwise = show mf

-- | Pure compilation semantics configuration shared across IR optimization and backends.
data CompileConfig = CompileConfig
  { mathFlags :: !MathFlags
  }
  deriving (Eq, Ord, Show)

strictConfig :: CompileConfig
strictConfig = CompileConfig {mathFlags = strictMath}

balancedConfig :: CompileConfig
balancedConfig = CompileConfig {mathFlags = balancedMath}

fastConfig :: CompileConfig
fastConfig = CompileConfig {mathFlags = fastMath}

defaultConfig :: CompileConfig
defaultConfig = balancedConfig

withMath :: MathFlags -> CompileConfig
withMath mf = defaultConfig {mathFlags = mf}

data ScalarLit
  = LitF32 !Float
  | LitF64 !Double
  | LitI64 !Int64
  deriving (Show)

scalarLitKey :: ScalarLit -> (Int, Word64)
scalarLitKey (LitF32 x) = (0, fromIntegral (castFloatToWord32 x))
scalarLitKey (LitF64 x) = (1, castDoubleToWord64 x)
scalarLitKey (LitI64 n) = (2, fromIntegral n)

instance Eq ScalarLit where
  a == b = scalarLitKey a == scalarLitKey b

instance Ord ScalarLit where
  compare a b = compare (scalarLitKey a) (scalarLitKey b)

cTypeName :: DType -> String
cTypeName F32 = "float"
cTypeName F64 = "double"
cTypeName I64 = "int64_t"

cMathFn :: DType -> String -> String
cMathFn F32 fn = fn ++ "f"
cMathFn F64 fn = fn
cMathFn I64 fn = fn

cFloat32Lit :: Float -> String
cFloat32Lit x
  | isNaN x = "NAN"
  | isInfinite x = if x > 0 then "INFINITY" else "(-INFINITY)"
  | isNegativeZero x = "(-0.0f)"
  | otherwise = show x ++ "f"

cFloat64Lit :: Double -> String
cFloat64Lit x
  | isNaN x = "NAN"
  | isInfinite x = if x > 0 then "INFINITY" else "(-INFINITY)"
  | isNegativeZero x = "(-0.0)"
  | otherwise = show x

cInt64Lit :: Int64 -> String
cInt64Lit n
  | n == minBound = "(-9223372036854775807LL - 1LL)"
  | otherwise = show n ++ "LL"

cLiteral :: DType -> ScalarLit -> String
cLiteral F32 (LitF32 x) = cFloat32Lit x
cLiteral F64 (LitF32 x) = cFloat64Lit (realToFrac x)
cLiteral I64 (LitF32 x) = cInt64Lit (round x)
cLiteral F32 (LitF64 x) = cFloat32Lit (realToFrac x)
cLiteral F64 (LitF64 x) = cFloat64Lit x
cLiteral I64 (LitF64 x) = cInt64Lit (round x)
cLiteral F32 (LitI64 n) = cFloat32Lit (fromIntegral n)
cLiteral F64 (LitI64 n) = cFloat64Lit (fromIntegral n)
cLiteral I64 (LitI64 n) = cInt64Lit n

cZeroLit :: DType -> String
cZeroLit F32 = "0.0f"
cZeroLit F64 = "0.0"
cZeroLit I64 = "0LL"

cOneLit :: DType -> String
cOneLit F32 = "1.0f"
cOneLit F64 = "1.0"
cOneLit I64 = "1LL"

data ConstVec
  = ConstF32 !(VS.Vector Float)
  | ConstF64 !(VS.Vector Double)
  | ConstI64 !(VS.Vector Int)

instance Eq ConstVec where
  ConstF32 a == ConstF32 b =
    (VS.unsafeCast a :: VS.Vector Word32) == VS.unsafeCast b
  ConstF64 a == ConstF64 b =
    (VS.unsafeCast a :: VS.Vector Word64) == VS.unsafeCast b
  ConstI64 a == ConstI64 b = a == b
  _ == _ = False

instance Ord ConstVec where
  compare (ConstF32 a) (ConstF32 b) =
    compare (VS.unsafeCast a :: VS.Vector Word32) (VS.unsafeCast b)
  compare (ConstF32 _) _ = LT
  compare _ (ConstF32 _) = GT
  compare (ConstF64 a) (ConstF64 b) =
    compare (VS.unsafeCast a :: VS.Vector Word64) (VS.unsafeCast b)
  compare (ConstF64 _) _ = LT
  compare _ (ConstF64 _) = GT
  compare (ConstI64 a) (ConstI64 b) = compare a b

instance Show ConstVec where
  show (ConstF32 v) = "ConstF32[" ++ show (VS.length v) ++ "]"
  show (ConstF64 v) = "ConstF64[" ++ show (VS.length v) ++ "]"
  show (ConstI64 v) = "ConstI64[" ++ show (VS.length v) ++ "]"

constVecLength :: ConstVec -> Int
constVecLength (ConstF32 v) = VS.length v
constVecLength (ConstF64 v) = VS.length v
constVecLength (ConstI64 v) = VS.length v

constIdentity :: ConstVec -> (Ptr (), Int, Int, DType)
constIdentity cv = case cv of
  ConstF32 v ->
    let (fp, off, len) = VS.unsafeToForeignPtr v
     in (castPtr (unsafeForeignPtrToPtr fp), off, len, F32)
  ConstF64 v ->
    let (fp, off, len) = VS.unsafeToForeignPtr v
     in (castPtr (unsafeForeignPtrToPtr fp), off, len, F64)
  ConstI64 v ->
    let (fp, off, len) = VS.unsafeToForeignPtr v
     in (castPtr (unsafeForeignPtrToPtr fp), off, len, I64)

class (Storable e, Num e, Real e) => TensorScalar e where
  dtypeOf :: Proxy e -> DType
  toScalarLit :: e -> ScalarLit
  packConstVec :: VS.Vector e -> ConstVec

instance TensorScalar Float where
  dtypeOf _ = F32
  toScalarLit = LitF32
  packConstVec = ConstF32

instance TensorScalar Double where
  dtypeOf _ = F64
  toScalarLit = LitF64
  packConstVec = ConstF64

instance TensorScalar Int where
  dtypeOf _ =
    if sizeOf (0 :: Int) == 8
      then I64
      else error "HTensor: Int backend requires 64-bit Int (sizeOf Int == 8)"
  toScalarLit = LitI64 . fromIntegral
  packConstVec = ConstI64

type NodeId = Int

data AccessMode
  = AccessLinear
  | AccessScalar
  | AccessBroadcastRow !Int
  | AccessBroadcastCol !Int
  deriving (Eq, Ord, Show)

data ScalarOp
  = SLit !ScalarLit
  | SArg !Int
  | SLocal !Int
  | SNeg !ScalarOp
  | SAbs !ScalarOp
  | SSignum !ScalarOp
  | SAdd !ScalarOp !ScalarOp
  | SSub !ScalarOp !ScalarOp
  | SMul !ScalarOp !ScalarOp
  | SDiv !ScalarOp !ScalarOp
  | SExp !ScalarOp
  | SLog !ScalarOp
  | SSqrt !ScalarOp
  | SSin !ScalarOp
  | SCos !ScalarOp
  | STanh !ScalarOp
  | SPow !ScalarOp !ScalarOp
  | SMax !ScalarOp !ScalarOp
  | SMin !ScalarOp !ScalarOp
  deriving (Eq, Ord, Show)

-- | Ordered SSA scalar block evaluated per output element.
-- Binding @k@ (0-indexed) may only reference 'SArg' and 'SLocal' @< k@.
data ScalarBlock = ScalarBlock
  { sbBindings :: ![ScalarOp],
    sbResult :: !ScalarOp
  }
  deriving (Eq, Ord, Show)

scalarBlock :: ScalarOp -> ScalarBlock
scalarBlock = ScalarBlock []

data NodeOp
  = OpInput !Int
  | OpConst !Int
  | OpElementwise ![(NodeId, AccessMode)] !ScalarBlock
  | OpTranspose !NodeId !Int !Int
  | OpBroadcastRow !NodeId !Int !Int
  | OpBroadcastCol !NodeId !Int !Int
  | OpBroadcastScalar !NodeId !Int
  | OpReshape !NodeId
  | OpMatMul !NodeId !Bool !NodeId !Bool !Int !Int !Int
  | OpRow !NodeId !Int !Int !Int
  | OpCol !NodeId !Int !Int !Int
  | OpDiag !NodeId !Int
  | OpSumAll !NodeId !Int
  deriving (Eq, Ord, Show)

data IRNode = IRNode
  { nodeId :: !NodeId,
    nodeDims :: ![Int],
    nodeSize :: !Int,
    nodeOp :: !NodeOp
  }
  deriving (Eq, Show)

data Graph = Graph
  { gDType :: !DType,
    gNumInputs :: !Int,
    gInputShapes :: !(IntMap [Int]),
    gConsts :: ![ConstVec],
    gNodes :: ![IRNode],
    gOutput :: !NodeId
  }
  deriving (Eq, Show)

lowerExp :: (TensorScalar e) => Exp e -> ScalarBlock
lowerExp = simplifyScalarBlock strictMath . scalarBlock . go
  where
    go (ELit x) = SLit (toScalarLit x)
    go (EVar i) = SArg i
    go (ENeg a) = SNeg (go a)
    go (EAbs a) = SAbs (go a)
    go (ESignum a) = SSignum (go a)
    go (EAdd a b) = SAdd (go a) (go b)
    go (ESub a b) = SSub (go a) (go b)
    go (EMul a b) = SMul (go a) (go b)
    go (EDiv a b) = SDiv (go a) (go b)
    go (EExp a) = SExp (go a)
    go (ELog a) = SLog (go a)
    go (ESqrt a) = SSqrt (go a)
    go (ESin a) = SSin (go a)
    go (ECos a) = SCos (go a)
    go (ETanh a) = STanh (go a)
    go (EPow a b) = SPow (go a) (go b)
    go (EMax a b) = SMax (go a) (go b)
    go (EMin a b) = SMin (go a) (go b)

isAnyZeroLit :: ScalarLit -> Bool
isAnyZeroLit (LitF32 x) = x == 0
isAnyZeroLit (LitF64 x) = x == 0
isAnyZeroLit (LitI64 n) = n == 0

isPosZeroLit :: ScalarLit -> Bool
isPosZeroLit (LitF32 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitF64 x) = x == 0 && not (isNegativeZero x)
isPosZeroLit (LitI64 n) = n == 0

isNegZeroLit :: ScalarLit -> Bool
isNegZeroLit (LitF32 x) = isNegativeZero x
isNegZeroLit (LitF64 x) = isNegativeZero x
isNegZeroLit (LitI64 n) = n == 0

isIntLit :: ScalarLit -> Bool
isIntLit (LitI64 _) = True
isIntLit _ = False

isOneLit :: ScalarLit -> Bool
isOneLit (LitF32 1) = True
isOneLit (LitF64 1) = True
isOneLit (LitI64 1) = True
isOneLit _ = False

isNegOneLit :: ScalarLit -> Bool
isNegOneLit (LitF32 (-1)) = True
isNegOneLit (LitF64 (-1)) = True
isNegOneLit (LitI64 (-1)) = True
isNegOneLit _ = False

isTwoLit :: ScalarLit -> Bool
isTwoLit (LitF32 2) = True
isTwoLit (LitF64 2) = True
isTwoLit (LitI64 2) = True
isTwoLit _ = False

litOneLike :: ScalarLit -> ScalarLit
litOneLike (LitF32 _) = LitF32 1
litOneLike (LitF64 _) = LitF64 1
litOneLike (LitI64 _) = LitI64 1

cFmax :: (RealFloat a) => a -> a -> a
cFmax x y
  | isNaN x = y
  | isNaN y = x
  | x == 0 && y == 0 = if isNegativeZero x then y else x
  | otherwise = if x >= y then x else y

cFmin :: (RealFloat a) => a -> a -> a
cFmin x y
  | isNaN x = y
  | isNaN y = x
  | x == 0 && y == 0 = if isNegativeZero x then x else y
  | otherwise = if x <= y then x else y

foldUnaryLit ::
  (Float -> Float) ->
  (Double -> Double) ->
  (Int64 -> Int64) ->
  ScalarLit ->
  ScalarLit
foldUnaryLit f32 _ _ (LitF32 x) = LitF32 (f32 x)
foldUnaryLit _ f64 _ (LitF64 x) = LitF64 (f64 x)
foldUnaryLit _ _ fi (LitI64 n) = LitI64 (fi n)

foldBinLit ::
  (Float -> Float -> Float) ->
  (Double -> Double -> Double) ->
  (Int64 -> Int64 -> Int64) ->
  ScalarLit ->
  ScalarLit ->
  ScalarLit
foldBinLit f32 _ _ (LitF32 x) (LitF32 y) = LitF32 (f32 x y)
foldBinLit _ f64 _ (LitF64 x) (LitF64 y) = LitF64 (f64 x y)
foldBinLit _ _ fi (LitI64 x) (LitI64 y) = LitI64 (fi x y)
foldBinLit f32 _ _ (LitF32 x) (LitI64 y) = LitF32 (f32 x (fromIntegral y))
foldBinLit f32 _ _ (LitI64 x) (LitF32 y) = LitF32 (f32 (fromIntegral x) y)
foldBinLit _ f64 _ (LitF64 x) (LitI64 y) = LitF64 (f64 x (fromIntegral y))
foldBinLit _ f64 _ (LitI64 x) (LitF64 y) = LitF64 (f64 (fromIntegral x) y)
foldBinLit _ f64 _ (LitF32 x) (LitF64 y) = LitF64 (f64 (realToFrac x) y)
foldBinLit _ f64 _ (LitF64 x) (LitF32 y) = LitF64 (f64 x (realToFrac y))

simplifyScalar :: MathFlags -> ScalarOp -> ScalarOp
simplifyScalar mf = go
  where
    allowZeroMul = ignoreNaNs mf && ignoreInfs mf && ignoreSignedZeros mf
    allowZeroSign = ignoreSignedZeros mf
    go s = case s of
      SLit x -> SLit x
      SArg i -> SArg i
      SLocal i -> SLocal i
      SNeg a -> case go a of
        SLit x -> SLit (foldUnaryLit negate negate negate x)
        SNeg x -> x
        x -> SNeg x
      SAbs a -> case go a of
        SLit x -> SLit (foldUnaryLit abs abs abs x)
        SAbs x -> SAbs x
        x -> SAbs x
      SSignum a -> case go a of
        SLit x -> SLit (foldUnaryLit signum signum signum x)
        x -> SSignum x
      SAdd a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (+) (+) (+) x y)
        (SLit x, y) | isNegZeroLit x || (allowZeroSign && isAnyZeroLit x) -> y
        (x, SLit y) | isNegZeroLit y || (allowZeroSign && isAnyZeroLit y) -> x
        (x, SNeg y) -> go (SSub x y)
        (x, y) -> SAdd x y
      SSub a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (-) (-) (-) x y)
        (x, SLit y) | isPosZeroLit y || (allowZeroSign && isAnyZeroLit y) -> x
        (SLit x, y) | isNegZeroLit x || (allowZeroSign && isAnyZeroLit x) -> go (SNeg y)
        (x, SNeg y) -> go (SAdd x y)
        (x, y) -> SSub x y
      SMul a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit (*) (*) (*) x y)
        (SLit x, _) | (isIntLit x || allowZeroMul) && isAnyZeroLit x -> SLit x
        (_, SLit y) | (isIntLit y || allowZeroMul) && isAnyZeroLit y -> SLit y
        (SLit x, y) | isOneLit x -> y
        (x, SLit y) | isOneLit y -> x
        (SLit x, y) | isNegOneLit x -> go (SNeg y)
        (x, SLit y) | isNegOneLit y -> go (SNeg x)
        (x, y) -> SMul x y
      SDiv a b -> case (go a, go b) of
        (SLit (LitF32 x), SLit (LitF32 y)) | y /= 0 -> SLit (LitF32 (x / y))
        (SLit (LitF64 x), SLit (LitF64 y)) | y /= 0 -> SLit (LitF64 (x / y))
        (x, SLit y) | isOneLit y -> x
        (x, SLit y) | isNegOneLit y -> go (SNeg x)
        (x, y) -> SDiv x y
      SExp a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (exp x))
        SLit (LitF64 x) -> SLit (LitF64 (exp x))
        x -> SExp x
      SLog a -> case go a of
        SLit (LitF32 x) | x > 0 -> SLit (LitF32 (log x))
        SLit (LitF64 x) | x > 0 -> SLit (LitF64 (log x))
        x -> SLog x
      SSqrt a -> case go a of
        SLit (LitF32 x) | x >= 0 -> SLit (LitF32 (sqrt x))
        SLit (LitF64 x) | x >= 0 -> SLit (LitF64 (sqrt x))
        x -> SSqrt x
      SSin a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (sin x))
        SLit (LitF64 x) -> SLit (LitF64 (sin x))
        x -> SSin x
      SCos a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (cos x))
        SLit (LitF64 x) -> SLit (LitF64 (cos x))
        x -> SCos x
      STanh a -> case go a of
        SLit (LitF32 x) -> SLit (LitF32 (tanh x))
        SLit (LitF64 x) -> SLit (LitF64 (tanh x))
        x -> STanh x
      SPow a b -> case (go a, go b) of
        (SLit (LitF32 x), SLit (LitF32 y)) -> SLit (LitF32 (x ** y))
        (SLit (LitF64 x), SLit (LitF64 y)) -> SLit (LitF64 (x ** y))
        (x, SLit y) | isOneLit y -> x
        (_, SLit y) | isAnyZeroLit y -> SLit (litOneLike y)
        (x, SLit y) | isTwoLit y -> go (SMul x x)
        (x, y) -> SPow x y
      SMax a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit cFmax cFmax max x y)
        (x, y) -> SMax x y
      SMin a b -> case (go a, go b) of
        (SLit x, SLit y) -> SLit (foldBinLit cFmin cFmin min x y)
        (x, y) -> SMin x y

isAtomicScalar :: ScalarOp -> Bool
isAtomicScalar (SLit _) = True
isAtomicScalar (SArg _) = True
isAtomicScalar (SLocal _) = True
isAtomicScalar _ = False

-- | Hash-consing DAG node for local CSE inside a 'ScalarBlock'.
data DagOp
  = DLit !ScalarLit
  | DArg !Int
  | DNeg !Int
  | DAbs !Int
  | DSignum !Int
  | DAdd !Int !Int
  | DSub !Int !Int
  | DMul !Int !Int
  | DDiv !Int !Int
  | DExp !Int
  | DLog !Int
  | DSqrt !Int
  | DSin !Int
  | DCos !Int
  | DTanh !Int
  | DPow !Int !Int
  | DMax !Int !Int
  | DMin !Int !Int
  deriving (Eq, Ord)

dagChildren :: DagOp -> [Int]
dagChildren op = case op of
  DLit _ -> []
  DArg _ -> []
  DNeg a -> [a]
  DAbs a -> [a]
  DSignum a -> [a]
  DAdd a b -> [a, b]
  DSub a b -> [a, b]
  DMul a b -> [a, b]
  DDiv a b -> [a, b]
  DExp a -> [a]
  DLog a -> [a]
  DSqrt a -> [a]
  DSin a -> [a]
  DCos a -> [a]
  DTanh a -> [a]
  DPow a b -> [a, b]
  DMax a b -> [a, b]
  DMin a b -> [a, b]

isAtomicDag :: DagOp -> Bool
isAtomicDag (DLit _) = True
isAtomicDag (DArg _) = True
isAtomicDag _ = False

data DagBuild = DagBuild
  { dbNext :: !Int,
    dbNodes :: !(IntMap DagOp),
    dbCse :: !(Map DagOp Int)
  }

internDag :: DagOp -> State DagBuild Int
internDag op = do
  st <- get
  case Map.lookup op (dbCse st) of
    Just existing -> return existing
    Nothing -> do
      let i = dbNext st
      put
        st
          { dbNext = i + 1,
            dbNodes = IM.insert i op (dbNodes st),
            dbCse = Map.insert op i (dbCse st)
          }
      return i

-- | Simplify a 'ScalarBlock': algebraic folding, atomic propagation,
-- hash-consing local CSE (hoisting only shared subexpressions and non-atomic
-- 'SSignum' operands into 'SLocal' bindings), and dead-local pruning.
simplifyScalarBlock :: MathFlags -> ScalarBlock -> ScalarBlock
simplifyScalarBlock mf (ScalarBlock bs res) =
  let -- Step 1: Algebraic simplification + propagate atomic locals
      (bs1Rev, atomicEnv, _) =
        foldl'
          ( \(acc, aEnv, nextL) (oldIdx, expr) ->
              let subst' = substScalarWithLocals SArg (\k -> IM.findWithDefault (SLocal k) k aEnv) expr
                  expr' = simplifyScalar mf subst'
               in if isAtomicScalar expr'
                    then (acc, IM.insert oldIdx expr' aEnv, nextL)
                    else (expr' : acc, IM.insert oldIdx (SLocal nextL) aEnv, nextL + 1)
          )
          ([], IM.empty, 0 :: Int)
          (zip [0 :: Int ..] bs)
      bs1 = reverse bs1Rev
      res1 = simplifyScalar mf (substScalarWithLocals SArg (\k -> IM.findWithDefault (SLocal k) k atomicEnv) res)

      -- Step 2: Hash-cons into a maximal-sharing DAG
      buildAll = do
        localIds <- foldM buildBinding IM.empty (zip [0 ..] bs1)
        buildExpr localIds res1
      buildBinding env (idx, expr) = do
        did <- buildExpr env expr
        return (IM.insert idx did env)
      buildExpr env e =
        let bin ctor a b = do
              x <- buildExpr env a
              y <- buildExpr env b
              internDag (ctor x y)
         in case e of
              SLit x -> internDag (DLit x)
              SArg i -> internDag (DArg i)
              SLocal k -> return (env IM.! k)
              SNeg a -> buildExpr env a >>= internDag . DNeg
              SAbs a -> buildExpr env a >>= internDag . DAbs
              SSignum a -> buildExpr env a >>= internDag . DSignum
              SAdd a b -> bin DAdd a b
              SSub a b -> bin DSub a b
              SMul a b -> bin DMul a b
              SDiv a b -> bin DDiv a b
              SExp a -> buildExpr env a >>= internDag . DExp
              SLog a -> buildExpr env a >>= internDag . DLog
              SSqrt a -> buildExpr env a >>= internDag . DSqrt
              SSin a -> buildExpr env a >>= internDag . DSin
              SCos a -> buildExpr env a >>= internDag . DCos
              STanh a -> buildExpr env a >>= internDag . DTanh
              SPow a b -> bin DPow a b
              SMax a b -> bin DMax a b
              SMin a b -> bin DMin a b

      (rootDagId, dagSt) = runState buildAll (DagBuild 0 IM.empty Map.empty)
      dagNodes = dbNodes dagSt

      -- Step 3: Reachability + in-degree counting from rootDagId
      liveDag = collectLiveDag dagNodes rootDagId IS.empty
      (inDeg, forceHoist) =
        IS.foldl'
          ( \(deg, fh) nid ->
              let op = dagNodes IM.! nid
                  deg' = foldl' (\m c -> IM.insertWith (+) c 1 m) deg (dagChildren op)
                  fh' = case op of
                    DSignum c -> IS.insert c fh
                    _ -> fh
               in (deg', fh')
          )
          (IM.singleton rootDagId (1 :: Int), IS.empty)
          liveDag

      -- Step 4: Re-materialize live DAG into linear SSA ScalarBlock
      -- Bind a DAG node to SLocal iff it is non-atomic and (shared or forced by SSignum) and /= rootDagId.
      materialize (bindingsRev, nextLoc, exprOf) nid =
        let op = dagNodes IM.! nid
            cExpr c = exprOf IM.! c
            rebuilt = case op of
              DLit x -> SLit x
              DArg i -> SArg i
              DNeg a -> SNeg (cExpr a)
              DAbs a -> SAbs (cExpr a)
              DSignum a -> SSignum (cExpr a)
              DAdd a b -> SAdd (cExpr a) (cExpr b)
              DSub a b -> SSub (cExpr a) (cExpr b)
              DMul a b -> SMul (cExpr a) (cExpr b)
              DDiv a b -> SDiv (cExpr a) (cExpr b)
              DExp a -> SExp (cExpr a)
              DLog a -> SLog (cExpr a)
              DSqrt a -> SSqrt (cExpr a)
              DSin a -> SSin (cExpr a)
              DCos a -> SCos (cExpr a)
              DTanh a -> STanh (cExpr a)
              DPow a b -> SPow (cExpr a) (cExpr b)
              DMax a b -> SMax (cExpr a) (cExpr b)
              DMin a b -> SMin (cExpr a) (cExpr b)
            uses = IM.findWithDefault 0 nid inDeg
            shouldBind =
              nid /= rootDagId
                && not (isAtomicDag op)
                && (uses >= 2 || IS.member nid forceHoist)
         in if shouldBind
              then (rebuilt : bindingsRev, nextLoc + 1, IM.insert nid (SLocal nextLoc) exprOf)
              else (bindingsRev, nextLoc, IM.insert nid rebuilt exprOf)

      (finalBindsRev, _, finalExprOf) =
        foldl' materialize ([], 0 :: Int, IM.empty) (IS.toAscList liveDag)
   in ScalarBlock
        { sbBindings = reverse finalBindsRev,
          sbResult = finalExprOf IM.! rootDagId
        }
  where
    collectLiveDag nodes nid vis
      | IS.member nid vis = vis
      | otherwise =
          let vis' = IS.insert nid vis
           in case IM.lookup nid nodes of
                Nothing -> vis'
                Just op -> foldl' (\v c -> collectLiveDag nodes c v) vis' (dagChildren op)

scalarCost :: ScalarOp -> Int
scalarCost s = case s of
  SLit _ -> 0
  SArg _ -> 0
  SLocal _ -> 0
  SNeg a -> 1 + scalarCost a
  SAbs a -> 1 + scalarCost a
  SSignum a -> 1 + scalarCost a
  SAdd a b -> 1 + scalarCost a + scalarCost b
  SSub a b -> 1 + scalarCost a + scalarCost b
  SMul a b -> 1 + scalarCost a + scalarCost b
  SDiv a b -> 3 + scalarCost a + scalarCost b
  SExp a -> 8 + scalarCost a
  SLog a -> 8 + scalarCost a
  SSqrt a -> 4 + scalarCost a
  SSin a -> 8 + scalarCost a
  SCos a -> 8 + scalarCost a
  STanh a -> 10 + scalarCost a
  SPow a b -> 10 + scalarCost a + scalarCost b
  SMax a b -> 1 + scalarCost a + scalarCost b
  SMin a b -> 1 + scalarCost a + scalarCost b

blockCost :: ScalarBlock -> Int
blockCost (ScalarBlock bs r) = sum (map scalarCost bs) + scalarCost r

hasTranscendental :: ScalarOp -> Bool
hasTranscendental s = case s of
  SLit _ -> False
  SArg _ -> False
  SLocal _ -> False
  SNeg a -> hasTranscendental a
  SAbs a -> hasTranscendental a
  SSignum a -> hasTranscendental a
  SAdd a b -> hasTranscendental a || hasTranscendental b
  SSub a b -> hasTranscendental a || hasTranscendental b
  SMul a b -> hasTranscendental a || hasTranscendental b
  SDiv a b -> hasTranscendental a || hasTranscendental b
  SExp _ -> True
  SLog _ -> True
  SSqrt _ -> True
  SSin _ -> True
  SCos _ -> True
  STanh _ -> True
  SPow _ _ -> True
  SMax a b -> hasTranscendental a || hasTranscendental b
  SMin a b -> hasTranscendental a || hasTranscendental b

blockHasTranscendental :: ScalarBlock -> Bool
blockHasTranscendental (ScalarBlock bs r) = any hasTranscendental bs || hasTranscendental r

substScalar :: (Int -> ScalarOp) -> ScalarOp -> ScalarOp
substScalar f = substScalarWithLocals f SLocal

substScalarWithLocals :: (Int -> ScalarOp) -> (Int -> ScalarOp) -> ScalarOp -> ScalarOp
substScalarWithLocals fArg fLoc = go
  where
    go s = case s of
      SLit x -> SLit x
      SArg i -> fArg i
      SLocal i -> fLoc i
      SNeg a -> SNeg (go a)
      SAbs a -> SAbs (go a)
      SSignum a -> SSignum (go a)
      SAdd a b -> SAdd (go a) (go b)
      SSub a b -> SSub (go a) (go b)
      SMul a b -> SMul (go a) (go b)
      SDiv a b -> SDiv (go a) (go b)
      SExp a -> SExp (go a)
      SLog a -> SLog (go a)
      SSqrt a -> SSqrt (go a)
      SSin a -> SSin (go a)
      SCos a -> SCos (go a)
      STanh a -> STanh (go a)
      SPow a b -> SPow (go a) (go b)
      SMax a b -> SMax (go a) (go b)
      SMin a b -> SMin (go a) (go b)

collectArgs :: ScalarOp -> IntSet
collectArgs s = case s of
  SLit _ -> IS.empty
  SArg i -> IS.singleton i
  SLocal _ -> IS.empty
  SNeg a -> collectArgs a
  SAbs a -> collectArgs a
  SSignum a -> collectArgs a
  SAdd a b -> IS.union (collectArgs a) (collectArgs b)
  SSub a b -> IS.union (collectArgs a) (collectArgs b)
  SMul a b -> IS.union (collectArgs a) (collectArgs b)
  SDiv a b -> IS.union (collectArgs a) (collectArgs b)
  SExp a -> collectArgs a
  SLog a -> collectArgs a
  SSqrt a -> collectArgs a
  SSin a -> collectArgs a
  SCos a -> collectArgs a
  STanh a -> collectArgs a
  SPow a b -> IS.union (collectArgs a) (collectArgs b)
  SMax a b -> IS.union (collectArgs a) (collectArgs b)
  SMin a b -> IS.union (collectArgs a) (collectArgs b)

collectBlockArgs :: ScalarBlock -> IntSet
collectBlockArgs (ScalarBlock bs r) =
  foldl' (\acc e -> IS.union acc (collectArgs e)) (collectArgs r) bs

findOutputNode :: Graph -> IRNode
findOutputNode g =
  case filter (\n -> nodeId n == gOutput g) (gNodes g) of
    (n : _) -> n
    [] -> error ("Data.Tensor.Compiler.IR.findOutputNode: missing output node %" ++ show (gOutput g))

data ScalarFeatures = ScalarFeatures
  { sfSignum :: !Bool,
    sfMax :: !Bool,
    sfMin :: !Bool
  }
  deriving (Eq, Show)

noScalarFeatures :: ScalarFeatures
noScalarFeatures = ScalarFeatures False False False

mergeFeatures :: ScalarFeatures -> ScalarFeatures -> ScalarFeatures
mergeFeatures (ScalarFeatures s1 x1 n1) (ScalarFeatures s2 x2 n2) =
  ScalarFeatures (s1 || s2) (x1 || x2) (n1 || n2)

scalarFeaturesOp :: ScalarOp -> ScalarFeatures
scalarFeaturesOp s = case s of
  SLit _ -> noScalarFeatures
  SArg _ -> noScalarFeatures
  SLocal _ -> noScalarFeatures
  SNeg a -> scalarFeaturesOp a
  SAbs a -> scalarFeaturesOp a
  SSignum a -> mergeFeatures (ScalarFeatures True False False) (scalarFeaturesOp a)
  SAdd a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SSub a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SMul a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SDiv a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SExp a -> scalarFeaturesOp a
  SLog a -> scalarFeaturesOp a
  SSqrt a -> scalarFeaturesOp a
  SSin a -> scalarFeaturesOp a
  SCos a -> scalarFeaturesOp a
  STanh a -> scalarFeaturesOp a
  SPow a b -> mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b)
  SMax a b -> mergeFeatures (ScalarFeatures False True False) (mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b))
  SMin a b -> mergeFeatures (ScalarFeatures False False True) (mergeFeatures (scalarFeaturesOp a) (scalarFeaturesOp b))

graphScalarFeatures :: Graph -> ScalarFeatures
graphScalarFeatures g = foldl' step noScalarFeatures (gNodes g)
  where
    step acc n = case nodeOp n of
      OpElementwise _ (ScalarBlock bs r) | nodeSize n > 0 ->
        foldl' (\a e -> mergeFeatures a (scalarFeaturesOp e)) (mergeFeatures acc (scalarFeaturesOp r)) bs
      _ -> acc

-- | Emit only the C / CUDA scalar helper functions actually referenced by the graph.
cMathHelpers :: String -> MathFlags -> DType -> ScalarFeatures -> [String]
cMathHelpers qual mf dt feats =
  let fastSignum = ignoreNaNs mf && ignoreSignedZeros mf
      fastMinMax = ignoreSignedZeros mf
      helpers = case dt of
        I64 ->
          [qual ++ "static inline int64_t htensor_imax64(int64_t a, int64_t b) { return a > b ? a : b; }" | sfMax feats]
            ++ [qual ++ "static inline int64_t htensor_imin64(int64_t a, int64_t b) { return a < b ? a : b; }" | sfMin feats]
        F32 ->
          [qual ++ "static inline float htensor_signum_f32(float x) { if (isnan(x) || x == 0.0f) return x; return x > 0.0f ? 1.0f : -1.0f; }" | sfSignum feats && not fastSignum]
            ++ [qual ++ "static inline float htensor_fmax_f32(float a, float b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0f && b == 0.0f) return signbit(a) ? b : a; return a > b ? a : b; }" | sfMax feats && not fastMinMax]
            ++ [qual ++ "static inline float htensor_fmin_f32(float a, float b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0f && b == 0.0f) return signbit(a) ? a : b; return a < b ? a : b; }" | sfMin feats && not fastMinMax]
        F64 ->
          [qual ++ "static inline double htensor_signum_f64(double x) { if (isnan(x) || x == 0.0) return x; return x > 0.0 ? 1.0 : -1.0; }" | sfSignum feats && not fastSignum]
            ++ [qual ++ "static inline double htensor_fmax_f64(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0 && b == 0.0) return signbit(a) ? b : a; return a > b ? a : b; }" | sfMax feats && not fastMinMax]
            ++ [qual ++ "static inline double htensor_fmin_f64(double a, double b) { if (isnan(a)) return b; if (isnan(b)) return a; if (a == 0.0 && b == 0.0) return signbit(a) ? a : b; return a < b ? a : b; }" | sfMin feats && not fastMinMax]
   in if null helpers then [] else helpers ++ [""]

-- | Shared C99 / CUDA scalar expression emitter.
emitScalarCExpr :: MathFlags -> DType -> (Int -> String) -> ScalarOp -> String
emitScalarCExpr mf dt argExpr = go
  where
    ty = cTypeName dt
    fn = cMathFn dt
    fastSignum = ignoreNaNs mf && ignoreSignedZeros mf
    fastMinMax = ignoreSignedZeros mf
    go s = case s of
      SLit x -> cLiteral dt x
      SArg i -> argExpr i
      SLocal k -> "t" ++ show k
      SNeg a -> "(-(" ++ go a ++ "))"
      SAbs a -> case dt of
        I64 -> "llabs(" ++ go a ++ ")"
        _ -> fn "fabs" ++ "(" ++ go a ++ ")"
      SSignum a -> case dt of
        F32 | not fastSignum -> "htensor_signum_f32(" ++ go a ++ ")"
        F64 | not fastSignum -> "htensor_signum_f64(" ++ go a ++ ")"
        _ ->
          "((" ++ ty ++ ")(((" ++ go a ++ ") > " ++ cZeroLit dt ++ ") - ((" ++ go a ++ ") < " ++ cZeroLit dt ++ ")))"
      SAdd a b -> "(" ++ go a ++ " + " ++ go b ++ ")"
      SSub a b -> "(" ++ go a ++ " - " ++ go b ++ ")"
      SMul a b -> "(" ++ go a ++ " * " ++ go b ++ ")"
      SDiv a b -> "(" ++ go a ++ " / " ++ go b ++ ")"
      SExp a -> fn "exp" ++ "(" ++ go a ++ ")"
      SLog a -> fn "log" ++ "(" ++ go a ++ ")"
      SSqrt a -> fn "sqrt" ++ "(" ++ go a ++ ")"
      SSin a -> fn "sin" ++ "(" ++ go a ++ ")"
      SCos a -> fn "cos" ++ "(" ++ go a ++ ")"
      STanh a -> fn "tanh" ++ "(" ++ go a ++ ")"
      SPow a b -> fn "pow" ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMax a b -> case dt of
        I64 -> "htensor_imax64(" ++ go a ++ ", " ++ go b ++ ")"
        F32 -> (if fastMinMax then "fmaxf" else "htensor_fmax_f32") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
        F64 -> (if fastMinMax then "fmax" else "htensor_fmax_f64") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
      SMin a b -> case dt of
        I64 -> "htensor_imin64(" ++ go a ++ ", " ++ go b ++ ")"
        F32 -> (if fastMinMax then "fminf" else "htensor_fmin_f32") ++ "(" ++ go a ++ ", " ++ go b ++ ")"
        F64 -> (if fastMinMax then "fmin" else "htensor_fmin_f64") ++ "(" ++ go a ++ ", " ++ go b ++ ")"

nodeInputs :: NodeOp -> [NodeId]
nodeInputs op = case op of
  OpInput _ -> []
  OpConst _ -> []
  OpElementwise xs _ -> map fst xs
  OpTranspose x _ _ -> [x]
  OpBroadcastRow x _ _ -> [x]
  OpBroadcastCol x _ _ -> [x]
  OpBroadcastScalar x _ -> [x]
  OpReshape x -> [x]
  OpMatMul a _ b _ _ _ _ -> [a, b]
  OpRow x _ _ _ -> [x]
  OpCol x _ _ _ -> [x]
  OpDiag x _ -> [x]
  OpSumAll x _ -> [x]

remapNodeInputs :: (NodeId -> NodeId) -> NodeOp -> NodeOp
remapNodeInputs f op = case op of
  OpInput k -> OpInput k
  OpConst k -> OpConst k
  OpElementwise xs blk -> OpElementwise [(f nid, mode) | (nid, mode) <- xs] blk
  OpTranspose x m n -> OpTranspose (f x) m n
  OpBroadcastRow x m n -> OpBroadcastRow (f x) m n
  OpBroadcastCol x m n -> OpBroadcastCol (f x) m n
  OpBroadcastScalar x sz -> OpBroadcastScalar (f x) sz
  OpReshape x -> OpReshape (f x)
  OpMatMul a ta b tb m p n -> OpMatMul (f a) ta (f b) tb m p n
  OpRow x i m n -> OpRow (f x) i m n
  OpCol x j m n -> OpCol (f x) j m n
  OpDiag x n -> OpDiag (f x) n
  OpSumAll x n -> OpSumAll (f x) n

data LowerState = LowerState
  { lsNextId :: !NodeId,
    lsNodesRev :: ![IRNode],
    lsNodeDims :: !(IntMap [Int]),
    lsConstsRev :: ![ConstVec],
    lsNextConst :: !Int,
    lsConstMap :: !(Map (Ptr (), Int, Int, DType) Int),
    lsMaxInput :: !Int,
    lsInputShapes :: !(IntMap [Int]),
    lsCse :: !(Map (NodeOp, [Int]) NodeId)
  }

emptyLowerState :: LowerState
emptyLowerState =
  LowerState
    { lsNextId = 0,
      lsNodesRev = [],
      lsNodeDims = IM.empty,
      lsConstsRev = [],
      lsNextConst = 0,
      lsConstMap = Map.empty,
      lsMaxInput = -1,
      lsInputShapes = IM.empty,
      lsCse = Map.empty
    }

emitNode :: [Int] -> Int -> NodeOp -> State LowerState NodeId
emitNode dims sz op = do
  st <- get
  case Map.lookup (op, dims) (lsCse st) of
    Just existing -> return existing
    Nothing -> do
      let nid = lsNextId st
          node = IRNode nid dims sz op
      put
        st
          { lsNextId = nid + 1,
            lsNodesRev = node : lsNodesRev st,
            lsNodeDims = IM.insert nid dims (lsNodeDims st),
            lsCse = Map.insert (op, dims) nid (lsCse st)
          }
      return nid

addConst :: ConstVec -> State LowerState Int
addConst vec = do
  st <- get
  let key = constIdentity vec
  case Map.lookup key (lsConstMap st) of
    Just existingCid -> return existingCid
    Nothing -> do
      let cid = lsNextConst st
      put
        st
          { lsNextConst = cid + 1,
            lsConstsRev = vec : lsConstsRev st,
            lsConstMap = Map.insert key cid (lsConstMap st)
          }
      return cid

recordInput :: Int -> [Int] -> State LowerState ()
recordInput slot dims = modify' $ \st ->
  case IM.lookup slot (lsInputShapes st) of
    Just prevDims
      | prevDims /= dims ->
          error $
            "Data.Tensor.Compiler.IR.lowerTensor: input slot "
              ++ show slot
              ++ " shape conflict ("
              ++ show prevDims
              ++ " vs "
              ++ show dims
              ++ ")"
    _ ->
      st
        { lsMaxInput = max (lsMaxInput st) slot,
          lsInputShapes = IM.insert slot dims (lsInputShapes st)
        }

lowerTensor :: forall e sh. (TensorScalar e, Shape sh) => Tensor E sh e -> Graph
lowerTensor arr =
  let (outId, st) = runState (go arr) emptyLowerState
   in Graph
        { gDType = dtypeOf (Proxy @e),
          gNumInputs = lsMaxInput st + 1,
          gInputShapes = lsInputShapes st,
          gConsts = reverse (lsConstsRev st),
          gNodes = reverse (lsNodesRev st),
          gOutput = outId
        }
  where
    go :: forall sh'. (Shape sh') => Tensor E sh' e -> State LowerState NodeId
    go e =
      let dims = shapeDims (Proxy @sh')
          sz = size (Proxy @sh')
       in case e of
            ERef nid -> do
              st <- get
              case IM.lookup nid (lsNodeDims st) of
                Nothing ->
                  error $
                    "Data.Tensor.Compiler.IR.lowerTensor: dangling ERef %"
                      ++ show nid
                      ++ " (letTensor variable escaped its scope)"
                Just refDims
                  | refDims /= dims ->
                      error $
                        "Data.Tensor.Compiler.IR.lowerTensor: ERef %"
                          ++ show nid
                          ++ " shape mismatch ("
                          ++ show refDims
                          ++ " vs "
                          ++ show dims
                          ++ ")"
                  | otherwise -> return nid
            EInput (InputId slot) -> do
              when (slot < 0) $
                error ("Data.Tensor.Compiler.IR.lowerTensor: negative input slot " ++ show slot)
              recordInput slot dims
              emitNode dims sz (OpInput slot)
            EConst ts -> do
              let vec = toStorableVector ts
              when (VS.length vec /= sz) $
                error $
                  "Data.Tensor.Compiler.IR.lowerTensor: constTensor backing length mismatch (expected "
                    ++ show sz
                    ++ " for shape "
                    ++ show dims
                    ++ ", got "
                    ++ show (VS.length vec)
                    ++ ")"
              cid <- addConst (packConstVec vec)
              emitNode dims sz (OpConst cid)
            EFill s -> do
              let blk = lowerExp s
              emitNode dims sz (OpElementwise [] blk)
            EMap f a -> do
              aid <- go a
              let blk = lowerExp (f (EVar 0))
              emitNode dims sz (OpElementwise [(aid, AccessLinear)] blk)
            EZipWith f a b -> do
              aid <- go a
              bid <- go b
              let blk = lowerExp (f (EVar 0) (EVar 1))
              if aid == bid
                then
                  let blk' =
                        simplifyScalarBlock
                          strictMath
                          ScalarBlock
                            { sbBindings = map (substScalar (\_ -> SArg 0)) (sbBindings blk),
                              sbResult = substScalar (\_ -> SArg 0) (sbResult blk)
                            }
                   in emitNode dims sz (OpElementwise [(aid, AccessLinear)] blk')
                else emitNode dims sz (OpElementwise [(aid, AccessLinear), (bid, AccessLinear)] blk)
            ETranspose (a :: Tensor E (m >< n >< Z) e) -> do
              aid <- go a
              let m = fromIntegral (natVal (Proxy @m))
                  n = fromIntegral (natVal (Proxy @n))
              emitNode dims sz (OpTranspose aid m n)
            EBroadcastRow a -> do
              aid <- go a
              case dims of
                [m, n] -> emitNode dims sz (OpBroadcastRow aid m n)
                _ -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid broadcastRow dims " ++ show dims)
            EBroadcastCol a -> do
              aid <- go a
              case dims of
                [m, n] -> emitNode dims sz (OpBroadcastCol aid m n)
                _ -> error ("Data.Tensor.Compiler.IR.lowerTensor: invalid broadcastCol dims " ++ show dims)
            EBroadcastScalar a -> do
              aid <- go a
              emitNode dims sz (OpBroadcastScalar aid sz)
            EReshape a -> do
              aid <- go a
              emitNode dims sz (OpReshape aid)
            EView a -> do
              aid <- go a
              st <- get
              let srcDims = lsNodeDims st IM.! aid
                  srcSz = product srcDims
              when (srcSz /= sz) $
                error $
                  "Data.Tensor.Compiler.IR.lowerTensor: unsafeReshape size mismatch ("
                    ++ show srcDims
                    ++ " ["
                    ++ show srcSz
                    ++ " elems] -> "
                    ++ show dims
                    ++ " ["
                    ++ show sz
                    ++ " elems])"
              emitNode dims sz (OpReshape aid)
            EMatMul (a :: Tensor E (m >< p >< Z) e) (b :: Tensor E (p >< n >< Z) e) -> do
              aid <- go a
              bid <- go b
              let m = fromIntegral (natVal (Proxy @m))
                  p = fromIntegral (natVal (Proxy @p))
                  n = fromIntegral (natVal (Proxy @n))
              emitNode dims sz (OpMatMul aid False bid False m p n)
            ERow i (a :: Tensor E (m >< n >< Z) e) -> do
              let m = fromIntegral (natVal (Proxy @m))
                  n = fromIntegral (natVal (Proxy @n))
              when (i < 0 || i >= m) $
                error $
                  "Data.Tensor.Compiler.IR.lowerTensor: row index "
                    ++ show i
                    ++ " out of bounds for "
                    ++ show m
                    ++ "x"
                    ++ show n
                    ++ " matrix"
              aid <- go a
              emitNode dims sz (OpRow aid i m n)
            ECol j (a :: Tensor E (m >< n >< Z) e) -> do
              let m = fromIntegral (natVal (Proxy @m))
                  n = fromIntegral (natVal (Proxy @n))
              when (j < 0 || j >= n) $
                error $
                  "Data.Tensor.Compiler.IR.lowerTensor: column index "
                    ++ show j
                    ++ " out of bounds for "
                    ++ show m
                    ++ "x"
                    ++ show n
                    ++ " matrix"
              aid <- go a
              emitNode dims sz (OpCol aid j m n)
            EDiag (a :: Tensor E (n >< n >< Z) e) -> do
              aid <- go a
              let n = fromIntegral (natVal (Proxy @n))
              emitNode dims sz (OpDiag aid n)
            ESumAll (a :: Tensor E sh1 e) -> do
              aid <- go a
              let szA = size (Proxy @sh1)
              emitNode dims sz (OpSumAll aid szA)
            ELet rhs body -> do
              rhsId <- go rhs
              go (body (ERef rhsId))
