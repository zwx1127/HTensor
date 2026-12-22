{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Data.Tensor.Compiler.IR
  ( DType (..),
    ScalarLit (..),
    TensorScalar (..),
    NodeId,
    ConstVec (..),
    ScalarOp (..),
    NodeOp (..),
    IRNode (..),
    Graph (..),
    lowerTensor,
    simplifyScalar,
    scalarCost,
    substScalar,
    nodeInputs,
    remapNodeInputs,
    cTypeName,
    cMathFn,
    cLiteral,
    cZeroLit,
    cOneLit,
  )
where

import Control.Monad.State.Strict
import Data.Int (Int64)
import Data.IntMap.Strict (IntMap)
import qualified Data.IntMap.Strict as IM
import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import Data.Proxy (Proxy (..))
import Data.Tensor.Shape
import Data.Tensor.Source.Storable
import Data.Tensor.Symbolic
import qualified Data.Vector.Storable as VS
import Foreign.Storable (Storable, sizeOf)
import GHC.TypeLits (natVal)

data DType = F32 | F64 | I64
  deriving (Eq, Ord, Show)

data ScalarLit
  = LitFloat !Double
  | LitInt !Int64
  deriving (Eq, Ord, Show)

cTypeName :: DType -> String
cTypeName F32 = "float"
cTypeName F64 = "double"
cTypeName I64 = "int64_t"

cMathFn :: DType -> String -> String
cMathFn F32 fn = fn ++ "f"
cMathFn F64 fn = fn
cMathFn I64 fn = fn

cFloatLit :: DType -> Double -> String
cFloatLit dt x
  | isNaN x = "NAN"
  | isInfinite x = if x > 0 then "INFINITY" else "(-INFINITY)"
  | otherwise = case dt of
      F32 -> show x ++ "f"
      F64 -> show x
      I64 -> show (round x :: Int64) ++ "LL"

cInt64Lit :: Int64 -> String
cInt64Lit n
  | n == minBound = "(-9223372036854775807LL - 1LL)"
  | otherwise = show n ++ "LL"

cLiteral :: DType -> ScalarLit -> String
cLiteral dt (LitFloat x) = cFloatLit dt x
cLiteral I64 (LitInt n) = cInt64Lit n
cLiteral dt (LitInt n) = cFloatLit dt (fromIntegral n)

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
  ConstF32 a == ConstF32 b = a == b
  ConstF64 a == ConstF64 b = a == b
  ConstI64 a == ConstI64 b = a == b
  _ == _ = False

instance Show ConstVec where
  show (ConstF32 v) = "ConstF32[" ++ show (VS.length v) ++ "]"
  show (ConstF64 v) = "ConstF64[" ++ show (VS.length v) ++ "]"
  show (ConstI64 v) = "ConstI64[" ++ show (VS.length v) ++ "]"

class (Storable e, Num e, Real e) => TensorScalar e where
  dtypeOf :: Proxy e -> DType
  toScalarLit :: e -> ScalarLit
  packConstVec :: VS.Vector e -> ConstVec

instance TensorScalar Float where
  dtypeOf _ = F32
  toScalarLit = LitFloat . realToFrac
  packConstVec = ConstF32

instance TensorScalar Double where
  dtypeOf _ = F64
  toScalarLit = LitFloat
  packConstVec = ConstF64

instance TensorScalar Int where
  dtypeOf _ =
    if sizeOf (0 :: Int) == 8
      then I64
      else error "HTensor: Int backend requires 64-bit Int (sizeOf Int == 8)"
  toScalarLit = LitInt . fromIntegral
  packConstVec = ConstI64

type NodeId = Int

data ScalarOp
  = SLit !ScalarLit
  | SArg !Int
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

data NodeOp
  = OpInput !Int
  | OpConst !Int
  | OpElementwise ![NodeId] !ScalarOp
  | OpTranspose !NodeId !Int !Int
  | OpBroadcastRow !NodeId !Int !Int
  | OpBroadcastCol !NodeId !Int !Int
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
    gInputSizes :: !(IntMap Int),
    gConsts :: ![ConstVec],
    gNodes :: ![IRNode],
    gOutput :: !NodeId
  }
  deriving (Eq, Show)

lowerExp :: (TensorScalar e) => Exp e -> ScalarOp
lowerExp = simplifyScalar . go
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

isZeroLit :: ScalarLit -> Bool
isZeroLit (LitFloat 0) = True
isZeroLit (LitInt 0) = True
isZeroLit _ = False

isOneLit :: ScalarLit -> Bool
isOneLit (LitFloat 1) = True
isOneLit (LitInt 1) = True
isOneLit _ = False

isNegOneLit :: ScalarLit -> Bool
isNegOneLit (LitFloat (-1)) = True
isNegOneLit (LitInt (-1)) = True
isNegOneLit _ = False

foldUnaryLit :: (Double -> Double) -> (Int64 -> Int64) -> ScalarLit -> ScalarLit
foldUnaryLit ff _ (LitFloat x) = LitFloat (ff x)
foldUnaryLit _ fi (LitInt n) = LitInt (fi n)

foldBinLit :: (Double -> Double -> Double) -> (Int64 -> Int64 -> Int64) -> ScalarLit -> ScalarLit -> ScalarLit
foldBinLit ff _ (LitFloat x) (LitFloat y) = LitFloat (ff x y)
foldBinLit _ fi (LitInt x) (LitInt y) = LitInt (fi x y)
foldBinLit ff _ (LitFloat x) (LitInt y) = LitFloat (ff x (fromIntegral y))
foldBinLit ff _ (LitInt x) (LitFloat y) = LitFloat (ff (fromIntegral x) y)

simplifyScalar :: ScalarOp -> ScalarOp
simplifyScalar s = case s of
  SLit x -> SLit x
  SArg i -> SArg i
  SNeg a -> case simplifyScalar a of
    SLit x -> SLit (foldUnaryLit negate negate x)
    SNeg x -> x
    x -> SNeg x
  SAbs a -> case simplifyScalar a of
    SLit x -> SLit (foldUnaryLit abs abs x)
    SAbs x -> SAbs x
    x -> SAbs x
  SSignum a -> case simplifyScalar a of
    SLit x -> SLit (foldUnaryLit signum signum x)
    x -> SSignum x
  SAdd a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit x, SLit y) -> SLit (foldBinLit (+) (+) x y)
    (SLit x, y) | isZeroLit x -> y
    (x, SLit y) | isZeroLit y -> x
    (x, SNeg y) -> simplifyScalar (SSub x y)
    (x, y) -> SAdd x y
  SSub a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit x, SLit y) -> SLit (foldBinLit (-) (-) x y)
    (x, SLit y) | isZeroLit y -> x
    (SLit x, y) | isZeroLit x -> simplifyScalar (SNeg y)
    (x, SNeg y) -> simplifyScalar (SAdd x y)
    (x, y) -> SSub x y
  SMul a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit x, SLit y) -> SLit (foldBinLit (*) (*) x y)
    (SLit x, _) | isZeroLit x -> SLit x
    (_, SLit y) | isZeroLit y -> SLit y
    (SLit x, y) | isOneLit x -> y
    (x, SLit y) | isOneLit y -> x
    (SLit x, y) | isNegOneLit x -> simplifyScalar (SNeg y)
    (x, SLit y) | isNegOneLit y -> simplifyScalar (SNeg x)
    (x, y) -> SMul x y
  SDiv a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit (LitFloat x), SLit (LitFloat y)) | y /= 0 -> SLit (LitFloat (x / y))
    (x, SLit y) | isOneLit y -> x
    (x, SLit y) | isNegOneLit y -> simplifyScalar (SNeg x)
    (x, y) -> SDiv x y
  SExp a -> case simplifyScalar a of
    SLit (LitFloat x) -> SLit (LitFloat (exp x))
    x -> SExp x
  SLog a -> case simplifyScalar a of
    SLit (LitFloat x) | x > 0 -> SLit (LitFloat (log x))
    x -> SLog x
  SSqrt a -> case simplifyScalar a of
    SLit (LitFloat x) | x >= 0 -> SLit (LitFloat (sqrt x))
    x -> SSqrt x
  SSin a -> case simplifyScalar a of
    SLit (LitFloat x) -> SLit (LitFloat (sin x))
    x -> SSin x
  SCos a -> case simplifyScalar a of
    SLit (LitFloat x) -> SLit (LitFloat (cos x))
    x -> SCos x
  STanh a -> case simplifyScalar a of
    SLit (LitFloat x) -> SLit (LitFloat (tanh x))
    x -> STanh x
  SPow a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit (LitFloat x), SLit (LitFloat y)) -> SLit (LitFloat (x ** y))
    (x, SLit y) | isOneLit y -> x
    (_, SLit y) | isZeroLit y -> SLit (LitFloat 1)
    (x, SLit (LitFloat 2)) -> simplifyScalar (SMul x x)
    (x, y) -> SPow x y
  SMax a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit x, SLit y) -> SLit (foldBinLit max max x y)
    (x, y) -> SMax x y
  SMin a b -> case (simplifyScalar a, simplifyScalar b) of
    (SLit x, SLit y) -> SLit (foldBinLit min min x y)
    (x, y) -> SMin x y

scalarCost :: ScalarOp -> Int
scalarCost s = case s of
  SLit _ -> 0
  SArg _ -> 0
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

substScalar :: (Int -> ScalarOp) -> ScalarOp -> ScalarOp
substScalar f = go
  where
    go s = case s of
      SLit x -> SLit x
      SArg i -> f i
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

nodeInputs :: NodeOp -> [NodeId]
nodeInputs op = case op of
  OpInput _ -> []
  OpConst _ -> []
  OpElementwise xs _ -> xs
  OpTranspose x _ _ -> [x]
  OpBroadcastRow x _ _ -> [x]
  OpBroadcastCol x _ _ -> [x]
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
  OpElementwise xs s -> OpElementwise (map f xs) s
  OpTranspose x m n -> OpTranspose (f x) m n
  OpBroadcastRow x m n -> OpBroadcastRow (f x) m n
  OpBroadcastCol x m n -> OpBroadcastCol (f x) m n
  OpReshape x -> OpReshape (f x)
  OpMatMul a ta b tb m p n -> OpMatMul (f a) ta (f b) tb m p n
  OpRow x i m n -> OpRow (f x) i m n
  OpCol x j m n -> OpCol (f x) j m n
  OpDiag x n -> OpDiag (f x) n
  OpSumAll x n -> OpSumAll (f x) n

data LowerState = LowerState
  { lsNextId :: !NodeId,
    lsNodesRev :: ![IRNode],
    lsConstsRev :: ![ConstVec],
    lsNextConst :: !Int,
    lsMaxInput :: !Int,
    lsInputSizes :: !(IntMap Int),
    lsCse :: !(Map (NodeOp, [Int]) NodeId)
  }

emptyLowerState :: LowerState
emptyLowerState =
  LowerState
    { lsNextId = 0,
      lsNodesRev = [],
      lsConstsRev = [],
      lsNextConst = 0,
      lsMaxInput = -1,
      lsInputSizes = IM.empty,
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
            lsCse = Map.insert (op, dims) nid (lsCse st)
          }
      return nid

addConst :: ConstVec -> State LowerState Int
addConst vec = do
  st <- get
  let cid = lsNextConst st
  put
    st
      { lsNextConst = cid + 1,
        lsConstsRev = vec : lsConstsRev st
      }
  return cid

recordInput :: Int -> Int -> State LowerState ()
recordInput slot sz = modify' $ \st ->
  case IM.lookup slot (lsInputSizes st) of
    Just prevSz
      | prevSz /= sz ->
          error $
            "Data.Tensor.Compiler.IR.lowerTensor: input slot "
              ++ show slot
              ++ " size conflict ("
              ++ show prevSz
              ++ " vs "
              ++ show sz
              ++ ")"
    _ ->
      st
        { lsMaxInput = max (lsMaxInput st) slot,
          lsInputSizes = IM.insert slot sz (lsInputSizes st)
        }

lowerTensor :: forall e sh. (TensorScalar e, Shape sh) => Tensor E sh e -> Graph
lowerTensor arr =
  let (outId, st) = runState (go arr) emptyLowerState
   in Graph
        { gDType = dtypeOf (Proxy @e),
          gNumInputs = lsMaxInput st + 1,
          gInputSizes = lsInputSizes st,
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
            ERef nid -> return nid
            EInput (InputId slot) -> do
              when (slot < 0) $
                error ("Data.Tensor.Compiler.IR.lowerTensor: negative input slot " ++ show slot)
              recordInput slot sz
              emitNode dims sz (OpInput slot)
            EConst ts -> do
              cid <- addConst (packConstVec (toStorableVector ts))
              emitNode dims sz (OpConst cid)
            EFill s -> do
              let sop = lowerExp s
              emitNode dims sz (OpElementwise [] sop)
            EMap f a -> do
              aid <- go a
              let sop = lowerExp (f (EVar 0))
              emitNode dims sz (OpElementwise [aid] sop)
            EZipWith f a b -> do
              aid <- go a
              bid <- go b
              let sop = lowerExp (f (EVar 0) (EVar 1))
              if aid == bid
                then
                  let sop' = simplifyScalar (substScalar (\_ -> SArg 0) sop)
                   in emitNode dims sz (OpElementwise [aid] sop')
                else emitNode dims sz (OpElementwise [aid, bid] sop)
            ETranspose (a :: Tensor E (m >< n >< Z) e) -> do
              aid <- go a
              let m = fromIntegral (natVal (Proxy @m))
                  n = fromIntegral (natVal (Proxy @n))
              emitNode dims sz (OpTranspose aid m n)
            EBroadcastRow (a :: Tensor E (n >< Z) e) -> do
              aid <- go a
              let m = head dims
                  n = fromIntegral (natVal (Proxy @n))
              emitNode dims sz (OpBroadcastRow aid m n)
            EBroadcastCol (a :: Tensor E (m >< Z) e) -> do
              aid <- go a
              let m = fromIntegral (natVal (Proxy @m))
                  n = dims !! 1
              emitNode dims sz (OpBroadcastCol aid m n)
            EReshape a -> do
              aid <- go a
              emitNode dims sz (OpReshape aid)
            EView a -> do
              aid <- go a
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
