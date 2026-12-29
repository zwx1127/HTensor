{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.Symbolic.Internal
  ( E,
    Tensor (..),
    SomeTensorE (..),
    InputId (..),
    input,
    Exp (..),
    SymReduceOp (..),
  )
where

import Data.Tensor.DType (TensorScalar)
import Data.Tensor.Linear.Base
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import Data.Typeable (Typeable)
import Data.Word (Word64)
import Foreign.Storable (Storable)
import GHC.TypeLits (KnownNat)

data Exp e
  = ELit !e
  | EVar !Int
  | EDimVar !String !Int
  | ENeg !(Exp e)
  | EAbs !(Exp e)
  | ESignum !(Exp e)
  | EAdd !(Exp e) !(Exp e)
  | ESub !(Exp e) !(Exp e)
  | EMul !(Exp e) !(Exp e)
  | EDiv !(Exp e) !(Exp e)
  | EExp !(Exp e)
  | ELog !(Exp e)
  | ESqrt !(Exp e)
  | ESin !(Exp e)
  | ECos !(Exp e)
  | ETanh !(Exp e)
  | EAsin !(Exp e)
  | EAcos !(Exp e)
  | EAtan !(Exp e)
  | EPow !(Exp e) !(Exp e)
  | EMax !(Exp e) !(Exp e)
  | EMin !(Exp e) !(Exp e)
  | ESelectGt !(Exp e) !(Exp e) !(Exp e) !(Exp e)
  | EGuardNz !(Exp e) !(Exp e)
  | ELinearIdx
  | ECoordAxis !Int
  | ERandU01 !Word64 !(Exp e)
  deriving (Eq, Ord, Show)

instance (Num e) => Num (Exp e) where
  (+) = EAdd
  (-) = ESub
  (*) = EMul
  negate = ENeg
  abs = EAbs
  signum = ESignum
  fromInteger = ELit . fromInteger

instance (Fractional e) => Fractional (Exp e) where
  (/) = EDiv
  fromRational = ELit . fromRational

instance (Floating e) => Floating (Exp e) where
  pi = ELit pi
  exp = EExp
  log = ELog
  sqrt = ESqrt
  (**) = EPow
  sin = ESin
  cos = ECos
  tanh = ETanh
  asin = EAsin
  acos = EAcos
  atan = EAtan
  sinh x = (exp x - exp (negate x)) / 2
  cosh x = (exp x + exp (negate x)) / 2
  asinh x = log (x + sqrt (x * x + 1))
  acosh x = log (x + sqrt (x * x - 1))
  atanh x = 0.5 * log ((1 + x) / (1 - x))

data E

newtype InputId = InputId {unInputId :: Int}
  deriving (Eq, Ord, Show)

-- | Low-level positional input slot constructor (used internally by 'Compilable' HOAS lowering).
{-# INLINE input #-}
input :: (TensorShape sh) => Int -> Tensor E sh e
input = EInput . InputId

data SymReduceOp
  = SymSum
  | SymMax
  | SymMin
  deriving (Eq, Ord, Show)

instance TensorRepr E where
  data Tensor E sh e where
    EInput :: (TensorShape sh) => !InputId -> Tensor E sh e
    EConst :: (Shape sh, Storable e) => !(Tensor S sh e) -> Tensor E sh e
    -- | Unified N-ary pointwise expression (@N >= 0@), subsuming fill, map, and N-way zipWith.
    EPointwise :: (TensorShape sh) => !(Exp e) -> ![Tensor E sh e] -> Tensor E sh e
    ETranspose :: (KnownDim m, KnownDim n) => !(Matrix E m n e) -> Matrix E n m e
    EPermute :: (TensorShape sh, TensorShape shOut) => ![Int] -> !(Tensor E sh e) -> Tensor E shOut e
    ESliceAxis :: (TensorShape sh, TensorShape shOut) => !Int -> !Int -> !Int -> !(Tensor E sh e) -> Tensor E shOut e
    EPadAxis :: (TensorShape sh, TensorShape shOut) => !Int -> !Int -> !Int -> !e -> !(Tensor E sh e) -> Tensor E shOut e
    EConcatAxis :: (TensorShape sh1, TensorShape sh2, TensorShape shOut) => !Int -> !(Tensor E sh1 e) -> !(Tensor E sh2 e) -> Tensor E shOut e
    EDiagMat :: (KnownDim n) => !(Vector E n e) -> Matrix E n n e
    EBroadcastRow :: (KnownDim m, KnownDim n) => !(Vector E n e) -> Matrix E m n e
    EBroadcastCol :: (KnownDim m, KnownDim n) => !(Vector E m e) -> Matrix E m n e
    EBroadcastScalar :: (TensorShape sh) => !(Scalar E e) -> Tensor E sh e
    EExpandAxis :: (TensorShape sh, TensorShape shOut) => !Int -> !DimSpec -> !(Tensor E sh e) -> Tensor E shOut e
    EReshape :: (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => !(Tensor E sh1 e) -> Tensor E sh2 e
    EView :: (TensorShape sh1, TensorShape sh2) => !(Tensor E sh1 e) -> Tensor E sh2 e
    -- | Unified 2D, 3D batched, and N-D strided-batched matrix contraction over any static or symbolic @batchSh@.
    EMatMul ::
      (KnownDim m, KnownDim p, KnownDim n, TensorShape batchSh) =>
      !(Tensor E (m ': p ': batchSh) e) ->
      !(Tensor E (p ': n ': batchSh) e) ->
      Tensor E (m ': n ': batchSh) e
    EIm2Col ::
      (KnownNat h, KnownNat w, KnownNat cIn, KnownNat b, Shape outSh) =>
      !Int ->
      !Int ->
      !Int ->
      !Int ->
      !Int ->
      !Int ->
      !(Tensor E '[h, w, cIn, b] e) ->
      Tensor E outSh e
    ERow :: (KnownDim m, KnownDim n) => !Int -> !(Matrix E m n e) -> Vector E n e
    ECol :: (KnownDim m, KnownDim n) => !Int -> !(Matrix E m n e) -> Vector E m e
    EDiag :: (KnownDim n) => !(Matrix E n n e) -> Vector E n e
    ESumAll :: (TensorShape sh) => !(Tensor E sh e) -> Scalar E e
    EReduceAll :: (TensorShape sh) => !SymReduceOp -> !(Tensor E sh e) -> Scalar E e
    EReduceAxis :: (TensorShape sh, TensorShape shOut) => !SymReduceOp -> !Int -> !(Tensor E sh e) -> Tensor E shOut e
    EArgExtremum :: (TensorShape sh, TensorShape shOut, TensorScalar a) => !Bool -> !Int -> !(Tensor E sh a) -> Tensor E shOut Int
    EGather :: (TensorShape sh, TensorShape idxSh, TensorShape shOut) => !Int -> !(Tensor E sh e) -> !(Tensor E idxSh Int) -> Tensor E shOut e
    EGatherAlong :: (TensorShape sh, TensorShape shOut) => !Int -> !(Tensor E sh e) -> !(Tensor E shOut Int) -> Tensor E shOut e
    EScatterAdd :: (TensorShape srcSh, TensorShape idxSh, TensorShape shOut) => !Int -> !(Tensor E srcSh e) -> !(Tensor E idxSh Int) -> Tensor E shOut e
    EScatterAddAlong :: (TensorShape sh, TensorShape shOut) => !Int -> !(Tensor E sh e) -> !(Tensor E sh Int) -> Tensor E shOut e
    ECast :: (TensorShape sh, TensorScalar a, TensorScalar e) => !(Tensor E sh a) -> Tensor E sh e
    ELet :: (TensorShape sh1, TensorShape sh2) => !(Tensor E sh1 e) -> !(Tensor E sh1 e -> Tensor E sh2 e) -> Tensor E sh2 e
    ELetTyped :: (TensorShape sh1, TensorShape sh2, TensorScalar a) => !(Tensor E sh1 a) -> !(Tensor E sh1 a -> Tensor E sh2 e) -> Tensor E sh2 e
    EStopGrad :: (TensorShape sh) => !(Tensor E sh e) -> Tensor E sh e
    ERef :: (TensorShape sh) => !Int -> Tensor E sh e
    EAdParam :: (TensorShape sh) => !Int -> Tensor E sh e
    ESubGraph :: (TensorShape sh, Typeable subG) => ![SomeTensorE ()] -> !subG -> !Int -> Tensor E sh e

  {-# INLINE tensorDims #-}
  tensorDims :: forall sh e. (TensorShape sh) => Tensor E sh e -> [Int]
  tensorDims _ =
    case traverse specAsStatic (shapeSpecs @sh) of
      Just ds -> ds
      Nothing ->
        error $
          "Data.Tensor.Symbolic.tensorDims: symbolic shape "
            ++ formatSpecs (shapeSpecs @sh)
            ++ " depends on runtime dimensions (use shapeSpecsOf instead)"

  {-# INLINE reshape #-}
  reshape = EReshape

  {-# INLINE unsafeReshape #-}
  unsafeReshape = EView

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape _ = EView

instance Fillable E e where
  {-# INLINE repeatTensor #-}
  repeatTensor x = EPointwise (ELit x) []
  {-# INLINE repeatTensorWithDims #-}
  repeatTensorWithDims _ x = EPointwise (ELit x) []
  {-# INLINE repeatTensorAuto #-}
  repeatTensorAuto x = EPointwise (ELit x) []

-- | Poly-kinded existential wrapper for heterogeneous-shape and heterogeneous-DType symbolic tensors.
-- The phantom tag @tag@ retains backwards-compatible signatures while allowing multi-DType graphs.
data SomeTensorE tag where
  SomeTensorE :: forall k (sh :: [k]) a tag. (TensorShape sh, TensorScalar a) => !(Tensor E sh a) -> SomeTensorE tag
