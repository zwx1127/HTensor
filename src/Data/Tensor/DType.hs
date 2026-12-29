{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE TypeFamilies #-}

-- | Hardware scalar data types ('DType'), zero-dependency IEEE-754 half-precision
-- ('Float16') and brain floating-point ('BFloat16') types with round-to-nearest-even
-- conversions, literal/constant containers, and the 'TensorScalar' class.
module Data.Tensor.DType
  ( -- * Half-Precision Floating-Point Types (Zero External Dependencies)
    Float16 (..),
    floatToFloat16,
    float16ToFloat,
    BFloat16 (..),
    floatToBFloat16,
    bfloat16ToFloat,

    -- * Compiled Scalar Data Types & Precision Helpers
    DType (..),
    dtypeBytes,
    isFloatDType,
    isHalfDType,
    computeDType,

    -- * Scalar Literals, Constant Buffers & TensorScalar Class
    ScalarLit (..),
    ConstVec (..),
    constVecLength,
    constVecDType,
    constIdentity,
    TensorScalar (..),
  )
where

import Data.Bits (shiftL, shiftR, (.&.), (.|.))
import qualified Data.Vector.Generic as VG
import qualified Data.Vector.Generic.Mutable as VGM
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Unboxed as U
import Data.Word (Word16, Word32, Word64)
import Foreign.ForeignPtr.Unsafe (unsafeForeignPtrToPtr)
import Foreign.Ptr (Ptr, castPtr)
import Foreign.Storable (Storable (..))
import GHC.Float (castDoubleToWord64, castFloatToWord32, castWord32ToFloat)
import Data.Int (Int64)

-- ============================================================================
-- IEEE-754 binary16 (Float16): 1 sign bit, 5 exponent bits (bias 15), 10 mantissa bits
-- ============================================================================

-- | 16-bit IEEE-754 half-precision floating-point scalar ('F16').
newtype Float16 = Float16 {unFloat16 :: Word16}

-- | Exact IEEE-754 round-to-nearest-even conversion from 32-bit 'Float' to 16-bit 'Float16'.
{-# INLINE floatToFloat16 #-}
floatToFloat16 :: Float -> Float16
floatToFloat16 x =
  let w = castFloatToWord32 x
      sgn = (w `shiftR` 16) .&. 0x8000
      absW = w .&. 0x7fffffff
   in Float16 . fromIntegral $
        if absW > 0x7f800000
          then sgn .|. 0x7e00 .|. ((absW `shiftR` 13) .&. 0x01ff)
          else
            if absW >= 0x477ff000
              then sgn .|. 0x7c00
              else
                if absW < 0x33000000
                  then sgn
                  else
                    if absW < 0x38800000
                      then
                        let exp32 = fromIntegral (absW `shiftR` 23) :: Int
                            mant = (absW .&. 0x007fffff) .|. 0x00800000
                            sh = 126 - exp32
                            halfBit = 1 `shiftL` (sh - 1)
                            lsb = (mant `shiftR` sh) .&. 1
                         in sgn .|. ((mant + halfBit - 1 + lsb) `shiftR` sh)
                      else
                        let rebiased = absW - 0x38000000
                            lsb = (rebiased `shiftR` 13) .&. 1
                         in sgn .|. ((rebiased + 0x0fff + lsb) `shiftR` 13)

-- | Exact lossless conversion from 16-bit 'Float16' to 32-bit 'Float'.
{-# INLINE float16ToFloat #-}
float16ToFloat :: Float16 -> Float
float16ToFloat (Float16 w16) =
  let h = fromIntegral w16 :: Word32
      sgn = (h .&. 0x8000) `shiftL` 16
      exp16 = (h `shiftR` 10) .&. 0x1f
      mant16 = h .&. 0x03ff
   in case exp16 of
        0
          | mant16 == 0 -> castWord32ToFloat sgn
          | otherwise ->
              let normalize !m !e
                    | (m .&. 0x0400) /= 0 =
                        let mClean = m .&. 0x03ff
                         in castWord32ToFloat (sgn .|. (e `shiftL` 23) .|. (mClean `shiftL` 13))
                    | otherwise = normalize (m `shiftL` 1) (e - 1)
               in normalize (mant16 `shiftL` 1) 112
        31
          | mant16 == 0 -> castWord32ToFloat (sgn .|. 0x7f800000)
          | otherwise -> castWord32ToFloat (sgn .|. 0x7fc00000 .|. (mant16 `shiftL` 13))
        _ ->
          castWord32ToFloat (sgn .|. ((exp16 + 112) `shiftL` 23) .|. (mant16 `shiftL` 13))

instance Eq Float16 where
  {-# INLINE (==) #-}
  a == b = float16ToFloat a == float16ToFloat b

instance Ord Float16 where
  {-# INLINE compare #-}
  compare a b = compare (float16ToFloat a) (float16ToFloat b)
  {-# INLINE (<) #-}
  a < b = float16ToFloat a < float16ToFloat b
  {-# INLINE (<=) #-}
  a <= b = float16ToFloat a <= float16ToFloat b
  {-# INLINE (>) #-}
  a > b = float16ToFloat a > float16ToFloat b
  {-# INLINE (>=) #-}
  a >= b = float16ToFloat a >= float16ToFloat b

instance Show Float16 where
  showsPrec p = showsPrec p . float16ToFloat

instance Read Float16 where
  readsPrec p s = [(floatToFloat16 v, rest) | (v, rest) <- readsPrec p s]

instance Storable Float16 where
  {-# INLINE sizeOf #-}
  sizeOf _ = 2
  {-# INLINE alignment #-}
  alignment _ = 2
  {-# INLINE peek #-}
  peek p = Float16 <$> peek (castPtr p)
  {-# INLINE poke #-}
  poke p (Float16 w) = poke (castPtr p) w

instance Num Float16 where
  {-# INLINE (+) #-}
  a + b = floatToFloat16 (float16ToFloat a + float16ToFloat b)
  {-# INLINE (-) #-}
  a - b = floatToFloat16 (float16ToFloat a - float16ToFloat b)
  {-# INLINE (*) #-}
  a * b = floatToFloat16 (float16ToFloat a * float16ToFloat b)
  {-# INLINE negate #-}
  negate (Float16 w) = Float16 (w `xor16` 0x8000)
  {-# INLINE abs #-}
  abs (Float16 w) = Float16 (w .&. 0x7fff)
  {-# INLINE signum #-}
  signum = floatToFloat16 . signum . float16ToFloat
  {-# INLINE fromInteger #-}
  fromInteger = floatToFloat16 . fromInteger

instance Fractional Float16 where
  {-# INLINE (/) #-}
  a / b = floatToFloat16 (float16ToFloat a / float16ToFloat b)
  {-# INLINE recip #-}
  recip = floatToFloat16 . recip . float16ToFloat
  {-# INLINE fromRational #-}
  fromRational = floatToFloat16 . fromRational

instance Floating Float16 where
  pi = floatToFloat16 pi
  exp = floatToFloat16 . exp . float16ToFloat
  log = floatToFloat16 . log . float16ToFloat
  sqrt = floatToFloat16 . sqrt . float16ToFloat
  a ** b = floatToFloat16 (float16ToFloat a ** float16ToFloat b)
  sin = floatToFloat16 . sin . float16ToFloat
  cos = floatToFloat16 . cos . float16ToFloat
  tan = floatToFloat16 . tan . float16ToFloat
  asin = floatToFloat16 . asin . float16ToFloat
  acos = floatToFloat16 . acos . float16ToFloat
  atan = floatToFloat16 . atan . float16ToFloat
  sinh = floatToFloat16 . sinh . float16ToFloat
  cosh = floatToFloat16 . cosh . float16ToFloat
  tanh = floatToFloat16 . tanh . float16ToFloat
  asinh = floatToFloat16 . asinh . float16ToFloat
  acosh = floatToFloat16 . acosh . float16ToFloat
  atanh = floatToFloat16 . atanh . float16ToFloat

instance Real Float16 where
  toRational = toRational . float16ToFloat

instance RealFrac Float16 where
  properFraction x =
    let (n, f) = properFraction (float16ToFloat x)
     in (n, floatToFloat16 f)

instance RealFloat Float16 where
  floatRadix _ = 2
  floatDigits _ = 11
  floatRange _ = (-13, 16)
  decodeFloat = decodeFloat . float16ToFloat
  encodeFloat m e = floatToFloat16 (encodeFloat m e)
  isNaN (Float16 w) = (w .&. 0x7fff) > 0x7c00
  isInfinite (Float16 w) = (w .&. 0x7fff) == 0x7c00
  isDenormalized (Float16 w) = (w .&. 0x7c00) == 0 && (w .&. 0x03ff) /= 0
  isNegativeZero (Float16 w) = w == 0x8000
  isIEEE _ = True
  atan2 a b = floatToFloat16 (atan2 (float16ToFloat a) (float16ToFloat b))

newtype instance U.MVector s Float16 = MV_Float16 (U.MVector s Word16)

newtype instance U.Vector Float16 = V_Float16 (U.Vector Word16)

instance VGM.MVector U.MVector Float16 where
  {-# INLINE basicLength #-}
  basicLength (MV_Float16 v) = VGM.basicLength v
  {-# INLINE basicUnsafeSlice #-}
  basicUnsafeSlice i n (MV_Float16 v) = MV_Float16 (VGM.basicUnsafeSlice i n v)
  {-# INLINE basicOverlaps #-}
  basicOverlaps (MV_Float16 a) (MV_Float16 b) = VGM.basicOverlaps a b
  {-# INLINE basicUnsafeNew #-}
  basicUnsafeNew n = MV_Float16 <$> VGM.basicUnsafeNew n
  {-# INLINE basicInitialize #-}
  basicInitialize (MV_Float16 v) = VGM.basicInitialize v
  {-# INLINE basicUnsafeReplicate #-}
  basicUnsafeReplicate n (Float16 w) = MV_Float16 <$> VGM.basicUnsafeReplicate n w
  {-# INLINE basicUnsafeRead #-}
  basicUnsafeRead (MV_Float16 v) i = Float16 <$> VGM.basicUnsafeRead v i
  {-# INLINE basicUnsafeWrite #-}
  basicUnsafeWrite (MV_Float16 v) i (Float16 w) = VGM.basicUnsafeWrite v i w
  {-# INLINE basicClear #-}
  basicClear (MV_Float16 v) = VGM.basicClear v
  {-# INLINE basicSet #-}
  basicSet (MV_Float16 v) (Float16 w) = VGM.basicSet v w
  {-# INLINE basicUnsafeCopy #-}
  basicUnsafeCopy (MV_Float16 a) (MV_Float16 b) = VGM.basicUnsafeCopy a b
  {-# INLINE basicUnsafeMove #-}
  basicUnsafeMove (MV_Float16 a) (MV_Float16 b) = VGM.basicUnsafeMove a b
  {-# INLINE basicUnsafeGrow #-}
  basicUnsafeGrow (MV_Float16 v) n = MV_Float16 <$> VGM.basicUnsafeGrow v n

instance VG.Vector U.Vector Float16 where
  {-# INLINE basicUnsafeFreeze #-}
  basicUnsafeFreeze (MV_Float16 v) = V_Float16 <$> VG.basicUnsafeFreeze v
  {-# INLINE basicUnsafeThaw #-}
  basicUnsafeThaw (V_Float16 v) = MV_Float16 <$> VG.basicUnsafeThaw v
  {-# INLINE basicLength #-}
  basicLength (V_Float16 v) = VG.basicLength v
  {-# INLINE basicUnsafeSlice #-}
  basicUnsafeSlice i n (V_Float16 v) = V_Float16 (VG.basicUnsafeSlice i n v)
  {-# INLINE basicUnsafeIndexM #-}
  basicUnsafeIndexM (V_Float16 v) i = Float16 <$> VG.basicUnsafeIndexM v i
  {-# INLINE basicUnsafeCopy #-}
  basicUnsafeCopy (MV_Float16 dst) (V_Float16 src) = VG.basicUnsafeCopy dst src
  {-# INLINE elemseq #-}
  elemseq _ x y = unFloat16 x `seq` y

instance U.Unbox Float16

-- ============================================================================
-- BFloat16: 1 sign bit, 8 exponent bits (bias 127), 7 mantissa bits
-- ============================================================================

-- | 16-bit Brain Floating-Point scalar ('BF16'), sharing IEEE binary32's 8-bit exponent range.
newtype BFloat16 = BFloat16 {unBFloat16 :: Word16}

-- | Exact round-to-nearest-even conversion from 32-bit 'Float' to 16-bit 'BFloat16'.
{-# INLINE floatToBFloat16 #-}
floatToBFloat16 :: Float -> BFloat16
floatToBFloat16 x =
  let w = castFloatToWord32 x
   in if (w .&. 0x7fffffff) > 0x7f800000
        then BFloat16 (fromIntegral ((w `shiftR` 16) .|. 0x0040))
        else
          let lsb = (w `shiftR` 16) .&. 1
              bias = 0x7fff + lsb
           in BFloat16 (fromIntegral ((w + bias) `shiftR` 16))

-- | Exact lossless conversion from 16-bit 'BFloat16' to 32-bit 'Float'.
{-# INLINE bfloat16ToFloat #-}
bfloat16ToFloat :: BFloat16 -> Float
bfloat16ToFloat (BFloat16 w16) =
  castWord32ToFloat ((fromIntegral w16 :: Word32) `shiftL` 16)

xor16 :: Word16 -> Word16 -> Word16
xor16 a b = fromIntegral ((fromIntegral a :: Word32) `xorW32` (fromIntegral b :: Word32))
  where
    xorW32 x y = (x .|. y) - (x .&. y)

instance Eq BFloat16 where
  {-# INLINE (==) #-}
  a == b = bfloat16ToFloat a == bfloat16ToFloat b

instance Ord BFloat16 where
  {-# INLINE compare #-}
  compare a b = compare (bfloat16ToFloat a) (bfloat16ToFloat b)
  {-# INLINE (<) #-}
  a < b = bfloat16ToFloat a < bfloat16ToFloat b
  {-# INLINE (<=) #-}
  a <= b = bfloat16ToFloat a <= bfloat16ToFloat b
  {-# INLINE (>) #-}
  a > b = bfloat16ToFloat a > bfloat16ToFloat b
  {-# INLINE (>=) #-}
  a >= b = bfloat16ToFloat a >= bfloat16ToFloat b

instance Show BFloat16 where
  showsPrec p = showsPrec p . bfloat16ToFloat

instance Read BFloat16 where
  readsPrec p s = [(floatToBFloat16 v, rest) | (v, rest) <- readsPrec p s]

instance Storable BFloat16 where
  {-# INLINE sizeOf #-}
  sizeOf _ = 2
  {-# INLINE alignment #-}
  alignment _ = 2
  {-# INLINE peek #-}
  peek p = BFloat16 <$> peek (castPtr p)
  {-# INLINE poke #-}
  poke p (BFloat16 w) = poke (castPtr p) w

instance Num BFloat16 where
  {-# INLINE (+) #-}
  a + b = floatToBFloat16 (bfloat16ToFloat a + bfloat16ToFloat b)
  {-# INLINE (-) #-}
  a - b = floatToBFloat16 (bfloat16ToFloat a - bfloat16ToFloat b)
  {-# INLINE (*) #-}
  a * b = floatToBFloat16 (bfloat16ToFloat a * bfloat16ToFloat b)
  {-# INLINE negate #-}
  negate (BFloat16 w) = BFloat16 (w `xor16` 0x8000)
  {-# INLINE abs #-}
  abs (BFloat16 w) = BFloat16 (w .&. 0x7fff)
  {-# INLINE signum #-}
  signum = floatToBFloat16 . signum . bfloat16ToFloat
  {-# INLINE fromInteger #-}
  fromInteger = floatToBFloat16 . fromInteger

instance Fractional BFloat16 where
  {-# INLINE (/) #-}
  a / b = floatToBFloat16 (bfloat16ToFloat a / bfloat16ToFloat b)
  {-# INLINE recip #-}
  recip = floatToBFloat16 . recip . bfloat16ToFloat
  {-# INLINE fromRational #-}
  fromRational = floatToBFloat16 . fromRational

instance Floating BFloat16 where
  pi = floatToBFloat16 pi
  exp = floatToBFloat16 . exp . bfloat16ToFloat
  log = floatToBFloat16 . log . bfloat16ToFloat
  sqrt = floatToBFloat16 . sqrt . bfloat16ToFloat
  a ** b = floatToBFloat16 (bfloat16ToFloat a ** bfloat16ToFloat b)
  sin = floatToBFloat16 . sin . bfloat16ToFloat
  cos = floatToBFloat16 . cos . bfloat16ToFloat
  tan = floatToBFloat16 . tan . bfloat16ToFloat
  asin = floatToBFloat16 . asin . bfloat16ToFloat
  acos = floatToBFloat16 . acos . bfloat16ToFloat
  atan = floatToBFloat16 . atan . bfloat16ToFloat
  sinh = floatToBFloat16 . sinh . bfloat16ToFloat
  cosh = floatToBFloat16 . cosh . bfloat16ToFloat
  tanh = floatToBFloat16 . tanh . bfloat16ToFloat
  asinh = floatToBFloat16 . asinh . bfloat16ToFloat
  acosh = floatToBFloat16 . acosh . bfloat16ToFloat
  atanh = floatToBFloat16 . atanh . bfloat16ToFloat

instance Real BFloat16 where
  toRational = toRational . bfloat16ToFloat

instance RealFrac BFloat16 where
  properFraction x =
    let (n, f) = properFraction (bfloat16ToFloat x)
     in (n, floatToBFloat16 f)

instance RealFloat BFloat16 where
  floatRadix _ = 2
  floatDigits _ = 8
  floatRange _ = (-125, 128)
  decodeFloat = decodeFloat . bfloat16ToFloat
  encodeFloat m e = floatToBFloat16 (encodeFloat m e)
  isNaN (BFloat16 w) = (w .&. 0x7fff) > 0x7f80
  isInfinite (BFloat16 w) = (w .&. 0x7fff) == 0x7f80
  isDenormalized (BFloat16 w) = (w .&. 0x7f80) == 0 && (w .&. 0x007f) /= 0
  isNegativeZero (BFloat16 w) = w == 0x8000
  isIEEE _ = True
  atan2 a b = floatToBFloat16 (atan2 (bfloat16ToFloat a) (bfloat16ToFloat b))

newtype instance U.MVector s BFloat16 = MV_BFloat16 (U.MVector s Word16)

newtype instance U.Vector BFloat16 = V_BFloat16 (U.Vector Word16)

instance VGM.MVector U.MVector BFloat16 where
  {-# INLINE basicLength #-}
  basicLength (MV_BFloat16 v) = VGM.basicLength v
  {-# INLINE basicUnsafeSlice #-}
  basicUnsafeSlice i n (MV_BFloat16 v) = MV_BFloat16 (VGM.basicUnsafeSlice i n v)
  {-# INLINE basicOverlaps #-}
  basicOverlaps (MV_BFloat16 a) (MV_BFloat16 b) = VGM.basicOverlaps a b
  {-# INLINE basicUnsafeNew #-}
  basicUnsafeNew n = MV_BFloat16 <$> VGM.basicUnsafeNew n
  {-# INLINE basicInitialize #-}
  basicInitialize (MV_BFloat16 v) = VGM.basicInitialize v
  {-# INLINE basicUnsafeReplicate #-}
  basicUnsafeReplicate n (BFloat16 w) = MV_BFloat16 <$> VGM.basicUnsafeReplicate n w
  {-# INLINE basicUnsafeRead #-}
  basicUnsafeRead (MV_BFloat16 v) i = BFloat16 <$> VGM.basicUnsafeRead v i
  {-# INLINE basicUnsafeWrite #-}
  basicUnsafeWrite (MV_BFloat16 v) i (BFloat16 w) = VGM.basicUnsafeWrite v i w
  {-# INLINE basicClear #-}
  basicClear (MV_BFloat16 v) = VGM.basicClear v
  {-# INLINE basicSet #-}
  basicSet (MV_BFloat16 v) (BFloat16 w) = VGM.basicSet v w
  {-# INLINE basicUnsafeCopy #-}
  basicUnsafeCopy (MV_BFloat16 a) (MV_BFloat16 b) = VGM.basicUnsafeCopy a b
  {-# INLINE basicUnsafeMove #-}
  basicUnsafeMove (MV_BFloat16 a) (MV_BFloat16 b) = VGM.basicUnsafeMove a b
  {-# INLINE basicUnsafeGrow #-}
  basicUnsafeGrow (MV_BFloat16 v) n = MV_BFloat16 <$> VGM.basicUnsafeGrow v n

instance VG.Vector U.Vector BFloat16 where
  {-# INLINE basicUnsafeFreeze #-}
  basicUnsafeFreeze (MV_BFloat16 v) = V_BFloat16 <$> VG.basicUnsafeFreeze v
  {-# INLINE basicUnsafeThaw #-}
  basicUnsafeThaw (V_BFloat16 v) = MV_BFloat16 <$> VG.basicUnsafeThaw v
  {-# INLINE basicLength #-}
  basicLength (V_BFloat16 v) = VG.basicLength v
  {-# INLINE basicUnsafeSlice #-}
  basicUnsafeSlice i n (V_BFloat16 v) = V_BFloat16 (VG.basicUnsafeSlice i n v)
  {-# INLINE basicUnsafeIndexM #-}
  basicUnsafeIndexM (V_BFloat16 v) i = BFloat16 <$> VG.basicUnsafeIndexM v i
  {-# INLINE basicUnsafeCopy #-}
  basicUnsafeCopy (MV_BFloat16 dst) (V_BFloat16 src) = VG.basicUnsafeCopy dst src
  {-# INLINE elemseq #-}
  elemseq _ x y = unBFloat16 x `seq` y

instance U.Unbox BFloat16

-- ============================================================================
-- Compiled Scalar Data Types, Literals, Constant Vectors & TensorScalar
-- ============================================================================

data DType = F16 | BF16 | F32 | F64 | I64
  deriving (Eq, Ord, Show)

-- | Scalar storage element size in bytes for a compiled 'DType'.
{-# INLINE dtypeBytes #-}
dtypeBytes :: DType -> Int
dtypeBytes F16 = 2
dtypeBytes BF16 = 2
dtypeBytes F32 = 4
dtypeBytes F64 = 8
dtypeBytes I64 = 8

-- | True for continuous floating-point types ('F16', 'BF16', 'F32', 'F64').
{-# INLINE isFloatDType #-}
isFloatDType :: DType -> Bool
isFloatDType I64 = False
isFloatDType _ = True

-- | True for 16-bit half-precision storage types ('F16', 'BF16').
{-# INLINE isHalfDType #-}
isHalfDType :: DType -> Bool
isHalfDType F16 = True
isHalfDType BF16 = True
isHalfDType _ = False

-- | Register arithmetic / accumulation precision used inside 'Data.Tensor.Compiler.IR.OpMapReduce'
-- ('F16' and 'BF16' compute and accumulate in 'F32').
{-# INLINE computeDType #-}
computeDType :: DType -> DType
computeDType F16 = F32
computeDType BF16 = F32
computeDType dt = dt

data ScalarLit
  = LitF16 !Float16
  | LitBF16 !BFloat16
  | LitF32 !Float
  | LitF64 !Double
  | LitI64 !Int64
  deriving (Show)

scalarLitKey :: ScalarLit -> (Int, Word64)
scalarLitKey (LitF16 x) = (0, fromIntegral (unFloat16 x))
scalarLitKey (LitBF16 x) = (1, fromIntegral (unBFloat16 x))
scalarLitKey (LitF32 x) = (2, fromIntegral (castFloatToWord32 x))
scalarLitKey (LitF64 x) = (3, castDoubleToWord64 x)
scalarLitKey (LitI64 n) = (4, fromIntegral n)

instance Eq ScalarLit where
  a == b = scalarLitKey a == scalarLitKey b

instance Ord ScalarLit where
  compare a b = compare (scalarLitKey a) (scalarLitKey b)

data ConstVec
  = ConstF16 !(VS.Vector Float16)
  | ConstBF16 !(VS.Vector BFloat16)
  | ConstF32 !(VS.Vector Float)
  | ConstF64 !(VS.Vector Double)
  | ConstI64 !(VS.Vector Int)

instance Eq ConstVec where
  ConstF16 a == ConstF16 b =
    (VS.unsafeCast a :: VS.Vector Word16) == VS.unsafeCast b
  ConstBF16 a == ConstBF16 b =
    (VS.unsafeCast a :: VS.Vector Word16) == VS.unsafeCast b
  ConstF32 a == ConstF32 b =
    (VS.unsafeCast a :: VS.Vector Word32) == VS.unsafeCast b
  ConstF64 a == ConstF64 b =
    (VS.unsafeCast a :: VS.Vector Word64) == VS.unsafeCast b
  ConstI64 a == ConstI64 b = a == b
  _ == _ = False

instance Ord ConstVec where
  compare (ConstF16 a) (ConstF16 b) =
    compare (VS.unsafeCast a :: VS.Vector Word16) (VS.unsafeCast b)
  compare (ConstF16 _) _ = LT
  compare _ (ConstF16 _) = GT
  compare (ConstBF16 a) (ConstBF16 b) =
    compare (VS.unsafeCast a :: VS.Vector Word16) (VS.unsafeCast b)
  compare (ConstBF16 _) _ = LT
  compare _ (ConstBF16 _) = GT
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
  show (ConstF16 v) = "ConstF16[" ++ show (VS.length v) ++ "]"
  show (ConstBF16 v) = "ConstBF16[" ++ show (VS.length v) ++ "]"
  show (ConstF32 v) = "ConstF32[" ++ show (VS.length v) ++ "]"
  show (ConstF64 v) = "ConstF64[" ++ show (VS.length v) ++ "]"
  show (ConstI64 v) = "ConstI64[" ++ show (VS.length v) ++ "]"

constVecLength :: ConstVec -> Int
constVecLength (ConstF16 v) = VS.length v
constVecLength (ConstBF16 v) = VS.length v
constVecLength (ConstF32 v) = VS.length v
constVecLength (ConstF64 v) = VS.length v
constVecLength (ConstI64 v) = VS.length v

constVecDType :: ConstVec -> DType
constVecDType (ConstF16 _) = F16
constVecDType (ConstBF16 _) = BF16
constVecDType (ConstF32 _) = F32
constVecDType (ConstF64 _) = F64
constVecDType (ConstI64 _) = I64

constIdentity :: ConstVec -> (Ptr (), Int, Int, DType)
constIdentity cv = case cv of
  ConstF16 v ->
    let (fp, off, len) = VS.unsafeToForeignPtr v
     in (castPtr (unsafeForeignPtrToPtr fp), off, len, F16)
  ConstBF16 v ->
    let (fp, off, len) = VS.unsafeToForeignPtr v
     in (castPtr (unsafeForeignPtrToPtr fp), off, len, BF16)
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
  dtypeOf :: DType
  toScalarLit :: e -> ScalarLit
  packConstVec :: VS.Vector e -> ConstVec

instance TensorScalar Float16 where
  dtypeOf = F16
  toScalarLit = LitF16
  packConstVec = ConstF16

instance TensorScalar BFloat16 where
  dtypeOf = BF16
  toScalarLit = LitBF16
  packConstVec = ConstBF16

instance TensorScalar Float where
  dtypeOf = F32
  toScalarLit = LitF32
  packConstVec = ConstF32

instance TensorScalar Double where
  dtypeOf = F64
  toScalarLit = LitF64
  packConstVec = ConstF64

instance TensorScalar Int where
  dtypeOf =
    if sizeOf (0 :: Int) == 8
      then I64
      else error "HTensor: Int backend requires 64-bit Int (sizeOf Int == 8)"
  toScalarLit = LitI64 . fromIntegral
  packConstVec = ConstI64
