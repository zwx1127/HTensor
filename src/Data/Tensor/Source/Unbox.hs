{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.Source.Unbox
  ( U,
    Tensor (..),
  )
where

import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Vector.Unboxed as U

data U

instance TensorRepr U where
  data Tensor U sh e where
    TUnbox :: (TensorShape sh) => !(U.Vector Int) -> !(U.Vector e) -> Tensor U sh e

  {-# INLINE tensorDims #-}
  tensorDims (TUnbox dimsU _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor U sh1 e -> Tensor U sh2 e
  reshape (TUnbox d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Unbox.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TUnbox (U.fromList d2) vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor U sh1 e -> Tensor U sh2 e
  unsafeReshape (TUnbox d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Unbox.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TUnbox (U.fromList d2) vec

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor U sh1 e -> Tensor U sh2 e
  unsafeCoerceShape dims (TUnbox _ vec) =
    case validateRuntimeDims (shapeSpecs @sh2) dims of
      Right valid -> TUnbox (U.fromList valid) vec
      Left err -> error ("Data.Tensor.Source.Unbox.generalizeShape: " ++ show err)

instance (U.Unbox e) => Fillable U e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor U sh e
  repeatTensor x = TUnbox (staticDimsU @sh) (U.replicate (shapeSize sh) x)

  {-# INLINE repeatTensorWithDims #-}
  repeatTensorWithDims :: forall sh. (TensorShape sh) => [Int] -> e -> Tensor U sh e
  repeatTensorWithDims dims x =
    case validateRuntimeDims (shapeSpecs @sh) dims of
      Right valid ->
        let dimsU = U.fromList valid
         in TUnbox dimsU (U.replicate (U.product dimsU) x)
      Left err -> error ("Data.Tensor.Source.Unbox.repeatTensorWithDims: " ++ show err)

instance (U.Unbox e) => Source U e where
  {-# INLINE linearIndex #-}
  linearIndex (TUnbox _ vec) ix = vec U.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TUnbox _ vec) ix = vec `U.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor U sh e
  fromList xs =
    let n = shapeSize sh
        elems = exactList "Data.Tensor.Source.Unbox.fromList" n (shapeStr sh) xs
     in TUnbox (staticDimsU @sh) (U.fromListN n elems)

  {-# INLINE fromListWithDims #-}
  fromListWithDims :: forall sh. (TensorShape sh) => [Int] -> [e] -> Either ShapeError (Tensor U sh e)
  fromListWithDims dims xs = do
    (validDims, n, elems) <- exactDynamicList (shapeSpecs @sh) dims xs
    return (TUnbox (U.fromList validDims) (U.fromListN n elems))

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor U sh e
  generate f =
    let f' = f . indexFrom sh
     in TUnbox (staticDimsU @sh) (U.generate (shapeSize sh) f')

  {-# INLINE generateWithDims #-}
  generateWithDims :: forall sh. (TensorShape sh) => [Int] -> (Index sh -> e) -> Tensor U sh e
  generateWithDims dims f =
    case validateRuntimeDims (shapeSpecs @sh) dims of
      Right validDims ->
        let dimsU = U.fromList validDims
         in TUnbox dimsU (U.generate (U.product dimsU) (f . fromIndexWithDims @sh validDims))
      Left err -> error ("Data.Tensor.Source.Unbox.generateDyn: " ++ show err)

  {-# INLINE seqTensor #-}
  seqTensor (TUnbox dimsU vec) x = dimsU `seq` vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (TensorShape sh, Show e) => Tensor U sh e -> String
  tensorToString (TUnbox dimsU vec) = "(" ++ formatDims (U.toList dimsU) ++ ") " ++ show vec
