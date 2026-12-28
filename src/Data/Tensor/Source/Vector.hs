{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.Source.Vector
  ( V,
    Tensor (..),
  )
where

import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Vector as V
import qualified Data.Vector.Unboxed as U

data V

instance TensorRepr V where
  data Tensor V sh e where
    TVector :: (TensorShape sh) => !(U.Vector Int) -> !(V.Vector e) -> Tensor V sh e

  {-# INLINE tensorDims #-}
  tensorDims (TVector dimsU _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor V sh1 e -> Tensor V sh2 e
  reshape (TVector d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Vector.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TVector (U.fromList d2) vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor V sh1 e -> Tensor V sh2 e
  unsafeReshape (TVector d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Vector.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TVector (U.fromList d2) vec

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor V sh1 e -> Tensor V sh2 e
  unsafeCoerceShape dims (TVector _ vec) =
    case validateRuntimeDims (shapeSpecs @sh2) dims of
      Right valid -> TVector (U.fromList valid) vec
      Left err -> error ("Data.Tensor.Source.Vector.generalizeShape: " ++ show err)

instance Fillable V e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor V sh e
  repeatTensor x = TVector (staticDimsU @sh) (V.replicate (shapeSize sh) x)

  {-# INLINE repeatTensorWithDims #-}
  repeatTensorWithDims :: forall sh. (TensorShape sh) => [Int] -> e -> Tensor V sh e
  repeatTensorWithDims dims x =
    case validateRuntimeDims (shapeSpecs @sh) dims of
      Right valid ->
        let dimsU = U.fromList valid
         in TVector dimsU (V.replicate (U.product dimsU) x)
      Left err -> error ("Data.Tensor.Source.Vector.repeatTensorWithDims: " ++ show err)

instance Source V e where
  {-# INLINE linearIndex #-}
  linearIndex (TVector _ vec) ix = vec V.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TVector _ vec) ix = vec `V.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor V sh e
  fromList xs =
    let n = shapeSize sh
        elems = exactList "Data.Tensor.Source.Vector.fromList" n (shapeStr sh) xs
     in TVector (staticDimsU @sh) (V.fromListN n elems)

  {-# INLINE fromListWithDims #-}
  fromListWithDims :: forall sh. (TensorShape sh) => [Int] -> [e] -> Either ShapeError (Tensor V sh e)
  fromListWithDims dims xs = do
    (validDims, n, elems) <- exactDynamicList (shapeSpecs @sh) dims xs
    return (TVector (U.fromList validDims) (V.fromListN n elems))

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor V sh e
  generate f =
    let f' = f . indexFrom sh
     in TVector (staticDimsU @sh) (V.generate (shapeSize sh) f')

  {-# INLINE generateWithDims #-}
  generateWithDims :: forall sh. (TensorShape sh) => [Int] -> (Index sh -> e) -> Tensor V sh e
  generateWithDims dims f =
    case validateRuntimeDims (shapeSpecs @sh) dims of
      Right validDims ->
        let dimsU = U.fromList validDims
         in TVector dimsU (V.generate (U.product dimsU) (f . fromIndexWithDims @sh validDims))
      Left err -> error ("Data.Tensor.Source.Vector.generateDyn: " ++ show err)

  {-# INLINE seqTensor #-}
  seqTensor (TVector dimsU vec) x = dimsU `seq` vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (TensorShape sh, Show e) => Tensor V sh e -> String
  tensorToString (TVector dimsU vec) = "(" ++ formatDims (U.toList dimsU) ++ ") " ++ show vec
