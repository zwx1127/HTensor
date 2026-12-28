{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

module Data.Tensor.Source.Storable
  ( S,
    Tensor (..),
    fromStorableVector,
    fromStorableVectorDyn,
    fromStorableVectorDynEither,
    toStorableVector,
    toMStorableVector,
    unsafeWithTensor,
    unsafeWithMutTensor,
    fromSource,
    fromUnbox,
    toUnbox,
  )
where

import Data.Tensor.Shape
import Data.Tensor.Source
import qualified Data.Tensor.Source.Unbox as UT
import qualified Data.Vector.Storable as VS
import qualified Data.Vector.Storable.Mutable as VSM
import qualified Data.Vector.Unboxed as U
import Foreign.Ptr (Ptr)
import Foreign.Storable (Storable)

data S

checkValidDimsOrErr :: forall sh. (TensorShape sh) => String -> [Int] -> U.Vector Int
checkValidDimsOrErr caller dims =
  case validateRuntimeDims (shapeSpecs @sh) dims of
    Right valid -> U.fromList valid
    Left err ->
      error $
        caller
          ++ ": invalid runtime dimensions "
          ++ show dims
          ++ " for shape "
          ++ formatSpecs (shapeSpecs @sh)
          ++ " ("
          ++ show err
          ++ ")"

instance TensorRepr S where
  data Tensor S sh e where
    TStorable :: (TensorShape sh) => !(U.Vector Int) -> !(VS.Vector e) -> Tensor S sh e

  {-# INLINE tensorDims #-}
  tensorDims (TStorable dimsU _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor S sh1 e -> Tensor S sh2 e
  reshape (TStorable d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Storable.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TStorable (U.fromList d2) vec

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor S sh1 e -> Tensor S sh2 e
  unsafeReshape (TStorable d1 vec) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Storable.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TStorable (U.fromList d2) vec

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor S sh1 e -> Tensor S sh2 e
  unsafeCoerceShape dims (TStorable _ vec) =
    TStorable (checkValidDimsOrErr @sh2 "Data.Tensor.Source.Storable.generalizeShape" dims) vec

instance TensorRepr (Mut S) where
  data Tensor (Mut S) sh e where
    TMStorable :: (TensorShape sh) => !(U.Vector Int) -> !(VSM.IOVector e) -> Tensor (Mut S) sh e

  {-# INLINE tensorDims #-}
  tensorDims (TMStorable dimsU _) = U.toList dimsU

  {-# INLINE reshape #-}
  reshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2, Size sh1 ~ Size sh2) => Tensor (Mut S) sh1 e -> Tensor (Mut S) sh2 e
  reshape (TMStorable d1 mv) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Storable.reshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TMStorable (U.fromList d2) mv

  {-# INLINE unsafeReshape #-}
  unsafeReshape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => Tensor (Mut S) sh1 e -> Tensor (Mut S) sh2 e
  unsafeReshape (TMStorable d1 mv) =
    let d2 = resolveReshapeDims "Data.Tensor.Source.Storable.unsafeReshape" (shapeSpecs @sh1) (U.toList d1) (shapeSpecs @sh2)
     in TMStorable (U.fromList d2) mv

  {-# INLINE unsafeCoerceShape #-}
  unsafeCoerceShape :: forall sh1 sh2 e. (TensorShape sh1, TensorShape sh2) => [Int] -> Tensor (Mut S) sh1 e -> Tensor (Mut S) sh2 e
  unsafeCoerceShape dims (TMStorable _ mv) =
    TMStorable (checkValidDimsOrErr @sh2 "Data.Tensor.Source.Storable.generalizeShape" dims) mv

instance (Storable e) => MutableRepr S e where
  {-# INLINE newMut #-}
  newMut :: forall sh. (Shape sh) => IO (Tensor (Mut S) sh e)
  newMut = TMStorable (staticDimsU @sh) <$> VSM.new (shapeSize sh)

  {-# INLINE newMutWithDims #-}
  newMutWithDims :: forall sh. (TensorShape sh) => [Int] -> IO (Tensor (Mut S) sh e)
  newMutWithDims dims = do
    let dimsU = checkValidDimsOrErr @sh "Data.Tensor.Source.Storable.newMutWithDims" dims
    TMStorable dimsU <$> VSM.new (U.product dimsU)

  {-# INLINE freeze #-}
  freeze :: forall sh. (TensorShape sh) => Tensor (Mut S) sh e -> IO (Tensor S sh e)
  freeze (TMStorable dimsU mv) = TStorable dimsU <$> VS.freeze mv

  {-# INLINE unsafeFreeze #-}
  unsafeFreeze :: forall sh. (TensorShape sh) => Tensor (Mut S) sh e -> IO (Tensor S sh e)
  unsafeFreeze (TMStorable dimsU mv) = TStorable dimsU <$> VS.unsafeFreeze mv

  {-# INLINE thaw #-}
  thaw :: forall sh. (TensorShape sh) => Tensor S sh e -> IO (Tensor (Mut S) sh e)
  thaw (TStorable dimsU vec) = TMStorable dimsU <$> VS.thaw vec

instance (Storable e) => Fillable S e where
  {-# INLINE repeatTensor #-}
  repeatTensor :: forall sh. (Shape sh) => e -> Tensor S sh e
  repeatTensor x = TStorable (staticDimsU @sh) (VS.replicate (shapeSize sh) x)

  {-# INLINE repeatTensorWithDims #-}
  repeatTensorWithDims :: forall sh. (TensorShape sh) => [Int] -> e -> Tensor S sh e
  repeatTensorWithDims dims x =
    let dimsU = checkValidDimsOrErr @sh "Data.Tensor.Source.Storable.repeatTensorWithDims" dims
     in TStorable dimsU (VS.replicate (U.product dimsU) x)

instance (Storable e) => Source S e where
  {-# INLINE linearIndex #-}
  linearIndex (TStorable _ vec) ix = vec VS.! ix

  {-# INLINE unsafeLinearIndex #-}
  unsafeLinearIndex (TStorable _ vec) ix = vec `VS.unsafeIndex` ix

  {-# INLINE fromList #-}
  fromList :: forall sh. (Shape sh) => [e] -> Tensor S sh e
  fromList xs =
    let n = shapeSize sh
        elems = exactList "Data.Tensor.Source.Storable.fromList" n (shapeStr sh) xs
     in TStorable (staticDimsU @sh) (VS.fromListN n elems)

  {-# INLINE fromListWithDims #-}
  fromListWithDims :: forall sh. (TensorShape sh) => [Int] -> [e] -> Either ShapeError (Tensor S sh e)
  fromListWithDims dims xs = do
    (validDims, n, elems) <- exactDynamicList (shapeSpecs @sh) dims xs
    return (TStorable (U.fromList validDims) (VS.fromListN n elems))

  {-# INLINE generate #-}
  generate :: forall sh. (Shape sh) => (Index sh -> e) -> Tensor S sh e
  generate f =
    let f' = f . indexFrom sh
     in TStorable (staticDimsU @sh) (VS.generate (shapeSize sh) f')

  {-# INLINE generateWithDims #-}
  generateWithDims :: forall sh. (TensorShape sh) => [Int] -> (Index sh -> e) -> Tensor S sh e
  generateWithDims dims f =
    let dimsU = checkValidDimsOrErr @sh "Data.Tensor.Source.Storable.generateDyn" dims
        validDims = U.toList dimsU
     in TStorable dimsU (VS.generate (U.product dimsU) (f . fromIndexWithDims @sh validDims))

  {-# INLINE seqTensor #-}
  seqTensor (TStorable dimsU vec) x = dimsU `seq` vec `seq` x

  {-# INLINE tensorToString #-}
  tensorToString :: forall sh. (TensorShape sh, Show e) => Tensor S sh e -> String
  tensorToString (TStorable dimsU vec) = "(" ++ formatDims (U.toList dimsU) ++ ") " ++ show vec

{-# INLINE fromStorableVector #-}
fromStorableVector :: forall sh e. (Shape sh, Storable e) => VS.Vector e -> Tensor S sh e
fromStorableVector vec
  | VS.length vec == n = TStorable (staticDimsU @sh) vec
  | otherwise =
      error $
        "fromStorableVector: expected length "
          ++ show n
          ++ " for shape "
          ++ shapeStr sh
          ++ ", got "
          ++ show (VS.length vec)
  where
    n = shapeSize sh

-- | Safe IO-boundary zero-copy constructor for algebraic/dynamic shapes @sh@ from a 'VS.Vector':
-- validates @dims@ against @sh@ (rank, fixed extents, positivity @>= 1@ for 'Sym', symbol consistency)
-- and checks @product dims == VS.length vec@.
fromStorableVectorDynEither ::
  forall sh ->
  (TensorShape sh, Storable e) =>
  [Int] ->
  VS.Vector e ->
  Either ShapeError (Tensor S sh e)
fromStorableVectorDynEither sh dims vec = do
  validDims <- validateRuntimeDims (shapeSpecs @sh) dims
  let expectedLen = product validDims
  if VS.length vec == expectedLen
    then Right (TStorable (U.fromList validDims) vec)
    else Left (ElementCountMismatch expectedLen (VS.length vec))

-- | Zero-copy constructor for algebraic/dynamic shapes @sh@ from a 'VS.Vector' (throwing on invalid dims or length).
fromStorableVectorDyn ::
  forall sh ->
  (TensorShape sh, Storable e) =>
  [Int] ->
  VS.Vector e ->
  Tensor S sh e
fromStorableVectorDyn sh dims vec =
  case fromStorableVectorDynEither sh dims vec of
    Right t -> t
    Left err ->
      error $
        "Data.Tensor.Source.Storable.fromStorableVectorDyn: shape validation failed for "
          ++ formatSpecs (shapeSpecs @sh)
          ++ " with dims="
          ++ show dims
          ++ " ("
          ++ show err
          ++ ")"

{-# INLINE toStorableVector #-}
toStorableVector :: Tensor S sh e -> VS.Vector e
toStorableVector (TStorable _ vec) = vec

{-# INLINE toMStorableVector #-}
toMStorableVector :: Tensor (Mut S) sh e -> VSM.IOVector e
toMStorableVector (TMStorable _ mv) = mv

{-# INLINE unsafeWithTensor #-}
unsafeWithTensor :: (Storable e) => Tensor S sh e -> (Ptr e -> IO a) -> IO a
unsafeWithTensor (TStorable _ vec) = VS.unsafeWith vec

{-# INLINE unsafeWithMutTensor #-}
unsafeWithMutTensor :: (Storable e) => Tensor (Mut S) sh e -> (Ptr e -> IO a) -> IO a
unsafeWithMutTensor (TMStorable _ mv) = VSM.unsafeWith mv

{-# INLINE fromSource #-}
fromSource :: forall r sh e. (Source r e, TensorShape sh, Storable e) => Tensor r sh e -> Tensor S sh e
fromSource t =
  let dims = tensorDims t
      n = product dims
   in TStorable (U.fromList dims) (VS.generate n (unsafeLinearIndex t))

{-# INLINE fromUnbox #-}
fromUnbox :: forall sh e. (TensorShape sh, U.Unbox e, Storable e) => Tensor UT.U sh e -> Tensor S sh e
fromUnbox (UT.TUnbox dimsU uvec) = TStorable dimsU (VS.convert uvec)

{-# INLINE toUnbox #-}
toUnbox :: forall sh e. (TensorShape sh, U.Unbox e, Storable e) => Tensor S sh e -> Tensor UT.U sh e
toUnbox (TStorable dimsU svec) = UT.TUnbox dimsU (VS.convert svec)
