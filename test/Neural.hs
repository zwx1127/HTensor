{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE FlexibleContexts #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE PolyKinds #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}
{-# LANGUAGE TypeOperators #-}

module Neural where

import Data.Tensor.Linear
import Data.Tensor.Shape
import Data.Tensor.Source
import Data.Tensor.Source.Storable
import GHC.TypeLits (KnownNat)

data Layer m n a = Layer
  { w :: Matrix S n m a,
    b :: Vector S n a,
    f :: Exp a -> Exp a,
    f' :: Exp a -> Exp a
  }

-- | Pre-compiled execution plans for a single layer at fixed batch size @p@.
-- Every plan's input shapes and output shape are checked at compile time.
data CompiledLayer p m n a = CompiledLayer
  { clLayer :: !(Layer m n a),
    clForwardZ :: !(CompiledPlan '[p >< m >< Z, n >< m >< Z, n >< Z] (p >< n >< Z) a),
    clActivate :: !(CompiledPlan '[p >< n >< Z] (p >< n >< Z) a),
    clForwardA :: !(CompiledPlan '[p >< m >< Z, n >< m >< Z, n >< Z] (p >< n >< Z) a),
    clBackward :: !(CompiledPlan '[p >< n >< Z, n >< m >< Z, p >< m >< Z] (p >< m >< Z) a),
    clBackwardEnd :: !(CompiledPlan '[p >< m >< Z, n >< m >< Z, n >< Z, p >< n >< Z] (p >< n >< Z) a),
    clUpdateW :: !(CompiledPlan '[n >< m >< Z, p >< n >< Z, p >< m >< Z] (n >< m >< Z) a),
    clUpdateB :: !(CompiledPlan '[n >< Z, p >< n >< Z] (n >< Z) a)
  }

infixr 5 :~:

data Neural m n a where
  Neural ::
    (KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
    Layer m n a ->
    Neural m n a
  (:~:) ::
    (KnownNat m, KnownNat n, KnownNat o, TensorScalar a, Floating a) =>
    Neural m o a ->
    Neural o n a ->
    Neural m n a

data CompiledNeural p m n a where
  CNeural ::
    (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
    CompiledLayer p m n a ->
    CompiledNeural p m n a
  (:~~:) ::
    (KnownNat p, KnownNat m, KnownNat n, KnownNat o, TensorScalar a, Floating a) =>
    CompiledNeural p m o a ->
    CompiledNeural p o n a ->
    CompiledNeural p m n a

compileLayer ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  a ->
  Layer m n a ->
  IO (CompiledLayer p m n a)
compileLayer rate l@Layer {f = act, f' = act'} = do
  pForwardZ <- compile3 $ \x wE bE -> (x |*| transpose wE) |+| broadcastRow bE
  pActivate <- compile1 $ \z -> mapTensor act z
  pForwardA <- compile3 $ \x wE bE -> mapTensor act ((x |*| transpose wE) |+| broadcastRow bE)
  pBackward <- compile3 $ \e wE z -> (e |*| wE) |⊙| mapTensor act' z
  pBackwardEnd <- compile4 $ \x wE bE y ->
    letTensor ((x |*| transpose wE) |+| broadcastRow bE) $ \z ->
      (mapTensor act z |-| y) |⊙| mapTensor act' z
  pUpdateW <- compile3 $ \wE e aIn ->
    wE |-| (rate .*| (transpose e |*| aIn))
  pUpdateB <- compile2 $ \bE e ->
    bE |-| cv2v (rate .*| (transpose e |*| (oneTensor :: Matrix E p 1 a)))
  return
    CompiledLayer
      { clLayer = l,
        clForwardZ = pForwardZ,
        clActivate = pActivate,
        clForwardA = pForwardA,
        clBackward = pBackward,
        clBackwardEnd = pBackwardEnd,
        clUpdateW = pUpdateW,
        clUpdateB = pUpdateB
      }

compileNeural ::
  forall p m n a.
  (KnownNat p) =>
  a ->
  Neural m n a ->
  IO (CompiledNeural p m n a)
compileNeural rate (Neural l) = CNeural <$> compileLayer @p rate l
compileNeural rate (n1 :~: n2) = (:~~:) <$> compileNeural @p rate n1 <*> compileNeural @p rate n2

extractNeural :: CompiledNeural p m n a -> Neural m n a
extractNeural (CNeural cl) = Neural (clLayer cl)
extractNeural (c1 :~~: c2) = extractNeural c1 :~: extractNeural c2

stepCompiledRoot ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  Matrix S p m a ->
  Matrix S p n a ->
  CompiledNeural p m n a ->
  IO (CompiledNeural p m n a)
stepCompiledRoot xIn y (CNeural cl) = do
  let l = clLayer cl
  e <- run4 (clBackwardEnd cl) xIn (w l) (b l) y
  w' <- run3 (clUpdateW cl) (w l) e xIn
  b' <- run2 (clUpdateB cl) (b l) e
  let !l' = l {w = w', b = b'}
  return (CNeural cl {clLayer = l'})
stepCompiledRoot xIn y (CNeural cl :~~: rest) = do
  let l = clLayer cl
  zNext <- run3 (clForwardZ cl) xIn (w l) (b l)
  aNext <- run1 (clActivate cl) zNext
  (rest', e) <- stepCompiled (zNext, aNext) y rest
  w' <- run3 (clUpdateW cl) (w l) e xIn
  b' <- run2 (clUpdateB cl) (b l) e
  let !l' = l {w = w', b = b'}
  return (CNeural cl {clLayer = l'} :~~: rest')
stepCompiledRoot _ _ ((_ :~~: _) :~~: _) =
  error "Neural.stepCompiledRoot: left-nested (:~:) networks are not supported; associate to the right"

stepCompiled ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  (Matrix S p m a, Matrix S p m a) ->
  Matrix S p n a ->
  CompiledNeural p m n a ->
  IO (CompiledNeural p m n a, Matrix S p m a)
stepCompiled (zIn, xIn) y (CNeural cl) = do
  let l = clLayer cl
  e <- run4 (clBackwardEnd cl) xIn (w l) (b l) y
  ePrev <- run3 (clBackward cl) e (w l) zIn
  w' <- run3 (clUpdateW cl) (w l) e xIn
  b' <- run2 (clUpdateB cl) (b l) e
  let !l' = l {w = w', b = b'}
  return (CNeural cl {clLayer = l'}, ePrev)
stepCompiled (zIn, xIn) y (CNeural cl :~~: rest) = do
  let l = clLayer cl
  -- Compute pre-activation z once, then apply activation directly to zNext (no duplicate GEMM!)
  zNext <- run3 (clForwardZ cl) xIn (w l) (b l)
  aNext <- run1 (clActivate cl) zNext
  (rest', e) <- stepCompiled (zNext, aNext) y rest
  ePrev <- run3 (clBackward cl) e (w l) zIn
  w' <- run3 (clUpdateW cl) (w l) e xIn
  b' <- run2 (clUpdateB cl) (b l) e
  let !l' = l {w = w', b = b'}
  return (CNeural cl {clLayer = l'} :~~: rest', ePrev)
stepCompiled _ _ ((_ :~~: _) :~~: _) =
  error "Neural.stepCompiled: left-nested (:~:) networks are not supported; associate to the right"

trainLoop ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  Int ->
  a ->
  Matrix S p m a ->
  Matrix S p n a ->
  Neural m n a ->
  IO (Neural m n a)
trainLoop totalSteps rate x y net = do
  cnet0 <- compileNeural @p rate net
  cnetFinal <- go totalSteps cnet0
  return (extractNeural cnetFinal)
  where
    go 0 !cn = return cn
    go k !cn = do
      !cn' <- stepCompiledRoot x y cn
      go (k - 1) cn'

predict ::
  forall p m n a.
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  Matrix S p m a ->
  Neural m n a ->
  IO (Matrix S p n a)
predict x net = do
  cnet <- compileNeural @p 0 net
  predictCompiled x cnet

predictCompiled ::
  (KnownNat p, KnownNat m, KnownNat n, TensorScalar a, Floating a) =>
  Matrix S p m a ->
  CompiledNeural p m n a ->
  IO (Matrix S p n a)
predictCompiled x (CNeural cl) =
  let l = clLayer cl
   in run3 (clForwardA cl) x (w l) (b l)
predictCompiled x (CNeural cl :~~: rest) = do
  let l = clLayer cl
  a <- run3 (clForwardA cl) x (w l) (b l)
  predictCompiled a rest
predictCompiled _ ((_ :~~: _) :~~: _) =
  error "Neural.predictCompiled: left-nested (:~:) networks are not supported; associate to the right"
