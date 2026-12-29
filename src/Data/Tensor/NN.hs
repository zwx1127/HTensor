{-# LANGUAGE AllowAmbiguousTypes #-}
{-# LANGUAGE NoStarIsType #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeFamilies #-}

-- | High-level, numerically stable, 100% differentiable neural network and
-- scientific computing building blocks compiled through HTensor's SSA IR.
module Data.Tensor.NN
  ( -- * Reductions & Statistics (Numeric & Named @#axis@ Labels)
    meanAll,
    meanAxis,
    meanNamed,
    varAxis,
    varNamed,

    -- * Activations (Polymorphic over 'Exp' & 'Tensor E')
    sigmoid,
    relu,
    leakyRelu,
    silu,
    gelu,
    softplus,

    -- * Normalization & Softmax (Numeric & Named @#axis@ Labels)
    logSoftmaxAxis,
    logSoftmaxNamed,
    softmaxAxis,
    softmaxNamed,
    layerNormAxis,
    layerNormNamed,
    rmsNormAxis,
    rmsNormNamed,

    -- * Loss Functions (Dense & Zero-One-Hot Sparse Token Cross-Entropy)
    mseLoss,
    binaryCrossEntropyWithLogits,
    crossEntropyWithLogitsAxis,
    crossEntropyWithLogitsNamed,
    sparseCrossEntropyWithLogitsAxis,
    sparseCrossEntropyWithLogitsNamed,

    -- * Layers (Embedding, Linear, Multi-Head Attention, Causal Attention, Dropout, 2D Convolution)
    embedding,
    linear,
    scaledDotProductAttention,
    causalScaledDotProductAttention,
    dropout,
    conv2d,
    conv2dBias,

    -- * Composable Single-Plan Optimizers (Arbitrary DiffTree)
    sgdStep,
    sgdMomentumStep,
    adamStep,
  )
where

import Data.Tensor.AD (DiffTree (..), shareTree)
import Data.Tensor.Compiler.Common (SymbolicOutputs (..))
import Data.Tensor.Compiler.IR (TensorScalar)
import Data.Tensor.Linear.Base (BatchedMatrix, Matrix, Scalar, Vector)
import Data.Tensor.Shape
import Data.Tensor.Source (unsafeReshape)
import Data.Tensor.Symbolic
import GHC.TypeLits ( type (*) )

-- ============================================================================
-- Reductions & Statistics
-- ============================================================================

-- | Arithmetic mean of all elements in a non-empty static or symbolic tensor.
{-# INLINE meanAll #-}
meanAll ::
  forall sh e.
  (TensorShape sh, CheckNonEmptyShape sh, Fractional e) =>
  Tensor E sh e ->
  Scalar E e
meanAll x =
  case traverse specAsStatic (shapeSpecs @sh) of
    Just ds -> (1 / fromIntegral (product ds)) .*| sumAll x
    Nothing -> mapTensor (/ sizeExp @sh) (sumAll x)

-- | Arithmetic mean along compile-time verified non-empty static or symbolic axis @ax@.
{-# INLINE meanAxis #-}
meanAxis ::
  forall ax sh e.
  (ValidNonEmptyAxis ax sh, Fractional e) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
meanAxis x =
  case specAsStatic (dimSpec @(AxisDim ax sh)) of
    Just n -> (1 / fromIntegral n) .*| sumAxis @ax x
    Nothing -> mapTensor (/ dimExp @(AxisDim ax sh)) (sumAxis @ax x)

-- | Arithmetic mean along a compile-time named axis label (e.g. @meanNamed \@'[\"feat\", \"batch\"] #batch x@).
{-# INLINE meanNamed #-}
meanNamed ::
  forall names name sh e.
  (ValidNamedNonEmptyAxis names name sh, Fractional e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
meanNamed _ = meanAxis @(LookupAxis name names)

-- | Population variance along axis @ax@: @mean((x - mean(x))^2)@.
{-# INLINE varAxis #-}
varAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, Fractional e) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) e
varAxis x =
  letTensor (expandAxis @ax @(AxisDim ax sh) (meanAxis @ax x)) $ \mu ->
    letTensor (x - mu) $ \centered ->
      meanAxis @ax (centered * centered)

-- | Population variance along a compile-time named axis label.
{-# INLINE varNamed #-}
varNamed ::
  forall names name sh e.
  (ValidNamedNormAxis names name sh, Fractional e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) e
varNamed _ = varAxis @(LookupAxis name names)

-- ============================================================================
-- Activations (Polymorphic over Scalar Exp, Fixed-Shape Tensor E, and Host Floats)
-- ============================================================================

-- | Logistic sigmoid: @1 / (1 + exp(-x))@. Works on 'Exp', 'Tensor E', and plain 'Floating' scalars.
{-# INLINE sigmoid #-}
sigmoid :: (Floating a) => a -> a
sigmoid x = 1 / (1 + exp (negate x))

-- | SiLU / Swish activation: @x * sigmoid(x)@. Works on 'Exp', 'Tensor E', and plain 'Floating' scalars.
{-# INLINE silu #-}
silu :: (Floating a) => a -> a
silu x = x / (1 + exp (negate x))

-- | Gaussian Error Linear Unit (Hendrycks & Gimpel tanh approximation).
-- Works on 'Exp', 'Tensor E', and plain 'Floating' scalars.
{-# INLINE gelu #-}
gelu :: (Floating a) => a -> a
gelu x =
  let c = sqrt (2 / pi)
   in 0.5 * x * (1 + tanh (c * (x + 0.044715 * x * x * x)))

-- | Leaky ReLU: @x > 0 ? x : alpha * x@.
{-# INLINE leakyRelu #-}
leakyRelu :: (Num e) => e -> Exp e -> Exp e
leakyRelu alpha x = selectPos x x (lit alpha * x)

-- | Numerically stable Softplus: @log(1 + exp(x)) = max(x, 0) + log(1 + exp(-|x|))@.
{-# INLINE softplus #-}
softplus :: (Floating e) => Exp e -> Exp e
softplus x = maxScalar x 0 + log (1 + exp (negate (abs x)))

-- ============================================================================
-- Numerically Stable Normalization & Softmax
-- ============================================================================

-- | Numerically stable log-softmax along axis @ax@ using max-shift log-sum-exp.
{-# INLINE logSoftmaxAxis #-}
logSoftmaxAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, Floating e) =>
  Tensor E sh e ->
  Tensor E sh e
logSoftmaxAxis x =
  letTensor (expandAxis @ax @(AxisDim ax sh) (stopGradTensor (maxAxis @ax x))) $ \mx ->
    letTensor (x - mx) $ \shifted ->
      letTensor (log (sumAxis @ax (exp shifted))) $ \lse ->
        shifted - expandAxis @ax @(AxisDim ax sh) lse

-- | Numerically stable log-softmax along a compile-time named axis label.
{-# INLINE logSoftmaxNamed #-}
logSoftmaxNamed ::
  forall names name sh e.
  (ValidNamedNormAxis names name sh, Floating e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E sh e
logSoftmaxNamed _ = logSoftmaxAxis @(LookupAxis name names)

-- | Numerically stable softmax along axis @ax@.
{-# INLINE softmaxAxis #-}
softmaxAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, Floating e) =>
  Tensor E sh e ->
  Tensor E sh e
softmaxAxis x =
  letTensor (expandAxis @ax @(AxisDim ax sh) (stopGradTensor (maxAxis @ax x))) $ \mx ->
    letTensor (exp (x - mx)) $ \ex ->
      letTensor (expandAxis @ax @(AxisDim ax sh) (sumAxis @ax ex)) $ \s ->
        ex / s

-- | Numerically stable softmax along a compile-time named axis label
-- (e.g. @softmaxNamed \@'[\"seqQ\", \"seqK\", \"heads\", \"batch\"] #seqK scores@).
{-# INLINE softmaxNamed #-}
softmaxNamed ::
  forall names name sh e.
  (ValidNamedNormAxis names name sh, Floating e) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E sh e
softmaxNamed _ = softmaxAxis @(LookupAxis name names)

-- | Layer normalization along axis @ax@: @(x - mean) / sqrt(var + eps)@.
{-# INLINE layerNormAxis #-}
layerNormAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, Floating e) =>
  e ->
  Tensor E sh e ->
  Tensor E sh e
layerNormAxis eps x =
  letTensor (expandAxis @ax @(AxisDim ax sh) (meanAxis @ax x)) $ \mu ->
    letTensor (x - mu) $ \centered ->
      letTensor (meanAxis @ax (centered * centered)) $ \v ->
        let invStd = mapTensor (\t -> 1 / sqrt (t + lit eps)) v
         in centered * expandAxis @ax @(AxisDim ax sh) invStd

-- | Layer normalization along a compile-time named axis label.
{-# INLINE layerNormNamed #-}
layerNormNamed ::
  forall names name sh e.
  (ValidNamedNormAxis names name sh, Floating e) =>
  Axis name ->
  e ->
  Tensor E sh e ->
  Tensor E sh e
layerNormNamed _ = layerNormAxis @(LookupAxis name names)

-- | Root Mean Square Layer Normalization along axis @ax@: @x / sqrt(mean(x^2) + eps)@.
{-# INLINE rmsNormAxis #-}
rmsNormAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, Floating e) =>
  e ->
  Tensor E sh e ->
  Tensor E sh e
rmsNormAxis eps x =
  letTensor (meanAxis @ax (x * x)) $ \ms ->
    let invRms = mapTensor (\t -> 1 / sqrt (t + lit eps)) ms
     in x * expandAxis @ax @(AxisDim ax sh) invRms

-- | Root Mean Square Layer Normalization along a compile-time named axis label.
{-# INLINE rmsNormNamed #-}
rmsNormNamed ::
  forall names name sh e.
  (ValidNamedNormAxis names name sh, Floating e) =>
  Axis name ->
  e ->
  Tensor E sh e ->
  Tensor E sh e
rmsNormNamed _ = rmsNormAxis @(LookupAxis name names)

-- ============================================================================
-- Loss Functions
-- ============================================================================

-- | Mean Squared Error loss: @mean((pred - target)^2)@.
{-# INLINE mseLoss #-}
mseLoss ::
  forall sh e.
  (TensorShape sh, CheckNonEmptyShape sh, Fractional e) =>
  Tensor E sh e ->
  Tensor E sh e ->
  Scalar E e
mseLoss preds targets =
  letTensor (preds - targets) $ \err ->
    meanAll (err * err)

-- | Numerically stable Binary Cross-Entropy with raw logits:
-- @mean(softplus(logits) - targets * logits)@.
{-# INLINE binaryCrossEntropyWithLogits #-}
binaryCrossEntropyWithLogits ::
  forall sh e.
  (TensorShape sh, CheckNonEmptyShape sh, Floating e) =>
  Tensor E sh e ->
  Tensor E sh e ->
  Scalar E e
binaryCrossEntropyWithLogits logits targets =
  meanAll (zipWithTensor (\l t -> softplus l - t * l) logits targets)

-- | Numerically stable multi-class Cross-Entropy with raw logits along class axis @ax@
-- against probability/one-hot targets of the same shape @sh@.
{-# INLINE crossEntropyWithLogitsAxis #-}
crossEntropyWithLogitsAxis ::
  forall ax sh e.
  (ValidNormAxis ax sh, CheckNonEmptyShape (RemoveAxis ax sh), Floating e) =>
  Tensor E sh e ->
  Tensor E sh e ->
  Scalar E e
crossEntropyWithLogitsAxis logits targets =
  letTensor (expandAxis @ax @(AxisDim ax sh) (stopGradTensor (maxAxis @ax logits))) $ \mx ->
    letTensor (logits - mx) $ \shifted ->
      letTensor (log (sumAxis @ax (exp shifted))) $ \lse ->
        let logProbs = shifted - expandAxis @ax @(AxisDim ax sh) lse
            perSample = sumAxis @ax (targets * logProbs)
         in negate (meanAll perSample)

-- | Multi-class Cross-Entropy with raw logits along a compile-time named class axis label.
{-# INLINE crossEntropyWithLogitsNamed #-}
crossEntropyWithLogitsNamed ::
  forall names name sh e.
  ( ValidNamedNormAxis names name sh,
    CheckNonEmptyShape (RemoveAxis (LookupAxis name names) sh),
    Floating e
  ) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E sh e ->
  Scalar E e
crossEntropyWithLogitsNamed _ = crossEntropyWithLogitsAxis @(LookupAxis name names)

-- | Numerically stable sparse integer-target Cross-Entropy with raw logits along class axis @ax@,
-- without materializing any @[Vocab, ...]@ one-hot tensor.
-- Out-of-range targets (such as @-1@ padding tokens) are ignored automatically under @ZeroOut@
-- semantics: they contribute @0@ loss, are excluded from the valid-token mean denominator
-- (clamped to @>= 1@), and receive exact @0@ logit gradients across the entire vocabulary.
{-# INLINE sparseCrossEntropyWithLogitsAxis #-}
sparseCrossEntropyWithLogitsAxis ::
  forall ax sh e.
  ( ValidNormAxis ax sh,
    CheckNonEmptyShape (RemoveAxis ax sh),
    TensorScalar e,
    Floating e
  ) =>
  Tensor E sh e ->
  Tensor E (RemoveAxis ax sh) Int ->
  Scalar E e
sparseCrossEntropyWithLogitsAxis logits targets =
  letTensor (stopGradTensor (maxAxis @ax logits)) $ \mx ->
    let mxExp = expandAxis @ax @(AxisDim ax sh) mx
        lse = mx + log (sumAxis @ax (exp (logits - mxExp)))
        picked = selectAlongAxis @ax logits targets
        validInt =
          mapTensor
            (\t -> selectGt t (-1) (selectGt (dimExp @(AxisDim ax sh)) t 1 0) 0)
            targets
        validMask = castTensor @e validInt
        validDenom =
          mapTensor
            (\c -> maxScalar c 1)
            (sumAll validMask)
     in sumAll (validMask * lse - picked) / validDenom

-- | Named-axis variant of 'sparseCrossEntropyWithLogitsAxis'
-- (e.g. @sparseCrossEntropyWithLogitsNamed \@'[\"vocab\", \"seq\", \"batch\"] #vocab logits targets@).
{-# INLINE sparseCrossEntropyWithLogitsNamed #-}
sparseCrossEntropyWithLogitsNamed ::
  forall names name sh e.
  ( ValidNamedNormAxis names name sh,
    CheckNonEmptyShape (RemoveAxis (LookupAxis name names) sh),
    TensorScalar e,
    Floating e
  ) =>
  Axis name ->
  Tensor E sh e ->
  Tensor E (RemoveAxis (LookupAxis name names) sh) Int ->
  Scalar E e
sparseCrossEntropyWithLogitsNamed _ = sparseCrossEntropyWithLogitsAxis @(LookupAxis name names)

-- ============================================================================
-- Layers: Embedding, Linear, 4D Multi-Head Attention, 2D Convolution
-- ============================================================================

-- | Sparse token/feature embedding lookup over a @[dModel, vocab]@ column-major weight table
-- and arbitrary-rank @tokSh@ integer token IDs, producing @[dModel, ..tokSh]@.
-- Out-of-range token IDs (such as @-1@ padding) map to the zero vector and accumulate @0@ gradient.
{-# INLINE embedding #-}
embedding ::
  forall dModel vocab tokSh e.
  (KnownDim dModel, KnownDim vocab, TensorShape tokSh, TensorShape (dModel ': tokSh)) =>
  Tensor E '[dModel, vocab] e ->
  Tensor E tokSh Int ->
  Tensor E (dModel ': tokSh) e
embedding = gatherAxis @1

-- | Fully connected affine projection: @x * transpose(w) + broadcastRow(b)@.
-- Supports both static @[Nat]@ and dynamic batch @[Dim]@ matrices!
{-# INLINE linear #-}
linear ::
  (KnownDim b, KnownDim inD, KnownDim outD, Num e) =>
  Matrix E b inD e ->
  Matrix E outD inD e ->
  Vector E outD e ->
  Matrix E b outD e
linear x w b = (x |*| transpose w) + broadcastRow b

-- | 4D Scaled Dot-Product Multi-Head Attention (supports dynamic @seqQ@, @seqK@, @heads@, @batch@!):
-- @softmax_#seqK((Q * K^T) / sqrt(dK)) * V@.
{-# INLINE scaledDotProductAttention #-}
scaledDotProductAttention ::
  forall seqQ seqK dK dV heads batch e.
  ( KnownDim seqQ,
    KnownDim seqK,
    KnownDim dK,
    KnownDim dV,
    KnownDim heads,
    KnownDim batch,
    CheckAxisNonEmpty 1 '[seqQ, seqK, heads, batch],
    CheckDimPositive "dK" dK,
    Floating e
  ) =>
  Tensor E '[seqQ, dK, heads, batch] e ->
  Tensor E '[seqK, dK, heads, batch] e ->
  Tensor E '[seqK, dV, heads, batch] e ->
  Tensor E '[seqQ, dV, heads, batch] e
scaledDotProductAttention q k v =
  let kT = permute @'[1, 0, 2, 3] k
      qk = q |*| kT
      scores = case specAsStatic (dimSpec @dK) of
        Just dKVal -> (1 / sqrt (fromIntegral dKVal)) .*| qk
        Nothing -> mapTensor (/ sqrt (dimExp @dK)) qk
      attn = softmaxNamed @'["seqQ", "seqK", "heads", "batch"] #seqK scores
   in attn |*| v

-- | 4D Causal Scaled Dot-Product Multi-Head Attention supporting static & dynamic shapes
-- across full-sequence training (@seqQ == seqK@), chunked prefill (@seqQ <= seqK@), and
-- single-step KV-cache decoding (@seqQ == 1@): masks positions @k > q + (seqK - seqQ)@
-- in registers via 'coordIdx' with zero mask tensor allocation.
{-# INLINE causalScaledDotProductAttention #-}
causalScaledDotProductAttention ::
  forall seqQ seqK dK dV heads batch e.
  ( KnownDim seqQ,
    KnownDim seqK,
    KnownDim dK,
    KnownDim dV,
    KnownDim heads,
    KnownDim batch,
    CheckAxisNonEmpty 1 '[seqQ, seqK, heads, batch],
    CheckDimPositive "dK" dK,
    Floating e
  ) =>
  Tensor E '[seqQ, dK, heads, batch] e ->
  Tensor E '[seqK, dK, heads, batch] e ->
  Tensor E '[seqK, dV, heads, batch] e ->
  Tensor E '[seqQ, dV, heads, batch] e
causalScaledDotProductAttention q k v =
  let kT = permute @'[1, 0, 2, 3] k
      qk = q |*| kT
      invSqrtDk = case specAsStatic (dimSpec @dK) of
        Just dKVal -> lit (1 / sqrt (fromIntegral dKVal))
        Nothing -> 1 / sqrt (dimExp @dK)
      posOffset = dimExp @seqK - dimExp @seqQ
      maskedScores =
        mapTensor
          (\s -> selectGt (coordIdx 1) (coordIdx 0 + posOffset) (lit (-1.0e4)) (s * invSqrtDk))
          qk
      attn = softmaxNamed @'["seqQ", "seqK", "heads", "batch"] #seqK maskedScores
   in attn |*| v

-- | Stateless inverted Dropout parameterized by drop probability @rate@ in @[0, 1)@
-- and a symbolic 'Scalar E' seed. Recomputes the mask deterministically in registers
-- during reverse-mode AD with zero mask buffer memory traffic.
{-# INLINE dropout #-}
dropout ::
  (TensorShape sh, Floating e, Ord e) =>
  e ->
  Scalar E e ->
  Tensor E sh e ->
  Tensor E sh e
dropout rate seed x
  | rate <= 0 = x
  | rate >= 1 = fillTensor 0
  | otherwise =
      let keepScale = 1 / (1 - rate)
       in zipWithTensor
            (\s xv -> selectGt (randU01 0 s) (lit rate) (lit keepScale * xv) 0)
            (broadcastScalar seed)
            x
-- lowered to @im2col@ ('OpScatter') + a single strided-batched BLAS/cuBLAS GEMM.
-- Column-major layout: input @'[h, w, cIn, batch]@, kernel @'[kH, kW, cIn, cOut]@,
-- output @'[outH, outW, cOut, batch]@. Fully differentiable via reverse-mode AD.
{-# INLINE conv2d #-}
conv2d ::
  forall sH sW h w cIn cOut batch kH kW outH outW e.
  (ValidConv2D sH sW h w cIn cOut batch kH kW outH outW) =>
  Tensor E '[h, w, cIn, batch] e ->
  Tensor E '[kH, kW, cIn, cOut] e ->
  Tensor E '[outH, outW, cOut, batch] e
conv2d x k =
  let col :: BatchedMatrix E (outH * outW) (kH * kW * cIn) batch e
      col = im2col @kH @kW @sH @sW @outH @outW x
      kMat :: Matrix E (kH * kW * cIn) cOut e
      kMat = unsafeReshape k
      kBatched :: BatchedMatrix E (kH * kW * cIn) cOut batch e
      kBatched = expandAxis @2 @batch kMat
      outFlat :: BatchedMatrix E (outH * outW) cOut batch e
      outFlat = col |*| kBatched
   in unsafeReshape outFlat

-- | 2D convolution with zero-copy broadcast per-output-channel bias.
{-# INLINE conv2dBias #-}
conv2dBias ::
  forall sH sW h w cIn cOut batch kH kW outH outW e.
  (ValidConv2D sH sW h w cIn cOut batch kH kW outH outW, Num e) =>
  Tensor E '[h, w, cIn, batch] e ->
  Tensor E '[kH, kW, cIn, cOut] e ->
  Vector E cOut e ->
  Tensor E '[outH, outW, cOut, batch] e
conv2dBias x k b =
  let b4d = expandAxis @3 @batch (expandAxis @1 @outW (expandAxis @0 @outH b))
   in conv2d @sH @sW x k + b4d

-- ============================================================================
-- Composable Single-Plan Optimizers over Arbitrary DiffTree
-- ============================================================================

-- | Pure symbolic SGD parameter update over an arbitrary 'DiffTree'.
{-# INLINE sgdStep #-}
sgdStep ::
  (DiffTree t, Num e, SymOutElem t ~ e) =>
  e ->
  t ->
  t ->
  t
sgdStep lr = zipWithTree (\p g -> p - (lr .*| g))

-- | Pure symbolic SGD with Momentum update over an arbitrary 'DiffTree':
-- @v' = beta * v + grad; p' = p - lr * v'@. Returns @(params', vel')@
-- with explicit @O(1)@ DAG sharing on @vel'@.
{-# INLINE sgdMomentumStep #-}
sgdMomentumStep ::
  (DiffTree t, TensorScalar e, SymOutElem t ~ e) =>
  e ->
  e ->
  t ->
  t ->
  t ->
  (t, t)
sgdMomentumStep lr beta params grads vel =
  let vel' = shareTree (zipWithTree (\v g -> (beta .*| v) + g) vel grads)
      params' = zipWithTree (\p v' -> p - (lr .*| v')) params vel'
   in (params', vel')

-- | Pure symbolic Adam update over an arbitrary 'DiffTree'.
-- Takes bias-correction divisors @invBc1 = 1 / (1 - beta1^t)@ and
-- @invBc2 = 1 / (1 - beta2^t)@ as symbolic 'Scalar E' inputs so one compiled
-- 'Plan' runs all training steps without recompilation.
-- Returns @(params', m', v')@ with explicit @O(1)@ DAG sharing on @m'@, @v'@, and @grads@.
--
-- /Mixed-precision note:/ When training 'Data.Tensor.DType.BFloat16' or 'Data.Tensor.DType.Float16'
-- models, keep master weights and Adam moments @(m, v)@ in 'Float' (@FP32@) and cast
-- half-precision gradients via 'Data.Tensor.Symbolic.castTensor' (since @0.999 :: BFloat16@
-- rounds to @1.0@ and @1e-8 :: Float16@ underflows to @0.0@).
{-# INLINE adamStep #-}
adamStep ::
  (DiffTree t, TensorScalar e, Floating e, SymOutElem t ~ e) =>
  e ->
  e ->
  e ->
  e ->
  Scalar E e ->
  Scalar E e ->
  t ->
  t ->
  t ->
  t ->
  (t, t, t)
adamStep lr beta1 beta2 eps invBc1 invBc2 params grads0 m v =
  let grads = shareTree grads0
      m' = shareTree (zipWithTree (\mi g -> (beta1 .*| mi) + ((1 - beta1) .*| g)) m grads)
      v' = shareTree (zipWithTree (\vi g -> (beta2 .*| vi) + ((1 - beta2) .*| (g * g))) v grads)
      params' =
        zipWith3Tree
          ( \p mi' vi' ->
              let mHat = scaleTensor invBc1 mi'
                  vHat = scaleTensor invBc2 vi'
               in zipWith3Tensor (\pi' mh vh -> pi' - lit lr * mh / (sqrt vh + lit eps)) p mHat vHat
          )
          params
          m'
          v'
   in (params', m', v')
