module Data.Tensor.Compiler.Pretty
  ( prettyGraph,
    prettyLayout,
    prettyViewRef,
    prettyScalar,
    prettyScalarBlock,
    prettyMemoryPlan,
    prettyOptReport,
    prettyOptReportWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate)
import Data.Tensor.Compiler.Common (Compilable (..))
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Layout
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Compiler.SymDim

prettyScalarLit :: ScalarLit -> String
prettyScalarLit (LitF16 x) = show x ++ "h"
prettyScalarLit (LitBF16 x) = show x ++ "bf"
prettyScalarLit (LitF32 x) = show x ++ "f"
prettyScalarLit (LitF64 x) = show x
prettyScalarLit (LitI64 n) = show n

prettyScalar :: ScalarOp -> String
prettyScalar s = case s of
  SLit lit -> prettyScalarLit lit
  SArg i -> "a" ++ show i
  SLocal i -> "t" ++ show i
  SDimVar (DimId k) -> "d" ++ show k
  SNeg a -> "(-" ++ prettyScalar a ++ ")"
  SAbs a -> "abs(" ++ prettyScalar a ++ ")"
  SSignum a -> "sign(" ++ prettyScalar a ++ ")"
  SAdd a b -> "(" ++ prettyScalar a ++ " + " ++ prettyScalar b ++ ")"
  SSub a b -> "(" ++ prettyScalar a ++ " - " ++ prettyScalar b ++ ")"
  SMul a b -> "(" ++ prettyScalar a ++ " * " ++ prettyScalar b ++ ")"
  SDiv a b -> "(" ++ prettyScalar a ++ " / " ++ prettyScalar b ++ ")"
  SExp a -> "exp(" ++ prettyScalar a ++ ")"
  SLog a -> "log(" ++ prettyScalar a ++ ")"
  SSqrt a -> "sqrt(" ++ prettyScalar a ++ ")"
  SSin a -> "sin(" ++ prettyScalar a ++ ")"
  SCos a -> "cos(" ++ prettyScalar a ++ ")"
  STanh a -> "tanh(" ++ prettyScalar a ++ ")"
  SAsin a -> "asin(" ++ prettyScalar a ++ ")"
  SAcos a -> "acos(" ++ prettyScalar a ++ ")"
  SAtan a -> "atan(" ++ prettyScalar a ++ ")"
  SPow a b -> "pow(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"
  SMax a b -> "max(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"
  SMin a b -> "min(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"
  SSelectGt l r a b ->
    "(" ++ prettyScalar l ++ " > " ++ prettyScalar r ++ " ? " ++ prettyScalar a ++ " : " ++ prettyScalar b ++ ")"
  SGuardNz c v ->
    "(" ++ prettyScalar c ++ " != 0 ? " ++ prettyScalar v ++ " : 0)"
  SIota lay ->
    "iota@" ++ prettyLayout lay
  SRandU01 salt a lay ->
    "rand_u01#" ++ show salt ++ "(" ++ prettyScalar a ++ ", @" ++ prettyLayout lay ++ ")"
  SCast dt a ->
    "cast<" ++ show dt ++ ">(" ++ prettyScalar a ++ ")"

prettyScalarBlock :: ScalarBlock -> String
prettyScalarBlock (ScalarBlock [] res) = prettyScalar res
prettyScalarBlock (ScalarBlock bs res) =
  "let "
    ++ intercalate "; " ["t" ++ show i ++ " = " ++ prettyScalar e | (i, e) <- zip [0 :: Int ..] bs]
    ++ " in "
    ++ prettyScalar res

prettyLayout :: IndexLayout -> String
prettyLayout lay =
  let IndexLayout off ms = normalizeLayout lay
      offStr = if sdIsZero off then "" else "+" ++ show off
      modesStr = "(" ++ intercalate ", " [show d ++ ":" ++ show s | Mode d s <- ms] ++ ")"
   in offStr ++ modesStr

prettyViewRef :: ViewRef -> String
prettyViewRef (ViewRef nid lay) =
  let IndexLayout off ms = normalizeLayout lay
   in case ms of
        [] | sdIsZero off -> "%" ++ show nid
        [Mode _ s] | sdIsZero off && sdIsOne s -> "%" ++ show nid
        _ -> "%" ++ show nid ++ "@" ++ prettyLayout lay

prettyReduceOp :: ReduceOp -> String
prettyReduceOp RedSum = "sum"
prettyReduceOp RedMax = "max"
prettyReduceOp RedMin = "min"

prettyNodeOp :: NodeOp -> String
prettyNodeOp op = case op of
  OpInput k -> "input[" ++ show k ++ "]"
  OpConst k -> "const[" ++ show k ++ "]"
  OpView vr -> "view(" ++ prettyViewRef vr ++ ")"
  OpMapReduce xs blk Nothing ->
    "fused_ew(["
      ++ intercalate ", " (map prettyViewRef xs)
      ++ "], "
      ++ prettyScalarBlock blk
      ++ ")"
  OpMapReduce xs blk (Just (ReduceSpec rop rlen)) ->
    "reduce_"
      ++ prettyReduceOp rop
      ++ "(len="
      ++ show rlen
      ++ ", ["
      ++ intercalate ", " (map prettyViewRef xs)
      ++ "], "
      ++ prettyScalarBlock blk
      ++ ")"
  OpArgExtremum isMax vr rlen ->
    (if isMax then "argmax" else "argmin")
      ++ "(len="
      ++ show rlen
      ++ ", "
      ++ prettyViewRef vr
      ++ ")"
  OpContract cs ->
    let batchPrefix = if not (sdIsOne (ctBatch cs)) then show (ctBatch cs) ++ "x" else ""
        dimsStr = "[" ++ batchPrefix ++ show (ctM cs) ++ "x" ++ show (ctK cs) ++ "x" ++ show (ctN cs) ++ "]"
        alphaStr = if isOneLit (ctAlpha cs) then "" else prettyScalarLit (ctAlpha cs) ++ "*"
        cStr = case ctC cs of
          Nothing -> ""
          Just cRef ->
            " + "
              ++ (if isOneLit (ctBeta cs) then "" else prettyScalarLit (ctBeta cs) ++ "*")
              ++ prettyViewRef cRef
     in "contract("
          ++ alphaStr
          ++ prettyViewRef (ctA cs)
          ++ " * "
          ++ prettyViewRef (ctB cs)
          ++ cStr
          ++ " "
          ++ dimsStr
          ++ ")"
  OpScatter bg ps ->
    "scatter(bg="
      ++ prettyScalarLit bg
      ++ ", ["
      ++ intercalate
        ", "
        [ prettyViewRef (spSrc p) ++ " -> @" ++ prettyLayout (spDstLayout p)
        | p <- ps
        ]
      ++ "])"
  OpGather gs ->
    "gather(data="
      ++ prettyViewRef (gsData gs)
      ++ ", idx="
      ++ prettyViewRef (gsIndices gs)
      ++ ", ["
      ++ show (gsInner gs)
      ++ "x"
      ++ show (gsAxisLen gs)
      ++ "->"
      ++ show (gsIdxLen gs)
      ++ "x"
      ++ show (gsOuter gs)
      ++ "])"
  OpScatterAdd gs ->
    "scatter_add(src="
      ++ prettyViewRef (gsData gs)
      ++ ", idx="
      ++ prettyViewRef (gsIndices gs)
      ++ ", ["
      ++ show (gsInner gs)
      ++ "x"
      ++ show (gsIdxLen gs)
      ++ "->"
      ++ show (gsAxisLen gs)
      ++ "x"
      ++ show (gsOuter gs)
      ++ "])"

prettyGraph :: Graph -> String
prettyGraph g =
  let outStr = case gOutputs g of
        [o] -> "output=%" ++ show o
        os -> "outputs=[" ++ intercalate ", " (map (\o -> "%" ++ show o) os) ++ "]"
      dimsHeader =
        if null (gDimParams g)
          then ""
          else ", sym_dims=[" ++ intercalate ", " ["d" ++ show (unDimId (dpId d)) ++ "=" ++ dpName d | d <- gDimParams g] ++ "]"
   in unlines $
        [ "Graph (dtype="
            ++ show (gDType g)
            ++ dimsHeader
            ++ ", inputs="
            ++ show (gNumInputs g)
            ++ ", consts="
            ++ show (length (gConsts g))
            ++ ", "
            ++ outStr
            ++ "):"
        ]
          ++ map fmtNode (gNodes g)
  where
    fmtNode n =
      "  %"
        ++ show (nodeId n)
        ++ " : "
        ++ show (nodeDType n)
        ++ show (nodeDims n)
        ++ " = "
        ++ prettyNodeOp (nodeOp n)

prettyMemoryPlan :: MemoryPlan -> String
prettyMemoryPlan mp =
  unlines $
    [ "MemoryPlan (scratch_slots="
        ++ show (length (mpSlotSizes mp))
        ++ ", slot_sizes="
        ++ show (mpSlotSizes mp)
        ++ ", copy_out="
        ++ show (mpOutputNeedsCopy mp)
        ++ "):"
    ]
      ++ [ "  %" ++ show nid ++ " -> " ++ show loc
         | (nid, loc) <- IM.toAscList (mpNodeLoc mp)
         ]

prettyOptReport :: (Compilable f, TensorScalar (CompiledElem f)) => f -> String
prettyOptReport = prettyOptReportWith defaultConfig

prettyOptReportWith :: (Compilable f, TensorScalar (CompiledElem f)) => CompileConfig -> f -> String
prettyOptReportWith cfg f =
  let rawG = lowerTensors (toSymbolicOutputsFn 0 f)
      (optG, plan, stats) = optimizeGraphWith cfg rawG
   in unlines
        [ "=== Raw SSA Graph ===",
          prettyGraph rawG,
          "=== Optimization Stats (" ++ mathFlagsLabel (mathFlags cfg) ++ ") ===",
          "  nodes: " ++ show (statsRawNodes stats) ++ " -> " ++ show (statsOptNodes stats),
          "  algebraic rewrites:     " ++ show (statsAlgebraicRewrites stats),
          "  e-graph rewrites:       " ++ show (statsEGraphRewrites stats),
          "  transpose->GEMM fused:  " ++ show (statsTransposeGemmFusions stats),
          "  elementwise fusions:    " ++ show (statsElementwiseFusions stats),
          "  scratch buffer slots:   "
            ++ show (statsNaiveScratchSlots stats)
            ++ " -> "
            ++ show (statsScratchSlots stats),
          "",
          "=== Optimized SSA Graph ===",
          prettyGraph optG,
          prettyMemoryPlan plan
        ]
