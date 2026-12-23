module Data.Tensor.Compiler.Pretty
  ( prettyGraph,
    prettyScalar,
    prettyScalarBlock,
    prettyMemoryPlan,
    prettyOptReport,
    prettyOptReportWith,
  )
where

import qualified Data.IntMap.Strict as IM
import Data.List (intercalate)
import Data.Tensor.Compiler.IR
import Data.Tensor.Compiler.Optimize
import Data.Tensor.Shape (Shape)
import Data.Tensor.Source (Tensor)
import Data.Tensor.Symbolic (E)

prettyScalar :: ScalarOp -> String
prettyScalar s = case s of
  SLit (LitF32 x) -> show x ++ "f"
  SLit (LitF64 x) -> show x
  SLit (LitI64 n) -> show n
  SArg i -> "a" ++ show i
  SLocal i -> "t" ++ show i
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
  SPow a b -> "pow(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"
  SMax a b -> "max(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"
  SMin a b -> "min(" ++ prettyScalar a ++ ", " ++ prettyScalar b ++ ")"

prettyScalarBlock :: ScalarBlock -> String
prettyScalarBlock (ScalarBlock [] res) = prettyScalar res
prettyScalarBlock (ScalarBlock bs res) =
  "let "
    ++ intercalate "; " ["t" ++ show i ++ " = " ++ prettyScalar e | (i, e) <- zip [0 :: Int ..] bs]
    ++ " in "
    ++ prettyScalar res

prettyAccess :: (NodeId, AccessMode) -> String
prettyAccess (nid, mode) = case mode of
  AccessLinear -> "%" ++ show nid
  AccessScalar -> "%" ++ show nid ++ "[0]"
  AccessBroadcastRow m -> "%" ++ show nid ++ "[bcast_row/" ++ show m ++ "]"
  AccessBroadcastCol m -> "%" ++ show nid ++ "[bcast_col%" ++ show m ++ "]"

prettyNodeOp :: NodeOp -> String
prettyNodeOp op = case op of
  OpInput k -> "input[" ++ show k ++ "]"
  OpConst k -> "const[" ++ show k ++ "]"
  OpElementwise xs blk ->
    "fused_ew(["
      ++ intercalate ", " (map prettyAccess xs)
      ++ "], "
      ++ prettyScalarBlock blk
      ++ ")"
  OpTranspose x m n -> "transpose(%" ++ show x ++ ", " ++ show m ++ "x" ++ show n ++ ")"
  OpBroadcastRow x m n -> "broadcast_row(%" ++ show x ++ " -> " ++ show m ++ "x" ++ show n ++ ")"
  OpBroadcastCol x m n -> "broadcast_col(%" ++ show x ++ " -> " ++ show m ++ "x" ++ show n ++ ")"
  OpBroadcastScalar x sz -> "broadcast_scalar(%" ++ show x ++ ", len=" ++ show sz ++ ")"
  OpReshape x -> "reshape(%" ++ show x ++ ")"
  OpMatMul a ta b tb m p n ->
    "matmul(%"
      ++ show a
      ++ (if ta then "^T" else "")
      ++ ", %"
      ++ show b
      ++ (if tb then "^T" else "")
      ++ " ["
      ++ show m
      ++ "x"
      ++ show p
      ++ "x"
      ++ show n
      ++ "])"
  OpRow x i m n -> "row(%" ++ show x ++ ", " ++ show i ++ " of " ++ show m ++ "x" ++ show n ++ ")"
  OpCol x j m n -> "col(%" ++ show x ++ ", " ++ show j ++ " of " ++ show m ++ "x" ++ show n ++ ")"
  OpDiag x n -> "diag(%" ++ show x ++ ", " ++ show n ++ ")"
  OpSumAll x n -> "sum_all(%" ++ show x ++ ", len=" ++ show n ++ ")"

prettyGraph :: Graph -> String
prettyGraph g =
  unlines $
    [ "Graph (dtype="
        ++ show (gDType g)
        ++ ", inputs="
        ++ show (gNumInputs g)
        ++ ", consts="
        ++ show (length (gConsts g))
        ++ ", output=%"
        ++ show (gOutput g)
        ++ "):"
    ]
      ++ map fmtNode (gNodes g)
  where
    fmtNode n =
      "  %"
        ++ show (nodeId n)
        ++ " : "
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

prettyOptReport :: (TensorScalar e, Shape sh) => Tensor E sh e -> String
prettyOptReport = prettyOptReportWith defaultConfig

prettyOptReportWith :: (TensorScalar e, Shape sh) => CompileConfig -> Tensor E sh e -> String
prettyOptReportWith cfg arr =
  let rawG = lowerTensor arr
      (optG, plan, stats) = optimizeGraphWith cfg rawG
   in unlines
        [ "=== Raw SSA Graph ===",
          prettyGraph rawG,
          "=== Optimization Stats (" ++ mathFlagsLabel (mathFlags cfg) ++ ") ===",
          "  nodes: " ++ show (statsRawNodes stats) ++ " -> " ++ show (statsOptNodes stats),
          "  algebraic rewrites:     " ++ show (statsAlgebraicRewrites stats),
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
