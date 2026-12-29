# HTensor

[![Haskell](https://img.shields.io/badge/language-Haskell-5e5086?logo=haskell&logoColor=white)](https://www.haskell.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-CPU%20(OpenBLAS)%20%7C%20CUDA%20(cuBLAS%20%2B%20Tensor%20Cores)-brightgreen)](#架构与编译流水线)

[English](README.md) · **简体中文**

**面向 Haskell 的类型安全多维张量编译器与反向模式自动微分库**，支持多态即时编译（JIT）至 **CPU**（C99 / OpenMP / SIMD / OpenBLAS）与 **NVIDIA CUDA**（NVCC / cuBLAS / Tensor Cores / CUDA Graphs）。

[快速上手](#快速上手) · [核心特性](#核心特性) · [使用示例](#使用示例) · [架构与编译流水线](#架构与编译流水线) · [系统环境依赖](#系统环境依赖) · [运行时配置与浮点语义](#运行时配置与浮点语义) · [基准评测](#编译测试与基准评测)

---

## 核心特性

- **多类（Poly-Kinded）静态 `[Nat]` 与代数动态 `[Dim]` 形状系统 + `#axis` 命名轴** — 同时支持纯编译期静态字面量形状（`sh :: [Nat]`）与混合符号维度（`sh :: [Dim]`，含 `Fix`、`Sym`、`Sym0`、`DimAdd`、`DimMul`），实现**一次编译、任意运行时动态尺寸执行**；结合 `OverloadedLabels` 命名轴（`#seqK`、`#vocab`），在编译期静态拦截维度失配、非法 `reshape`、越界切片与非法 `permute` 置换。
- **多精度图与半精度 Tensor Core 加速（`Float16` / `BFloat16`）** — 零外部依赖的 IEEE-754 RNE `Float16` 与 `BFloat16` 实现、多数据类型混合 SSA 计算图（`castTensor`、`letTensorTyped`）、`FP32` 高精度累加归约、128-bit 向量化 `F16`/`BF16`/`F32`/`F64` CUDA 核函数、`cublasGemmEx` Tensor Core 矩阵收缩以及并行 `argmaxAxis`/`argminAxis`。
- **自然数学表达式、零内存坐标生成与无状态 Philox 随机数** — `Tensor E sh e` 原生实现 `Num`、`Fractional`、`Floating`，底层由 N 元 `Applicative` `Pointwise`（`pw`、`runPointwise`）直接降维为单节点融合核；内置寄存器级 `SIota` 坐标生成（`iotaAxis`，零掩码显存 `causalScaledDotProductAttention`）与无状态纯函数式 `Philox-2x32-7` PRNG（`randUniform`、`randNormal` 及反向零掩码显存重计算的 `dropout`）。
- **统一反向模式自动微分、`stopGrad` 与稀疏 `ZeroOut` 自伴随对偶** — `valAndGrad`、`grad`、`vjp` 与 `stopGrad` 对任意 `DiffTree`（单张量、元组、`:&` 树及横跨 `E`/`S`/`Mut S`/`D`/`Mut D` 五态的 `Generic` HKD 记录）多态通用；微分在稠密视图对偶（`OpView` ↔ `OpScatter`）与稀疏索引投影对偶（`OpGather` ↔ `OpScatterAdd`，基于原生忽略 `-1` padding 的 `ZeroOut` 语义，支撑 `embedding` 与零大张量临时缓冲的 `sparseCrossEntropyWithLogits`）下完全闭合。
- **`O(1)` 编译激活检查点与开放 FFI / KV-Cache 内存边界** — `CheckpointBlock[Ctx]` 配合零分配 `withCheckpointWorkspace` 以单层 `O(1)` 编译耗时支撑任意 `L` 层深度训练，并在 GPU 上自动实现跨层异步流式 CUDA Graph 回放；`sliceMut` / `sliceContig` 原生支持零分配增量 KV-Cache 自回归解码，`CustomVjp`（`>>>:`）配合零拷贝 `ForeignPtr` / 裸 `cudaStream_t` 钩子可无缝接入外部 Safetensors、C/Rust 或 FlashAttention 算子。
- **`MathFlags` 守护的 DAG 感知 E-Graph 与原地内存规划器** — 纯函数式等式饱和（`(A*B)*C` 矩阵链重结合、GEMM 公因式提取、标量提升、`trace(A*B) -> O(nk)` 点积化简、广播归约折叠）+ 后端参数化 `CostModel` 提取、多算子逐元素/归约融合、GEMM 尾声吸收，以及按字节精确对齐的生命周期临时槽位复用。

---

## 快速上手

只需导入顶层门面模块 `Data.Tensor`（如需神经网络组件可一并导入 `Data.Tensor.NN`）：

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}

import Control.Monad (when)
import Data.Tensor
import Data.Tensor.NN (sigmoid)

main :: IO ()
main = do
  let x = repeatTensor 0.5 :: Matrix S 17 8 Float
      w = repeatTensor 0.2 :: Matrix S 12 8 Float
      b = repeatTensor 0.1 :: Vector S 12 Float

  -- CPU JIT（NativeRepr CPU ~ S：C99 + OpenMP/SIMD + OpenBLAS）
  plan <- compile $ \xE wE bE ->
    sigmoid ((xE |*| transpose wE) + broadcastRow bE)
  out <- run plan x w b
  print out

  -- CUDA JIT（NativeRepr CUDA ~ D：NVCC + cuBLAS + CUDA Graphs）
  hasGpu <- cudaAvailable
  when hasGpu $ do
    gpuPlan <- compileOn @CUDA $ \xE wE bE ->
      sigmoid ((xE |*| transpose wE) + broadcastRow bE)

    -- 1) 显式跨总线便捷执行（输入输出均为主机 Tensor S）：
    hostOut <- runHost gpuPlan x w b
    print hostOut

    -- 2) 零拷贝显存驻留原生执行（输入输出均为设备 Tensor D）：
    (dx, dw, db) <- toDevice (x, w, b)
    dOut <- run gpuPlan dx dw db
    print =<< fromDevice dOut
    freeTree (dx, dw, db)
    freeImm dOut
```

> **内存布局约定：** 张量采用**列主序**（Column-Major，与 Fortran / BLAS 原生一致）。一维扁平列表可使用 `fromList`（或 `fromListWith ColMajor`）按列主序构造，使用 `fromListWith RowMajor` 按行主序构造 N 维张量，二维嵌套列表可使用 `fromLists`。

---

## 使用示例

### 1. 单 Plan 融合训练步与 `iterateMut` 双缓冲循环

`valAndGrad` 支持对任意 `DiffTree`（单张量、元组、`:&` 链或 `Generic` HKD 记录）进行反向模式求导并自动共享前向子表达式。将编译后的更新 `Plan` 与 `iterateMut` 配合，即可在 `CPU`（`@S`）或 `CUDA`（`@D`，自动捕获并单次 API 回放 CUDA Graph）上执行零每步分配的乒乓双缓冲训练循环：

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor

main :: IO ()
main = do
  let lr = 0.05 :: Double
      x  = repeatTensor 0.5 :: Matrix S 8 6 Double
      w0 = repeatTensor 0.2 :: Matrix S 4 6 Double
      b0 = repeatTensor 0.1 :: Vector S 4 Double
      y  = repeatTensor 1.0 :: Matrix S 8 4 Double

  stepPlan <- compile $
    \(xE :: Matrix E 8 6 Double)
     (yE :: Matrix E 8 4 Double)
     (wE :: Matrix E 4 6 Double, bE :: Vector E 4 Double) ->
      let loss (w', b') =
            let err = (xE |*| transpose w') + broadcastRow b' - yE
             in 0.5 .*| sumAll (err * err)
          (_lossVal, (dw, db)) = valAndGrad loss (wE, bE)
       in (wE - (lr .*| dw), bE - (lr .*| db))

  -- 基于双缓冲乒乓状态的零每步内存分配循环
  (wFinal, bFinal) <- iterateMut 100 (w0, b0) $ \_ params dstMut ->
    runInto stepPlan x y params dstMut
  print (wFinal, bFinal)
```

### 2. 命名轴（`#axis`）、零拷贝 `slice2D` 子矩阵乘法与高阶多态 `|*|`

`OverloadedLabels` 在编译期零运行时开销地解析 `#axis` 标签，`|*|`（`matmul`）统一支持 2D 矩阵、3D 批量矩阵与 N 维多头张量收缩：

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor
import Data.Tensor.NN (softmaxNamed)

-- 命名轴 Softmax + 基于统一 `|*|` 的 4D 多头注意力收缩
attnScores ::
  Tensor E '[16, 8, 4, 2] Float ->
  Tensor E '[32, 8, 4, 2] Float ->
  Tensor E '[32, 8, 4, 2] Float ->
  Tensor E '[16, 8, 4, 2] Float
attnScores q k v =
  let scores = 0.35355338 .*| (q |*| permute @'[1, 0, 2, 3] k)
      probs  = softmaxNamed @'["seqQ", "seqK", "heads", "batch"] #seqK scores
   in probs |*| v

-- 零拷贝 2D 子矩阵 GEMM（直接降维为 BLAS 指针偏移 + lda，零临时缓冲）
subGemm :: Matrix E 28 24 Double -> Matrix E 26 22 Double -> Matrix E 18 14 Double
subGemm a b = slice2D @3 @18 @2 @16 a |*| slice2D @4 @16 @5 @14 b
```

### 3. 作用域安全的 GPU 显存驻留执行（`Tensor D` & `Tensor (Mut D)`）

`withMut` 保证正常退出或异常时确定性释放显存，`runInto` / `runIntoAsync` 直接在预分配的 `Tensor (Mut D)` 缓冲区上原地执行：

```haskell
(dx, dw, db) <- toDevice (x, w, b)
res <- withMut $ \dOut -> do
  runInto gpuPlan dx dw db dOut
  fromDevice =<< unsafeFreeze dOut
freeTree (dx, dw, db)
```

### 4. 查看图优化报告与生成的底层源码

导入 `Data.Tensor.Compiler` 可直接检视 IR 重写统计、E-Graph 步骤、内存槽位复用规划以及生成的 C99 / CUDA 源码：

```haskell
import Data.Tensor.Compiler

-- 打印优化前后 IR 对比、重写次数统计与静态临时内存规划
putStrLn (prettyOptReport expr)

-- 仅导出后端源码而不触发编译
putStrLn (emitC expr)
putStrLn (emitCUDA expr)
```

### 5. 动态维度（`[Dim]`）一次编译多尺寸运行、`BFloat16` 混合精度 AD、检查点与 KV-Cache

基于符号维度 `Sym "seq"` 与 `Sym "batch"` 仅编译一次（混合 `BFloat16` 权重、`Int` Token 索引与自动忽略 `-1` padding 的 `Float` 主损失函数），即可在不同运行时序列长度与 Batch 尺寸下零重编译直接复用同一 `Plan`：

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedLabels #-}
{-# LANGUAGE RequiredTypeArguments #-}
{-# LANGUAGE TypeApplications #-}

import Data.Tensor
import Data.Tensor.NN (embedding, rmsNormNamed, sparseCrossEntropyWithLogitsNamed)

main :: IO ()
main = do
  lossAndGrad <- compile $
    \(embW  :: Tensor E '[Fix 16, Fix 64] BFloat16)
     (headW :: Tensor E '[Fix 64, Fix 16] BFloat16)
     (toks  :: Tensor E '[Sym "seq", Sym "batch"] Int)
     (tgts  :: Tensor E '[Sym "seq", Sym "batch"] Int) ->
      let (lossF32, gradsBF16) =
            valAndGrad
              (\(ew, hw) ->
                let x      = rmsNormNamed @'["d", "seq", "batch"] #d 1e-5 (embedding ew toks)
                    logits = castTensor @Float (expandAxis @2 @(Sym "batch") hw |*| x)
                 in sparseCrossEntropyWithLogitsNamed @'["vocab", "seq", "batch"] #vocab logits tgts)
              (embW, headW)
       in (castTensor @BFloat16 lossF32, gradsBF16)

  let emb0  = generate (\(d :. v :. Z) -> floatToBFloat16 (sin (fromIntegral (d + v)) * 0.1))
      head0 = generate (\(v :. d :. Z) -> floatToBFloat16 (cos (fromIntegral (v + d)) * 0.1))
      toks4 = fromListDyn [Sym "seq", Sym "batch"] [4, 2] [1, 5, 9, 2,  3, 7, 4, 0]
      tgts4 = fromListDyn [Sym "seq", Sym "batch"] [4, 2] [5, 9, 2, 8,  7, 4, -1, -1]
      toks6 = fromListDyn [Sym "seq", Sym "batch"] [6, 1] [2, 4, 6, 8, 10, 12]
      tgts6 = fromListDyn [Sym "seq", Sym "batch"] [6, 1] [4, 6, 8, 10, 12, 14]

  -- 在 (seq=4, batch=2) 与 (seq=6, batch=1) 上直接复用同一个已编译 Plan：
  (loss1, (_dEmb1, _dHead1)) <- run lossAndGrad emb0 head0 toks4 tgts4
  (loss2, (_dEmb2, _dHead2)) <- run lossAndGrad emb0 head0 toks6 tgts6
  print (loss1 ! Z, loss2 ! Z)
```

对于深层 `L` 层堆叠网络与自回归推理，`compileCheckpointBlockCtxOn` + `withCheckpointWorkspace` 以 `O(1)` 编译时间支撑零分配流式 CUDA Graph 训练，`sliceMut` / `sliceContig` 则可在预分配 KV-Cache 上实现零拷贝原地更新与前缀读取：

```haskell
-- 1) O(1) 编译的 L 层激活检查点 VJP + 可复用零分配工作区
ckpt <- compileCheckpointBlockCtxOn @CUDA transformerBlock
withCheckpointWorkspace $ \ws -> do
  ((loss, dHead), dLayers, dX0) <-
    runStackedVjpCheckpointedCtxWith ws ckpt layerSeedsAndParams dX0 $ \dXL ->
      run headLossAndVjpPlan dHeadW dXL dTargets
  ...

-- 2) 零拷贝可变 KV-Cache 槽位写入 + 历史前缀视图读取（每步 0 次显存分配）
kSlot   <- sliceMut @2 pos 1 kCacheMut
runInto kvProjPlan dEmbW dWq dWk dWv dOneTok (mX1, mQ1, kSlot, vSlot)
kPrefix <- sliceContig @2 0 (pos + 1) kCacheImm
runInto kvDecodePlan dWo dHeadW vX1 vQ1 kPrefix vPrefix mNextTok
```

---

## 架构与编译流水线

```mermaid
flowchart LR
  A["多类类型化 eDSL<br/>Tensor E ([Nat] / [Dim]) e"] --> B["统一反向模式 AD<br/>vjp / valAndGrad / stopGrad"]
  B --> C["多精度 SSA IR +<br/>CuTe 风格布局代数"]
  C --> D["三阶段图优化器<br/>不动点融合 · MathFlags E-Graph · CostModel"]
  D --> E["字节感知静态内存规划<br/>活跃期分析与槽位复用"]
  E --> F["CPU 后端 (NativeRepr = S)<br/>C99 + OpenMP/SIMD + OpenBLAS"]
  E --> G["CUDA 后端 (NativeRepr = D)<br/>NVCC + cuBLAS/TensorCores + CUDA Graphs"]
```

### 核心设计支柱

1. **统一的多类张量表示（`Tensor r sh e`、`Mut r` 与多数据类型支持）**：
   - 主机实体存储（`S` Storable、`U` Unbox、`V` Boxed）、GPU 显存驻留存储（`D`）、连续零拷贝子缓冲视图（`sliceMut`、`sliceContig`）、可变缓冲（`Mut S`、`Mut D`）与符号延迟计算图（`E`）共享同一套 `TensorRepr` 体系，全面覆盖静态 `[Nat]` 与代数动态 `[Dim]` 形状，以及 `Float16`、`BFloat16`、`Float`、`Double`、`Int` 五类标量与五态 `Generic` HKD `TensorTree`。
2. **CuTe 风格布局代数与稠密/稀疏闭合 SSA IR**：
   - 所有视图变换均表示为层次化仿射布局 `IndexLayout`（`offset + Σ coord_k * stride_k`），支持代数合并与有界 `LayoutMorphism` 复合。
   - 符号程序降维至对微分完全闭合的多精度 SSA IR：`OpInput`、`OpConst`、`OpView` ↔ `OpScatter`（稠密视图/散布对偶）、`OpGather` ↔ `OpScatterAdd`（稀疏 `ZeroOut` 索引对偶）、`OpMapReduce`（融合 N 元逐元素运算、`SIota` 坐标、无状态 `Philox-2x32-7` PRNG 与归约）、`OpArgExtremum`（`argmax`/`argmin`）以及 `OpContract`（GEMM / 跨步批量 GEMM）。
3. **三阶段优化器、后端代价模型与函数级模块化组合**：
   - **阶段 1**：视图吸收（直融进 `OpMapReduce`、`OpContract`、`OpGather`、`OpScatterAdd`）、代数化简与 Map-Reduce 融合。
   - **阶段 2**：受 `MathFlags` 精度语义约束的纯函数式 E-Graph 等式饱和与后端专属 `CostModel`（`cpuCostModel` / `cudaCostModel`）最优提取。
   - **阶段 3**：GEMM 尾声吸收、Hash-Consing CSE/DCE、字节感知的缓冲区活跃期槽位复用，以及函数级 `CheckpointBlock` / `CheckpointWorkspace` / `CustomVjp`（`>>>:`）组合。
4. **双后端即时编译（JIT）与多级缓存**：
   - **CPU（`NativeRepr CPU = S`）**：C99 + 协同式 OpenMP/OpenBLAS（自动管理 `OMP_WAIT_POLICY=PASSIVE` 与非嵌套批量 BLAS 线程）JIT 编译器，配备 128-bit 硬件架构指纹的原子级 XDG `.so`/`.dll` 磁盘缓存、`FP32` 累加半精度核与零拷贝 `ForeignPtr` 主机互操作。
   - **CUDA（`NativeRepr CUDA = D`）**：按需 NVCC JIT + 共享运行时辅助库（编译期无需安装 CUDA），支持 128-bit 向量化 `htensor_f16x8`/`htensor_bf16x8`/`float4`/`double2` 融合核、Warp Shuffle 归约、`cublasGemmEx`（`FP16`/`BF16`/`TF32` Tensor Core + `FP32` 累加）、硬件 `atomicAdd` `OpScatterAdd`、CUDA Graph 自动捕获回放以及裸设备指针/流 FFI 互操作钩子。

### 模块总览

| 模块 | 核心职责 |
| --- | --- |
| `Data.Tensor` | 顶层主门面模块：统一重导出形状、`DType`、`#axis` 标签、`S`/`D`/`Mut`、符号 eDSL、AD、`Compose` 与 JIT 执行接口 |
| `Data.Tensor.DType` | 零依赖 IEEE-754 `Float16` 与 `BFloat16`（RNE 舍入）、`DType`、`TensorScalar` |
| `Data.Tensor.Shape` | 多类静态（`sh :: [Nat]`）与代数动态（`sh :: [Dim]`：`Fix`、`Sym`、`Sym0`、`DimAdd`、`DimMul`）形状系统、`Axis` / `#label` 类型证明 |
| `Data.Tensor.Source` (`Storable`, `Unbox`, `Vector`) | `TensorRepr`、`Mut`、`MutableRepr`、零拷贝连续切片 `sliceMut`/`sliceContig`、`ForeignPtr` 零拷贝主机 FFI 互操作 |
| `Data.Tensor.Linear` (`Base`) | 类型安全的线性代数别名（`Matrix`、`BatchedMatrix`、`Vector`、`RVector`、`CVector`、`Scalar`）与常用运算 |
| `Data.Tensor.Symbolic` | 符号 eDSL（`Tensor E`、`Pointwise`）、`iotaAxis`、无状态 `randUniform`/`randNormal`、`castTensor`、`gatherAxis`/`scatterAddAxis`、`argmaxAxis`、统一 `\|*\|` |
| `Data.Tensor.AD` | `DiffTree` 多态反向模式自动微分（`vjp`、`valAndGrad`、`grad`、`stopGrad`、`shareTree`、`letTree`）及混合精度求导 |
| `Data.Tensor.NN` | `embedding`、`rmsNormNamed`、`layerNormNamed`、`causalScaledDotProductAttention`、`dropout`、`sparseCrossEntropyWithLogitsNamed`、`conv2d`、`adamStep` |
| `Data.Tensor.Compose` | `O(1)` 编译的 `CheckpointBlock[Ctx]`、零分配 `CheckpointWorkspace`（`withCheckpointWorkspace`）、可组合自定义反向阶段 `CustomVjp`（`>>>:`、`mkCustomVjp`） |
| `Data.Tensor.Eval` | 多态后端编译与执行（`Backend`、`NativeRepr`、`ShapeTree`、`withMut`、`create`、`iterateMut`、`run`、`runInto`、`runHost`） |
| `Data.Tensor.Compiler` (`SymDim`, `Layout`, `IR`, `EGraph`, `Optimize`, `Pretty`, `Backend`, `CPU`, `CUDA`) | 编译器内核、`SymDim` 多项式代数、`IndexLayout` 布局代数、多精度 SSA IR、E-Graph 饱和、C99/CUDA 代码生成与 `prettyOptReport` |

---

## 系统环境依赖

### Haskell 工具链

- **GHC >= 9.14**（`base >= 4.22`、`GHC2024`、`RequiredTypeArguments`、`MultilineStrings`、`OrPatterns`）
- **cabal-install >= 3.12**

### CPU JIT（必需）

CPU 后端在运行时编译生成的 C99 内核并链接 OpenBLAS 与 OpenMP：

- **C 编译器**：默认使用 `gcc`（可通过 `HTENSOR_CC` 或 `CC` 覆盖）
- **OpenBLAS**：头文件与动态链接库
- **OpenMP 运行时**：`libgomp` / `libomp`

```bash
# Debian / Ubuntu
sudo apt install gcc libopenblas-dev

# macOS (Homebrew)
brew install gcc openblas

# Windows (MSYS2 UCRT64)
pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-openblas
```

### CUDA JIT（可选）

CUDA 后端在运行时通过 `nvcc` 按需编译 `.cu` 内核并链接共享 CUDA Runtime 与 cuBLAS。**纯 CPU 构建与运行无需安装 CUDA。**

- NVIDIA CUDA Toolkit（`nvcc`、共享库 `cudart`、`cublas`）
- 兼容的 NVIDIA 显卡驱动（运行时可通过 `cudaAvailable` / `cudaDeviceCount` 探测）
- **Windows**：当 `cl.exe` 未加入 `PATH` 时，`HTensor` 会自动通过 `vswhere.exe` + `vcvars64.bat` 探测 Visual Studio / MSVC 环境（亦可通过 `HTENSOR_NVCC_FLAGS` 手动指定）。

### 在 Cabal 项目中引入 HTensor

在项目的 `cabal.project` 中添加：

```cabal
source-repository-package
  type: git
  location: https://github.com/zwx1127/HTensor.git
  tag: master
```

随后在 `.cabal` 文件的 `build-depends` 中加入 `HTensor` 即可。

---

## 运行时配置与浮点语义

### `MathFlags` 浮点精度预设

可通过代码接口 `compileWith` / `compileOnWith`（`strictConfig`、`balancedConfig`、`tf32Config`、`fastConfig` 或 `setMath` / `setTF32`）或环境变量 `HTENSOR_MATH_MODE` 配置：

| 模式 | NaN / Inf / `-0.0` | FMA 融合乘加 | 归约策略 | 编译器 / cuBLAS 标志 |
| --- | --- | --- | --- | --- |
| `strict` | 严格保留（IEEE-754） | 禁用 | 严格顺序归约 | `-ffp-contract=off` / `--fmad=false`, `CUBLAS_PEDANTIC_MATH` |
| `balanced` *（默认）* | 保留 | 启用 | 确定性并行分块两两归约 | 保留 IEEE 异常语义 + FMA |
| `fast` | 假定有限值 / 忽略负零 | 启用 | 并行 + 快速数学代数重写 | `-ffast-math` / `--use_fast_math` |

### 环境变量一览

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `HTENSOR_MATH_MODE` | `balanced` | 浮点精度预设：`strict` \| `balanced` \| `fast` |
| `HTENSOR_FAST_MATH` | *（未设置）* | 设为 `1` 等价于 `HTENSOR_MATH_MODE=fast` |
| `HTENSOR_TF32` | `0`（`fast` 下为 `1`） | 设为 `1` 启用 cuBLAS TF32 Tensor Core 加速（`CUBLAS_TF32_TENSOR_OP_MATH`） |
| `HTENSOR_CC` / `CC` | `gcc` | CPU JIT 使用的 C 编译器路径 |
| `HTENSOR_CFLAGS` | *（自动生成）* | 自定义 CPU 编译参数（`strict` 模式下仍强制附加 `-ffp-contract=off`） |
| `HTENSOR_EXTRA_CFLAGS` | *（未设置）* | 额外追加的 CPU 编译参数（如 `-I/path/to/openblas/include`），不覆盖 `MathFlags` |
| `HTENSOR_LDFLAGS` | `-lopenblas -lm` | 自定义 CPU 链接参数 |
| `HTENSOR_EXTRA_LDFLAGS` | *（未设置）* | 额外追加的 CPU 链接参数（如 `-L/path/to/openblas/lib`） |
| `HTENSOR_NVCC` | `nvcc` | CUDA JIT 使用的 `nvcc` 编译器路径 |
| `HTENSOR_CUDA_ARCH` | *（自动探测）* | 目标 CUDA 架构（如 `sm_89`、`sm_120`、`native`） |
| `HTENSOR_NVCC_FLAGS` | *（自动生成）* | 自定义 `nvcc` 编译参数 |
| `HTENSOR_CUDA_LDFLAGS` | `-lcudart -lcublas` *(POSIX)* / `-lcublas` *(Windows)* | 自定义 CUDA 链接参数 |
| `HTENSOR_CACHE_DIR` | `$XDG_CACHE_HOME/htensor-jit` | 自定义 JIT 动态库磁盘缓存目录 |
| `OMP_WAIT_POLICY` | `PASSIVE` *（未设置时自动注入）* | OpenMP 工作线程等待策略；首次加载 CPU JIT 动态库前默认设为 `PASSIVE` 以消除与 OpenBLAS 的自旋锁争用 |

> **并发提示：** CPU 后端在首次加载 OpenMP 动态库前会自动设置 `OMP_WAIT_POLICY=PASSIVE`（若用户未显式配置），并在批量矩阵乘中自动避免 OpenMP × OpenBLAS 嵌套线程膨胀；当在多个 Haskell 线程（`+RTS -N`）间高并发并行调用 `clonePlan` 实例时，可进一步设置 `OPENBLAS_NUM_THREADS=1` 与 `OMP_NUM_THREADS=1` 避免跨实例线程超订。

---

## 编译、测试与基准评测

```bash
# 编译库、测试套件与基准评测可执行程序
cabal build all --enable-tests

# 运行 Hspec 测试套件（CPU 测试始终运行；检测到可用 GPU 时自动运行 CUDA 测试）
cabal test

# 运行 CPU 与 CUDA 基准评测套件
cabal run HTensor-bench
```

### 基准评测结果

以下数据在默认 `balanced` 精度模式下通过 `cabal run HTensor-bench` 实测采集：
- **CPU**：Intel Core i5-12490F（6 核 / 12 线程）· GCC 16.2.0（OpenBLAS + OpenMP）
- **GPU**：NVIDIA GeForce RTX 5080（16 GB GDDR7 · Driver 610.88）· CUDA 12.8（`nvcc` + cuBLAS）
- **运行时**：GHC 9.14.2 · Windows x86_64

> **评测方法与透明度说明：**
> - **计时统计**：采用单调纳秒时钟（`GHC.Clock.getMonotonicTimeNSec`），自适应预热（≥ 150 ms），独立采集 9 组样本批次（每组约 40 ms），报告稳健的**中位数（Median）**与**四分位距（IQR = `Q3 − Q1`）**。
> - **CUDA 同步口径**：`runInto` 每次调用均执行 `cudaStreamSynchronize`（反映单步端到端延迟）；`runIntoAsync + syncPlan` 在同一流上批量流水线发射并在计时窗口内严格执行 `syncPlan`（反映 GPU 稳态吞吐）。
> - **正确性校验**：所有算子融合、E-Graph 重写、稀疏对比稠密交叉熵（`maxDiff < 1e-5`）及增量 KV-Cache 对比全序列解码均在计时前完成数值一致性校验。
> - **性能归因**：稠密矩阵乘直接降维至 OpenBLAS（CPU）/ cuBLAS（CUDA）；HTensor 的核心增益来自编译期形状安全、零拷贝布局视图、多算子融合、E-Graph 代数重写、单图反向 AD（含 `stopGrad` 与零临时大张量稀疏交叉熵）、零分配激活检查点工作区以及 CUDA Graph 单次 API 回放调度。
> - **编译耗时 vs 执行耗时**：下表测量预编译 `Plan` 的稳态执行性能。2 层 MLP 反向 AD 图的热磁盘缓存加载约 **3.1–3.5 ms**（进程内缓存命中约 **1.5–2.2 ms**）；完整 Causal Transformer 的 `CheckpointBlockCtx` 热缓存加载仅需 **20.8–22.7 ms**（以 `O(1)` 常数编译耗时支撑任意深度 `L`，较仅 3 层展开单图的 `83.9 ms` 快 **4.04×**；首次冷启动 NVCC 编译约 **4.8–5.2 s**）。

#### 1. 编译器优化（算子融合与 E-Graph 代数重写）

| 优化评测项 | 后端 | 未优化基线 | HTensor 优化后 | 加速比 |
| --- | --- | ---: | ---: | ---: |
| **算子融合**：5 算子逐元素链（`1024×1024` `Double`，32 MB 逻辑 I/O） | CPU | 3.7048 ms (9.1 GB/s, 5 plans) | **1.0524 ms** (IQR 0.11 ms · **31.9 GB/s**, 0 临时缓冲) | **3.52×–3.62×** |
| **算子融合**：5 算子逐元素链（`4096×2048` `Double`，256 MB > 64 MB L2） | CUDA | 1.2982 ms (206.8 GB/s, 5 plans) | **0.5086 ms** 同步 / **0.4974 ms** 异步 (**539.7 GB/s**, `double2`) | **2.55× / 2.61×** |
| **E-Graph 重结合**：`(A*B)*C → A*(B*C)`（`1024×1024×16` `Float`） | CPU | 3.8113 ms (`strict`, 2.18 GFLOPs) | **0.3696 ms** (`balanced`, 0.07 GFLOPs) | **10.31×** |
| **E-Graph 重结合**：`(A*B)*C → A*(B*C)`（`2048×2048×16` `Float`） | CUDA | 0.5101 ms 同步 / 0.4884 ms 异步 | **0.0574 ms** 同步 / **0.0471 ms** 异步 | **8.88× / 10.38×** |

#### 2. 单 Plan 端到端反向模式 AD（`valAndGrad`：前向 + Loss + 反向梯度 + SGD）

| 2 层 MLP（`tanh` + MSE + SGD） | 后端与调度模式 | 图节点与内存槽位优化 | 中位单步延迟 (IQR) | 训练吞吐 |
| --- | --- | --- | ---: | ---: |
| `128×64 → 128 → 32` (`Float`) | CPU (`runInto`) | `45 → 22` 节点，`11 → 6` 槽位 | 0.5575 ms (0.0108 ms) | **230k samples/s** |
| `128×64 → 128 → 32` (`Float`) | CUDA 逐核直发（禁用 CUDA Graph） | `45 → 20` 节点，`9 → 5` 槽位 | 0.1560 ms (0.0038 ms) | 821k samples/s |
| `128×64 → 128 → 32` (`Float`) | CUDA Graph 回放（同步 / 异步） | `45 → 20` 节点，`9 → 5` 槽位 | **0.0498 ms** / **0.0336 ms** (0.0004 ms) | **3.81M samples/s（4.65×–4.93× Graph 提速）** |
| `512×256 → 512 → 64` (`Float`) | CUDA Graph 回放（同步 / 异步） | `45 → 20` 节点，`9 → 5` 槽位 | **0.0681 ms** / **0.0542 ms** (0.0006 ms) | **9.45M samples/s** |

#### 3. 零拷贝布局代数与 OpenBLAS / cuBLAS 矩阵吞吐（`Float`）

| 计算负载 | 后端与执行模式 | 中位延迟 (IQR) | 实测算力 |
| --- | --- | ---: | ---: |
| GEMM + 转置视图 (`512×512`) | CPU `run` / `runInto` | 0.5607 ms / **0.5228 ms** (0.036 ms) | 478.7 / **513.5 GFLOPS** |
| GEMM + 转置视图 (`1024×1024`) | CPU `run` / `runInto` | 4.0986 ms / **3.5057 ms** (0.298 ms) | 524.0 / **612.6 GFLOPS** |
| `slice2D` 子矩阵 GEMM（`640×640` 内切 `512×512`，0 临时缓冲） | CPU `runInto` | **0.4974 ms** (0.037 ms) | **539.7 GFLOPS** |
| 批量矩阵乘 `\|*\|` + `permute` (`128×128×16`) | CPU `runInto` | **0.1874 ms** (0.012 ms) | **358.1 GFLOPS** |
| GEMM + 转置视图 (`1024×1024`) | CUDA `runHostInto` / `runInto` / `runIntoAsync` | 1.3139 ms / 0.0807 ms / **0.0683 ms** | 1.63 / 26.6 / **31.5 TFLOPS** |
| GEMM + 转置视图 (`2048×2048`) | CUDA `runInto` / `runIntoAsync` | 0.4560 ms / **0.4527 ms** (0.007 ms) | 37.7 / **38.0 TFLOPS** |
| GEMM + 转置视图 (`4096×4096`) | CUDA `runInto` / `runIntoAsync` | **3.4778 ms** / 3.5299 ms (0.035 ms) | **39.5 TFLOPS** |
| 批量矩阵乘 `\|*\|` + `permute` (`256×256×16`) | CUDA `runInto` / `runIntoAsync` | 0.0422 ms / **0.0312 ms** (0.0002 ms) | 12.7 / **17.2 TFLOPS** |

#### 4. 多精度与 Tensor Core 矩阵乘算力（`4096×4096`，单次 `137.44 GFLOPs`，CUDA）

| 精度与标量类型 | cuBLAS 计算模式 | 中位延迟 (IQR) | 实测算力 | 相对 FP32 加速比 |
| --- | --- | ---: | ---: | ---: |
| **FP32** (`Float`) | IEEE-754 `cublasSgemm` | 3.4725 ms (0.0365 ms) | **39.58 TFLOPS** | 1.00× |
| **TF32** (`Float`, `tf32Config`) | Tensor Core (`CUBLAS_TF32_TENSOR_OP_MATH`) | 2.6241 ms (0.0254 ms) | **52.37 TFLOPS** | **1.32×** |
| **BF16** (`BFloat16`) | Tensor Core (`CUDA_R_16BF` + FP32 累加) | 1.3233 ms (0.0149 ms) | **103.86 TFLOPS** | **2.62×**（显存减半） |
| **FP16** (`Float16`) | Tensor Core (`CUDA_R_16F` + FP32 累加) | **1.1623 ms** (0.0110 ms) | **118.25 TFLOPS** | **2.99×**（显存减半） |

#### 5. 稀疏 `OpGather` / `OpScatterAdd` 交叉熵与 Embedding（`ZeroOut` `-1` Padding 语义）

| 稀疏负载 | 后端 | 稠密 One-Hot 基线 | HTensor 稀疏索引（`Int`） | 提速与显存/内存节省 |
| --- | --- | ---: | ---: | ---: |
| **交叉熵前向 + 反向**（`Vocab=16384, Tokens=512`） | CPU | 16.4262 ms（`32 MB` 标签） | **13.3327 ms**（`4 KB` 标签） | **快 1.23×–1.28× · 标签内存缩小 8,192×** |
| **LLM 大词表交叉熵前向 + 反向**（`Vocab=32000, Tokens=2048`，`250 MiB` logits） | CUDA | 2.4713 ms（`250 MB` 标签） | **1.8762 ms**（IQR 0.004 ms · `16 KB` 标签） | **快 1.32× · 标签显存缩小 16,000×** |
| **Embedding 查表前向（`OpGather`）**（`d=512, Vocab=32000, 4096 tokens`） | CUDA | — | **0.0145 ms** (IQR 0.0001 ms) | **283.1M tokens/s** |
| **Embedding 梯度反向（`OpScatterAdd`）**（`d=512, Vocab=32000, 4096 tokens`） | CUDA | — | **0.0852 ms** (IQR 0.0011 ms) | **48.1M tokens/s**（硬件 `atomicAdd`） |

#### 6. 激活检查点 Causal Transformer 端到端训练与零分配 KV-Cache 解码（CUDA）

- **一次编译激活检查点 Causal Transformer 训练**（`d=256, heads=8, dFF=1024, Vocab=8192, seq=256, batch=8` = `2,048 tokens/step`；完整涵盖 `embedding` + `L` 层 `CheckpointBlockCtx` [`RMSNorm` + `SIota` 零掩码因果注意力 + 无状态 Philox `Dropout` + `SiLU` FFN] + `-1` 掩码 `sparseCrossEntropyWithLogitsNamed` + 全参数 `Adam` + 零分配 `withCheckpointWorkspace`）：

| 层数与精度 | 中位单步延迟 (IQR) | 训练吞吐 | BF16 相对 FP32 加速比 |
| --- | ---: | ---: | ---: |
| **4 层** 前向 + 检查点反向 + Adam (`FP32`) | 9.76 ms (0.04 ms) | **209.8k tokens/s** | 1.00× |
| **4 层** 前向 + 检查点反向 + Adam (`BF16`) | **6.17 ms** (0.04 ms) | **332.0k tokens/s** | **1.58×** |
| **12 层** 前向 + 检查点反向 + Adam (`FP32`) | 24.05 ms (0.09 ms) | **85.1k tokens/s** | 1.00× |
| **12 层** 前向 + 检查点反向 + Adam (`BF16`) | **15.69 ms** (0.16 ms) | **130.5k tokens/s** | **1.54×** |

- **自回归增量 KV-Cache 解码**（`d=512, heads=8, Vocab=16384, batch=1`；零分配 `sliceMut` 原地槽位写入 + `sliceContig` 历史前缀读取 + `argmaxAxis` + CUDA Graph 回放 vs 全序列重计算）：

| 上下文长度 (`ctx`) | 全序列重计算 | 增量 KV-Cache（`sliceMut` / `sliceContig`） | 解码加速比 |
| --- | ---: | ---: | ---: |
| `ctx = 64` | 0.1118 ms/tok (8,947 tok/s) | **0.1012 ms/tok (9,877 tok/s)** | **1.10×** |
| `ctx = 256` | 0.2611 ms/tok (3,830 tok/s) | **0.1044 ms/tok (9,583 tok/s)** | **2.50×** |
| `ctx = 1024` | 1.1530 ms/tok (867 tok/s) | **0.1243 ms/tok (8,042 tok/s)** | **9.27×** |

<details>
<summary><code>prettyOptReport</code> 输出示例（前向网络 + 误差梯度：12 节点 → 6 节点，仅需 1 个临时内存槽位）</summary>

```text
=== Optimization Stats (balanced) ===
  nodes: 12 -> 6
  algebraic rewrites:     0
  e-graph rewrites:       0
  transpose->GEMM fused:  1
  elementwise fusions:    6
  scratch buffer slots:   1 -> 1

=== Optimized SSA Graph ===
Graph (dtype=F32, inputs=4, consts=0, output=%5):
  %0 : F32[128,64] = input[0]
  %1 : F32[64,64] = input[1]
  %2 : F32[128,64] = contract(%0 * %1@(64:64, 64:1) [128x64x64])
  %3 : F32[64] = input[2]
  %4 : F32[128,64] = input[3]
  %5 : F32[128,64] = fused_ew([%4, %2, %3@(128:0, 64:1)], let t0 = (1.0f / (1.0f + exp((-(a1 + a2))))) in ((t0 - a0) * (t0 * (1.0f - t0))))

MemoryPlan (scratch_slots=1, slot_sizes=[8192], copy_out=False):
  %0 -> LocInput 0
  %1 -> LocInput 1
  %2 -> LocScratch 0
  %3 -> LocInput 2
  %4 -> LocInput 3
  %5 -> LocOutput 0
```

可以看到：`transpose` 直接折叠进 BLAS `contract` 视图（`%1@(64:64, 64:1)`），`broadcastRow` 直接折叠进融合逐元素核（`%3@(128:0, 64:1)`），局部 ANF CSE 在 `(sigmoid(z) - y)` 与 `sigmoid'(z)` 之间共享了 `t0 = sigmoid(z)`，使超越函数 `exp()` 仅计算一次。

</details>

---

## 参与贡献

欢迎提交 Issue、Bug 反馈与 Pull Request！在发起 PR 前请确保本地通过 `cabal test`。

## 开源许可

HTensor 基于 [Apache License 2.0](LICENSE) 开源发布。
