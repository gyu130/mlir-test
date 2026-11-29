# 面向 CPU/GPU 异构算力的 MLIR 编译栈实践

> 以 MyDialect 为例的异构编译与代码生成实际案例
> 基于 LLVM/MLIR 22.1.8
>
> 配套文档：[TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md)（技术细节与实现原理）。
> 本文档是案例视角的独立文档，原技术文档保持不变；两者冲突时以源码为准。

---

## 目录

1. [案例范围](#1-案例范围)
2. [案例背景与目标](#2-案例背景与目标)
3. [异构系统架构](#3-异构系统架构)
4. [异构关键机制](#4-异构关键机制)
5. [端到端编译流程](#5-端到端编译流程)
6. [实施步骤与命令](#6-实施步骤与命令)
7. [验证结果](#7-验证结果)
8. [已知限制与后续工作](#8-已知限制与后续工作)
9. [与原技术文档的对应关系](#9-与原技术文档的对应关系)

---

## 1. 案例范围

**覆盖**（均在源码中实现并有测试）：

- 一份 ONNX / MLIR 输入，经统一前端落到 CPU 与 GPU 两种异构目标；
- 设备抽象（`device_exec` / `device_alloc` / `device_copy` / `device_wait`）与 host/device 边界；
- 设备放置与跨设备数据搬运的自动插入（HAL 风格，IR 层与后端解耦）；
- CPU 侧 JIT（进程内 ExecutionEngine）与 AOT（`.so`）；
- GPU 侧 AOT 产物：带嵌入式 fatbin（cubin + PTX）的独立 ELF，目标机只依赖 `libcuda.so.1`；
- 图优化与循环优化流水线（融合、布局传播、LICM、图重写、分块、并行化、调度）。

**不覆盖**（明确边界，避免误读）：

- NPU / 昇腾 / 其它 DSA 后端——当前只有 x86_64 CPU 与 NVIDIA GPU 两条目标路径；
- 运行时调度：多卡并发、负载均衡、统一内存/零拷贝、PCIe 带宽与流水重叠建模；
- 实机性能对比数据（延迟/吞吐/加速比）——本机无 NVIDIA GPU，只有功能验证与产物验证；
- 内存优化 pass：buffer 复用、内存池、alloc/dealloc 生命周期规划均未实现。

**适合的用途**：作为「编译器/IR 层的异构编译与代码生成」技术案例，说明一份 IR 如何完成设备划分、数据搬运与按目标生成代码。**不适合**直接作为「异构系统落地部署」案例引用性能结论。

---

## 2. 案例背景与目标

典型异构部署中，CPU 负责控制流与标量/小规模计算，GPU 承担大规模稠密张量计算，两者之间有显式的数据搬运与同步。若前后端各自为政，同一模型需要维护两套代码；若完全交给运行时，编译期又失去布局与融合优化的机会。

本案例的目标是用一套 MLIR 编译栈同时解决：

1. **单一前端**：ONNX 与简化 C 两个入口，统一转成 `mydialect` 方言；
2. **显式设备抽象**：在 IR 中保留 host/device 边界，使设备划分、搬运、同步可被交换与检查；
3. **目标相关代码生成**：同一份优化后 IR，分别生成 CPU 机器码与 GPU fatbin；
4. **可验证**：每个阶段都有 lit 测试或可执行产物，避免「只在纸面上成立」。

---

## 3. 异构系统架构

### 3.1 部署拓扑

```
┌─────────────────────────────── Host (x86_64) ───────────────────────────────┐
│                                                                             │
│   mydriver / mlir-opt                                                       │
│     ├─ 前端：ONNX stub / SimpleCParser                                      │
│     ├─ 优化：canonicalize/CSE、常量折叠、布局传播、融合、图重写、LICM        │
│     ├─ 设备划分：PlaceDevicePass → device_exec（host/device 边界）           │
│     └─ 目标分叉                                                             │
│          ├─ CPU：LowerMyDialectPrint → scf/arith/memref → LLVM              │
│          │        ├─ JIT：进程内 ExecutionEngine（直接出机器码）             │
│          │        └─ AOT：llc/clang → .o → .so（可 dlopen）                  │
│          └─ GPU：LowerDevicePass → gpu.launch → NVVM pipeline               │
│                   → fatbin（cubin + PTX）嵌入 ELF                           │
│                                                                             │
│   CPU 执行：本机直接运行 JIT/AOT 产物                                       │
└─────────────────────────────────┬───────────────────────────────────────────┘
                                  │ PCIe（由 CUDA driver API 完成搬运）
┌─────────────────────────────────▼───────────────────────────────────────────┐
│                    NVIDIA GPU（示例目标 sm_80）                              │
│   driver：libcuda.so.1（目标机唯一运行时依赖）                              │
│   kernel：gpu.launch 生成的逐元素 / 矩阵乘 kernel，由 fatbin 提供            │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 分层职责

| 层 | 载体 | 职责 |
|---|---|---|
| 输入层 | ONNX stub 方言 / 简化 C | 模型或源码进入编译栈 |
| 方言层 | `mydialect`（含 `hw_*` 算子族、`device_*` 原语） | 表达设备语义与 host/device 边界 |
| 优化层 | mydialect Pass 与标准 Pass | 融合、布局、常量传播、循环优化 |
| 划分层 | `PlaceDevicePass` / `DistributePass` | 设备归属、跨设备搬运插入 |
| 降级层 | `LowerMyDialectPrint` / `LowerDevicePass` | 落到 scf/arith/memref 或 `gpu.launch` |
| 后端层 | JIT / AOT / NVVM + fatbin | 生成机器码或可部署 ELF |

---

## 4. 异构关键机制

### 4.1 设备抽象与 host/device 边界

`MyDialectHwOps.td` 提供四个原语：

| Op | 语义 |
|---|---|
| `mydialect.device_exec "$device"` | 设备子图容器，单块 region，结果由 `device_yield` 产出 |
| `mydialect.device_alloc "$device"` | 在指定设备分配静态 shape memref |
| `mydialect.device_copy %src, %dst` | host↔device / device↔device 搬运，可标记 async |
| `mydialect.device_wait "$device"` | 设备同步屏障（`"all"` 为全局） |

这些原语只描述语义，不绑定具体 runtime，后续可在 `LowerDevicePass` 里统一降到 `mydialect.hal.*` 调用（HAL 风格），保证 IR 与后端解耦。

### 4.2 设备放置

`--mydialect-place-device` 以硬件算子族（`hw_mul/hw_add/.../hw_matmul/hw_load/hw_store`）与逐元素张量算子为种子，沿纯算子 def-use 双向闭包，把连续设备段包装为 `device_exec`；region 内定义、外部使用的值通过 `device_yield` 提升为操作结果。终止符与操作数个数/类型由 `DeviceExecOp::verify()` 强校验。

### 4.3 跨设备数据搬运

`--mydialect-distribute` 构建 `Value → device` 映射。对每个 `device_exec` 的 memref 操作数，若其定义在不同设备上，就在该操作前自动插入：

```mlir
%buf = mydialect.device_alloc "gpu" : memref<2x3xi32>
mydialect.device_copy %A, %buf : memref<2x3xi32> -> memref<2x3xi32>
```

当前 `device_copy` 默认同步；async copy + `device_wait` 流水化留作后续选项。约束：仅支持静态 shape memref。

在 **GPU AOT** 路径（`--gpu-aot`）中，编译期还会对每个 `gpu.launch` 捕获的 host memref 自动插入标准 GPU 运行时搬运序列，确保 kernel 拿到的是设备指针而非 host 指针：

```mlir
%s0 = gpu.wait async
%d, %ta = gpu.alloc async [%s0] : memref<4x8xf32>      // 设备分配
%tc = gpu.memcpy async [%ta] %d, %host : ...           // H2D
gpu.wait [%tc]
gpu.launch ...                                         // body 内 host memref 已替换为 %d
%s1 = gpu.wait async
%t  = gpu.memcpy async [%s1] %host, %d : ...           // D2H
%u  = gpu.dealloc async [%t] %d : ...
```

这些操作降级到 GPU-to-LLVM 的标准运行时符号（`mgpuMemAlloc/mgpuMemcpy/mgpuMemFree`），由内置 shim 用 CUDA driver API 实现；shim 负责 `cuInit` 与 primary context 的建立。

### 4.4 目标相关降级

- **CPU**：`--mydialect-lower-device --target=cpu` 在 `LowerMyDialectPrint` **之后**内联 `device_exec` 的 region，使 JIT 可执行；
- **GPU**：`--mydialect-lower-device --target=gpu` 在 `LowerMyDialectPrint` **之前**执行（此时张量算子仍在），把逐元素算子与 matmul/conv 生成 `gpu.launch` 手写 kernel（逐元素 gridX=ceil(N/256)、blockX=256），并保留 host/device 边界以识别 kernel 调用点。

顺序不能颠倒：GPU 需要在张量算子存在时 kernel 化，CPU 需要在降级后内联。

### 4.5 双后端产物

| 路径 | 命令 | 产物 | 目标机依赖 |
|---|---|---|---|
| CPU JIT | `mydriver --parse-mlir a.mlir` | 进程内机器码 | 本机 |
| CPU AOT | `mydriver --parse-mlir a.mlir --aot-compile=out` | `out/*.so` | libc + 同版本运行环境 |
| GPU AOT | `mydriver --parse-mlir a.mlir --device-target=gpu --gpu-aot=out` | `out/<entry>_gpu`（含 fatbin 的 ELF） | `libcuda.so.1` |

GPU AOT 的关键点：fatbin 由 NVVM pipeline 内部隐式调用 ptxas/fatbinary 生成，同时包含 cubin 与 PTX；链接时只加 `-L<toolkit>/lib64/stubs -lcuda`，**不写 RUNPATH**，否则目标机会优先加载 stubs 里的空实现导致 `cuModuleLoadData` 静默失败。

**设备内存搬运**：`gpu.launch` 体内引用的 host memref 不能直接作为 kernel 参数（kernel 访问 host 指针会非法访存，表现为输出全 0）。因此在写 `.gpu.mlir` 前，`mydriver` 会遍历每个 `gpu.launch`，对被捕获的 host memref 插入标准的 GPU 运行时序列：

```
%s0 = gpu.wait async
%d, %ta = gpu.alloc async [%s0] : memref<...>      // 设备分配
%tc = gpu.memcpy async [%ta] %d, %host : ...       // H2D
gpu.wait [%tc]                                      // 保证 H2D 完成
gpu.launch ...                                      // body 内 host memref 已替换为 %d
%s1 = gpu.wait async
%t  = gpu.memcpy async [%s1] %host, %d : ...        // D2H
%u  = gpu.dealloc async [%t] %d : ...
gpu.wait [%u]
```

这些 op 由 GPU-to-LLVM 降级为 `mgpuMemAlloc` / `mgpuMemcpy` / `mgpuMemFree`，`mgpu_*` shim 再映射到 `cuMemAlloc` / `cuMemcpy` / `cuMemFree`。shim 在首次调用前执行 `cuInit(0)`（否则所有 driver API 返回 `CUDA_ERROR_NOT_INITIALIZED`），并对每个 `cu*` 调用检查返回码，失败会打印到 stderr，不再静默吞错。

---

## 5. 端到端编译流程

### 5.1 流水线

```
ONNX / C / MLIR 文本
  → [可选] --convert-onnx-to-mydialect        （类型 + 算子重写）
  → my-opt → constant-fold-mydialect → CSE → SymbolDCE
  → mydialect-layout-propagation
  → mydialect-fuse-elementwise                （代价模型驱动）
  → mydialect-graph-rewrite                   （规则库）
  → mydialect-licm                            （纯算子外提）
  → mydialect-place-device
  → lower-hw-mul
  → mydialect-count-op-cycle-est
  ├─ GPU 目标：mydialect-lower-device(gpu) → gpu.launch
  │             → gpu-lower-to-nvvm-pipeline → mlir-translate → clang
  │             → <entry>_gpu（fatbin ELF）
  └─ CPU 目标：lower-mydialect-print
                → mydialect-lower-device(cpu)   （内联 device_exec）
                → mydialect-tile → mydialect-parallelize
                → lower-affine → canonicalize
                → mydialect-schedule
                → scf-to-cf → convert-to-llvm
                → JIT 或 --aot-compile
```

（`--opt-level` 控制可选优化的档位；`--mydialect-distribute` 在需要显式设备划分时插入。）

### 5.2 跨 region 常量传播

`ForOp` / `LoopOp` / `DeviceExecOp` 实现 `RegionBranchOpInterface`，终止符 `YieldOp` / `LoopYieldOp` / `DeviceYieldOp` 实现 `RegionBranchTerminatorOpInterface`；方言实现 `materializeConstant`（标量属性 → `arith.constant`，`ElementsAttr` + `MyTensorType` → `constant_tensor`）。

效果：`--sccp` 能沿循环 iter_arg 回边与 `device_exec` 边界传播常量，折叠结果可被物化回 SSA。例如循环内 `mydialect.addi 3, 4` 折叠为 `7`，`device_exec` 的常量结果被下游直接使用。

测试：`test/loopopt/region_branch_sccp.mlir`。

### 5.3 融合代价模型

`--mydialect-fuse-elementwise` 不再要求 producer「只有一个使用者」，改为：

- **组内多用免复制**：同一生产者被组内多个消费者使用，body 内只计算一次（按值 memo）；
- **跨组多用需代价判定**：比较复制子树的估算 cycle 与省下的中间张量 store+load（默认 2 cycle），划算才复制。

| 选项 | 默认 | 说明 |
|---|---|---|
| `--fusion-max-dup` | 1 | 允许的最大复制份数；1 表示保持「不复制」行为 |
| `--fusion-live-regs` | 0 | 大于 0 时用 Sethi-Ullman 数作为寄存器压力门槛 |
| `--fusion-model` | `heuristic` | `heuristic`（加减乘延迟/功能单元参数）或 `hw`（复用 OpCountCycleEstimate 的 FU/延迟模型） |

测试：`test/fusion/fuse_elementwise.mlir`、`no_fusion.mlir`、`cost_model.mlir`。

### 5.4 通用图重写规则库

`--mydialect-graph-rewrite` 把优化规则登记为具名规则集（`RewriteRuleSet.h`：`name / benefit / defaultOn / populate`），既可整体运行，也可按名选择。

| 选项 | 默认 | 说明 |
|---|---|---|
| `--max-iter` | 10 | 贪婪重写最大迭代次数 |
| `--fold` | true | 是否启用通用常量折叠 |
| `--rules` | 空 | 逗号分隔的规则名；空表示全部 `defaultOn` 规则 |

12 条规则：

- 复用既有：`remove-redundant-print`、`addi-cse`、`identity-tensor`、`double-transpose`、`chained-reshape`；
- 新增：`relu-of-relu`、`reshape-identity`、`add-zero`、`mul-one`、`matmul-identity`、`concat-merge`、`compose-transpose`。

测试：`test/graph-rewrite/graph_rewrite.mlir`（默认全规则 + `--rules=add-zero` 选择性）。

### 5.5 循环不变量外提（LICM）

`--mydialect-licm` 把同时满足 `isMemoryEffectFree` 与 `isSpeculatable`、且所有操作数都定义在循环外并支配循环的叶子 op 提到循环之前，覆盖 `scf.for` / `scf.while` / `affine.for` / `mydialect.for` / `mydialect.loop`；采用 post-order 遍历 + 不动点（`--max-iter`，默认 8），支持逐层外提。

与 `ConstantFoldMyDialectPass` 内的 `LoopInvariantHoistPattern` 分工：后者针对 `mydialect.for` 且额外处理不变 `load`（需别名安全检查）；LICM 面向通用纯算子（如循环内不变的 transpose、reshape、常量算术）。

测试：`test/loopopt/licm_pure_ops.mlir`。

---

## 6. 实施步骤与命令

### 6.1 构建

```bash
ninja -C build_mlir mlir-opt mydriver
```

产物：`build_mlir/bin/mlir-opt`（加载全部 Pass）、`build_mlir/bin/mydriver`（端到端驱动）。

### 6.2 CPU 路径

```bash
# JIT：进程内编译并执行
mydriver --parse-mlir tensor.mlir

# AOT：生成共享库（入口为 main 符号）
mydriver --parse-mlir lowered.mlir --aot-compile=out
```

说明：AOT 的自运行路径查找 `main`；ONNX 模型导出的入口通常是 `main_graph`，需要额外包装一层 `func.func @main` 或由宿主 `dlopen` 调用。

### 6.3 GPU 路径

```bash
# 本机（无 GPU）编译，产物拷到 GPU 机执行
mydriver --parse-mlir onnx_add.mlir \
  --device-target=gpu --gpu-aot out --gpu-arch sm_80

# 目标机
scp out/main_graph_gpu gpu-host:
ssh gpu-host ./main_graph_gpu
```

产物目录包含 `<entry>.gpu.mlir`、`<entry>.nvvm.mlir`、`<entry>.ll`、宿主 `main`、`mgpu_shim.c` 与最终 ELF。可部署性检查：

```bash
readelf -d out/main_graph_gpu | grep NEEDED
# NEEDED: libcuda.so.1
# NEEDED: libc.so.6
# 无 RUNPATH：避免目标机误加载 toolkit stubs 的空实现
```

### 6.4 多设备（HAL 风格）

```bash
mlir-opt --mydialect-place-device --mydialect-distribute test/device/distribute.mlir
```

输出在两个连续 `device_exec`（`gpu` → `hw`）之间自动插入 `device_alloc` + `device_copy`。

---

## 7. 验证结果

### 7.1 功能验证（lit）

```bash
cd build_mlir && ./bin/llvm-lit -q ../mlir/examples/mydialect/test
```

当前共 55 个用例，仅 3 个既有失败，与本文档所述能力无关：

| 用例 | 原因 |
|---|---|
| `verify/for_step_zero_rejected` | 测试缺 `not` 指令，期望值写反 |
| `verify/hw_matmul_dim_mismatch` | 同上，缺少 `not` |
| `lowering/tensor_reduce_sum_lowering` | `CHECK-NOT` 断言与 0D 归约实现矛盾 |

新增能力的用例全部通过：`loopopt/region_branch_sccp.mlir`、`fusion/cost_model.mlir`、`graph-rewrite/graph_rewrite.mlir`、`loopopt/licm_pure_ops.mlir`。

### 7.2 GPU AOT 端到端验证（WSL2 + NVIDIA MX350）

用真实 PyTorch 模型 `MixedChain`（Add→Mul→ReLU→MatMul，经 ONNX → onnx-mlir 转 MLIR）跑完整链路：

```bash
# 构建机（无 GPU）：编译为 sm_61 fatbin + 可部署 ELF
mydriver --parse-mlir test/models/onnx_mixed.mlir --device-target=gpu \
         --gpu-aot=test/models/gpu-linux --gpu-arch sm_61
# 目标机（WSL2 + MX350，驱动 572.83）：直接运行
./main_graph_gpu
```

实测输出（与 CPU JIT / numpy golden 完全一致，输入按 `(i+1)` 填充）：

```
[gpu-aot] main_graph[0]  = 2592.000000
[gpu-aot] main_graph[15] = 254592.000000
```

调试中定位并修复了 GPU AOT 运行期的三个缺陷（均在 host 侧 shim / IR 重写，与 kernel 本身无关）：

| 缺陷 | 现象 | 修复 |
|---|---|---|
| 只用 `malloc` 分配 host 缓冲，host 指针直接当 kernel 参数 | 输出全 0 | 编译期为每个捕获的 memref 插入 `gpu.alloc + gpu.memcpy`(H2D/D2H) + `gpu.dealloc`，并补 `mgpuMemAlloc/Memcpy/MemFree` |
| shim 未调用 `cuInit` | `initialization error` | 首次调用前惰性 `cuInit(0)` |
| 未建立 driver API 当前 context | `invalid device context` | `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent` |

### 7.3 JIT 缓存

同一模块二次运行命中 bitcode 缓存，跳过 MLIR lowering：

```
首次：[jit-cache] MISS cache=1 time=185ms
再次：[jit-cache] HIT  cache=1 time=42ms
```

（实测记录见 [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md) 5.10。）

### 7.4 尚未覆盖的验证

GPU 路径已在 WSL2 + MX350 上完成功能验证（见 7.2）。构建机本身无 GPU，故仍不提供 CPU vs GPU 的延迟/吞吐对比；Windows 原生 + CUDA 10.2 驱动组合未实机复测（构建包已提供，与 Linux 路径共用同一套 shim 与 kernel）。

---

## 8. 已知限制与后续工作

| 限制 | 影响 | 后续方向 |
|---|---|---|
| 无 NPU/DSA 后端 | 案例只能覆盖 CPU + GPU | 新增目标相关 lowering 与 runtime 适配层（独立工作量） |
| 无实机性能数据 | 无法给出加速比结论 | 在有 GPU 的机器上跑端到端模型基准 |
| 无运行时调度 | 多卡并发、负载均衡、流水重叠缺失 | 引入 HAL runtime 调度器，async copy + `device_wait` 流水化 |
| 无内存优化 pass | 无 buffer 复用/内存池/dealloc 规划 | 生命周期分析 + buffer 复用 + 栈化提升 |
| 动态 shape 覆盖不全 | `reduce` 第二步、`matmul`、`concat` 轴维、GPU kernel 对动态 shape 有限制 | 统一改用 `memref.dim` 驱动的循环/分配 helper |
| `device_copy` 仅同步、仅静态 shape | 跨设备搬运无流水化 | 支持动态尺寸 + async + 合并搬运 |
| JIT 缓存粒度为整模块 | 改一个函数需整体重编 | 函数级拆分 + ORC 动态链接 |

---

## 9. 与原技术文档的对应关系

| 本文档 | 原技术文档 |
|---|---|
| 3.2 分层职责、第 4 章 异构机制 | 第 2 章 总体架构、5.8 GPU 加速路径、5.9 分布式/异构执行 |
| 4.5 双后端产物 | 5.10 JIT 缓存与 AOT、5.11 GPU AOT |
| 5.1 流水线 | 5.4 完整驱动流水线 |
| 5.2 ~ 5.5 新增优化能力 | 原文档未覆盖（本次实现同步补充） |
| 6 实施步骤 | 13.2 运行示例 |
| 7 验证结果 | 11.10 ~ 11.12 用例、5.10/5.11 实测记录 |
| 8 限制与后续 | 5.9 约束与后续、5.10 增量编译、5.11 链接注意 |

原技术文档中的方言定义、类型系统、ONNX 转换、C 前端、并发 JIT、周期估算等实现细节，本文档不重复展开，请直接参考 [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md)。
