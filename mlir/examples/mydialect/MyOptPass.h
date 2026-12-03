#ifndef MYOPT_PASS_H
#define MYOPT_PASS_H
#include "mlir/Pass/Pass.h"
#include <memory>
#include <string>

namespace mydialect {
std::unique_ptr<mlir::Pass> createMyOptPass();
void registerMyOptPass();
// --mydialect-fuse-elementwise：add/mul 张量链融合为 fused_elementwise
std::unique_ptr<mlir::Pass> createFusionElementwisePass();
// --mydialect-tile：对 elementwise scf.for 做 strip-mining 分块
std::unique_ptr<mlir::Pass> createTilePass();
// --mydialect-linalg-opt：对 lowering 生成的 linalg.generic 做分块
// （linalg::tileLinalgOp），随后由 --convert-linalg-to-loops 降回 scf.for
std::unique_ptr<mlir::Pass> createLinalgOptimizePass();
// --mydialect-loop-optimize：循环融合 / 交换 / 向量化
std::unique_ptr<mlir::Pass> createLoopOptimizePass();
// --mydialect-for-to-affine：把 mydialect.for 降级为 affine.for
std::unique_ptr<mlir::Pass> createForToAffinePass();
// --mydialect-affine-opt：affine.for 上的融合 / 分块 / 向量化
std::unique_ptr<mlir::Pass> createAffineOptimizePass();
// --mydialect-parallelize：把可安全并行的 elementwise scf.for 提升为 scf.forall
std::unique_ptr<mlir::Pass> createParallelPass();
// --mydialect-schedule：基本块级 list scheduling（FU 数量 + 延迟模型）
std::unique_ptr<mlir::Pass> createSchedulePass();
// --mydialect-place-device：以 hw_mul 为种子做 device placement，
// 把设备子图包进 mydialect.device_exec region
std::unique_ptr<mlir::Pass> createPlaceDevicePass(std::string deviceName = "hw");
// --mydialect-lower-device：按 target 落地 device_exec 边界
// （target=cpu 内联 region，其它值保留边界）
std::unique_ptr<mlir::Pass> createLowerDevicePass(std::string target = "cpu",
                                                  bool verbose = false);
// --mydialect-npu-memory-plan：为 npu device_exec region 规划存储层次
// （on-chip/off-chip memory_space）并把同步 device_copy 改写为异步 DMA
std::unique_ptr<mlir::Pass> createNpuMemoryPlanPass();
// --mydialect-npu-emitc-prep：npu→EmitC 前置整理（HAL call 改写 + cast 清理）
std::unique_ptr<mlir::Pass> createNpuEmitCPrepPass();
// --mydialect-layout-propagation：把布局转换提升出 elementwise 算子并复合
std::unique_ptr<mlir::Pass> createLayoutPropagationPass();
} // namespace mydialect
#endif
