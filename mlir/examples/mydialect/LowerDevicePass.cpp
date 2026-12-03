// LowerDevicePass.cpp：--mydialect-lower-device
// 异构部署边界落地：
//   target=cpu    : 内联 mydialect.device_exec region，退回 host 执行
//   target=device : 保留 host/device 边界
//   target=gpu    : 保留边界，把 region 内 hw_matmul 与逐元素张量算子
//                   （add/mul/sub/div/relu/identity/cmpi）替换为手写
//                   gpu.launch kernel（不接 nvvm/rocdl 降级，用户按需接
//                   MLIR GPU 后端）
#include "MyOptPass.h"
#include "MyDialect.h"
#include "pass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>
#include <algorithm>

using namespace mlir;

namespace mydialect {
namespace {

static void inlineDevice(DeviceExecOp op) {
  Block &body = op.getBody().front();
  auto yield = cast<DeviceYieldOp>(body.getTerminator());
  for (unsigned i = 0; i < op.getNumResults(); ++i)
    op.getResult(i).replaceAllUsesWith(yield.getOperand(i));
  yield->erase();
  op->getBlock()->getOperations().splice(Block::iterator(op),
                                         body.getOperations());
  op->erase();
}

static Value getMemDim(OpBuilder &b, Location loc, Value memref, int rank,
                       int axis) {
  auto ty = cast<MemRefType>(memref.getType());
  int64_t s = ty.getDimSize(axis);
  if (!ShapedType::isDynamic(s))
    return arith::ConstantIndexOp::create(b, loc, s);
  auto cidx = arith::ConstantIndexOp::create(b, loc, axis);
  return memref::DimOp::create(b, loc, memref, cidx);
}

static Value ceilDiv(OpBuilder &b, Location loc, Value a, Value bVal) {
  return arith::CeilDivSIOp::create(b, loc, a, bVal);
}

// MyTensorType → 等 shape 的 memref（rank、静态维度保持一致）
static Type tensorTypeToMemrefType(Type ty) {
  auto tt = dyn_cast<MyTensorType>(ty);
  if (!tt)
    return ty;
  SmallVector<int64_t> dims;
  for (Attribute a : tt.getShape())
    dims.push_back(cast<IntegerAttr>(a).getInt());
  return MemRefType::get(dims, tt.getElementType());
}

// flat index → 多维下标：从最内维开始 idx[d] = cur % size[d]; cur /= size[d]
static void emitMultiDimIndices(OpBuilder &b, Location loc, Value flatIdx,
                                ArrayRef<int64_t> sizes,
                                SmallVectorImpl<Value> &indices) {
  indices.resize(sizes.size());
  Value cur = flatIdx;
  for (int d = static_cast<int>(sizes.size()) - 1; d >= 0; --d) {
    Value sz = arith::ConstantIndexOp::create(b, loc, sizes[d]);
    indices[d] = arith::RemUIOp::create(b, loc, cur, sz);
    cur = arith::DivUIOp::create(b, loc, cur, sz);
  }
}

enum class ElemBinaryKind { Add, Mul, Sub, Div };

static Value emitBinaryArith(OpBuilder &b, Location loc, ElemBinaryKind kind,
                             Value lhs, Value rhs) {
  Type elemTy = lhs.getType();
  if (isa<FloatType>(elemTy)) {
    switch (kind) {
    case ElemBinaryKind::Add:
      return arith::AddFOp::create(b, loc, lhs, rhs);
    case ElemBinaryKind::Mul:
      return arith::MulFOp::create(b, loc, lhs, rhs);
    case ElemBinaryKind::Sub:
      return arith::SubFOp::create(b, loc, lhs, rhs);
    case ElemBinaryKind::Div:
      return arith::DivFOp::create(b, loc, lhs, rhs);
    }
  }
  switch (kind) {
  case ElemBinaryKind::Add:
    return arith::AddIOp::create(b, loc, lhs, rhs);
  case ElemBinaryKind::Mul:
    return arith::MulIOp::create(b, loc, lhs, rhs);
  case ElemBinaryKind::Sub:
    return arith::SubIOp::create(b, loc, lhs, rhs);
  case ElemBinaryKind::Div:
    return arith::DivSIOp::create(b, loc, lhs, rhs);
  }
  llvm_unreachable("unknown elementwise binary kind");
}

// 逐元素算子 → 手写 gpu.launch kernel：
//   grid = (ceil(N/256), 1, 1), block = (256, 1, 1)
//   thread 按 flat index 覆盖整个张量，反解成多维下标后 load → compute → store
// 返回 false 表示无法处理（动态 shape 等），调用方保留原 op。
static bool lowerElementwiseToGpuKernel(
    Operation *op, ArrayRef<Value> ins,
    llvm::function_ref<Value(OpBuilder &, Location, ArrayRef<Value>)> compute) {
  Location loc = op->getLoc();
  Type resTy = op->getResult(0).getType();
  auto resMemTy = dyn_cast<MemRefType>(tensorTypeToMemrefType(resTy));
  if (!resMemTy || !resMemTy.hasStaticShape())
    return false;
  for (Value v : ins) {
    auto memTy = dyn_cast<MemRefType>(tensorTypeToMemrefType(v.getType()));
    if (!memTy || !memTy.hasStaticShape())
      return false;
  }

  ArrayRef<int64_t> dims = resMemTy.getShape();
  int64_t n = 1;
  for (int64_t d : dims)
    n *= d;

  OpBuilder b(op);
  // host 侧：张量操作数 → memref（type converter 收尾时会把 identity cast 折叠掉）
  SmallVector<Value> memrefs;
  for (Value v : ins)
    memrefs.push_back(
        UnrealizedConversionCastOp::create(
            b, loc, tensorTypeToMemrefType(v.getType()), v)
            .getResult(0));
  // 静态 shape：不需要 dynamicSize 操作数
  Value resMem =
      memref::AllocOp::create(b, loc, resMemTy, ValueRange{}).getResult();

  Value c256 = arith::ConstantIndexOp::create(b, loc, 256);
  Value cN = arith::ConstantIndexOp::create(b, loc, n);
  Value c1 = arith::ConstantIndexOp::create(b, loc, 1);
  Value gridX = ceilDiv(b, loc, cN, c256);

  auto launch = gpu::LaunchOp::create(b, loc, gridX, c1, c1, c256, c1, c1);
  Block &body = launch.getBody().front();
  b.setInsertionPointToStart(&body);

  Value bidX = gpu::BlockIdOp::create(b, loc, gpu::Dimension::x);
  Value tidX = gpu::ThreadIdOp::create(b, loc, gpu::Dimension::x);
  Value flat = arith::AddIOp::create(
      b, loc, arith::MulIOp::create(b, loc, bidX, c256), tidX);
  Value inRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                        flat, cN);
  auto ifOp = scf::IfOp::create(b, loc, inRange, /*withElse=*/false);
  b.setInsertionPointToStart(&ifOp.getThenRegion().front());

  SmallVector<Value> idx;
  emitMultiDimIndices(b, loc, flat, dims, idx);
  SmallVector<Value> loaded;
  for (Value m : memrefs)
    loaded.push_back(memref::LoadOp::create(b, loc, m, idx));
  Value res = compute(b, loc, loaded);
  memref::StoreOp::create(b, loc, res, resMem, idx);

  b.setInsertionPointToEnd(&body);
  gpu::TerminatorOp::create(b, loc);

  // 结果 cast 必须显式定位到 gpu.launch 之后：此时 builder 仍停在 kernel body
  // 内，直接 create 会把 cast 插到 gpu.terminator 之后导致 op 非法
  b.setInsertionPoint(op);
  Value newRes =
      UnrealizedConversionCastOp::create(b, loc, resTy, resMem).getResult(0);
  op->getResult(0).replaceAllUsesWith(newRes);
  op->erase();
  return true;
}

// 逐元素算子分发（add/mul/sub/div 二元；relu/identity 一元；cmpi 比较）
static bool lowerElementwiseTensorOpToGpuKernel(Operation *op) {
  if (auto add = dyn_cast<AddTensorOp>(op)) {
    Value operands[2] = {add.getLhs(), add.getRhs()};
    return lowerElementwiseToGpuKernel(
        op, operands, [](OpBuilder &b, Location loc, ArrayRef<Value> in) {
          return emitBinaryArith(b, loc, ElemBinaryKind::Add, in[0], in[1]);
        });
  }
  if (auto mul = dyn_cast<MulTensorOp>(op)) {
    Value operands[2] = {mul.getLhs(), mul.getRhs()};
    return lowerElementwiseToGpuKernel(
        op, operands, [](OpBuilder &b, Location loc, ArrayRef<Value> in) {
          return emitBinaryArith(b, loc, ElemBinaryKind::Mul, in[0], in[1]);
        });
  }
  if (auto sub = dyn_cast<SubTensorOp>(op)) {
    Value operands[2] = {sub.getLhs(), sub.getRhs()};
    return lowerElementwiseToGpuKernel(
        op, operands, [](OpBuilder &b, Location loc, ArrayRef<Value> in) {
          return emitBinaryArith(b, loc, ElemBinaryKind::Sub, in[0], in[1]);
        });
  }
  if (auto div = dyn_cast<DivTensorOp>(op)) {
    Value operands[2] = {div.getLhs(), div.getRhs()};
    return lowerElementwiseToGpuKernel(
        op, operands, [](OpBuilder &b, Location loc, ArrayRef<Value> in) {
          return emitBinaryArith(b, loc, ElemBinaryKind::Div, in[0], in[1]);
        });
  }
  if (auto relu = dyn_cast<ReluTensorOp>(op)) {
    Value operands[1] = {relu.getX()};
    return lowerElementwiseToGpuKernel(
        op, operands, [](OpBuilder &b, Location loc, ArrayRef<Value> in) -> Value {
          Value v = in[0];
          Type elemTy = v.getType();
          // relu(x) = x < 0 ? 0 : x
          if (isa<FloatType>(elemTy)) {
            Value zero =
                arith::ConstantOp::create(b, loc, b.getFloatAttr(elemTy, 0.0));
            Value lt = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT,
                                             v, zero);
            return arith::SelectOp::create(b, loc, lt, zero, v);
          }
          Value zero =
              arith::ConstantOp::create(b, loc, b.getIntegerAttr(elemTy, 0));
          Value lt = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, v,
                                           zero);
          return arith::SelectOp::create(b, loc, lt, zero, v);
        });
  }
  if (auto identity = dyn_cast<IdentityTensorOp>(op)) {
    Value operands[1] = {identity.getIn()};
    return lowerElementwiseToGpuKernel(
        op, operands,
        [](OpBuilder &, Location, ArrayRef<Value> in) { return in[0]; });
  }
  if (auto cmpi = dyn_cast<CmpITensorOp>(op)) {
    int64_t predVal = cmpi.getPredicate();
    Value operands[2] = {cmpi.getLhs(), cmpi.getRhs()};
    return lowerElementwiseToGpuKernel(
        op, operands,
        [predVal](OpBuilder &b, Location loc, ArrayRef<Value> in) -> Value {
          auto pred = static_cast<arith::CmpIPredicate>(predVal);
          return arith::CmpIOp::create(b, loc, pred, in[0], in[1]);
        });
  }
  return false;
}

// gpu.launch body helper：hw_matmul
// grid=(ceil(M/TB), ceil(N/TB), 1), block=(TB, TB, 1)
// 每个 thread 算一个 C[i, j]，内层 K 循环累加乘积
// scf::IfOp builder 自动插 yield；scf::ForOp 有 iter_args 必须手动 yield
static void lowerHwMatmulToGpuKernel(OpBuilder &b, HwMatmulOp op) {
  Location loc = op.getLoc();
  Value A = op.getA(), B = op.getB(), C = op.getC();
  constexpr int64_t TB = 16;
  auto c16 = arith::ConstantIndexOp::create(b, loc, TB);
  auto c1 = arith::ConstantIndexOp::create(b, loc, 1);
  auto c0 = arith::ConstantIndexOp::create(b, loc, 0);

  Value M = getMemDim(b, loc, A, 2, 0);
  Value K = getMemDim(b, loc, A, 2, 1);
  Value N = getMemDim(b, loc, B, 2, 1);
  Value gridX = ceilDiv(b, loc, M, c16);
  Value gridY = ceilDiv(b, loc, N, c16);

  auto launch = gpu::LaunchOp::create(b, loc, gridX, gridY, c1,
                                      c16, c16, c1);
  Block &body = launch.getBody().front();
  b.setInsertionPointToStart(&body);

  Value bidX = gpu::BlockIdOp::create(b, loc, gpu::Dimension::x);
  Value bidY = gpu::BlockIdOp::create(b, loc, gpu::Dimension::y);
  Value tidX = gpu::ThreadIdOp::create(b, loc, gpu::Dimension::x);
  Value tidY = gpu::ThreadIdOp::create(b, loc, gpu::Dimension::y);
  Value i = arith::AddIOp::create(
      b, loc, arith::MulIOp::create(b, loc, bidX, c16), tidX);
  Value j = arith::AddIOp::create(
      b, loc, arith::MulIOp::create(b, loc, bidY, c16), tidY);

  // scf.if (i < M && j < N) { ... }
  auto iInRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                         i, M);
  auto jInRange = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                         j, N);
  auto inRange = arith::AndIOp::create(b, loc, iInRange, jInRange);
  auto ifOp = scf::IfOp::create(b, loc, inRange, /*withElse=*/false);

  b.setInsertionPointToStart(&ifOp.getThenRegion().front());
  Value i32Zero = arith::ConstantIntOp::create(b, loc, 0, 32);
  // scf.for k = 0 to K step 1 iter_args(acc = 0) { acc += A[i,k] * B[k,j]; }
  auto accLoop = scf::ForOp::create(b, loc, c0, K, c1,
                                     ValueRange{i32Zero});
  Block *accBlock = accLoop.getBody();
  b.setInsertionPointToStart(accBlock);
  Value k = accLoop.getInductionVar();
  Value acc = accLoop.getRegionIterArg(0);
  Value ai = memref::LoadOp::create(b, loc, A, ValueRange{i, k});
  Value bj = memref::LoadOp::create(b, loc, B, ValueRange{k, j});
  Value sum = arith::AddIOp::create(
      b, loc, acc, arith::MulIOp::create(b, loc, ai, bj));
  b.setInsertionPointToEnd(accBlock);
  scf::YieldOp::create(b, loc, ValueRange{sum});

  b.setInsertionPointAfter(accLoop);
  memref::StoreOp::create(b, loc, accLoop.getResult(0), C, ValueRange{i, j});

  b.setInsertionPointToEnd(&body);
  gpu::TerminatorOp::create(b, loc);
  op->erase();
}

// GPU 路径 dispatcher：递归 device_exec region，替换 hw_matmul 与逐元素
// 张量算子，其他保留
static void gpuLowerDevice(Region &region) {
  for (Block &block : region) {
    for (Operation &op : llvm::make_early_inc_range(block)) {
      if (auto matmul = dyn_cast<HwMatmulOp>(&op)) {
        OpBuilder b(&op);
        lowerHwMatmulToGpuKernel(b, matmul);
        continue;
      }
      // 逐元素张量算子：add/mul/sub/div/relu/identity/cmpi → gpu.launch
      if (lowerElementwiseTensorOpToGpuKernel(&op))
        continue;
      // 其他 HW 算子（hw_add/hw_mul/hw_div/hw_and/hw_or/hw_xor/hw_load/hw_store）
      // 单标量粒度不值得 GPU kernel，保持原样交给 HW 路径（extern call）。
      for (Region &nested : op.getRegions())
        gpuLowerDevice(nested);
    }
  }
}

// NPU 路径：device_exec region 内所有 mydialect tensor op（add/mul/sub/div/
// relu/identity/cmpi/reshape/transpose/matmul/conv/softmax/sigmoid/tanh/
// maxpool/avgpool/batchnorm/concat/reduce_sum/reduce_max/exp）
// → 全部 lower 成 memref + scf.for + linalg.generic。
// 后续接真实 NPU 后端（昇腾/寒武纪/算能等）时，再把 scf.for/linalg 替换成
// 算子库调用指令流。当前 "最小后端" 语义：先把 tensor op 拆掉，
// 让 host 侧能看到裸 memref 循环便于 profile / debug / 后端接管。
// 外部 runtime 符号声明：NPU 存储层次 / DMA 原语的 HAL 落地
static func::FuncOp getOrCreateHalDecl(PatternRewriter &rewriter, Location loc,
                                       ModuleOp module, llvm::StringRef sym,
                                       FunctionType fnTy) {
  if (auto existing = module.lookupSymbol<func::FuncOp>(sym)) {
    if (existing.getFunctionType() != fnTy) return nullptr;
    return existing;
  }
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  auto fn = rewriter.create<func::FuncOp>(loc, sym, fnTy);
  fn.setPrivate();
  return fn;
}

// device_alloc → memref.alloc（静态 shape；动态 shape 留给 runtime 路径）
struct DeviceAllocToMemRefAlloc : OpRewritePattern<DeviceAllocOp> {
  using OpRewritePattern<DeviceAllocOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(DeviceAllocOp op,
                                PatternRewriter &rw) const override {
    auto ty = dyn_cast<MemRefType>(op.getBuffer().getType());
    if (!ty || !ty.hasStaticShape()) return failure();
    rw.replaceOpWithNewOp<memref::AllocOp>(op, ty);
    return success();
  }
};

// device_copy → memref.copy（同步行为）
struct DeviceCopyToMemRefCopy : OpRewritePattern<DeviceCopyOp> {
  using OpRewritePattern<DeviceCopyOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(DeviceCopyOp op,
                                PatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<memref::CopyOp>(op, op.getSrc(), op.getDst());
    return success();
  }
};

// device_wait → 删除（同步路径上无副作用）
struct DeviceWaitErase : OpRewritePattern<DeviceWaitOp> {
  using OpRewritePattern<DeviceWaitOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(DeviceWaitOp op,
                                PatternRewriter &rw) const override {
    rw.eraseOp(op);
    return success();
  }
};

// npu_dma_copy → func.call @mydialect.hal.dma_copy(src, dst) -> i64
struct NpuDmaCopyToCall : OpRewritePattern<NpuDmaCopyOp> {
  using OpRewritePattern<NpuDmaCopyOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(NpuDmaCopyOp op,
                                PatternRewriter &rw) const override {
    auto module = op->getParentOfType<ModuleOp>();
    if (!module) return failure();
    auto fnTy = FunctionType::get(op.getContext(),
                                  {op.getSrc().getType(), op.getDst().getType()},
                                  {rw.getI64Type()});
    auto fn = getOrCreateHalDecl(rw, op.getLoc(), module,
                                 "mydialect.hal.dma_copy", fnTy);
    if (!fn) return op.emitError("mismatched declaration of "
                                 "mydialect.hal.dma_copy");
    auto call = func::CallOp::create(rw, op.getLoc(), fn,
                                     ValueRange{op.getSrc(), op.getDst()});
    rw.replaceOp(op, call->getResult(0));
    return success();
  }
};

// npu_dma_wait → func.call @mydialect.hal.dma_wait(token)
struct NpuDmaWaitToCall : OpRewritePattern<NpuDmaWaitOp> {
  using OpRewritePattern<NpuDmaWaitOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(NpuDmaWaitOp op,
                                PatternRewriter &rw) const override {
    auto module = op->getParentOfType<ModuleOp>();
    if (!module) return failure();
    auto fnTy = FunctionType::get(op.getContext(), {rw.getI64Type()}, {});
    auto fn = getOrCreateHalDecl(rw, op.getLoc(), module,
                                 "mydialect.hal.dma_wait", fnTy);
    if (!fn) return op.emitError("mismatched declaration of "
                                 "mydialect.hal.dma_wait");
    func::CallOp::create(rw, op.getLoc(), fn, ValueRange{op.getToken()});
    rw.eraseOp(op);
    return success();
  }
};

// npu_dma_barrier → func.call @mydialect.hal.dma_barrier()
struct NpuDmaBarrierToCall : OpRewritePattern<NpuDmaBarrierOp> {
  using OpRewritePattern<NpuDmaBarrierOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(NpuDmaBarrierOp op,
                                PatternRewriter &rw) const override {
    auto module = op->getParentOfType<ModuleOp>();
    if (!module) return failure();
    auto fnTy = FunctionType::get(op.getContext(), {}, {});
    auto fn = getOrCreateHalDecl(rw, op.getLoc(), module,
                                 "mydialect.hal.dma_barrier", fnTy);
    if (!fn) return op.emitError("mismatched declaration of "
                                 "mydialect.hal.dma_barrier");
    func::CallOp::create(rw, op.getLoc(), fn, ValueRange{});
    rw.eraseOp(op);
    return success();
  }
};

static void npuLowerDevice(DeviceExecOp dev) {
  MLIRContext *ctx = dev.getContext();
  // TypeConverter：MyTensorType → memref；其他类型 identity（同 MyDialectTypeConverter）
  mlir::TypeConverter converter;
  // LIFO：identity 先注册（兜底），具体规则后注册（先尝试）
  converter.addConversion([](mlir::Type ty) { return ty; });
  converter.addConversion([](mydialect::MyTensorType tensorTy) -> mlir::Type {
    mlir::ArrayAttr shapeAttr = tensorTy.getShape();
    mlir::Type elemTy = tensorTy.getElementType();
    mlir::SmallVector<int64_t, 4> dims;
    for (mlir::Attribute a : shapeAttr.getAsRange<mlir::IntegerAttr>())
      dims.push_back(cast<mlir::IntegerAttr>(a).getInt());
    return mlir::MemRefType::get(dims, elemTy);
  });
  // materialization：未被直接匹配的 cast 用 unrealized_conversion_cast 占位
  converter.addSourceMaterialization(
      [](mlir::OpBuilder &builder, mlir::Type resultType,
         mlir::ValueRange inputs, mlir::Location loc) -> mlir::Value {
        if (inputs.size() != 1) return nullptr;
        return builder.create<mlir::UnrealizedConversionCastOp>(
            loc, resultType, inputs[0]).getResult(0);
      });
  converter.addTargetMaterialization(
      [](mlir::OpBuilder &builder, mlir::Type resultType,
         mlir::ValueRange inputs, mlir::Location loc) -> mlir::Value {
        if (inputs.size() != 1) return nullptr;
        return builder.create<mlir::UnrealizedConversionCastOp>(
            loc, resultType, inputs[0]).getResult(0);
      });

  RewritePatternSet patterns(ctx);
  populateMyDialectToLowerPatterns(patterns, converter);

  ConversionTarget target(*ctx);
  target.addLegalDialect<func::FuncDialect, arith::ArithDialect,
                         scf::SCFDialect, memref::MemRefDialect,
                         math::MathDialect, linalg::LinalgDialect>();
  target.addLegalOp<DeviceExecOp, DeviceYieldOp, DeviceAllocOp,
                    DeviceCopyOp, DeviceWaitOp, NpuDmaCopyOp,
                    NpuDmaWaitOp, NpuDmaBarrierOp>();
  // hw / loop / constant_tensor / fused_elementwise / print / tensor_to_scalar /
  // scalar_to_tensor / loop_yield 等 mydialect op 在后续 pass 处理
  target.addLegalDialect<MyDialect>();
  // tensor op 全部 illegal → 触发 populateMyDialectToLowerPatterns 的 lowering
  target.addIllegalOp<AddTensorOp, MulTensorOp, SubTensorOp, DivTensorOp,
                      ReluTensorOp, IdentityTensorOp, CmpITensorOp,
                      ReshapeTensorOp, TransposeTensorOp, MatMulTensorOp,
                      Conv2dTensorOp, SoftmaxTensorOp, SigmoidTensorOp,
                      TanhTensorOp, MaxPool2dTensorOp, AvgPool2dTensorOp,
                      BatchNormTensorOp, ConcatTensorOp, ReduceSumTensorOp,
                      ReduceMaxTensorOp, ExpTensorOp, ConstantTensorOp>();
  // 不把 UnrealizedConversionCastOp 标成 illegal：tensor↔memref 的桥接
  // op（tensor_to_scalar/scalar_to_tensor）由后续 pass 处理，这里产生的
  // materialization cast 需保留；npu 流水线会多次调用本 pass，若标 illegal
  // 第二次调用将无法合法化这些遗留 cast。

  (void)applyPartialConversion(dev.getOperation(), target, std::move(patterns));

  // 存储层次 / DMA 原语落地：device_alloc→memref.alloc、device_copy→memref.copy、
  // npu_dma_* → HAL extern call。
  // DeviceExecOp 不是 IsolatedFromAbove，不能对 region 直接跑 greedy，改为对
  // 匹配到的 op 列表应用（driver 不需要 isolation）。
  SmallVector<Operation *, 16> halOps;
  dev->walk([&](Operation *op) {
    if (isa<DeviceAllocOp, DeviceCopyOp, DeviceWaitOp, NpuDmaCopyOp,
            NpuDmaWaitOp, NpuDmaBarrierOp>(op))
      halOps.push_back(op);
  });
  RewritePatternSet halPatterns(ctx);
  halPatterns.add<DeviceAllocToMemRefAlloc, DeviceCopyToMemRefCopy,
                  DeviceWaitErase, NpuDmaCopyToCall, NpuDmaWaitToCall,
                  NpuDmaBarrierToCall>(ctx);
  (void)applyOpPatternsGreedily(halOps, std::move(halPatterns));
}

static void lowerRegion(Region &region, bool inlineAll, bool gpuTarget,
                        bool npuTarget, unsigned &count) {
  for (Block &block : region) {
    for (Operation &op : llvm::make_early_inc_range(block)) {
      if (auto dev = dyn_cast<DeviceExecOp>(&op)) {
        if (inlineAll) { inlineDevice(dev); ++count; }
        else if (gpuTarget) { gpuLowerDevice(dev->getRegion(0)); ++count; }
        else if (npuTarget) { npuLowerDevice(dev); ++count; }
        continue;
      }
      for (Region &nested : op.getRegions())
        lowerRegion(nested, inlineAll, gpuTarget, npuTarget, count);
    }
  }
}

struct LowerDevicePass
    : public PassWrapper<LowerDevicePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerDevicePass)
  LowerDevicePass() = default;
  LowerDevicePass(const LowerDevicePass &other) : PassWrapper(other) {}

  Option<std::string> target{
      *this, "target",
      llvm::cl::desc("Deployment target: cpu=inline, gpu=generate gpu.launch "
                     "kernels, otherwise keep the host/device boundary"),
      llvm::cl::init("cpu")};
  Option<bool> verbose{*this, "verbose",
                       llvm::cl::desc("Print lowering statistics"),
                       llvm::cl::init(false)};

  StringRef getArgument() const final { return "mydialect-lower-device"; }
  StringRef getDescription() const final {
    return "Lower mydialect.device_exec boundaries according to the "
           "deployment target";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect,
                    scf::SCFDialect, gpu::GPUDialect,
                    math::MathDialect, linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool inlineAll = target == "cpu";
    bool gpuTarget = target == "gpu";
    bool npuTarget = target == "npu";
    unsigned count = 0;
    for (Region &r : module->getRegions())
      lowerRegion(r, inlineAll, gpuTarget, npuTarget, count);
    if (verbose)
      llvm::errs() << "[mydialect-lower-device] target=" << target
                   << ", processed " << count << " device_exec ops\n";
  }
};

static PassRegistration<LowerDevicePass> regLowerDevice;

// ============ NPU 存储层次 / 异步 DMA 规划 ============
// 在 tensor op 已 lower 成 memref 之后运行，做三件事：
//   1) 给 region 内 device_alloc 标注 memory_space：被 device_yield 返回的
//      缓冲 → off-chip（ddr），其余 → on-chip（ub）；
//   2) 把 region 内引用、但定义在 region 外的 memref 输入经 on-chip buffer
//      + 异步 DMA 引入（boundary-dma）；
//   3) 把同步 device_copy 改写为 npu_dma_copy（返回 token），在 dst 首次
//      使用前插入 npu_dma_wait；若无明确使用者则在 region 末尾插 barrier。
// 该 pass 产出的 device_alloc / npu_dma_* 由紧随其后的 lower-device(npu)
// 统一落到 HAL extern call。
struct NpuMemoryPlanPass
    : public PassWrapper<NpuMemoryPlanPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NpuMemoryPlanPass)
  NpuMemoryPlanPass() = default;
  NpuMemoryPlanPass(const NpuMemoryPlanPass &other) : PassWrapper(other) {}

  Option<std::string> onChipSpace{
      *this, "on-chip-space", llvm::cl::desc("On-chip memory space name"),
      llvm::cl::init("ub")};
  Option<std::string> offChipSpace{
      *this, "off-chip-space", llvm::cl::desc("Off-chip memory space name"),
      llvm::cl::init("ddr")};
  Option<bool> asyncDma{*this, "async-dma",
                        llvm::cl::desc("Rewrite device_copy to async DMA"),
                        llvm::cl::init(true)};
  Option<bool> boundaryDma{
      *this, "boundary-dma",
      llvm::cl::desc("Stage external memrefs through on-chip DMA"),
      llvm::cl::init(true)};

  StringRef getArgument() const final { return "mydialect-npu-memory-plan"; }
  StringRef getDescription() const final {
    return "Plan NPU storage hierarchy and asynchronous DMA transfers";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    module.walk([&](DeviceExecOp dev) {
      if (!dev.getDevice().contains("npu"))
        return;
      planDevice(dev);
    });
  }

private:
  static bool isDevicePrimitive(Operation *op) {
    return isa<DeviceAllocOp, DeviceYieldOp, DeviceCopyOp, DeviceWaitOp,
               NpuDmaCopyOp, NpuDmaWaitOp, NpuDmaBarrierOp>(op);
  }

  // 1) memory_space 标注
  static void annotateMemorySpace(Block &body, StringAttr onChip,
                                  StringAttr offChip) {
    llvm::DenseSet<Value> yielded;
    if (auto yield = dyn_cast<DeviceYieldOp>(body.getTerminator()))
      for (Value v : yield.getValues())
        yielded.insert(v);
    body.walk([&](DeviceAllocOp alloc) {
      alloc->setAttr("memory_space",
                     yielded.contains(alloc.getBuffer()) ? offChip : onChip);
    });
  }

  // 2) 边界 DMA：region 外定义的 memref 输入经 on-chip buffer + 异步 DMA 引入
  static void insertBoundaryDma(DeviceExecOp dev, Block &body,
                                StringAttr onChip) {
    Location loc = dev.getLoc();
    llvm::DenseSet<Value> seen;
    llvm::SmallVector<Value, 8> externVals;
    dev->walk([&](Operation *op) {
      if (isDevicePrimitive(op))
        return;
      for (Value v : op->getOperands()) {
        if (!isa<MemRefType>(v.getType()))
          continue;
        Operation *def = v.getDefiningOp();
        if (def && dev->isAncestor(def))
          continue;
        if (seen.insert(v).second)
          externVals.push_back(v);
      }
    });

    OpBuilder b(&body, body.begin());
    for (Value v : externVals) {
      // on-chip 临时 buffer（与输入同 type）
      OperationState allocState(loc, DeviceAllocOp::getOperationName());
      allocState.addTypes(v.getType());
      allocState.addAttribute("device", dev.getDeviceAttr());
      allocState.addAttribute("memory_space", onChip);
      allocState.addOperands(ValueRange{});
      Value buf = b.create(allocState)->getResult(0);

      // 先把 region 内对原值的引用换成本地 buffer，再用原值建 DMA（src）
      v.replaceUsesWithIf(buf, [&](OpOperand &use) {
        return dev->isAncestor(use.getOwner());
      });

      OperationState dmaState(loc, NpuDmaCopyOp::getOperationName());
      dmaState.addOperands(ValueRange{v, buf});
      dmaState.addTypes(b.getI64Type());
      Operation *dma = b.create(dmaState);

      OperationState waitState(loc, NpuDmaWaitOp::getOperationName());
      waitState.addOperands(ValueRange{dma->getResult(0)});
      b.create(waitState);
    }
  }

  // 3) 同步 copy → 异步 DMA + wait/barrier
  static void lowerCopies(DeviceExecOp dev, Block &body) {
    MLIRContext *ctx = dev.getContext();
    llvm::SmallVector<DeviceCopyOp, 8> copies;
    for (Operation &op : body)
      if (auto c = dyn_cast<DeviceCopyOp>(&op))
        copies.push_back(c);

    bool needBarrier = false;
    OpBuilder b(ctx);
    for (DeviceCopyOp copy : copies) {
      Location loc = copy.getLoc();
      b.setInsertionPoint(copy);
      OperationState dmaState(loc, NpuDmaCopyOp::getOperationName());
      dmaState.addOperands(ValueRange{copy.getSrc(), copy.getDst()});
      dmaState.addTypes(b.getI64Type());
      Value token = b.create(dmaState)->getResult(0);

      // 找到 dst 在 copy 之后最早的一层使用者（提升到 body 的直接子 op）
      Operation *firstUse = nullptr;
      for (Operation *user : copy.getDst().getUsers()) {
        if (!dev->isAncestor(user))
          continue;
        Operation *top = user;
        while (top->getBlock() != &body)
          top = top->getParentOp();
        if (top == copy || isa<NpuDmaCopyOp, NpuDmaWaitOp, NpuDmaBarrierOp,
                                   DeviceCopyOp, DeviceWaitOp>(top))
          continue;
        if (!copy->isBeforeInBlock(top))
          continue;
        if (!firstUse || top->isBeforeInBlock(firstUse))
          firstUse = top;
      }

      if (firstUse) {
        b.setInsertionPoint(firstUse);
        OperationState waitState(loc, NpuDmaWaitOp::getOperationName());
        waitState.addOperands(ValueRange{token});
        b.create(waitState);
      } else {
        needBarrier = true;
      }
      copy.erase();
    }

    if (needBarrier) {
      b.setInsertionPoint(body.getTerminator());
      OperationState barState(dev.getLoc(),
                              NpuDmaBarrierOp::getOperationName());
      barState.addAttribute("scope", StringAttr::get(ctx, "npu"));
      b.create(barState);
    }
  }

  void planDevice(DeviceExecOp dev) {
    MLIRContext *ctx = dev.getContext();
    Block &body = dev.getBody().front();
    StringAttr onChip = StringAttr::get(ctx, onChipSpace);
    StringAttr offChip = StringAttr::get(ctx, offChipSpace);
    annotateMemorySpace(body, onChip, offChip);
    if (boundaryDma)
      insertBoundaryDma(dev, body, onChip);
    if (asyncDma)
      lowerCopies(dev, body);
  }
};

static PassRegistration<NpuMemoryPlanPass> regNpuMemoryPlan;

// ============ EmitC 前置整理 ============
// npu 走 EmitC 时的标准 pass 序列：
//   scf→emitc, arith→emitc, memref→emitc, [本 pass], func→emitc
// 本 pass 补齐标准 pass 覆盖不到的两处：
//   1) HAL extern call（func.call @mydialect.hal.*，带 memref 操作数）：
//      emitc.call 不接受 memref，改写为 emitc.call_opaque；memref 操作数
//      取首元素指针（subscript + address_of），符号点号改下划线；
//   2) 清理 dialect conversion 遗留的 unrealized_conversion_cast：
//      ptr→array（alloc 结果）、size_t↔index、以及死 cast。
struct NpuEmitCPrepPass
    : public PassWrapper<NpuEmitCPrepPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NpuEmitCPrepPass)
  NpuEmitCPrepPass() = default;
  NpuEmitCPrepPass(const NpuEmitCPrepPass &other) : PassWrapper(other) {}

  StringRef getArgument() const final { return "mydialect-npu-emitc-prep"; }
  StringRef getDescription() const final {
    return "Prepare NPU IR for EmitC: lower HAL calls and clean cast ops";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<emitc::EmitCDialect, func::FuncDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // EmitC/C++ 无法表达 memref 函数签名（C 侧需要指针 ABI），提前给出明确诊断
    if (hasMemRefFuncArgs(module)) {
      module.emitError("--emit-c: memref function arguments are not supported "
                       "yet (pointer ABI conversion not implemented)");
      signalPassFailure();
      return;
    }
    if (!lowerHalCalls(module) || !lowerLLVMCalls(module)) {
      signalPassFailure();
      return;
    }
    eraseHalDecls(module);
    cleanupCasts(module);
  }

private:
  static bool hasMemRefFuncArgs(ModuleOp module) {
    bool found = false;
    module.walk([&](func::FuncOp fn) {
      if (found)
        return;
      for (BlockArgument arg : fn.getArguments()) {
        if (isa<MemRefType>(arg.getType())) {
          found = true;
          return;
        }
      }
    });
    return found;
  }

  // emitc.array → 首元素指针（ptr<element>）
  static Value arrayToPtr(OpBuilder &b, Location loc, Value arrayVal) {
    auto arrTy = dyn_cast<emitc::ArrayType>(arrayVal.getType());
    if (!arrTy || arrTy.getRank() == 0)
      return Value();
    Value zero = emitc::ConstantOp::create(b, loc, b.getIndexType(),
                                           b.getIndexAttr(0));
    SmallVector<Value> zeros(arrTy.getRank(), zero);
    auto sub = emitc::SubscriptOp::create(
        b, loc, cast<TypedValue<emitc::ArrayType>>(arrayVal), ValueRange(zeros));
    return emitc::AddressOfOp::create(
        b, loc, emitc::PointerType::get(arrTy.getElementType()), sub);
  }

  static bool lowerHalCalls(ModuleOp module) {
    SmallVector<func::CallOp> calls;
    module.walk([&](func::CallOp c) {
      if (c.getCallee().starts_with("mydialect.hal."))
        calls.push_back(c);
    });
    for (func::CallOp call : calls) {
      OpBuilder b(call);
      SmallVector<Value> args;
      bool ok = true;
      for (Value operand : call.getOperands()) {
        Value v = operand;
        if (isa<MemRefType>(v.getType())) {
          auto cast = v.getDefiningOp<UnrealizedConversionCastOp>();
          if (!cast || cast.getInputs().size() != 1) {
            ok = false;
            break;
          }
          v = arrayToPtr(b, call.getLoc(), cast.getInputs()[0]);
          if (!v) {
            ok = false;
            break;
          }
        }
        args.push_back(v);
      }
      if (!ok) {
        call.emitError("cannot lower HAL call to EmitC (unsupported memref)");
        return false;
      }
      std::string name = call.getCallee().str();
      std::replace(name.begin(), name.end(), '.', '_');
      auto opaque = emitc::CallOpaqueOp::create(
          b, call.getLoc(), call->getResultTypes(), b.getStringAttr(name), args);
      call.replaceAllUsesWith(opaque.getResults());
      call.erase();
    }
    return true;
  }

  static bool lowerLLVMCalls(ModuleOp module) {
    // print 等 runtime 调用由 LowerMyDialectPrint 发成 llvm.call；EmitC 无法
    // 翻译 LLVM 方言，这里把它们改写为 emitc.call_opaque 并删除 llvm.func 声明。
    SmallVector<LLVM::CallOp, 8> calls;
    module.walk([&](LLVM::CallOp c) { calls.push_back(c); });
    for (LLVM::CallOp call : calls) {
      auto callee = call.getCallee();
      if (!callee || !call->getResultTypes().empty())
        return false;
      for (Value v : call.getOperands()) {
        Type ty = v.getType();
        if (!isa<IntegerType, FloatType, IndexType>(ty) &&
            ty.getDialect().getNamespace() != "emitc")
          return false;
      }
      OpBuilder b(call);
      emitc::CallOpaqueOp::create(b, call.getLoc(), TypeRange{},
                                  b.getStringAttr(callee->str()),
                                  ValueRange(call.getOperands()));
      call.erase();
    }
    SmallVector<LLVM::LLVMFuncOp, 8> fns;
    module.walk([&](LLVM::LLVMFuncOp fn) {
      if (fn.getName().starts_with("my_runtime_"))
        fns.push_back(fn);
    });
    for (LLVM::LLVMFuncOp fn : fns)
      fn.erase();
    return true;
  }

  static void eraseHalDecls(ModuleOp module) {
    SmallVector<func::FuncOp> decls;
    module.walk([&](func::FuncOp fn) {
      if (fn.getName().starts_with("mydialect.hal."))
        decls.push_back(fn);
    });
    for (func::FuncOp fn : decls)
      fn.erase();
  }

  // 消解 unrealized_conversion_cast：仅在所有使用者都是 emitc.subscript
  // （容器或下标操作数）时可安全替换；否则保留交给翻译阶段报错。
  static void cleanupCasts(ModuleOp module) {
    SmallVector<UnrealizedConversionCastOp> casts;
    module.walk([&](UnrealizedConversionCastOp c) { casts.push_back(c); });
    for (UnrealizedConversionCastOp c : casts) {
      if (c->use_empty()) {
        c.erase();
        continue;
      }
      if (c.getInputs()[0].getType() == c.getOutputs()[0].getType()) {
        c.getOutputs()[0].replaceAllUsesWith(c.getInputs()[0]);
        c.erase();
        continue;
      }
      bool allOk = true;
      for (OpOperand &use :
           llvm::make_early_inc_range(c.getOutputs()[0].getUses())) {
        auto sub = dyn_cast<emitc::SubscriptOp>(use.getOwner());
        if (!sub) {
          allOk = false;
          break;
        }
        sub->setOperand(use.getOperandNumber(), c.getInputs()[0]);
      }
      if (allOk)
        c.erase();
    }
  }
};

static PassRegistration<NpuEmitCPrepPass> regNpuEmitCPrep;

} // anonymous namespace

std::unique_ptr<mlir::Pass> createLowerDevicePass(std::string target,
                                                  bool verbose) {
  auto pass = std::make_unique<LowerDevicePass>();
  pass->target = std::move(target);
  pass->verbose = verbose;
  return pass;
}

std::unique_ptr<mlir::Pass> createNpuMemoryPlanPass() {
  return std::make_unique<NpuMemoryPlanPass>();
}

std::unique_ptr<mlir::Pass> createNpuEmitCPrepPass() {
  return std::make_unique<NpuEmitCPrepPass>();
}
} // namespace mydialect
