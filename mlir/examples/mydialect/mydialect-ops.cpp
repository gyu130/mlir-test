#include "MyDialectOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Types.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define GET_OP_CLASSES
#include "mydialect-opdefs.cpp.inc"   // 引入完整类定义

using namespace mlir;
namespace mydialect {

// AddTensorOp/MulTensorOp/IdentityTensorOp 的 inferReturnTypes 由
// SameOperandsAndResultType trait 自动生成，无需手写。
// 此处仅保留 verify() 与其他需手写 inferReturnTypes 的 op。

// ---------------- AddTensorOp ----------------
LogicalResult AddTensorOp::verify() {
  auto lhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getLhs().getType());
  auto rhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getRhs().getType());
  if (!lhsTy) return emitOpError("lhs is not mydialect tensor type");
  if (!rhsTy) return emitOpError("rhs is not mydialect tensor type");

  if(lhsTy.getShape() != rhsTy.getShape())
    return emitOpError("lhs/rhs shape mismatch");
  if(lhsTy.getElementType() != rhsTy.getElementType())
    return emitOpError("lhs/rhs element type mismatch");
  return success();
}

// ---------------- MulTensorOp ----------------
LogicalResult MulTensorOp::verify() {
  auto lhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getLhs().getType());
  auto rhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getRhs().getType());
  if (!lhsTy) return emitOpError("lhs is not mydialect tensor type");
  if (!rhsTy) return emitOpError("rhs is not mydialect tensor type");

  if(lhsTy.getShape() != rhsTy.getShape())
    return emitOpError("lhs/rhs shape mismatch");
  if(lhsTy.getElementType() != rhsTy.getElementType())
    return emitOpError("lhs/rhs element type mismatch");
  return success();
}

// ---------------- FusedElementwiseOp ----------------
LogicalResult FusedElementwiseOp::verify() {
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!resTy) return emitOpError("result is not mydialect tensor type");
  if (getInputs().empty())
    return emitOpError("expected at least one input tensor");

  // 所有输入张量与结果同 shape、同元素类型
  for (mlir::Value in : getInputs()) {
    auto inTy = llvm::dyn_cast<mydialect::MyTensorType>(in.getType());
    if (!inTy) return emitOpError("input is not mydialect tensor type");
    if (inTy.getShape() != resTy.getShape())
      return emitOpError("input/result shape mismatch");
    if (inTy.getElementType() != resTy.getElementType())
      return emitOpError("input/result element type mismatch");
  }

  // body：单块；块参数个数 == 输入个数，且类型 == 元素类型
  mlir::Block &blk = getBody().front();
  if (blk.getNumArguments() != getInputs().size())
    return emitOpError("body block argument count must equal input count");
  for (mlir::Value arg : blk.getArguments()) {
    if (arg.getType() != resTy.getElementType())
      return emitOpError("body block argument type must match element type");
  }

  // 终止符必须是 fused_yield，且产出值类型 == 元素类型
  auto yieldOp = llvm::dyn_cast<FusedYieldOp>(blk.getTerminator());
  if (!yieldOp)
    return emitOpError("body must be terminated by mydialect.fused_yield");
  if (yieldOp.getValue().getType() != resTy.getElementType())
    return emitOpError("fused_yield value type must match element type");
  return success();
}

// ---------------- DeviceExecOp ----------------
// region 终止符必须是 device_yield，且产出值个数/类型与 op 结果一致
LogicalResult DeviceExecOp::verify() {
  mlir::Block &blk = getBody().front();
  auto yieldOp = llvm::dyn_cast<DeviceYieldOp>(blk.getTerminator());
  if (!yieldOp)
    return emitOpError("body must be terminated by mydialect.device_yield");
  if (yieldOp.getNumOperands() != getNumResults())
    return emitOpError("device_yield operand count must equal result count");
  for (size_t i = 0; i < getNumResults(); ++i) {
    if (yieldOp.getOperand(i).getType() != getResult(i).getType())
      return emitOpError("device_yield operand type must match result type");
  }
  return success();
}

// ---------------- DeviceExecOp: RegionBranchOpInterface ----------------
// device_exec 总是进入 body（body 无块参数，直接使用外层 SSA 值），
// device_yield 退出到 op 结果。
void DeviceExecOp::getSuccessorRegions(RegionBranchPoint point,
                                       SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent()) {
    regions.push_back(
        RegionSuccessor(&getBody(), getBody().front().getArguments()));
    return;
  }
  regions.push_back(RegionSuccessor(getOperation(), getResults()));
}

OperandRange DeviceExecOp::getEntrySuccessorOperands(RegionSuccessor) {
  // device_exec 没有转发进 region 的操作数
  auto end = getOperation()->operand_end();
  return OperandRange(end, end);
}

// device_yield 的操作数即 device_exec 的结果
MutableOperandRange DeviceYieldOp::getMutableSuccessorOperands(RegionSuccessor) {
  return MutableOperandRange(*this);
}

// ---------------- DeviceCopyOp ----------------
LogicalResult DeviceCopyOp::verify() {
  auto srcTy = dyn_cast<mlir::MemRefType>(getSrc().getType());
  auto dstTy = dyn_cast<mlir::MemRefType>(getDst().getType());
  if (!srcTy) return emitOpError("src must be memref");
  if (!dstTy) return emitOpError("dst must be memref");
  if (srcTy.getShape() != dstTy.getShape())
    return emitOpError("src/dst shape mismatch");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError("src/dst element type mismatch");
  return success();
}

// ---------------- DeviceAllocOp ----------------
LogicalResult DeviceAllocOp::verify() {
  auto bufTy = dyn_cast<mlir::MemRefType>(getBuffer().getType());
  if (!bufTy) return emitOpError("result must be memref");
  // memory_space 可选；设置时必须是已知存储层次
  if (auto ms = getMemorySpaceAttr()) {
    llvm::StringRef s = ms.getValue();
    if (s != "ddr" && s != "l2" && s != "l1" && s != "ub" && s != "sram")
      return emitOpError("invalid memory_space '")
             << s << "' (expected one of ddr/l2/l1/ub/sram)";
  }
  return success();
}

// ---------------- NpuDmaCopyOp ----------------
LogicalResult NpuDmaCopyOp::verify() {
  auto srcTy = dyn_cast<mlir::MemRefType>(getSrc().getType());
  auto dstTy = dyn_cast<mlir::MemRefType>(getDst().getType());
  if (!srcTy) return emitOpError("src must be memref");
  if (!dstTy) return emitOpError("dst must be memref");
  if (srcTy.getShape() != dstTy.getShape())
    return emitOpError("src/dst shape mismatch");
  if (srcTy.getElementType() != dstTy.getElementType())
    return emitOpError("src/dst element type mismatch");
  return success();
}

// ---------------- CmpITensorOp ----------------
// 结果类型：与输入同 shape，但元素类型为 i1
LogicalResult CmpITensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  auto lhsTy = mlir::cast<mydialect::MyTensorType>(operands[0].getType());
  auto shapeAttr = lhsTy.getShape();
  auto i1Ty = IntegerType::get(ctx, 1);
  auto outTy = MyTensorType::get(ctx, shapeAttr, i1Ty);
  inferredReturnTypes.push_back(outTy);
  return success();
}

LogicalResult CmpITensorOp::verify() {
  auto lhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getLhs().getType());
  auto rhsTy = llvm::dyn_cast<mydialect::MyTensorType>(getRhs().getType());
  if (!lhsTy) return emitOpError("lhs is not mydialect tensor type");
  if (!rhsTy) return emitOpError("rhs is not mydialect tensor type");

  if(lhsTy.getShape() != rhsTy.getShape())
    return emitOpError("lhs/rhs shape mismatch");
  if(lhsTy.getElementType() != rhsTy.getElementType())
    return emitOpError("lhs/rhs element type mismatch");

  int64_t pred = static_cast<int64_t>(getPredicate());
  // predicate 采用 arith::CmpIPredicate 枚举值 eq=0..uge=9
  if (pred < 0 || pred > 9)
    return emitOpError("invalid comparison predicate value (range 0..9)");
  return success();
}

// ---------------- ConstantTensorOp ----------------
LogicalResult ConstantTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  // value 属性存储在 Properties 中（inherent attr），不在 attrs DictionaryAttr
  auto &props = *properties.as<const Properties *>();
  auto valueAttr = props.value;
  auto st = valueAttr.getShapedType();
  SmallVector<Attribute> shapeAttrVec;
  for(int64_t d : st.getShape()) {
    shapeAttrVec.push_back(IntegerAttr::get(IndexType::get(ctx), d));
  }
  auto shapeAttr = ArrayAttr::get(ctx, shapeAttrVec);
  auto outTy = MyTensorType::get(ctx, shapeAttr, st.getElementType());
  inferredReturnTypes.push_back(outTy);
  return success();
}

LogicalResult ConstantTensorOp::getConstantValue(Attribute &value) {
  auto props = getProperties();
  value = props.value;
  return success();
}

LogicalResult ConstantTensorOp::verify() {
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  auto elemAttr = getValue();
  if (!resTy) return emitOpError("result type is not mydialect tensor");

  if (resTy.getElementType() != elemAttr.getElementType())
    return emitOpError("element type mismatch between tensor type and constant attr");
  return success();
}

// ---------------- IdentityTensorOp ----------------
LogicalResult IdentityTensorOp::verify() {
  auto inTy = llvm::dyn_cast<mydialect::MyTensorType>(getIn().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!inTy) return emitOpError("input is not mydialect tensor type");
  if (!resTy) return emitOpError("result is not mydialect tensor type");

  if(inTy != resTy)
    return emitOpError("input and result tensor type must be identical");
  return success();
}

// ---------------- ReshapeTensorOp ----------------
// 不实现 inferReturnTypes：结果类型由 IR 显式指定，pattern 转换时显式构建。
LogicalResult ReshapeTensorOp::verify() {
  auto dataTy = llvm::dyn_cast<mydialect::MyTensorType>(getData().getType());
  auto shapeTy = llvm::dyn_cast<mydialect::MyTensorType>(getShape().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!dataTy) return emitOpError("data operand is not mydialect tensor");
  if (!shapeTy) return emitOpError("shape operand is not mydialect tensor");
  if (!resTy) return emitOpError("result is not mydialect tensor");

  if (shapeTy.getShape().size() != 1)
    return emitOpError("shape tensor must be rank-1");

  // 元素总数守恒：data 和 res 必须表示相同数量的元素。
  // 静态 shape 时在此处校验；动态 shape 交由运行时。
  auto prod = [](auto shape) -> std::optional<int64_t> {
    int64_t n = 1;
    for (auto a : shape) {
      int64_t d = llvm::cast<mlir::IntegerAttr>(a).getInt();
      if (d < 0) return std::nullopt;
      n *= d;
    }
    return n;
  };
  auto nd = prod(dataTy.getShape());
  auto nr = prod(resTy.getShape());
  if (nd && nr && *nd != *nr)
    return emitOpError("data element count must equal result element count "
                       "(reshape must preserve total elements)");
  return success();
}

// ---------------- TransposeTensorOp ----------------
LogicalResult TransposeTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  auto dataTy = llvm::cast<mydialect::MyTensorType>(operands[0].getType());
  // perm 属性存储在 Properties 中（inherent attr），不在 attrs DictionaryAttr
  auto &props = *properties.as<const Properties *>();
  auto permAttr = props.perm;
  SmallVector<Attribute> newShape;
  auto oldShape = dataTy.getShape();
  for(auto permItem : permAttr) {
    int64_t idx = llvm::cast<mlir::IntegerAttr>(permItem).getInt();
    newShape.push_back(oldShape[idx]);
  }
  auto outTy = MyTensorType::get(ctx, ArrayAttr::get(ctx, newShape), dataTy.getElementType());
  inferredReturnTypes.push_back(outTy);
  return success();
}

LogicalResult TransposeTensorOp::verify() {
  auto dataTy = llvm::dyn_cast<mydialect::MyTensorType>(getData().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  auto permAttr = getPerm();
  if (!dataTy) return emitOpError("data operand is not mydialect tensor");
  if (!resTy) return emitOpError("result is not mydialect tensor");

  int64_t rank = dataTy.getShape().size();
  if (permAttr.size() != rank)
    return emitOpError("perm array length must equal tensor rank");

  // perm 必须是 0..rank-1 的一个排列（无重复、全覆盖）
  llvm::SmallDenseSet<int64_t, 8> seen;
  for (auto item : permAttr) {
    int64_t dimIdx = llvm::cast<mlir::IntegerAttr>(item).getInt();
    if (dimIdx < 0 || dimIdx >= rank)
      return emitOpError("transpose perm index out of range");
    if (!seen.insert(dimIdx).second)
      return emitOpError("transpose perm must be a permutation (no duplicates)");
  }

  // 结果 shape 必须等于 data 按 perm 重排后的 shape
  llvm::SmallVector<mlir::Attribute> newShapeAttrs;
  for (auto item : permAttr) {
    int64_t idx = llvm::cast<mlir::IntegerAttr>(item).getInt();
    newShapeAttrs.push_back(dataTy.getShape()[idx]);
  }
  auto expectedShapeArr = mlir::ArrayAttr::get(dataTy.getContext(), newShapeAttrs);
  if (resTy.getShape() != expectedShapeArr)
    return emitOpError("result tensor shape must be the permuted shape of data");
  return success();
}

// ---------------- ReduceSumTensorOp ----------------
LogicalResult ReduceSumTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  auto dataTy = llvm::cast<mydialect::MyTensorType>(operands[0].getType());
  // axes/keep_dims 属性存储在 Properties 中（inherent attr），不在 attrs DictionaryAttr
  auto &props = *properties.as<const Properties *>();
  auto axesAttr = props.axes;
  auto keepDimsAttr = props.keep_dims;
  bool keepDims = keepDimsAttr ? keepDimsAttr.getValue() : false;
  auto inShape = dataTy.getShape();
  SmallVector<Attribute> outShapeAttrs;
  for(auto idx : llvm::seq<int64_t>(0, inShape.size())) {
    bool isReduce = llvm::any_of(axesAttr, [&](Attribute a){
      return llvm::cast<mlir::IntegerAttr>(a).getInt() == idx;
    });
    if(!isReduce) {
      outShapeAttrs.push_back(inShape[idx]);
    } else if(keepDims) {
      outShapeAttrs.push_back(IntegerAttr::get(IndexType::get(ctx), 1));
    }
  }
  auto outTy = mydialect::MyTensorType::get(ctx, ArrayAttr::get(ctx, outShapeAttrs), dataTy.getElementType());
  inferredReturnTypes.push_back(outTy);
  return success();
}

LogicalResult ReduceSumTensorOp::verify() {
  auto dataTy = llvm::dyn_cast<mydialect::MyTensorType>(getData().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  auto axesAttr = getAxes();
  if (!dataTy) return emitOpError("data operand is not mydialect tensor");
  if (!resTy) return emitOpError("result is not mydialect tensor");

  int64_t rank = dataTy.getShape().size();

  // axes 必须在 rank 范围内且无重复
  llvm::SmallDenseSet<int64_t, 8> seen;
  for (auto item : axesAttr) {
    int64_t axis = llvm::cast<mlir::IntegerAttr>(item).getInt();
    if (axis < 0 || axis >= rank)
      return emitOpError("reduce axis out of tensor rank range");
    if (!seen.insert(axis).second)
      return emitOpError("reduce axes must not contain duplicates");
  }

  // 结果 shape 必须与 inferReturnTypes 推导出的一致
  llvm::SmallVector<mlir::Attribute> outShapeAttrs;
  bool keepDims = getKeepDims();
  auto inShape = dataTy.getShape();
  for (int64_t idx = 0; idx < rank; ++idx) {
    bool isReduce = seen.contains(idx);
    if (!isReduce) {
      outShapeAttrs.push_back(inShape[idx]);
    } else if (keepDims) {
      outShapeAttrs.push_back(mlir::IntegerAttr::get(
          mlir::IndexType::get(dataTy.getContext()), 1));
    }
  }
  auto expectedShapeArr = mlir::ArrayAttr::get(dataTy.getContext(), outShapeAttrs);
  if (resTy.getShape() != expectedShapeArr)
    return emitOpError("result tensor shape does not match reduce axes/keep_dims");
  return success();
}

// ---------------- ForOp ----------------
LogicalResult ForOp::verify() {
  // step≠0 静态校验：若 step 是 arith.ConstantOp，且值为 0，则拒绝。
  // step=0 时 scf.for 将永不推进，是 UB（运行时无界循环或除零语义）。
  // 动态 step（非常量）不做校验，由运行时/其他 pass 处理。
  if (auto constOp = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(
          getStep().getDefiningOp())) {
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(
            constOp.getValue())) {
      if (intAttr.getInt() == 0)
        return emitOpError("step must not be zero");
    }
  }
  return success();
}

// ---------------- ForOp: RegionBranchOpInterface ----------------
// 分支语义与 scf.for 一致：
//   - 入口（parent）可能进入 body，也可能零次迭代直接退出到结果；
//   - 回边（yield）可能继续到 body，也可能退出到结果。
// body 块参数为 (iv, iter_args...)，分支只转发 iter_args（iv 由循环自身生成），
// 因此 region successor 的 inputs 显式取 getRegionIterArgs()。
void ForOp::getSuccessorRegions(RegionBranchPoint point,
                                SmallVectorImpl<RegionSuccessor> &regions) {
  regions.push_back(
      RegionSuccessor(&getBody(), getBody().getArguments().drop_front()));
  regions.push_back(RegionSuccessor(getOperation(), getResults()));
}

OperandRange ForOp::getEntrySuccessorOperands(RegionSuccessor successor) {
  // 进入 body：初始值成为 iter_args 块参数；零次迭代退出：初始值即结果
  return getIterArgs();
}

// yield 的所有操作数同时回边给 iter_args 块参数并作为循环结果
MutableOperandRange YieldOp::getMutableSuccessorOperands(RegionSuccessor) {
  return MutableOperandRange(*this);
}

// ---------------- LoopOp ----------------
LogicalResult LoopOp::verify() {
  Region &bodyRegion = getBody();
  if (bodyRegion.empty())
    return emitOpError("loop body region must not be empty");
  Block &bodyBlock = bodyRegion.front();
  if (!bodyBlock.mightHaveTerminator())
    return emitOpError("loop body must have a terminator");
  auto yieldOp = llvm::dyn_cast<LoopYieldOp>(bodyBlock.getTerminator());
  if (!yieldOp)
    return emitOpError("loop body must end with mydialect.loop_yield");

  // 1. yield carryArgs 数量必须等于 initArgs 数量
  size_t carryNum = getInitArgs().size();
  if (yieldOp.getCarryArgs().size() != carryNum)
    return emitOpError("yield carry args count must match loop initArgs count");
  // 2. results 数量必须等于 initArgs 数量
  if (getResults().size() != carryNum)
    return emitOpError("loop results count must match initArgs count");

  // 3. 类型校验：yield carry 张量类型与 loop 结果类型一致
  //    接受 MyTensorType 或 RankedTensorType（ONNX 转换时 body 里的 carry 可能
  //    还是 builtin tensor，Phase 2 的 onnx.Add pattern 会转换它们）
  auto getShapeElem = [](mlir::Type ty) -> std::optional<std::pair<mlir::ArrayRef<int64_t>, mlir::Type>> {
    if (auto mtt = llvm::dyn_cast<mydialect::MyTensorType>(ty)) {
      SmallVector<int64_t> shape;
      for (auto a : mtt.getShape())
        shape.push_back(mlir::cast<mlir::IntegerAttr>(a).getInt());
      return std::make_pair(mlir::ArrayRef<int64_t>(shape), mtt.getElementType());
    }
    if (auto rtt = llvm::dyn_cast<mlir::RankedTensorType>(ty))
      return std::make_pair(rtt.getShape(), rtt.getElementType());
    return std::nullopt;
  };
  for (auto [yieldVal, resVal] :
       llvm::zip(yieldOp.getCarryArgs(), getResults())) {
    auto ys = getShapeElem(yieldVal.getType());
    auto rs = getShapeElem(resVal.getType());
    if (!ys || !rs)
      return emitOpError("carry/result must be tensor type");
    if (ys->first != rs->first || ys->second != rs->second)
      return emitOpError("yield carry tensor type mismatch with loop result type");
  }
  return success();
}

// ---------------- LoopOp: RegionBranchOpInterface ----------------
// body 块参数约定（ONNX Loop 形态）：(iter, cond, carries...)，
// 个数与 op 操作数 (maxTripCount, initCond, initArgs...) 相同。
//   - 入口：只把 initArgs 转发给 carries。initCond 是标量 i1 而 cond 块参数
//     通常是 0 维张量，类型不一致无法映射，保守跳过（cond 只由回边喂入）。
//   - 回边：loop_yield 的 (newCond, newCarries) 全部转发给 (cond, carries)。
// 块参数不是该形态时（如无块参数的手写循环）保守地不建模 body 边。
void LoopOp::getSuccessorRegions(RegionBranchPoint point,
                                 SmallVectorImpl<RegionSuccessor> &regions) {
  if (!getBody().empty()) {
    Block &entry = getBody().front();
    if (entry.getNumArguments() == getNumOperands()) {
      auto args = entry.getArguments();
      regions.push_back(RegionSuccessor(
          &getBody(), point.isParent() ? args.drop_front(2) : args.drop_front(1)));
    }
  }
  // 退出：loop_yield 的 carries 即 op 结果
  regions.push_back(RegionSuccessor(getOperation(), getResults()));
}

OperandRange LoopOp::getEntrySuccessorOperands(RegionSuccessor successor) {
  // 进入 body：初始 carry 成为 carries 块参数；零次迭代退出：初始 carry 即结果
  return getInitArgs();
}

MutableOperandRange
LoopYieldOp::getMutableSuccessorOperands(RegionSuccessor successor) {
  // 退出到结果只转发 carries；回边转发 (cond, carries)
  if (successor.isParent())
    return getCarryArgsMutable();
  return MutableOperandRange(*this);
}

// ---------------- MatMulTensorOp ----------------
// 文件级 shapeAt 供多个 op 共用
static int64_t shapeAt(mydialect::MyTensorType t, size_t i) {
  return mlir::cast<mlir::IntegerAttr>(t.getShape()[i]).getInt();
}

llvm::LogicalResult MatMulTensorOp::inferReturnTypes(
    mlir::MLIRContext *ctx, std::optional<mlir::Location> loc,
    mlir::ValueRange operands, mlir::DictionaryAttr attrs,
    mlir::OpaqueProperties properties, mlir::RegionRange regions,
    mlir::SmallVectorImpl<mlir::Type> &inferredReturnTypes) {
  if (operands.size() < 2) return mlir::failure();
  auto aTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  auto bTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[1].getType());
  if (!aTy || !bTy) return mlir::failure();
  if (aTy.getShape().size() != 2 || bTy.getShape().size() != 2)
    return mlir::failure();
  if (shapeAt(aTy, 1) != shapeAt(bTy, 0)) return mlir::failure();
  llvm::SmallVector<mlir::Attribute> outShape = {
    mlir::IntegerAttr::get(mlir::IndexType::get(ctx), shapeAt(aTy, 0)),
    mlir::IntegerAttr::get(mlir::IndexType::get(ctx), shapeAt(bTy, 1))};
  inferredReturnTypes.push_back(mydialect::MyTensorType::get(
      ctx, mlir::ArrayAttr::get(ctx, outShape), aTy.getElementType()));
  return mlir::success();
}

LogicalResult MatMulTensorOp::verify() {
  auto aTy = llvm::dyn_cast<mydialect::MyTensorType>(getA().getType());
  auto bTy = llvm::dyn_cast<mydialect::MyTensorType>(getB().getType());
  auto yTy = llvm::dyn_cast<mydialect::MyTensorType>(getY().getType());
  if (!aTy || !bTy || !yTy)
    return emitOpError("operands/result must be MyTensorType");
  if (aTy.getShape().size() != 2 || bTy.getShape().size() != 2)
    return emitOpError("matmul_tensor currently requires rank-2 inputs");
  if (shapeAt(aTy, 1) != shapeAt(bTy, 0))
    return emitOpError("inner dimension K mismatch for matmul");
  if (yTy.getShape().size() != 2)
    return emitOpError("matmul result must be rank-2");
  if (shapeAt(yTy, 0) != shapeAt(aTy, 0) || shapeAt(yTy, 1) != shapeAt(bTy, 1))
    return emitOpError("matmul result shape must be [M, N]");
  if (aTy.getElementType() != bTy.getElementType() ||
      aTy.getElementType() != yTy.getElementType())
    return emitOpError("element types must match");
  return success();
}

// ---------------- ReduceMaxTensorOp ----------------
LogicalResult ReduceMaxTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  if (operands.empty()) return failure();
  auto dataTy = llvm::cast<mydialect::MyTensorType>(operands[0].getType());
  auto &props = *properties.as<const Properties *>();
  bool keepDims = props.keep_dims ? props.keep_dims.getValue() : false;
  auto axesAttr = props.axes;
  auto inShape = dataTy.getShape();
  SmallVector<Attribute> outShapeAttrs;
  for (auto idx : llvm::seq<int64_t>(0, inShape.size())) {
    bool isReduce = llvm::any_of(axesAttr, [&](Attribute a) {
      return llvm::cast<mlir::IntegerAttr>(a).getInt() == idx;
    });
    if (!isReduce) {
      outShapeAttrs.push_back(inShape[idx]);
    } else if (keepDims) {
      outShapeAttrs.push_back(IntegerAttr::get(IndexType::get(ctx), 1));
    }
  }
  auto outTy = mydialect::MyTensorType::get(
      ctx, ArrayAttr::get(ctx, outShapeAttrs), dataTy.getElementType());
  inferredReturnTypes.push_back(outTy);
  return success();
}

LogicalResult ReduceMaxTensorOp::verify() {
  auto dataTy = llvm::dyn_cast<mydialect::MyTensorType>(getData().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!dataTy || !resTy) return emitOpError("operands must be MyTensorType");
  int64_t rank = dataTy.getShape().size();
  llvm::SmallDenseSet<int64_t, 8> seen;
  for (auto item : getAxes()) {
    int64_t axis = llvm::cast<mlir::IntegerAttr>(item).getInt();
    if (axis < 0 || axis >= rank)
      return emitOpError("reduce axis out of range");
    if (!seen.insert(axis).second)
      return emitOpError("duplicate axes");
  }
  bool keepDims = getKeepDims();
  auto inShape = dataTy.getShape();
  SmallVector<Attribute> expectedShapeVec;
  for (int64_t idx = 0; idx < rank; ++idx) {
    bool isReduce = seen.contains(idx);
    if (!isReduce)
      expectedShapeVec.push_back(inShape[idx]);
    else if (keepDims)
      expectedShapeVec.push_back(IntegerAttr::get(IndexType::get(dataTy.getContext()), 1));
  }
  auto expected = ArrayAttr::get(dataTy.getContext(), expectedShapeVec);
  if (resTy.getShape() != expected)
    return emitOpError("result shape mismatch");
  if (dataTy.getElementType() != resTy.getElementType())
    return emitOpError("element type mismatch");
  return success();
}

// ---------------- ConcatTensorOp ----------------
LogicalResult ConcatTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  if (operands.empty()) return failure();
  auto &props = *properties.as<const Properties *>();
  int64_t rawAxis = props.axis.getInt();
  auto firstTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  if (!firstTy) return failure();
  int64_t axis = rawAxis;
  int64_t rank = firstTy.getShape().size();
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank) return failure();
  Type elemTy = firstTy.getElementType();
  SmallVector<int64_t> outDims;
  for (int64_t d = 0; d < rank; ++d) {
    if (d == axis) {
      bool axisDynamic = false;
      int64_t sum = 0;
      for (auto v : operands) {
        auto t = llvm::dyn_cast<mydialect::MyTensorType>(v.getType());
        if (!t) return failure();
        if (t.getShape().size() != rank) return failure();
        if (t.getElementType() != elemTy) return failure();
        int64_t dv = shapeAt(t, d);
        if (mlir::ShapedType::isDynamic(dv))
          axisDynamic = true;
        else
          sum += dv;
      }
      outDims.push_back(axisDynamic ? mlir::ShapedType::kDynamic : sum);
    } else {
      outDims.push_back(shapeAt(firstTy, d));
      for (auto v : operands.drop_front()) {
        auto t = llvm::dyn_cast<mydialect::MyTensorType>(v.getType());
        if (!t) return failure();
        if (shapeAt(t, d) != outDims[d]) return failure();
      }
    }
  }
  SmallVector<Attribute> outShapeVec;
  for (int64_t d : outDims)
    outShapeVec.push_back(IntegerAttr::get(IndexType::get(ctx), d));
  inferredReturnTypes.push_back(mydialect::MyTensorType::get(
      ctx, ArrayAttr::get(ctx, outShapeVec), elemTy));
  return success();
}

LogicalResult ConcatTensorOp::verify() {
  if (getInputs().empty()) return emitOpError("no inputs to concat");
  int64_t rawAxis = (int64_t)getAxis();
  auto firstTy = llvm::dyn_cast<mydialect::MyTensorType>(getInputs()[0].getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!firstTy || !resTy) return emitOpError("operands/result must be MyTensorType");
  int64_t rank = firstTy.getShape().size();
  int64_t realAxis = rawAxis;
  if (realAxis < 0) realAxis += rank;
  if (realAxis < 0 || realAxis >= rank)
    return emitOpError("axis out of range");
  for (auto v : getInputs()) {
    auto t = llvm::dyn_cast<mydialect::MyTensorType>(v.getType());
    if (!t) return emitOpError("all inputs must be MyTensorType");
    if (t.getShape().size() != rank)
      return emitOpError("inputs must have same rank");
    if (t.getElementType() != firstTy.getElementType())
      return emitOpError("all inputs must have same element type");
    for (int64_t d = 0; d < rank; ++d) {
      if (d != realAxis && shapeAt(t, d) != shapeAt(firstTy, d))
        return emitOpError("inputs must match on non-axis dimensions");
    }
  }
  // 结果 shape 校验
  SmallVector<int64_t> expectedDims(rank);
  for (int64_t d = 0; d < rank; ++d) {
    if (d == realAxis) {
      bool axisDynamic = false;
      int64_t sum = 0;
      for (auto v : getInputs()) {
        auto t = llvm::cast<mydialect::MyTensorType>(v.getType());
        int64_t dv = shapeAt(t, d);
        if (mlir::ShapedType::isDynamic(dv))
          axisDynamic = true;
        else
          sum += dv;
      }
      expectedDims[d] = axisDynamic ? mlir::ShapedType::kDynamic : sum;
    } else {
      expectedDims[d] = shapeAt(firstTy, d);
    }
  }
  if ((int64_t)resTy.getShape().size() != rank)
    return emitOpError("result rank mismatch");
  for (int64_t d = 0; d < rank; ++d) {
    if (shapeAt(resTy, d) != expectedDims[d])
      return emitOpError("result shape mismatch");
  }
  if (resTy.getElementType() != firstTy.getElementType())
    return emitOpError("result element type mismatch");
  return success();
}

// ---------------- Conv2dTensorOp ----------------
static ArrayAttr getOrPad(ArrayAttr a, MLIRContext *ctx, int64_t n, int64_t def) {
  if (a && (int64_t)a.size() == n) return a;
  SmallVector<Attribute> vec;
  for (int64_t i = 0; i < n; ++i)
    vec.push_back(IntegerAttr::get(IndexType::get(ctx), def));
  return ArrayAttr::get(ctx, vec);
}

LogicalResult Conv2dTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type>& inferredReturnTypes) {
  if (operands.size() < 2) return failure();
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  auto weightTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[1].getType());
  if (!inputTy || !weightTy) return failure();
  if (inputTy.getShape().size() != 4 || weightTy.getShape().size() != 4)
    return failure();
  // input [N, C_in, H, W], weight [C_out, C_in/G, kH, kW]，这里 G=1 → C_in 必须等于 C_in/G
  int64_t N = shapeAt(inputTy, 0);
  int64_t C_in = shapeAt(inputTy, 1);
  int64_t H = shapeAt(inputTy, 2);
  int64_t W = shapeAt(inputTy, 3);
  int64_t C_out = shapeAt(weightTy, 0);
  int64_t kH = shapeAt(weightTy, 2);
  int64_t kW = shapeAt(weightTy, 3);

  auto &props = *properties.as<const Properties *>();
  ArrayAttr padsAttr = props.pads;
  ArrayAttr stridesAttr = props.strides;
  ArrayAttr dilationsAttr = props.dilations;
  if (!stridesAttr || stridesAttr.empty()) stridesAttr = getOrPad(nullptr, ctx, 2, 1);
  if (!dilationsAttr || dilationsAttr.empty()) dilationsAttr = getOrPad(nullptr, ctx, 2, 1);
  if (!padsAttr) padsAttr = getOrPad(nullptr, ctx, 4, 0);
  // pads = [top, left, bottom, right]
  int64_t padTop    = llvm::cast<IntegerAttr>(padsAttr[0]).getInt();
  int64_t padLeft   = llvm::cast<IntegerAttr>(padsAttr[1]).getInt();
  int64_t padBottom = llvm::cast<IntegerAttr>(padsAttr[2]).getInt();
  int64_t padRight  = llvm::cast<IntegerAttr>(padsAttr[3]).getInt();
  int64_t strideH = llvm::cast<IntegerAttr>(stridesAttr[0]).getInt();
  int64_t strideW = llvm::cast<IntegerAttr>(stridesAttr[1]).getInt();
  int64_t dilH = llvm::cast<IntegerAttr>(dilationsAttr[0]).getInt();
  int64_t dilW = llvm::cast<IntegerAttr>(dilationsAttr[1]).getInt();

  int64_t OH = (H + padTop + padBottom - dilH * (kH - 1) - 1) / strideH + 1;
  int64_t OW = (W + padLeft + padRight - dilW * (kW - 1) - 1) / strideW + 1;

  SmallVector<Attribute> outShapeVec = {
    IntegerAttr::get(IndexType::get(ctx), N),
    IntegerAttr::get(IndexType::get(ctx), C_out),
    IntegerAttr::get(IndexType::get(ctx), OH),
    IntegerAttr::get(IndexType::get(ctx), OW)};
  inferredReturnTypes.push_back(mydialect::MyTensorType::get(
      ctx, ArrayAttr::get(ctx, outShapeVec), inputTy.getElementType()));
  return success();
}

LogicalResult Conv2dTensorOp::verify() {
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(getInput().getType());
  auto weightTy = llvm::dyn_cast<mydialect::MyTensorType>(getWeight().getType());
  auto outTy = llvm::dyn_cast<mydialect::MyTensorType>(getOutput().getType());
  if (!inputTy || !weightTy || !outTy)
    return emitOpError("all operands must be MyTensorType");
  if (inputTy.getShape().size() != 4 || weightTy.getShape().size() != 4)
    return emitOpError("conv2d requires rank-4 input/weight");
  // 验证 C_in 对齐（group=1）
  if (shapeAt(inputTy, 1) != shapeAt(weightTy, 1))
    return emitOpError("C_in of input/weight must match");
  if (inputTy.getElementType() != weightTy.getElementType() ||
      inputTy.getElementType() != outTy.getElementType())
    return emitOpError("element types must match");
  return success();
}

// ---------------- SigmoidTensorOp ----------------
// SameOperandsAndResultType trait 自动保证 input/res shape + elemType 一致。
LogicalResult SigmoidTensorOp::verify() {
  auto xTy = llvm::dyn_cast<mydialect::MyTensorType>(getX().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!xTy || !resTy) return emitOpError("operands must be MyTensorType");
  if (xTy.getShape() != resTy.getShape())
    return emitOpError("input/result shape mismatch");
  if (xTy.getElementType() != resTy.getElementType())
    return emitOpError("input/result element type mismatch");
  return success();
}

// ---------------- TanhTensorOp ----------------
LogicalResult TanhTensorOp::verify() {
  auto xTy = llvm::dyn_cast<mydialect::MyTensorType>(getX().getType());
  auto resTy = llvm::dyn_cast<mydialect::MyTensorType>(getRes().getType());
  if (!xTy || !resTy) return emitOpError("operands must be MyTensorType");
  if (xTy.getShape() != resTy.getShape())
    return emitOpError("input/result shape mismatch");
  if (xTy.getElementType() != resTy.getElementType())
    return emitOpError("input/result element type mismatch");
  return success();
}

// ---------------- MaxPool2dTensorOp ----------------
static ArrayAttr poolGetOrPad(ArrayAttr a, MLIRContext *ctx, int64_t n,
                              int64_t def) {
  if (a && (int64_t)a.size() == n) return a;
  SmallVector<Attribute> vec;
  for (int64_t i = 0; i < n; ++i)
    vec.push_back(IntegerAttr::get(IndexType::get(ctx), def));
  return ArrayAttr::get(ctx, vec);
}

// pool 输出 shape 推导：OH/OW 公式同 Conv2d
static bool inferPool2dOutShape(MyTensorType inputTy,
                                ArrayAttr kernelShape,
                                ArrayAttr pads,
                                ArrayAttr strides,
                                ArrayAttr dilations,
                                SmallVectorImpl<Attribute> &outShape) {
  int64_t H = shapeAt(inputTy, 2);
  int64_t W = shapeAt(inputTy, 3);
  int64_t N = shapeAt(inputTy, 0);
  int64_t C = shapeAt(inputTy, 1);

  int64_t kH = mlir::cast<IntegerAttr>(kernelShape[0]).getInt();
  int64_t kW = mlir::cast<IntegerAttr>(kernelShape[1]).getInt();

  int64_t padTop    = mlir::cast<IntegerAttr>(pads[0]).getInt();
  int64_t padLeft   = mlir::cast<IntegerAttr>(pads[1]).getInt();
  int64_t padBottom = mlir::cast<IntegerAttr>(pads[2]).getInt();
  int64_t padRight  = mlir::cast<IntegerAttr>(pads[3]).getInt();

  int64_t strideH = mlir::cast<IntegerAttr>(strides[0]).getInt();
  int64_t strideW = mlir::cast<IntegerAttr>(strides[1]).getInt();
  int64_t dilH    = mlir::cast<IntegerAttr>(dilations[0]).getInt();
  int64_t dilW    = mlir::cast<IntegerAttr>(dilations[1]).getInt();

  if (strideH <= 0 || strideW <= 0 || dilH <= 0 || dilW <= 0)
    return false;
  if (kH <= 0 || kW <= 0) return false;

  int64_t OH = (H + padTop + padBottom - dilH * (kH - 1) - 1) / strideH + 1;
  int64_t OW = (W + padLeft + padRight - dilW * (kW - 1) - 1) / strideW + 1;
  if (OH < 1 || OW < 1) return false;

  MLIRContext *ctx = inputTy.getContext();
  outShape.push_back(IntegerAttr::get(IndexType::get(ctx), N));
  outShape.push_back(IntegerAttr::get(IndexType::get(ctx), C));
  outShape.push_back(IntegerAttr::get(IndexType::get(ctx), OH));
  outShape.push_back(IntegerAttr::get(IndexType::get(ctx), OW));
  return true;
}

LogicalResult MaxPool2dTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  if (operands.empty()) return failure();
  auto &props = *properties.as<const Properties *>();
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  if (!inputTy) return failure();
  if (inputTy.getShape().size() != 4) return failure();

  ArrayAttr kernel = props.kernel_shape;
  ArrayAttr pads = props.pads;
  ArrayAttr strides = props.strides;
  ArrayAttr dilations = props.dilations;
  if (!kernel || kernel.size() != 2) return failure();
  MLIRContext *mctx = inputTy.getContext();
  if (!strides || strides.empty()) strides = poolGetOrPad(nullptr, mctx, 2, 1);
  if (!dilations || dilations.empty()) dilations = poolGetOrPad(nullptr, mctx, 2, 1);
  if (!pads) pads = poolGetOrPad(nullptr, mctx, 4, 0);

  SmallVector<Attribute> outShape;
  if (!inferPool2dOutShape(inputTy, kernel, pads, strides, dilations, outShape))
    return failure();

  inferredReturnTypes.push_back(mydialect::MyTensorType::get(
      ctx, ArrayAttr::get(ctx, outShape), inputTy.getElementType()));
  return success();
}

LogicalResult MaxPool2dTensorOp::verify() {
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(getInput().getType());
  auto outTy = llvm::dyn_cast<mydialect::MyTensorType>(getOutput().getType());
  if (!inputTy || !outTy) return emitOpError("operands must be MyTensorType");
  if (inputTy.getShape().size() != 4)
    return emitOpError("maxpool2d requires rank-4 input (NCHW)");
  if (inputTy.getElementType() != outTy.getElementType())
    return emitOpError("element types must match");
  // 基础 sanity：kernel_shape 必须 2 元素且 >0
  auto ks = getKernelShape();
  if (!ks || ks.size() != 2)
    return emitOpError("kernel_shape must be [kH, kW]");
  for (auto a : ks)
    if (mlir::cast<IntegerAttr>(a).getInt() <= 0)
      return emitOpError("kernel_shape entries must be positive");
  return success();
}

// ---------------- AvgPool2dTensorOp ----------------
LogicalResult AvgPool2dTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  if (operands.empty()) return failure();
  auto &props = *properties.as<const Properties *>();
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  if (!inputTy) return failure();
  if (inputTy.getShape().size() != 4) return failure();

  ArrayAttr kernel = props.kernel_shape;
  ArrayAttr pads = props.pads;
  ArrayAttr strides = props.strides;
  ArrayAttr dilations = props.dilations;
  if (!kernel || kernel.size() != 2) return failure();
  MLIRContext *mctx = inputTy.getContext();
  if (!strides || strides.empty()) strides = poolGetOrPad(nullptr, mctx, 2, 1);
  if (!dilations || dilations.empty()) dilations = poolGetOrPad(nullptr, mctx, 2, 1);
  if (!pads) pads = poolGetOrPad(nullptr, mctx, 4, 0);

  SmallVector<Attribute> outShape;
  if (!inferPool2dOutShape(inputTy, kernel, pads, strides, dilations, outShape))
    return failure();

  inferredReturnTypes.push_back(mydialect::MyTensorType::get(
      ctx, ArrayAttr::get(ctx, outShape), inputTy.getElementType()));
  return success();
}

LogicalResult AvgPool2dTensorOp::verify() {
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(getInput().getType());
  auto outTy = llvm::dyn_cast<mydialect::MyTensorType>(getOutput().getType());
  if (!inputTy || !outTy) return emitOpError("operands must be MyTensorType");
  if (inputTy.getShape().size() != 4)
    return emitOpError("avgpool2d requires rank-4 input (NCHW)");
  if (inputTy.getElementType() != outTy.getElementType())
    return emitOpError("element types must match");
  auto ks = getKernelShape();
  if (!ks || ks.size() != 2)
    return emitOpError("kernel_shape must be [kH, kW]");
  for (auto a : ks)
    if (mlir::cast<IntegerAttr>(a).getInt() <= 0)
      return emitOpError("kernel_shape entries must be positive");
  return success();
}

// ---------------- BatchNormTensorOp ----------------
LogicalResult BatchNormTensorOp::inferReturnTypes(
    MLIRContext *ctx, std::optional<Location> loc, ValueRange operands,
    DictionaryAttr attrs, OpaqueProperties properties, RegionRange regions,
    SmallVectorImpl<Type> &inferredReturnTypes) {
  if (operands.empty()) return failure();
  auto inputTy = llvm::dyn_cast<mydialect::MyTensorType>(operands[0].getType());
  if (!inputTy || inputTy.getShape().size() != 4) return failure();
  inferredReturnTypes.push_back(inputTy);
  return success();
}

LogicalResult BatchNormTensorOp::verify() {
  auto inputTy  = llvm::dyn_cast<mydialect::MyTensorType>(getInput().getType());
  auto outTy    = llvm::dyn_cast<mydialect::MyTensorType>(getOutput().getType());
  auto gammaTy  = llvm::dyn_cast<mydialect::MyTensorType>(getGamma().getType());
  auto betaTy   = llvm::dyn_cast<mydialect::MyTensorType>(getBeta().getType());
  auto meanTy   = llvm::dyn_cast<mydialect::MyTensorType>(getMean().getType());
  auto varTy    = llvm::dyn_cast<mydialect::MyTensorType>(getVar().getType());
  if (!inputTy || !outTy || !gammaTy || !betaTy || !meanTy || !varTy)
    return emitOpError("all operands must be MyTensorType");
  if (inputTy.getShape().size() != 4)
    return emitOpError("batch_norm requires rank-4 input (NCHW)");
  // gamma/beta/mean/var 必须都是 rank-1 且长度 == C
  int64_t C = shapeAt(inputTy, 1);
  auto check1d = [&](mydialect::MyTensorType t, StringRef name) -> LogicalResult {
    if (t.getShape().size() != 1) {
      emitOpError(name + " must be rank-1 [C]");
      return failure();
    }
    if (shapeAt(t, 0) != C) {
      emitOpError(name + " length must equal input C dim");
      return failure();
    }
    return success();
  };
  if (failed(check1d(gammaTy, "gamma"))) return failure();
  if (failed(check1d(betaTy, "beta"))) return failure();
  if (failed(check1d(meanTy, "mean"))) return failure();
  if (failed(check1d(varTy, "var"))) return failure();
  // 元素类型一致（input/output/gamma/beta/mean/var）
  mlir::Type et = inputTy.getElementType();
  if (outTy.getElementType() != et || gammaTy.getElementType() != et ||
      betaTy.getElementType() != et || meanTy.getElementType() != et ||
      varTy.getElementType() != et)
    return emitOpError("all element types must match");
  return success();
}

// ---------------- LoopYieldOp ----------------
LogicalResult LoopYieldOp::verify() {
  // cond：接受 i1 标量 或 0维 tensor<i1>
  auto ty = getCond().getType();
  bool condOk = ty.isInteger(1);
  if (!condOk) {
    if (auto rtt = llvm::dyn_cast<mlir::RankedTensorType>(ty))
      condOk = (rtt.getRank() == 0 && rtt.getElementType().isInteger(1));
    else if (auto mtt = llvm::dyn_cast<mydialect::MyTensorType>(ty))
      condOk = (mtt.getShape().empty() && mtt.getElementType().isInteger(1));
  }
  if (!condOk)
    return emitOpError("cond operand must be i1 or 0-d tensor<i1>");
  // carry args：接受 MyTensorType 或 RankedTensorType
  for (auto carry : getCarryArgs()) {
    if (!llvm::isa<mydialect::MyTensorType, mlir::RankedTensorType>(carry.getType()))
      return emitOpError("carry argument must be tensor type");
  }
  return success();
}

} // namespace mydialect
