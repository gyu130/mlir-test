#!/usr/bin/env python3
"""
用 PyTorch 定义三组模型，导出为 ONNX，再用 onnx-mlir 转成 ONNX stub 方言 MLIR。
最终产物可以直接喂给 `mydriver --parse-mlir`，与 test/models/ 下的手写文件等价。

依赖（需在目标机器安装）：
  pip install torch numpy onnx onnxruntime
  # onnx-mlir 自行构建或从 https://onnx.ai/onnx-mlir/ 下载，确保 --EmitONNXIR 可用

用法：
  python3 tools/gen_models_pytorch.py --out-dir test/models

输出：
  smoke_add.mlir    # 对应 test/models/smoke_add.mlir（Add 双输入）
  onnx_matmul.mlir  # 对应 test/models/onnx_matmul.mlir（MatMul + 内嵌权重）
  onnx_mixed.mlir   # 对应 test/models/onnx_mixed.mlir（Add→Mul→Relu→MatMul 链式）

可选：--onnx-mlir /path/to/onnx-mlir   指定 onnx-mlir 可执行文件路径
      --skip-onnx-mlir                 只导出 .onnx，不调用 onnx-mlir（用于手工后续）
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.onnx

OPSET = 13


# ============================================================
# 三组 PyTorch 模型
# ============================================================

class SmokeAdd(nn.Module):
    """最小时序：两个同 shape tensor 相加 → tensor。"""
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.add(a, b)


class OnnxMatMul(nn.Module):
    """单算子 MatMul，权重作为模型内常量（self.W）。"""
    def __init__(self, K: int, N: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(K, N), requires_grad=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.matmul(X, self.W)


class MixedChain(nn.Module):
    """Add → Mul → ReLU → MatMul 链式，权重模型内常量。"""
    def __init__(self, K: int, N: int):
        super().__init__()
        self.W = nn.Parameter(torch.empty(K, N), requires_grad=False)

    def forward(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.relu(torch.mul(torch.add(a, b), c)), self.W)


# ============================================================
# PyTorch → ONNX
# ============================================================

def export_onnx(model: nn.Module, inputs, out_onnx: Path, dynamic_axes=None, name: str = "main_graph"):
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            inputs,
            str(out_onnx),
            input_names=[f"X{i}" for i in range(len(inputs))] if len(inputs) > 1 else ["X"],
            output_names=["Y"],
            dynamic_axes=dynamic_axes or {},
            opset_version=OPSET,
            do_constant_folding=True,
            # 关键：固定 opset=13，避免 Softmax/ReduceSum 的 axis 从属性移到输入等变更
        )
    print(f"  [onnx] → {out_onnx}")


# ============================================================
# ONNX → ONNX stub 方言 MLIR（依赖 onnx-mlir）
# ============================================================

def export_mlir(onnx_path: Path, out_base: Path, onnx_mlir: str):
    """调用 `onnx-mlir --EmitONNXIR`，停在 ONNX 方言层，不继续降。

    onnx-mlir 输出命名规则：
      -o foo              → foo.onnx.mlir
      -o foo.mlir         → foo.mlir.onnx.mlir   （.mlir 后缀被当成文件本名的一部分）
    因此 out_base 不带后缀，最终产物固定为 out_base + '.onnx.mlir'。
    """
    cmd = [onnx_mlir, "--EmitONNXIR", str(onnx_path), "-o", str(out_base)]
    print(f"  [onnx-mlir] {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"onnx-mlir failed (exit={res.returncode})")
    actual = Path(str(out_base) + ".onnx.mlir")
    if not actual.exists():
        # 兜底：找任何被 onnx-mlir 生成的与 out_base 相关的 .mlir
        candidates = list(out_base.parent.glob(out_base.name + "*.mlir"))
        if len(candidates) != 1:
            raise RuntimeError(f"can't locate onnx-mlir output for out_base={out_base}")
        actual = candidates[0]
    print(f"  [mlir] → {actual}")
    return actual


# ============================================================
# 主流程
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="test/models")
    ap.add_argument("--onnx-mlir", default=os.environ.get("ONNX_MLIR", "onnx-mlir"),
                    help="onnx-mlir 可执行文件，默认从 PATH 或 $ONNX_MLIR 环境变量取")
    ap.add_argument("--skip-onnx-mlir", action="store_true",
                    help="只导出 .onnx，不调用 onnx-mlir（环境里没有就用这个）")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    onnx_ok = True
    if not args.skip_onnx_mlir:
        r = subprocess.run([args.onnx_mlir, "--version"], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[warn] onnx-mlir not available ({args.onnx_mlir}), --skip-onnx-mlir 处理")
            onnx_ok = False

    # -------------------- 1. smoke_add --------------------
    print("\n=== 1. smoke_add (Add) ===")
    M, K, N = 4, 8, 4
    model = SmokeAdd()
    a = torch.zeros(M, K, dtype=torch.float32)  # 占位 shape
    b = torch.zeros(M, K, dtype=torch.float32)
    export_onnx(model, (a, b), out / "smoke_add.onnx")
    if onnx_ok:
        export_mlir(out / "smoke_add.onnx", out / "smoke_add", args.onnx_mlir)

    # -------------------- 2. onnx_matmul --------------------
    print("\n=== 2. onnx_matmul (MatMul + 内嵌权重) ===")
    model = OnnxMatMul(K, N)
    # 固定权重：与 test/models/onnx_matmul.mlir 一致，便于比对
    with torch.no_grad():
        model.W.copy_(torch.tensor([
            [1., 2., 3., 4.], [2., 4., 6., 8.], [3., 6., 9., 12.],
            [4., 8., 12., 16.], [5., 10., 15., 20.], [6., 12., 18., 24.],
            [7., 14., 21., 28.], [8., 16., 24., 32.],
        ], dtype=torch.float32))
    X = torch.zeros(M, K, dtype=torch.float32)
    export_onnx(model, (X,), out / "onnx_matmul.onnx")
    if onnx_ok:
        export_mlir(out / "onnx_matmul.onnx", out / "onnx_matmul", args.onnx_mlir)

    # -------------------- 3. onnx_mixed --------------------
    print("\n=== 3. onnx_mixed (Add→Mul→Relu→MatMul) ===")
    model = MixedChain(K, N)
    with torch.no_grad():
        model.W.copy_(torch.tensor([
            [1., 2., 3., 4.], [2., 4., 6., 8.], [3., 6., 9., 12.],
            [4., 8., 12., 16.], [5., 10., 15., 20.], [6., 12., 18., 24.],
            [7., 14., 21., 28.], [8., 16., 24., 32.],
        ], dtype=torch.float32))
    a = torch.zeros(M, K, dtype=torch.float32)
    b = torch.zeros(M, K, dtype=torch.float32)
    c = torch.zeros(M, K, dtype=torch.float32)
    export_onnx(model, (a, b, c), out / "onnx_mixed.onnx")
    if onnx_ok:
        export_mlir(out / "onnx_mixed.onnx", out / "onnx_mixed", args.onnx_mlir)

    # -------------------- 验证脚本（用 numpy 直接算 golden） --------------------
    print("\n=== golden 验证脚本（纯 numpy 计算，可与 CPU JIT 输出比对）===")
    gold_py = out / "golden_numpy.py"
    gold_py.write_text(GOLDEN_TEMPLATE.format(M=M, K=K, N=N))
    print(f"  [golden] → {gold_py}")

    print("\n=== 接下来运行 ===")
    print(f"  mlir-opt --convert-onnx-to-mydialect {out}/onnx_mixed.onnx.mlir")
    print(f"  mydriver --parse-mlir {out}/onnx_mixed.onnx.mlir")
    print(f"  mydriver --parse-mlir {out}/onnx_mixed.onnx.mlir --device-target=gpu --gpu-aot=out --gpu-arch sm_61")


GOLDEN_TEMPLATE = '''# 与 mydriver 宿主填值约定一致：每个输入张量按 i+1 从 1 开始线性填充
# 用法：python3 {{out_dir}}/golden_numpy.py，然后把 JIT / GPU AOT 输出的首尾元素粘进来比对
import numpy as np
M, K, N = {M}, {K}, {N}

def iota(shape):
    n = int(np.prod(shape))
    return (np.arange(n, dtype=np.float32) + 1).reshape(shape)

W = np.array([
    [1., 2., 3., 4.], [2., 4., 6., 8.], [3., 6., 9., 12.],
    [4., 8., 12., 16.], [5., 10., 15., 20.], [6., 12., 18., 24.],
    [7., 14., 21., 28.], [8., 16., 24., 32.],
], dtype=np.float32)

# 1. MatMul 单算子
X = iota((M, K))
out_matmul = X @ W
print(f"MatMul golden[0]  = {{out_matmul.ravel()[0]}}")
print(f"MatMul golden[-1] = {{out_matmul.ravel()[-1]}}")

# 2. Add→Mul→Relu→MatMul 链式
a = iota((M, K)); b = iota((M, K)); c = iota((M, K))
out_mixed = np.maximum((a + b) * c, 0.0) @ W
print(f"Mixed   golden[0]  = {{out_mixed.ravel()[0]}}")
print(f"Mixed   golden[-1] = {{out_mixed.ravel()[-1]}}")
'''


if __name__ == "__main__":
    main()
