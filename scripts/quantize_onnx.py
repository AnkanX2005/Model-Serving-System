"""Dynamic int8 quantization of the ONNX model.

Quantization stores weights as 8-bit integers instead of 32-bit floats: the
file is ~4x smaller and matrix multiplications can run faster, at the cost of a
tiny accuracy loss.  IMPORTANT: it only helps models built from matrix
multiplications (neural nets).  Tree ensembles such as random forests have no
matrix multiplications, so nothing changes - this script detects and says so.

Usage:  python -m scripts.train_model --model-type mlp
        python -m scripts.export_onnx
        python -m scripts.quantize_onnx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize(model_dir: Path) -> Path:
    model_dir = Path(model_dir)
    src, dst = model_dir / "model.onnx", model_dir / "model_int8.onnx"

    ops = {node.op_type for node in onnx.load(str(src)).graph.node}
    if not ({"MatMul", "Gemm", "Conv"} & ops):
        print(f"No MatMul/Gemm/Conv layers found (ops: {sorted(ops)}). "
              "Quantization would not speed this model up (tree models are not quantizable this way). "
              "Train with --model-type mlp to see the effect.")
        return src

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)

    import onnxruntime as ort
    ref = np.load(model_dir / "reference_features.npy")[:300].astype(np.float32)
    outs = []
    for path in (src, dst):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        outs.append(s.run(["probabilities"], {s.get_inputs()[0].name: ref})[0])
    agree = float((outs[0].argmax(1) == outs[1].argmax(1)).mean())
    print(f"int8 model written to {dst}  size {src.stat().st_size/1e3:.0f}KB -> {dst.stat().st_size/1e3:.0f}KB  "
          f"label agreement with fp32 = {agree:.1%}  max|proba diff|={np.abs(outs[0]-outs[1]).max():.3e}")
    return dst


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="artifacts")
    quantize(Path(p.parse_args().model_dir))
