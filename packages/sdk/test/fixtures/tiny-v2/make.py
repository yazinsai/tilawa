"""Deterministic tiny Tilawa-v2 multi-head streaming graph for SDK tests (no training, random fixed weights).

Same I/O contract as `modal/v2_student_export.py`: input `x` [1, 45, 80] fbank window plus one streaming state;
outputs `log_probs`/`inter1_log_probs` [1, 8, 38] (40 ms), `timing_log_probs` [1, 16, 38], `gem` [1, 16, 2],
`boundary`/`conf` [1, 16] (20 ms), and `new_<state>`.

    uv run --with onnx==1.17.0 --with numpy python make.py
"""
import json
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

V, MELS, WIN, CHUNK = 38, 80, 45, 16
TOKENS = "|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~"
rng = np.random.default_rng(20261124)


def w(name, *shape, scale=1.0):
    return numpy_helper.from_array((rng.standard_normal(shape) * scale).astype(np.float32), name)


def const(name, values, dtype=np.int64):
    return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)


blank_bias = np.zeros(V, np.float32)
blank_bias[0] = 2.0
inits = [
    const("s0", [0]), const("s32", [32]), const("ax1", [1]),
    const("shape20", [1, CHUNK, 2, MELS]), const("shape40", [1, CHUNK // 2, 2, MELS]),
    numpy_helper.from_array(np.float32(0.1).reshape(()), "k01"),
    numpy_helper.from_array(np.float32(0.05).reshape(()), "k005"),
    w("W_final", MELS, V, scale=0.6), numpy_helper.from_array(blank_bias, "b_final"),
    w("W_inter1", MELS, V, scale=0.6), numpy_helper.from_array(blank_bias, "b_inter1"),
    w("W_timing", MELS, V, scale=0.6),
    w("W_gem", MELS, 2, scale=0.6), w("W_boundary", MELS, 1, scale=0.6), w("W_conf", MELS, 1, scale=0.6),
    const("sq2", [2]),
]
n = helper.make_node
nodes = [
    n("Slice", ["x", "s0", "s32", "ax1"], ["x32"]),
    n("Reshape", ["x32", "shape20"], ["x20r"]),
    n("ReduceMean", ["x20r"], ["x20"], axes=[2], keepdims=0),
    n("Reshape", ["x20", "shape40"], ["x40r"]),
    n("ReduceMean", ["x40r"], ["x40"], axes=[2], keepdims=0),
    n("Unsqueeze", ["cached_avg", "ax1"], ["st"]),
    n("Mul", ["st", "k005"], ["st_s"]),
    n("Mul", ["x40", "k01"], ["x40s"]),
    n("Add", ["x40s", "st_s"], ["h40p"]),
    n("Tanh", ["h40p"], ["h40"]),
    n("Mul", ["x20", "k01"], ["x20s"]),
    n("Tanh", ["x20s"], ["h20"]),
    n("MatMul", ["h40", "W_final"], ["lf"]), n("Add", ["lf", "b_final"], ["lfb"]), n("LogSoftmax", ["lfb"], ["log_probs"], axis=-1),
    n("MatMul", ["h40", "W_inter1"], ["li"]), n("Add", ["li", "b_inter1"], ["lib"]), n("LogSoftmax", ["lib"], ["inter1_log_probs"], axis=-1),
    n("MatMul", ["h20", "W_timing"], ["lt"]), n("LogSoftmax", ["lt"], ["timing_log_probs"], axis=-1),
    n("MatMul", ["h20", "W_gem"], ["gem"]),
    n("MatMul", ["h20", "W_boundary"], ["bd"]), n("Squeeze", ["bd", "sq2"], ["boundary"]),
    n("MatMul", ["h20", "W_conf"], ["cf"]), n("Squeeze", ["cf", "sq2"], ["conf"]),
    n("ReduceMean", ["x40"], ["new_cached_avg"], axes=[1], keepdims=0),
]
f32 = TensorProto.FLOAT
graph = helper.make_graph(
    nodes, "tiny-v2",
    [helper.make_tensor_value_info("x", f32, [1, WIN, MELS]), helper.make_tensor_value_info("cached_avg", f32, [1, MELS])],
    [
        helper.make_tensor_value_info("log_probs", f32, [1, CHUNK // 2, V]),
        helper.make_tensor_value_info("inter1_log_probs", f32, [1, CHUNK // 2, V]),
        helper.make_tensor_value_info("timing_log_probs", f32, [1, CHUNK, V]),
        helper.make_tensor_value_info("gem", f32, [1, CHUNK, 2]),
        helper.make_tensor_value_info("boundary", f32, [1, CHUNK]),
        helper.make_tensor_value_info("conf", f32, [1, CHUNK]),
        helper.make_tensor_value_info("new_cached_avg", f32, [1, MELS]),
    ],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="tilawa-tiny-v2")
model.ir_version = 8
onnx.checker.check_model(model)
here = Path(__file__).parent
data = model.SerializeToString()
(here / "model.onnx").write_bytes(data)
heads = {
    "log_probs": [1, CHUNK // 2, V, 40, "log_probs"], "inter1_log_probs": [1, CHUNK // 2, V, 40, "log_probs"],
    "timing_log_probs": [1, CHUNK, V, 20, "log_probs"], "gem": [1, CHUNK, 2, 20, "logits"],
    "boundary": [1, CHUNK, None, 20, "logit"], "conf": [1, CHUNK, None, 20, "logit"],
}
manifest = {
    "schema": 2, "id": "tiny-v2-random", "format": "onnx-fp32", "arch": "zipformer2-streaming-v2-multihead",
    "inventory": "tilawa-atomic-v3", "tokens": TOKENS, "blank": 0, "wordBoundary": 1,
    "sampleRate": 16000, "frameMs": 40, "auxFrameMs": 20,
    "fbank": {"mels": 80, "frameShiftMs": 10, "frameLengthMs": 25, "highFreq": -400, "snipEdges": True, "padValue": -23.0259},
    "window": WIN, "shift": 2 * CHUNK, "chunk": CHUNK, "leftContext": 0,
    "heads": {k: {"name": k, "shape": [d for d in v[:3] if d is not None], "dtype": "float32", "frameMs": v[3], "kind": v[4]} for k, v in heads.items()},
    "states": [{"name": "cached_avg", "shape": [1, MELS], "dtype": "float32"}],
    "file": "model.onnx", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
}
(here / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
print(len(data), manifest["sha256"])
