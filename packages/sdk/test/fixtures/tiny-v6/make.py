"""Deterministic tiny Tilawa v6 streaming + verifier ONNX fixtures for SDK tests (fixed random weights).

Matches the exact v6 ONNX contracts (`V6-005`..`V6-007`):
  Stream (`model.onnx`):
    Inputs:  `fbank` [1, 45, 80], `state_in_0` [1, 80]
    Outputs: `stream_phonemes` [1, 8, 45], `vad_probs` [1, 16, 3],
             `prosody_holds` [1, 16, 3], `signal_quality` [1, 8, 2], `state_out_0` [1, 80]
  Verifier (`verifier.onnx`):
    Input:   `feats_83` [1, T, 83] (dynamic T, 10 ms)
    Outputs: `verifier_phonemes` [1, T//2, 45], `verifier_holds` [1, T//2, 3], `verifier_quality` [1, T//2, 1]

    uv run --with onnx==1.17.0 --with numpy python make.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

V, MELS, WIN, CHUNK = 45, 80, 45, 16
TOKENS = "ءهعحغخقكجشيد"  # placeholder overwritten from ref-v6-45.json below
here = Path(__file__).parent
ref_path = here.parents[3] / "core/assets/ref-v6-45.json"
ref_doc = json.loads(ref_path.read_text("utf-8"))
TOKENS = ref_doc["inventory"]["compact_tokens"]
assert len(TOKENS) == V - 1

rng = np.random.default_rng(20261223)


def w(name, *shape, scale=0.4):
    return numpy_helper.from_array((rng.standard_normal(shape) * scale).astype(np.float32), name)


def const(name, values, dtype=np.int64):
    return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)


# 1. Tiny v6 streaming graph
blank_bias = np.zeros(V, np.float32)
blank_bias[0] = 0.2
n = helper.make_node
s_inits = [
    const("s0", [0]), const("s32", [32]), const("ax1", [1]),
    const("shape20", [1, CHUNK, 2, MELS]), const("shape40", [1, CHUNK // 2, 2, MELS]),
    numpy_helper.from_array(np.float32(0.1).reshape(()), "k01"),
    numpy_helper.from_array(np.float32(0.05).reshape(()), "k005"),
    w("W_ph", MELS, V), numpy_helper.from_array(blank_bias, "b_ph"),
    w("W_vad", MELS, 3), w("W_holds", MELS, 3), w("W_sq", MELS, 2),
]
s_nodes = [
    n("Slice", ["fbank", "s0", "s32", "ax1"], ["x32"]),
    n("Reshape", ["x32", "shape20"], ["x20r"]),
    n("ReduceMean", ["x20r"], ["x20"], axes=[2], keepdims=0),
    n("Reshape", ["x20", "shape40"], ["x40r"]),
    n("ReduceMean", ["x40r"], ["x40"], axes=[2], keepdims=0),
    n("Unsqueeze", ["state_in_0", "ax1"], ["st"]),
    n("Mul", ["st", "k005"], ["st_s"]),
    n("Mul", ["x40", "k01"], ["x40s"]),
    n("Add", ["x40s", "st_s"], ["h40p"]),
    n("Tanh", ["h40p"], ["h40"]),
    n("Mul", ["x20", "k01"], ["x20s"]),
    n("Tanh", ["x20s"], ["h20"]),
    n("MatMul", ["h40", "W_ph"], ["lp0"]),
    n("Add", ["lp0", "b_ph"], ["lp1"]),
    n("LogSoftmax", ["lp1"], ["stream_phonemes"], axis=-1),
    n("MatMul", ["h20", "W_vad"], ["vl"]),
    n("Softmax", ["vl"], ["vad_probs"], axis=-1),
    n("MatMul", ["h20", "W_holds"], ["hl"]),
    n("Sigmoid", ["hl"], ["prosody_holds"]),
    n("MatMul", ["h40", "W_sq"], ["sql"]),
    n("Sigmoid", ["sql"], ["signal_quality"]),
    n("ReduceMean", ["x40"], ["state_out_0"], axes=[1], keepdims=0),
]
f32 = TensorProto.FLOAT
s_graph = helper.make_graph(
    s_nodes, "tiny-v6-stream",
    [
        helper.make_tensor_value_info("fbank", f32, [1, WIN, MELS]),
        helper.make_tensor_value_info("state_in_0", f32, [1, MELS]),
    ],
    [
        helper.make_tensor_value_info("stream_phonemes", f32, [1, CHUNK // 2, V]),
        helper.make_tensor_value_info("vad_probs", f32, [1, CHUNK, 3]),
        helper.make_tensor_value_info("prosody_holds", f32, [1, CHUNK, 3]),
        helper.make_tensor_value_info("signal_quality", f32, [1, CHUNK // 2, 2]),
        helper.make_tensor_value_info("state_out_0", f32, [1, MELS]),
    ],
    s_inits,
)
s_model = helper.make_model(s_graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="tilawa-tiny-v6")
s_model.ir_version = 8
onnx.checker.check_model(s_model)
s_data = s_model.SerializeToString()
(here / "model.onnx").write_bytes(s_data)
s_manifest = {
    "schema": 3,
    "id": "tiny-v6-random",
    "file": "model.onnx",
    "bytes": len(s_data),
    "sha256": hashlib.sha256(s_data).hexdigest(),
    "inventory": "tilawa-hafs-v6-45",
    "vocabSize": V,
    "tokens": TOKENS,
    "sampleRate": 16000,
    "frameMs": 40,
    "auxFrameMs": 20,
    "chunkFrames20ms": CHUNK,
    "leftContextFrames20ms": 0,
    "rightContextFrames20ms": 0,
    "inputWindow10ms": WIN,
    "stride10ms": 2 * CHUNK,
    "shift10ms": 0,
    "inputNames": ["fbank", "state_in_0"],
    "outputNames": ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", "state_out_0"],
    "stateShapes": [[1, MELS]],
    "stateDtypes": ["float32"],
    "heads": {
        "stream_phonemes": ["B", 8, V],
        "vad_probs": ["B", 16, 3],
        "prosody_holds": ["B", 16, 3],
        "signal_quality": ["B", 8, 2],
    },
}
(here / "manifest.json").write_text(json.dumps(s_manifest, ensure_ascii=False, indent=1) + "\n", "utf-8")

# 2. Tiny v6 verifier graph (dynamic T -> T//2 via Conv1d stride=2)
IN_DIM = 83
v_inits = [
    w("W_conv", 16, IN_DIM, 2, scale=0.2),
    numpy_helper.from_array(np.zeros(16, np.float32), "b_conv"),
    w("W_vph", 16, V, scale=0.4),
    numpy_helper.from_array(blank_bias, "b_vph"),
    w("W_vholds", 16, 3, scale=0.4),
    w("W_vqual", 16, 1, scale=0.4),
]
v_nodes = [
    n("Transpose", ["feats_83"], ["x_ct"], perm=[0, 2, 1]),
    n("Conv", ["x_ct", "W_conv", "b_conv"], ["c_out"], kernel_shape=[2], strides=[2]),
    n("Transpose", ["c_out"], ["h_t"], perm=[0, 2, 1]),
    n("Tanh", ["h_t"], ["h"]),
    n("MatMul", ["h", "W_vph"], ["vp0"]),
    n("Add", ["vp0", "b_vph"], ["vp1"]),
    n("LogSoftmax", ["vp1"], ["verifier_phonemes"], axis=-1),
    n("MatMul", ["h", "W_vholds"], ["vh0"]),
    n("Sigmoid", ["vh0"], ["verifier_holds"]),
    n("MatMul", ["h", "W_vqual"], ["vq0"]),
    n("Sigmoid", ["vq0"], ["verifier_quality"]),
]
v_graph = helper.make_graph(
    v_nodes, "tiny-v6-verifier",
    [helper.make_tensor_value_info("feats_83", f32, [1, "T", IN_DIM])],
    [
        helper.make_tensor_value_info("verifier_phonemes", f32, [1, "T2", V]),
        helper.make_tensor_value_info("verifier_holds", f32, [1, "T2", 3]),
        helper.make_tensor_value_info("verifier_quality", f32, [1, "T2", 1]),
    ],
    v_inits,
)
v_model = helper.make_model(v_graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="tilawa-tiny-v6-verifier")
v_model.ir_version = 8
onnx.checker.check_model(v_model)
v_data = v_model.SerializeToString()
(here / "verifier.onnx").write_bytes(v_data)
v_manifest = {
    "schema": "tilawa.v6.verifier/1",
    "id": "tiny-v6-verifier-random",
    "file": "verifier.onnx",
    "bytes": len(v_data),
    "sha256": hashlib.sha256(v_data).hexdigest(),
    "inventory": "tilawa-hafs-v6-45",
    "vocabSize": V,
    "tokens": TOKENS,
    "frameMs": 20,
    "inDim": IN_DIM,
    "streamShift10ms": 0,
}
(here / "verifier-manifest.json").write_text(json.dumps(v_manifest, ensure_ascii=False, indent=1) + "\n", "utf-8")

# 3. Compact reference subset (Surahs 1, 36, 112-114) preserving full Tanzil copyright notice
sub_ref = dict(ref_doc)
sub_ref["ayahs"] = [a for a in ref_doc["ayahs"] if a["s"] in (1, 36, 112, 113, 114)]
r_data = json.dumps(sub_ref, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
(here / "reference.json").write_bytes(r_data)

print("stream:", len(s_data), s_manifest["sha256"])
print("verifier:", len(v_data), v_manifest["sha256"])
print("reference:", len(r_data), hashlib.sha256(r_data).hexdigest())
