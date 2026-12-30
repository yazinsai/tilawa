# Runtime optimizations: same weights, smaller and faster

Read this before exporting a new model or cutting a release. It is step 4 and step 8 of the [training playbook](model-training.md). A trained model can be made smaller to ship and faster to run without retraining, and without changing what it tells the reader. So an export isn't finished when it matches PyTorch: work through the checklist below first.

The evidence is [@abdelkareemkobo](https://github.com/abdelkareemkobo)'s LiteRT port of v6 Lite (December 2026): [Android branch](https://github.com/abdelkareemkobo/tilawa/tree/litert-android), [models and conversion scripts](https://huggingface.co/Abdelkareem/tilawa-v6-litert). It is not merged.

## What we measured

Checked on 2026-12-27 against the shipped v6 Lite int8 stream and verifier, with the same `@tilawa/core` 3.0.0 engine on a Mac mini. Only the model runtime was swapped.

| | Shipped | Port |
|---|---|---|
| Android native runtime, arm64 | 36.4 MB (ONNX Runtime 1.32.0) | 6.2 MB (LiteRT 2.5.0) |
| the same, compressed for download | 13.8 MB | 2.6 MB |
| Stream + verifier files | 39.4 MB | 41.1 MB |
| fbank in QuickJS, per second of audio | 23.65 ms (JS) | 0.67 ms (C), bit-identical on the clip tested |
| Confirmed mistakes on 598 recordings (159 `qdat_bench`, 6 long sessions, 433 private practice clips) | baseline | identical on every recording |
| Decoded phonemes that differ from shipped | baseline | 0.24–0.47% |

The verifier ran about 100 times in that comparison, nearly all on the 433 practice clips. `qdat_bench` calls it once in 159 clips, so it can't show that a verifier port is safe.

The author's figures, which we have not reproduced: 3.27 ms per 320 ms chunk on a OnePlus Pad 3, against 6.88 ms for an automatic conversion of the same checkpoint; 26.4 → 14.6 ms per chunk in Chrome on one thread; Android speed nearly doubled overall.

## How it works

**1. A smaller runtime.** We ship all of ONNX Runtime and use a small part of it. LiteRT with XNNPACK is about a sixth of the size. This is where the 30 MB comes from; the model files don't shrink.

**2. A graph rebuilt for the runtime.** An automatic conversion cut the stream model into 331 pieces, with a handover between each. Rebuilding it by hand in TensorFlow from our PyTorch checkpoint gives one piece. The changes that made it possible:

| Change | Exact? | Tied to LiteRT? |
|---|---|---|
| Swoosh activation: replace `log(1 + exp(z))` with `relu(z) + s·poly(s)`, `s = sigmoid(-abs(z))`, a degree-5 polynomial | No: max error 3.0e-5 (checked) | The gain is; the formula isn't |
| Fold the activation's constants into the weights and biases next to it | Up to float rounding | No |
| Trim `chunkwise_conv` taps that only ever touch zero padding. For `T` frames only the middle `2T-1` taps matter: 31→15, 15→7, 15→3 in the downsampled stacks | Yes (checked) | No |
| Merge linear layers that read the same input: attention-weights and first feed-forward projections, and the output heads in pairs | Up to float rounding, before int8 | No |
| Keep convolution states in the runtime's own layout (NHWC) | Yes | Yes |
| Export the verifier at four fixed lengths (1, 2, 4, 6 s) that share one set of weights | Pads to the next length | Yes |

**3. Less work around the model.**
- fbank moves from JS to C. ADR 0002 predicted this gain and declined it as about 5% of a phone core. The C version is about 150 lines and matched bit for bit, which weakens the case against it.
- The 80 streaming states stay in native memory and swap between two sets of buffers. We copy about 1.25 MB into and out of JS for every 320 ms of audio.

## What it costs

No accuracy cost showed up in our tests. The engineering cost is real:

- The graph is written by hand, so a change of architecture means changing it too. New weights in the same architecture only need a re-export.
- It adds a second model format to host, version and test. iOS and web still use ONNX.
- LiteRT 2.5.0 has no 32-bit x86 build.
- The int8 step uses a tool called `litert-slim` that we couldn't find on PyPI. Get it, or replace it, before relying on the scripts.
- State kept outside JS must be kept per session. The branch reuses the first session's buffers when a second one starts, which corrupts the first.

## Default: prefer the hand-built version

Decided by Yazin, 2026-12-27: when a hand-built graph or runtime brings a significant gain in size or speed with the same mistakes reported, prefer it over the automatic export. Having to rebuild it after a change of architecture is an accepted cost, not a reason to skip it. Measure the gain on a real phone first.

## Checklist for the next release

Each step stands alone. Measure it, and keep it only if it helps.

1. **Trim and merge in our own export.** Tap trimming, layer merging and constant folding don't depend on LiteRT, so they may speed up the ONNX model on every platform. Untested: ONNX Runtime may already do some of it.
2. **Count the pieces.** Log how many partitions the runtime splits the graph into. Many pieces means an operator it can't handle; replace that operator.
3. **Ship only the runtime we use.** Compare LiteRT with an ONNX Runtime build reduced to our operators.
4. **Stop copying states** through JS on native platforms.
5. **Move fbank to native code**, with a parity test against `fbank.ts`.
6. **Prove it's the same.** FP32 against PyTorch first, then int8 through the whole engine, comparing mistakes clip by clip with the shipped model. Include recordings with real mistakes, so that the verifier runs. Then test on a real phone.

Anything that can move a lab number still goes through the lab (see `AGENTS.md`).
