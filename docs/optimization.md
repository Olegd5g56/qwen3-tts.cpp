# Performance

Where the time goes now, what is left to win, what not to try again, and how to
measure. How it got here, with every experiment in full, is in
[history/optimization-log.md](history/optimization-log.md).

## Where the time goes

Whole request, `scripts/bench_speed.sh`, `bench_ru.txt`, 1.7B Q8_0, median of
nine, seed pinned, 2026-08-31. **Compare ms/frame across backends and seconds
only within one**: sampling differs per backend, so each produces a different
amount of audio.

| backend | wall | 1.7B ms/frame | 0.6B ms/frame | 0.6B gain |
|---|---|---|---|---|
| **Vulkan, RX 6800 XT** | **6.38 s** | **13.03** | 10.34 | 1.26x |
| ROCm, RX 6800 XT | 7.35 s | 14.98 | 12.47 | 1.20x |
| CUDA, GTX 1660 SUPER | 13.91 s | 27.49 | 23.07 | 1.19x |
| Vulkan, GTX 1660 SUPER | 16.16 s | 30.61 | 24.29 | 1.26x |
| CPU, Ryzen 7 5700X, 4 threads | 64.56 s | 133.17 | 98.61 | 1.35x |
| CPU, Ryzen 7 5700X, 8 threads | 62.63 s | 123.56 | 90.79 | 1.36x |

**Which backend to prefer is a property of the card.** Vulkan beats ROCm by 13%
on the 6800 XT, CUDA beats Vulkan by 10% on the 1660 SUPER.

**The 0.6B is a memory choice, not a speed one.** It has 2.8x fewer parameters
and is a quarter faster on a GPU, because both models have 28 layers: the number
of dispatches per frame is the same and only each matmul shrinks. The code
predictor and the vocoder do not shrink at all.

Inside generation, Vulkan, 490 frames, a `-DQWEN3_TTS_TIMING=ON` build:

| stage | ms/frame |
|---|---|
| talker forward | 5.0 |
| code predictor | 6.1 |
| **generate, total** | **11.2** |

The vocoder adds 1.1 on the same card.

**Generation is the whole cost of a request**, and it is bound by dispatches and
syncs, not by bandwidth: about 2000 GPU dispatches a frame, none of them large.
Two measurements settled that. Three concurrent requests on the 6800 XT each
slow down by only 1.48x while throughput doubles, so one request leaves the card
half idle. And the 6800 XT beats the 1660 SUPER by 1.56x with 3.5x its
bandwidth. **So a win is usually a driver-overhead win: large on Vulkan, small
on CUDA, zero on the CPU. A/B it on every backend.**

## What is open

Short, because everything on it has been priced.

1. **The code predictor's `io`, ceiling 5.6%.** Fifteen logits readbacks a frame
   at 44 us each. Every cheap route is closed (see below). What is left is
   sampling on the device: an argsort over 2048 logits that can cost more than
   it saves, and the output stops being bit-identical.
2. **The talker's Q/K/V fusion on CUDA.** A win on Vulkan and ROCm, a measured
   1.6% loss on CUDA, where one 4096-row matmul lands on a slower kernel than
   three smaller ones. Nobody knows why.
3. **`code_pred.lm_head.*` ships F16** while the rest is Q8_0. Near-lossless to
   quantise, 30 MB of file, ~2% of the stage. Never done.
4. **The streaming vocoder's host round trip, never timed.** `stream_decode`
   copies its carried state to the host after every chunk and back before the
   next, and the KV part grows with the utterance. One timing line around the
   copies in `audio_tokenizer_decoder.cpp` settles it.

## What got it here

| change | worth | in the log |
|---|---|---|
| per-frame graphs built once, codebook rows gathered on the device, Q/K/V and gate/up fused into one matmul each | ROCm −25.7%, CUDA −10.2%, Vulkan generate −35.2% | [2026-08-31](history/optimization-log.md#generation-is-dispatch-bound-and-the-graph-was-rebuilt-every-frame-2026-08-31) |
| 200 ms of the server's own rounding removed | up to 0.2 s per request | [2026-08-27](history/optimization-log.md#the-server-added-200-ms-to-every-request--the-3-hiccup-2026-08-27) |
| voice prefix kept between requests | 60-110 ms per request on CUDA, ~50 on ROCm | [2026-08-26](history/optimization-log.md#per-voice-prefill-reuse) |
| transposed convolutions as matmul + `col2im_1d` | vocoder 1.7-4.5x faster | [2026-08-26](history/optimization-log.md#the-conv_transpose-experiment) |
| attention over the populated KV window only | talker step 29.5 → 18.0 ms | [2026-08-20](history/optimization-log.md#history-the-august-2026-sweep) |

The 2026-08-31 changes give byte-identical audio before and after, same seed and
voice, on four backends. That is the bar to reuse: nothing weaker says anything
about an autoregressive model.

### Per-voice prefill reuse

An ICL prompt is `[role + codec overlay] [reference transcript] [line to speak]
[reference codes]`. Attention is causal, so everything up to the end of the
transcript is the same for every request with that voice, and its KV is kept.
The reference codes sit behind the new text and must be recomputed: 60% of the
prompt is not reusable, which is why this is worth 60-110 ms and not more.

Two things are cached per voice, `QWEN3_TTS_PREFIX_CACHE` voices at most: the
assembled reference block, and the KV of the prompt's head. The head is
prefilled as its own chunk **even on a miss**. Otherwise the first request for a
voice would differ from the next ones in the last bits, and so in the audio.

### The conv_transpose experiment

`CONV_TRANSPOSE_1D` was half of the vocoder's time and never ran on a GPU: ggml
accepts it only with F32 weights and these are F16. Widening them made it run
and made CUDA 2.5x *slower*, because that kernel is poor. Writing the same
operation as `mul_mat` + `col2im_1d` beats it on every backend measured, keeps
the weights F16 and costs 34 MB. Output matches the op at 67 dB SNR.
`QWEN3_TTS_CONV_T_GEMM=0` brings the op back for comparison.

Against the reference PyTorch pipeline the vocoder is still about 1.6x behind
cuDNN on a 1660 SUPER (4.29 against 2.67 ms/frame), and generation was 5x ahead
when last compared, [2026-08-24](history/optimization-log.md#against-the-reference-pytorch-pipeline).
Re-run `scripts/bench_torch_vs_ggml.py` before quoting either.

## Tried and ruled out — do not redo

Numbers and reasoning for each are in the log.

**The per-frame loop:**

- **One fused graph for all 15 codebooks.** ~3% on CUDA, unusable on Vulkan.
- **Queueing the logits read behind the graph.** Noise on three backends.
- **Reading fewer bytes.** 256 bytes cost the same 44 us as 8 KB: the price is
  the command buffer, not the payload.
- **Logits straight into pinned host memory.** The backends refuse the buffer
  type.
- **Uploading a step's constant inputs once.** Wrong as well as useless:
  `ggml_gallocr` reuses an input's memory, and the second frame reads garbage.
- **A smaller `QWEN3_TTS_MAX_NODES`.** 0.5%, noise.
- **CUDA graphs.** Enabled and capturing, but the loop is not bound by launches
  there.

**The model:**

- **Fewer codebooks** (`--codebooks`). The *text* falls apart below 12, and 12
  saves 2.4% ([7](history/fixed-issues.md#7)).
- **A 4-bit code predictor.** 6.6% end to end, and Oleg heard it.
- **An F32 vocoder.** 11% slower with the vocoder on the CPU. Not the same thing
  as the F32 *accumulator* it does use ([14](history/fixed-issues.md#14)).
- **A shorter reference clip for throughput.** Saves ~290 ms of prefill, and the
  model then speaks longer for the same text. Choose the clip for its delivery.

**The vocoder:**

- **Bigger chunks.** Nothing above ~100 frames, and memory grows 15 MB a frame.
  Below that there is a cliff: 25 frames cost 42%. (The overlapped path uses 16
  on purpose, so that decoding starts early.)
- **Avoiding `im2col`.** It is a few per cent of decode.

## Two cards

**CUDA and ROCm cannot be linked into one binary**: the HIP backend compiles the
same `ggml-cuda` sources, and the symbols collide. `GGML_BACKEND_DL=ON` might
get around it and has not been tried. CUDA + Vulkan in one binary is fine.

**For batch work, run two servers, one per card, and split the text.** About
+65% throughput with no code, more than any change listed above. Splitting one
request across cards is a latency optimisation nobody has measured.

## Tracking speed across commits

`scripts/bench_speed.sh` measures one configuration and appends a row to
`benchmarks/speed.tsv`, which is committed: append, never tidy.

```
export TTS_MODEL=... TTS_VOCODER=...
scripts/bench_speed.sh --build build-cuda --label "CUDA 1660S" --env CUDA_VISIBLE_DEVICES=0
```

**Two rows compare honestly only if everything matches except the thing being
studied**: commit, `GGML_NATIVE`, `QWEN3_TTS_TIMING`, model, text and voice are
all in the row for that reason.

| what changed | compare |
|---|---|
| code only, same backend and weights | `median_s`, after checking that `audio_s` matches |
| backend, weight type, anything that changes the tokens | `ms_per_frame` |

What the protocol does, and why each part is there:

- **A warm server, first request discarded.** A cold one costs about double, and
  the CLI pays the cold price every time.
- **A fixed seed.** Wall time is mostly how much audio the model chose to make.
  Unpinned, that swings 15% from run to run and the seconds swing with it.
- **Nine requests, the median.** This machine throws occasional 30% outliers.
- **The produced duration is checked.** If the runs differ, the row is marked
  `VARIES`.
- **Whole-request wall time as the headline.** Never compare backends by the
  server's own generation ms/frame: the vocoder overlaps generation on CUDA,
  ROCm and Metal and not on Vulkan or the CPU, so it means two different things.
- **One voice, the repo's own** (`benchmarks/voice/`). Voices speak at different
  rates. With no voice at all, the same text varies by 45%.

`--docker IMAGE` measures an image instead of a build directory. That is a
different configuration: portable build, its own GPU driver.

`benchmarks/bench_ru.txt` is the default input; changing it starts a new series.
`speed-v1.tsv` is the series before this protocol and is **not comparable**.
Rows in `speed.tsv` before `f17d877` are rounded up to 200 ms by a server bug.

## Measurement notes

- **Never compare by RTF when the amount of audio can change.** RTF is time per
  second of output, so a model that talks longer looks faster.
- **Never use `--temperature 0` for a repeatable run.** Greedy decoding is
  unstable on this model and can run to the frame cap. Fix the seed.
- **If the spread inside a group is close to the gap between groups, write "no
  effect".** Two "wins" of 7% and 11% on one day were single-run noise.
- **A number that only lands on a round grid is measuring the harness.** That is
  how the 200 ms bug hid in plain sight.
- **Check what was said, not only how fast.** Transcribe the output: RMS and
  duration miss a model that has started talking nonsense.
- **Before comparing two build directories**: `grep GGML_NATIVE */CMakeCache.txt`.
