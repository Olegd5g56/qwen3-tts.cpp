# Quantisation

**This document's job:** which weight types this model can actually use, what
each costs, and why two of them break. It exists because the answer is not the
usual llama.cpp answer — this model's activations are extreme enough that the
choice of weight type decides whether it works at all, not just how well.

The experiments behind every claim here are in
[history/quantisation-experiments.md](history/quantisation-experiments.md); the bugs are #16, #18, #21 and #22 in
[known-issues.md](known-issues.md).

## The one fact everything follows from

The talker's activations are enormous, and the two model sizes put the peak in
different places:

| model | largest SwiGLU | where |
|---|---|---|
| 0.6B | **185587** | `cp_prefill.blk.2` — the code predictor |
| 1.7B | **9495** | `talker.blk.2` — the talker |

F16 tops out at **65504**. Everything below is a consequence of that collision.

Measure it with `QWEN3_TTS_PROBE_NUM=1` (see `src/op_profiler.h`), and measure
it **on both model sizes** — a magnitude from one says nothing about the other.

## What to use

| `--type` | works | notes |
|---|---|---|
| **`q8_0`** | everywhere | **the default.** Cheapest to be sure about. |
| `q4_k` | everywhere | **the 4-bit type to use** - chosen by ear over `q4_0`, twice. Cost: drops a word from a spoken decimal 44 times in 60, so prefer `q8_0` for text with numbers |
| `q5_k` `q6_k` | everywhere | the middle of the ladder |
| `bf16` | everywhere with VRAM | bit-identical to the checkpoint |
| `q4_0` | everywhere | **not built any more.** Equal to `q4_k` on words (it loses four-digit integers where `q4_k` loses decimals) and behind it by ear, twice. Still works if you want it |
| `q3_k` | everywhere, but | **slower than `q4_k` on CUDA** (29.5 vs 25.5 ms/frame) while being smaller. Nothing recommends it on NVIDIA |
| `q2_k` | **nowhere** | loads and speaks one sentence, then **runs away on a paragraph** - 924 frames with no end-of-speech, deterministically, on both GPUs. See [26](known-issues.md#26) |
| `f32` | everywhere | 2x bytes for nothing; no reason left to use it |
| `f16` | **nowhere** | accepted so #16 stays reproducible; warns |

K-quants need `qwen3-tts-quantize` (see below); the Python converter cannot
write them.

Every one of these quantises `talker.text_embd` — the Qwen vocabulary table,
36% of the file — and keeps the *other* embedding tables (`codec_embd`,
`codebook`) at the source type. See *Which tensors are left alone* below.

## How much each one throws away

`qwen3-tts-quantize --verify` reports `rms(dequantised - original) / rms(original)`
per tensor and averaged. It is scale-free, so it compares across tensors, types
and model sizes - and it is the **only** ranking of weight types available on
this model, for the reason given under *How to compare two types*.

| type | bits/weight | rel. rms error | 0.6B | 1.7B |
|---|---|---|---|---|
| `q8_0` | 8.5 | **0.55%** | 1003 MiB | 2067 MiB |
| `q6_k` | 6.56 | 1.81% | 809 MiB | 1649 MiB |
| `q5_k` | 5.5 | 3.68% | 703 MiB | 1420 MiB |
| `q4_k` | 4.5 | 7.26% | 604 MiB | 1204 MiB |
| `q4_0` | 4.5 | 8.82% | 604 MiB | 1204 MiB |
| `q3_k` | 3.44 | not measured | 498 MiB | 975 MiB |
| `q2_k` | 2.63 | not measured | 417 MiB | 799 MiB |

Errors measured 2026-08-25 against the bf16 files; the two model sizes agree to
the third decimal, so this is a property of the format, not of the model. Sizes
re-measured 2026-08-27 after `talker.text_embd` stopped being skipped - every
file is 12-41% smaller than the same row was before that.

`q3_k` and `q2_k` are listed for the sizes only. Do not build them: `q2_k` runs
away on any paragraph ([26](known-issues.md#26)) and `q3_k` is *slower* than `q4_k` on
CUDA while being smaller.

Two things fall out of it:

**Less weight error does not mean fewer mistakes.** `q4_k` has 17% less error
than `q4_0` at the same size, and still drops a word from a spoken decimal where
`q4_0` does not. The table ranks distortion, not behaviour.

**A better quant is nearly free in bytes here.** In a `q4_k` file 25% of the
0.6B and 19% of the 1.7B is still `codec_embd`, `codebook`, the norms and the
heads, which are never quantised - so squeezing the rest pays less than the bit
widths promise. `q4_k` -> `q6_k` costs 205 MiB on the 0.6B (+34%) and 445 MiB
on the 1.7B (+37%), and cuts the error fourfold.
The usual llama.cpp instinct - squeeze to 4 bits, the file is mostly weights -
pays worse on this model than it does on an LLM.

## How to compare two types

**Never by one clip each.** The talker is autoregressive: a changed last bit
changes one sampled token, and everything after it. Under greedy decoding one
sentence came out anywhere from 52 to 189 frames across the types, in no
sensible order. One clip per type compares two draws, not two types.

What works, each for its own question:

| question | tool |
|---|---|
| how much was thrown away | `qwen3-tts-quantize --verify` |
| is this change numerically neutral | `QWEN3_TTS_DUMP_PREFILL`. It can rule a change out, never clear it |
| are the words still right | `scripts/seed_sweep.py`: 20-60 seeds, transcribed and scored, with confidence intervals |
| does it still sound good | ears, over several seeds |
| is it still the same voice | nothing to ask: no weight type changes speaker similarity by more than the seed does |

Two traps in the word test. Screen the line on `bf16` first: a construct the
full-precision model already breaks cannot rank anything. And check how whisper
writes the answer before scoring it, or you score the judge.

## What the word tests found

1.7B, voice `ostro`, 60-120 seeds, 2026-08-27
([in full](history/quantisation-experiments.md#one-case-where-the-rms-ranking-inverts--and-what-that-costs-the-metric-above)):

| scored | `bf16` | `q4_0` | `q4_k` |
|---|---|---|---|
| `17,5` in a sentence | 113/120 | 108/120 | **12/60** |
| `3480` | 80/120 | **58/120** | 41/60 |
| `Шопенгауэра` | 49/60 | 34/60 | 37/60 |

- **Neither 4-bit type wins on words.** `q4_k` drops the integer part of a
  decimal, `q4_0` loses four-digit integers. An ear broke the tie, twice: `q4_k`.
- **`q8_0`, `q6_k` and `q5_k` read that decimal back 19-20 times in 20.** Use `q8_0` where numbers
  matter.
- **Numbers are unreliable at any precision.** Even `bf16` returns `3480` two
  times in three, and the 0.6B gets `17,5` right 7 times in 60.

## Which tensors are left alone

The converter and `qwen3-tts-quantize` keep norms, biases, output heads,
`codec_embd` and `codebook` at the source type, plus any row that is not a whole
number of blocks: 38 speaker-encoder convolutions, and more of them for
K-quants, whose rows must divide by 256 rather than 32.

`talker.text_embd` used to be on that list and is not any more. It is the Qwen
vocabulary, 594 MiB on the 1.7B, and quantising it cut the files by 12-41%. Its
own error is 25 times smaller than that of the model around it, and 1460
transcribed clips found no difference anywhere
([in full](history/quantisation-experiments.md#the-embedding-tables-are-36-of-the-file-and-one-of-them-is-now-quantised)).

`code_pred.codec_embd.*` is another 120 MiB and has **not** been through that
test. The code predictor is the one place where 4-bit was heard. Do not move it
without running the test.

## Speed depends on the backend

Per-frame cost with the prefill taken out, whole requests, 1.7B, 2026-08-27:

| | CUDA 1660S | ROCm 6800 XT | generation only, CPU 8 threads |
|---|---|---|---|
| `bf16` | 41.6 | 28.5 | 124.8 |
| `q8_0` | 29.8 | 20.3 | 65.0 |
| `q6_k` | 28.5 | 20.3 | 50.8 |
| `q5_k` | 26.5 | 20.9 | 42.0 |
| `q4_k` | 25.5 | 20.2 | 34.1 |
| `q4_0` | 25.4 | 19.3 | 35.9 |
| `q3_k` | **29.5** | 19.3 | — |

These predate the 2026-08-31 speedups: read the ratios, not the milliseconds.

- **On the CPU the weight type is the biggest lever there is**, nearly 2x from
  `q8_0` to `q4_k`. On NVIDIA it is ~15%, on AMD nothing.
- **Fewer bits is not automatically faster.** `q3_k` is slower than `q4_k` on
  CUDA, because what matters is whether the backend has a good kernel for it.
- `bf16` is for checking numerics against the checkpoint, not for running.

## Making one

The Python converter writes bf16; `qwen3-tts-quantize` does the rest.

```
scripts/convert_tts_to_gguf.py --type bf16 <hf-dir> model-bf16.gguf
qwen3-tts-quantize model-bf16.gguf model-q4_k.gguf q4_k --verify
```

Any input type works - each tensor is dequantised to F32 and requantised - but
feed it bf16 when you care, since that is a lossless start.

`--tensor-type SUBSTR=TYPE` overrides by name, which is the whole mechanism
behind an "Unsloth Dynamic" UD-Q4_K_XL: a normal GGUF whose tensors carry
different types. Theirs are chosen with an importance matrix from a calibration
run; ours by hand.

```
qwen3-tts-quantize in.gguf out.gguf q4_k --tensor-type ffn_down=q6_k --tensor-type attn_v=q6_k
```

A tensor named explicitly by `--tensor-type` is quantised even if the skip
list would otherwise keep it: the list is a blanket policy, naming a tensor is
the operator overriding it.

## Why F16 is not a safe default

In ggml the **weight type silently picks the activation type**. `vec_dot_type`
for `GGML_TYPE_F16` is F16 (`ggml-cpu.c:224`), so F16 weights drag the
activations through F16 too — and 185587 becomes inf. Quantised types cannot do
this: their scale is derived from the data per block, so they have no fixed
ceiling. **Q8_0 is safer than F16 here despite carrying less information.**

bf16 sidesteps it entirely: same 2 bytes, F32's exponent range. And the
checkpoints are bf16 on disk, so `--type bf16` copies bits rather than
converting them — verified bit-exact against the safetensors.

## Why 4-bit needs a scale, and where it lives

On CUDA and HIP a matmul whose weights use the DS4 or D2S6 layout packs its
activations as `block_q8_1`, which carries the block's **sum in F16**
(`ggml-common.h:263`) so the kernel can correct for those types' dequant offset.
The sum is over 32 values, so in the worst case an activation of 2047 already
overflows it — though what actually trips it here is simpler: the 0.6B's 185587
clears 65504 on its own, no summing needed.

Q8_0 uses the D4 layout, which has no sum field (`ggml-cuda/mmq.cuh:60`) — that
is the whole reason it is immune. The CPU is immune too: its `vec_dot_type` for
Q4_0 is `block_q8_0`, also sumless.

The fix is in `tts_transformer.cpp`: `ffn_down`'s input is divided by 128 and
the result multiplied back, gated on the weight type by
`needs_q8_1_activation_sum()`. The matmul is linear so the answer is unchanged;
128 is the smallest power of two that clears the worst case.

**It is not free.** `d` is F16 too, so scaling down pushes small blocks toward
subnormals. Frame 0 stays bit-identical; from frame 1 logits drift ~0.5% with
token ranking preserved — the same order as reduction-order noise. Against inf
on frame 0 that is not a real cost, which is why it is gated rather than
unconditional.

## Which types need the scale

`needs_q8_1_activation_sum()` in `tts_transformer.cpp` is a copy of
`mmq_get_q8_1_ds_layout()` in `ggml-cuda/mmq.cuh`. Keep it that way.

| type | `q8_1` layout | needs the scale? |
|---|---|---|
| Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, IQ1_S | DS4 | **yes** |
| Q2_K | D2S6 | **yes** |
| Q8_0, Q5_0, Q3_K, Q6_K, IQ2/3/4_*, MXFP4 | D4 | no |

**Q4_K survives without the scale today, and the gate stays on anyway.** Tested
2026-08-25 by disabling it: Q4_0 fails on frame 0 as expected, Q4_K does not, on
either model size and on a 157-token prefill. The reason is that CUDA has two
kernels and only one of them reads the field — `vec_dot_q4_K_q8_1` (the vector
path, `vecdotq.cuh:946`) takes `d` alone and rebuilds the sum in F32, while
`vec_dot_q4_K_q8_1_impl_mmq` (`mmq.cuh:552`) reads the F16 `s`. Which one runs
depends on batch size, and `ggml_cuda_mul_mat` tries MMVQ before MMQ
(`ggml-cuda.cu:1856`), so the one matmul that carries 185587 — the code
predictor's, at `ne11 = 2` — happens to take the safe path.

That is a property of today's ggml, not of the model. A submodule bump, a
different batch shape, or a wider code-predictor prefill flips it, and the
symptom is inf on frame 0 with nothing else to go on. 0.5% logit drift is the
right price for not having that mine in the tree.

## Recorded ear verdicts, most recent first

- **2026-08-27, after the 480-clip word test.** Oleg: "k звучит заметно
  лучше чем 0". Said with the transcription table in front of him, so it is a
  verdict about *sound*, not about the words — and it is the second time his
  ear has put `q4_0` last (see August, below). **This is the deciding call for
  what gets built:** `bf16`, `q8_0`, `q4_k`. Everything else on the ladder
  stays supported by the tool and stops being produced — any of it regenerates
  from a bf16 file in about a minute, so there is no reason to keep one.
- **2026-08-25, 1.7B, cloned Russian voice, one seed each.** Oleg's read:
  heavily seed-dependent; on that draw `q4_k` came out best of the six, with
  possibly weaker cloning fidelity than `q8_0`/`bf16` but correct stress
  placement throughout. The cloning half of that was then measured and is below
  the resolution of the metric.
- **August 2026, code predictor only.** `q4_0` coarsens fine acoustic detail
  and Oleg could hear it. Never retracted, and `q4_0` has the worst weight
  error of any type here.
