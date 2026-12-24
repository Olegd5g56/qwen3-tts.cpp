# Known issues

Running log of bugs and rough edges found while working on this fork. Entries
stay here until fixed or deliberately dismissed — the point is that nothing
found in passing gets lost.

Status: **open** (not fixed) / **fixed** / **mitigated** (symptom addressed,
root cause still there) / **wontfix**.

| # | Issue | Status |
|---|---|---|
| [1](#1) | Streaming decoder is not fully causal — `test_streaming_parity` fails | closed 2026-08-20 |
| [2](#2) | Voice cache is not invalidated across model variants | fixed 2026-08-20 |
| [3](#3) | `--temperature 0` degenerates | fixed 2026-08-20 (budget catches it, both front ends warn) |
| [4](#4) | Vendored ggml could not build against CUDA 13 | fixed (ggml 0.9.11 → 0.20.2) |
| [5](#5) | Two ggml Vulkan backend instances serialise on one device | worked around (pipeline gated to CUDA/Metal) |
| [6](#6) | Stale architecture numbers in `AGENTS.md` | fixed 2026-08-20 |
| [7](#7) | Codebook truncation breaks generation, not just fidelity | wontfix 2026-08-20 |
| [8](#8) | ggml Vulkan multi-add fusion is pathological on RADV / RDNA2 | upstream mesa regression in 26.1.x; gone in 26.2.1 and never in 25.0.7 (2026-08-27) |
| [9](#9) | ROCm is no longer the slow option on gfx1030 | resolved |
| [10](#10) | Why CUDA used to measure slower than Vulkan | explained; fixed by the KV window |
| [11](#11) | Generation does not stop — runs to the 6144-frame cap on long text | mitigated (guard + retry); root cause is upstream and unfixed |
| [12](#12) | Frame budget counted a digit as a letter | fixed 2026-08-20 |
| [13](#13) | The vocoder never ran on the GPU | fixed 2026-08-24 |
| [14](#14) | GPU vocoder accumulated the whole conv tower in F16 | fixed 2026-08-24 |
| [15](#15) | Voice cloning spent 40 s in a hand-rolled O(n²) DFT | fixed 2026-08-24 |
| [16](#16) | An F16 talker runs away every time; Q8_0 and F32 do not | fixed 2026-08-25 (bf16 added) |
| [17](#17) | A vocoder OOM segfaults instead of failing — upstream ggml | fixed locally 2026-08-24; upstreaming deliberately deferred |
| [18](#18) | The converter's default output type is the one that does not work | fixed 2026-08-25 |
| [19](#19) | Nothing checks the vocoder's output for non-finite samples | fixed 2026-08-25 |
| [20](#20) | The decoder tests cannot run — their reference dumps are not in the repo | fixed 2026-08-26 (test deleted, not repaired) |
| [21](#21) | 4-bit: `q4_k` never worked at all, and `q4_0` broke on GPU | fixed 2026-08-25 |
| [22](#22) | A 1.7B bf16 talker does not fit on a 6 GB card | open 2026-08-25 |
| [23](#23) | A 60 s reference clip paired with an 8 s transcript | fixed 2026-08-26 (clip deleted) |
| [24](#24) | Material inherited from before the fork | fixed 2026-08-26 (swept) |
| [25](#25) | `Dockerfile.vulkan` does not build — ggml now needs SPIRV-Headers | fixed 2026-08-27 |
| [26](#26) | `q2_k` runs away on any paragraph — no end-of-speech, hits the frame budget | open 2026-08-27 |
| [27](#27) | The server rounded every request up to a multiple of 200 ms | fixed 2026-08-27 |
| [28](#28) | The Vulkan server aborts warming any voice — `ggml-vulkan` assert in the speaker encoder | fixed 2026-08-31 |
| [29](#29) | Streamed audio differed from one-shot — the test was wrong, not the code | fixed 2026-08-31 |
| [30](#30) | Vulkan on NVIDIA died on the first frame — an index view four bytes in | fixed 2026-08-31 |
| [31](#31) | `QWEN3_TTS_FORCE_CPU=1` could not clone a voice — #28 again, other end | fixed 2026-08-31 |
| [32](#32) | Live streams bypassed `--max-queue` and ran for clients that had already left | fixed 2026-12-24 |
| [33](#33) | A field of the wrong type was a 500 with an empty body | fixed 2026-12-24 |
| [34](#34) | The server ignored SIGTERM as PID 1, so `docker stop` had to kill it | fixed 2026-12-24 |
| [35](#35) | Reference clips were resampled by linear interpolation, with no low-pass | fixed 2026-12-24 |
| [36](#36) | Everything that touched a voice waited for the whole library to warm up | fixed 2026-12-24 |
| [—](#rough-edges) | Open rough edges (sampler duplication, env sprawl, no 429, C ABI lag, …) | open |

---

<a id="1"></a>
## 1. Streaming decoder is not fully causal — `test_streaming_parity` fails

**Status:** closed 2026-08-20 — not a bug; the test asked the wrong question
**Severity:** none (was: correctness)

`decode(32)` did not reproduce the first 32 frames of `decode(64)` — max-abs
6.096e-03 against a 1e-4 tolerance — which looked like tail/overlap state
depending on future frames. It is not.

- **Repeatability**: same input twice, `0.000e+00`. Nothing is jitter.
- **Decisive**: decode 64 frames, then 64 again with only `codes[32:]` changed
  — the prefix is **bit-identical**, at every length from 64 to 512.
- **Length sweep**: `decode(N/2)` vs `decode(N)` is zero everywhere *except*
  `N/2` in [32, 64]. The step is between 63 and 64 frames exactly.
- **Kernel swap**: replacing `ggml_flash_attn_ext` with explicit
  mul_mat/soft_max/mul_mat moves the failing lengths to 8/32/66/96 and changes
  the magnitudes. A structural leak would not care which kernel runs.

**Cause:** attention sums over the keys in an order set by how the kernel
blocks the row, so the sequence length changes the last bits; four
transposed-conv stages with snake activations amplify that to ~1e-3.

**The tell, reusable as a diagnostic:** the difference always starts at sample
1365 — exactly one frame. Frame 0 is bit-exact because its softmax has a single
term, and one term sums the same way in any order. Frame 1 is the first with
two. No state leak produces that boundary.

**Magnitude:** chunked vs one-shot is a steady **-55 dB** below the signal on
random codes (off-distribution, amplifies more); real speech is ~-67 dB. A
floor, not a drift.

The test now gates on the future-change comparison (must be bit-exact), judges
streaming against one-shot on error energy relative to the signal (-45 dB) plus
a peak-relative click gate, and reports repeatability. Reproduce:

```bash
QWEN3_TTS_TEST_VOCODER=/path/to/tokenizer.gguf ctest --test-dir build -R streaming
```

---

<a id="2"></a>
## 2. Voice cache is not invalidated across model variants

**Status:** fixed 2026-08-20
**Severity:** usability

Speaker embeddings are as wide as the talker's `hidden_size` (0.6B 1024, 1.7B
2048), but `cache.bin` was validated only against mtimes and the format
version — not the model that wrote it. Pointing the other variant at the
library failed every synth, with no way out but deleting every `cache.bin` by
hand.

`hdr.embedding_n` was already in the header; nothing read it. The old note
claimed the check needed the model loaded — wrong: the server already
snapshots `has_speaker_encoder` at load, so `VoiceStore` takes the width the
same way and `read_cache` compares a plain integer.

A mismatch is reported as *staleness*, so it falls into the existing re-encode
path. Every cache rejection now logs its reason.

**Cost of a switch:** the whole library re-encodes, ~10 s per voice (14 voices,
CUDA: 150 s). That is the audio tokenizer's conv encoder — the same conv1d wall
as the vocoder.

Per-width filenames (`cache-1024.bin` / `cache-2048.bin`) would make switching
free. Not done: switching is rare and one file per voice is simpler.

---

<a id="3"></a>
## 3. `--temperature 0` degenerates

**Status:** fixed 2026-08-20 (budget catches it, both front ends warn)
**Severity:** usability / trap

Greedy decoding is unstable on this model: it frequently runs to the cap and
emits near-silence. Independent of backend, reproduced on the pre-sweep binary.

Why it is worse than on a text LLM: the chosen codebook embeddings are summed
back into the talker's next step embedding, so the model listens to itself.
Without sampling noise, a state whose best continuation is "what I just did"
is mathematically inescapable — and near-silence is exactly such a state,
because the most predictable continuation of silence is more silence. Combined
with a weak EOS (#11), it never stops.

**Fixed as a trap, not as a mode.** The frame budget bounds the damage when it
degenerates, and both front ends warn on `temperature 0`, pointing at a low
temperature with a fixed seed for repeatable output. It does not fail every
greedy run — a short line often completes normally (verified: 36 frames, 200).
The failure is input- and seed-dependent, which is what made it confusing.

---

<a id="4"></a>
## 4. Vendored ggml could not build against CUDA 13

**Status:** fixed (ggml 0.9.11 → 0.20.2)
**Found:** 2026-08-19

`ggml/src/ggml-cuda/argsort.cu` gates `cuda::make_strided_iterator` on
`CCCL_MAJOR_VERSION >= 3 && CCCL_MINOR_VERSION >= 1`, which is true on CUDA
13.3 while the symbol is not actually available:

```
error: namespace "cuda" has no member "make_strided_iterator"
```

The CUDA backend therefore cannot be built against a current CUDA toolkit.
Resolved by moving the submodule to 0.20.2.

Note this is a *today* fact, not the history: this revision builds fine with
CUDA 12.x, which is what was installed when the fork's original CUDA
measurements were taken. The reason CUDA measured slower back then is issue
#10, not a broken build.

---

<a id="5"></a>
## 5. Two ggml Vulkan backend instances serialise on one device

**Status:** worked around (pipeline gated to CUDA/Metal)
**Found:** 2026-08-19
**Severity:** upstream behaviour, not a bug in this repo

Running the transformer and the vocoder from two threads, each owning its own
`ggml_backend_t` on the same Vulkan device, does not overlap — it collapses.
A 4-second line that takes ~2.5 s sequentially did not finish in 10 minutes.
The same arrangement on CUDA gives a 1.4x end-to-end win.

Worked around by enabling `decode_pipeline` only on CUDA/Metal
(`QWEN3_TTS_PIPELINE=1/0` overrides). Worth revisiting if ggml-vulkan grows
proper multi-queue support — the AMD card would benefit most.

**Coexistence is fine; only concurrency collapses.** Since 2026-08-24 the
decoder always takes its own backend instance (#13's follow-up), so two Vulkan
instances now exist on every run. That is harmless because the pipeline gate
keeps them from running at the same time — verified end to end on both RADV and
Nvidia's Vulkan driver, plus `streaming_parity_test`, which passes at −62.4 dB.

---

<a id="6"></a>
## 6. Stale architecture numbers in `AGENTS.md`

**Status:** fixed 2026-08-20
**Found:** 2026-08-19
**Severity:** docs

The "Model Architecture" section described the talker as "28-layer Qwen2 (1024
hidden ...)" — true only for the 0.6B. The 1.7B is `hidden_size=2048`,
`n_layers=28`, FFN 6144.

Worse, the code predictor was described as "same attention config" as the
talker. It is not: `code_predictor.embedding_length` is **1024 on both
variants**. That is the structural reason the 0.6B is not proportionally faster
end to end — the code predictor and the vocoder cost the same on both, only the
talker shrinks (see `optimization.md`).

Numbers now read off the ggufs directly, with the metadata keys listed so the
next person checks rather than trusts.

The prefill-embedding and special-token sections below it turned out to be
**correct** — verified against `build_prefill_graph()` and `tts_transformer.h`.
Added the two prefill variations they omitted (`nothink` path, ICL assembly)
and the missing language ids.

---

<a id="7"></a>
## 7. Codebook truncation breaks generation, not just fidelity

**Status:** wontfix 2026-08-20 — the dial works, the payoff does not justify it
**Severity:** design finding

`--codebooks N` truncates the RVQ chain and does cut the code predictor
proportionally (14.6 → 11.0 → 7.1 → 3.2 ms/frame at 16/12/8/4). The problem is
what it does to the *text*:

| codebooks | ASR of the output | audio length (43 s expected) |
|---|---|---|
| 16 | clean | 43.0 s |
| 12 | clean | 41.5 s |
| 8 | "беседно исчез 3-звучая иностранный пацан ик…" | 58.2 s |
| 4 | "из частной психиатрической клиники — personal Aloysius Sab!!!" | 48.6 s |

**Why**: every predicted codebook's embedding is summed back into the talker's
next step embedding. Zeroing the tail feeds the talker an input it never saw in
training, it drifts out of distribution, and the *text* degrades — a language
model failure, not a codec one.

**Measured ceiling** (0.6B, CUDA, pipeline on, 461-char line, fixed seed), per
frame because the two produce different amounts of audio:

| codebooks | code predictor | frames | total | per frame |
|---|---|---|---|---|
| 16 | 13.2 ms/frame | 313 | 20 459 ms | 65.4 ms |
| 12 | 9.7 ms/frame | 338 | 21 569 ms | 63.8 ms |

The predictor gets 3.5 ms/frame cheaper but **2 ms never reaches the clock** —
the generate/decode overlap was already hiding it. Net **2.4%** at the last
usable setting.

Making it work below 12 would need the talker fed something in-distribution for
the dropped codebooks (a learned or averaged placeholder, not zero).
Unvalidated, worth maybe 5%, and the vocoder is the wall anyway. Flag stays as
a research knob.

---

<a id="8"></a>
## 8. ggml Vulkan multi-add fusion is pathological on RADV / RDNA2

**Status:** worked around (env var), upstream bug
**Found:** 2026-08-19
**Severity:** major performance regression on AMD

Moving to ggml 0.20.2 made the Vulkan backend **3.3x slower on an RX 6800 XT**
(RADV, gfx1030) — and only there. Long clip, same input:

| build | RTF |
|---|---|
| ggml 0.9.11 (old) | 0.672 |
| ggml 0.20.2 | **2.203** |
| ggml 0.20.2 + `GGML_VK_DISABLE_FUSION=1` | 0.674 |
| ggml 0.20.2 + `GGML_VK_DISABLE_MULTI_ADD=1` | **0.649** |

So it is specifically the multi-add fusion, and disabling just that is enough —
it even edges out the old version. The vocoder sums 15 residual codebook
projections as a chain of `ggml_add` over very large tensors
(192000 x 96), which is exactly the pattern that fusion targets.

Not reproducible on NVIDIA's Vulkan driver (GTX 1660 SUPER: 6963 ms vs 6901 ms,
i.e. noise), so this is a RADV/RDNA2 path.

**Workaround:** `GGML_VK_DISABLE_MULTI_ADD=1` whenever the Vulkan backend runs
on an AMD card. Set in `Dockerfile.vulkan`. Harmless on NVIDIA.

**Worth reporting upstream** with the shape/dtype of the add chain.

### 2026-08-27: no longer reproduces here, and the workaround is now a no-op

Re-measured on Mesa 26.2.1 (RADV, api 1.4.354) under the pinned-seed protocol,
RX 6800 XT, `bench_ru.txt`, medians of 9. All three rows produced 43.28 s of
audio, so they are timing the same work:

| Vulkan fusion | median | ms/frame |
|---|---|---|
| as shipped | 10.21 s | 19.659 |
| `GGML_VK_DISABLE_MULTI_ADD=1` | 10.21 s | 19.659 |
| `GGML_VK_DISABLE_FUSION=1` | 11.21 s | **21.584** |

Disabling multi-add changes nothing to three decimal places. Disabling *all*
fusion costs 10%, so fusion is very much running and earning its keep — it is
specifically the multi-add pathology that is gone. The 3.3x is not there any
more, and Vulkan is now the fastest per-frame configuration on this machine
(19.66 ms/frame against ROCm's 20.31).

### And it is not the host's new Mesa, because the image's old Mesa agrees

The first version of this note said the env var stays because "an image does
not get to assume the host's Mesa is this new". That reasoning was untested —
nobody had ever run this measurement inside the container, where the userspace
Vulkan driver is Debian's, not the host's:

| | Mesa |
|---|---|
| host (Arch) | 26.2.1 |
| `qwen3-tts:vulkan` (debian:trixie-slim) | **25.0.7** |

Same three rows, run against the image with `bench_speed.sh --docker`, all
producing 42.48 s of audio:

| Vulkan fusion | median | ms/frame |
|---|---|---|
| as shipped (workaround unset) | 10.41 s | 20.421 |
| as deployed (`GGML_VK_DISABLE_MULTI_ADD=1`) | 10.41 s | 20.421 |
| `GGML_VK_DISABLE_FUSION=1` | 11.41 s | 22.383 |

Identical to three decimals on a Mesa a major version older, with the same 10%
still riding on fusion as a whole. **The multi-add pathology is gone on both
drivers available here.**

### It was a Mesa regression, not our graph

An earlier version of this note guessed the vocoder rewrite (`f775bbf`) had
removed the fused pattern. That guess is **wrong**, and it was wrong in a way
worth recording: both measurements above run current code, so "two drivers
agree" says nothing at all about whether the driver or the graph changed.

The chain #8 blamed is still there, untouched:

```
src/audio_tokenizer_decoder.cpp:1108
    rest_proj_2d = ggml_add(ctx0, rest_proj_2d, cb_proj_2d);   // per codebook
```

`git diff f775bbf^ f775bbf` does not touch it — that commit rewrote
conv_transpose, a different part of the decoder. So there is no mechanism by
which our code removed the pattern.

What did change is the driver, and `/var/log/pacman.log` dates it exactly:

| date | mesa on this host |
|---|---|
| 2026-08-15 | 26.1.7 |
| **2026-08-19 — #8 found here** | **26.1.7** |
| 2026-08-22 | 26.1.8 |
| 2026-08-23 | 26.2.1 |

The pathology was seen on **26.1.7**, and is absent on 26.2.1 (this host) and
on 25.0.7 (the image). A regression that landed in the 26.1 series and was
fixed by 26.2 fits every observation; nothing in our tree does.

**Still unresolved:** #13 says the vocoder was not reaching the GPU until
2026-08-24, which sits badly with a Vulkan fusion over vocoder tensors mattering
on 2026-08-19. Either #13's title is broader than its finding, or the fused
chain #8 hit was somewhere other than the vocoder. Nobody has checked.

**The env var stays in `Dockerfile.vulkan`** — measured free on both drivers,
and it still covers a driver neither of these represents. Status stays "worked
around" rather than "fixed": nothing was fixed *here*, it stopped reproducing.

Note what the flag actually does, because it is a trap for anyone measuring it:
ggml tests these switches with `getenv(...) != nullptr`, so
`GGML_VK_DISABLE_MULTI_ADD=0` disables multi-add exactly as `=1` does. The only
way to measure the image without its own workaround is to unset the variable —
`bench_speed.sh --unset-env` exists for that.

---

<a id="9"></a>
## 9. ROCm is no longer the slow option on gfx1030

**Status:** resolved — recommendation changed
**Found:** 2026-08-19

The old measurement (HIP 1:43 vs Vulkan 0:45 on the same utterance) is stale.
With ROCm 7.2.4 and ggml 0.20.2 on the RX 6800 XT:

| backend | RTF |
|---|---|
| Vulkan, old ggml (what the fork shipped) | 0.672 |
| Vulkan, new ggml + `DISABLE_MULTI_ADD` | 0.649 |
| ROCm/HIP | 0.673 |
| **ROCm/HIP + generate/decode overlap** | **0.530** |

HIP has caught up with Vulkan on raw throughput, and unlike Vulkan it supports
overlapping the vocoder with generation (it is the CUDA code path, hipified, so
each backend instance gets its own stream). That overlap is what puts it ahead.
Arch's rocBLAS ships Tensile kernels for gfx1030, so GEMM is not on a generic
fallback despite AMD having dropped the card from official support.

**Recommendation for AMD: build HIP, not Vulkan.**

---

<a id="10"></a>
## 10. Why CUDA used to measure slower than Vulkan

**Status:** explained; fixed by the KV window
**Found:** 2026-08-19

The fork carried the belief that CUDA was much slower than Vulkan on the
1660 SUPER. The measurement was real; the cause was the KV-window bug (#see
`optimization.md`), which hurt CUDA more than Vulkan:

| build | generate |
|---|---|
| Vulkan, ggml 0.9.11 — the original baseline | 38.3 ms/frame |
| CUDA, before the KV window fix | 45.6 ms/frame |
| CUDA, after the KV window fix | 31.5 ms/frame |

Running attention over the whole 6413-row cache instead of the ~260 populated
rows degraded CUDA's flash-attention path (huge n_kv, single query) more than
Vulkan's. Fixing the window reversed the ranking. The backend was never broken
or unexercised — it was doing 25x the necessary attention work and handling
that waste worse than the other backend did.


---

<a id="11"></a>
## 11. Generation does not stop — runs to the 6144-frame cap on long text

**Status:** mitigated (guard + retry); root cause is upstream and unfixed
**Found:** 2026-08-19
**Severity:** availability (a request occupies the model for ~5 minutes)

The decode loop has exactly one stop condition (`tts_transformer.cpp:3083`):

```cpp
if (next_token == cfg.codec_eos_id) break;
```

There is no fallback. If the sampler never draws EOS, the loop runs to
`max_len` = `MAX_AUDIO_TOKENS` = 6144 frames = **491 s of audio**, which is
~5 min of GPU time on the 1660 SUPER and ~8 min on slower paths.

**Reproducer** (**stale — see below**): `ward_max.txt` (4067 chars) + 1.7B Base +
voice `ostro`, `--seed 6`. Rate over a seed sweep:

| text | chars | seeds | runaways |
|---|---|---|---|
| `ward.txt` | 727 | 40 | **0** |
| `ward_max.txt` | 4067 | 15 | **1** (seed 6) |

Length is the trigger, not the wording — the failure needs a long generation
to occur at all.

**The seed-6 reproducer no longer reproduces (checked 2026-08-25).** It now
ends normally at 2851 frames, inside the healthy 2701–3088 band. Two things
moved under it, both after this entry was written:

- `f569cb0` (*attend only to the populated KV window*, 19 Aug) changed the
  attention reduction order. Its own message says greedy decoding "can take a
  different (equally valid) path" — so a seed no longer lands on the same
  token trajectory it did when this was filed.
- The `ostro` voice cache (`cache.bin`) was regenerated on 24 Aug, which
  changes the speaker embedding the generation starts from.

The bug is not fixed — its reproducer is. Do not read a clean seed 6 as
evidence that #11 is gone; find a fresh runaway by sweeping seeds instead. And
treat *any* recorded seed here as valid only against the commit that recorded
it: sampling follows the reduction order, so a perf change to attention
reshuffles which seeds fail.

**Fresh reproducer** (valid against `ba68c83`, and only against it — see the
warning above): same text, model and voice, **`--seed 20`**. Sweep of seeds
7–21 on 2026-08-25:

| | frames |
|---|---|
| 14 healthy seeds | 2684–3132 |
| **seed 20** | **5820 = the budget (runaway)** |

One runaway in 15 seeds — the same 1-in-15 rate this entry recorded on 19 Aug,
so nothing about the failure's frequency has changed, only which seed hits it.

**It is not a numerical blowup (settled 2026-08-25).** The non-finite logit
guard from `06cd5fc` checked the talker's and the code predictor's logits on
every one of seed 20's 5820 frames and never fired. Combined with the F16 KV
cache having a 460x margin (K/V peak at 141.7 against a 65504 ceiling), the
overflow mechanism behind #16 is ruled out here.

Note what that does and does not say: it rules out inf/NaN — the overflow class
— not gradual precision loss that stays finite. But it does close the specific
question of whether #11 is #16 wearing a different hat. It is not, and the two
never looked alike: #16 is noise from the first second, #11 speaks the whole
text correctly and only then wanders.

**What the failure actually looks like** (not what was first assumed):

- The model reads the whole text correctly. ASR at 200 s is clean and matches
  the script; normal runs for this text end at 2701–3088 frames (216–247 s),
  and the runaway's speech ends in the same place.
- After that, output drops ~6 dB and stays there for the remaining 260 s.
  ASR returns Whisper's silence hallucination ("Субтитры создавал ..."), i.e.
  it is not speech.
- It is **not** a repeating loop. Autocorrelation of the 100 ms RMS envelope
  over 300–480 s peaks at 0.09 — noise. A phrase-repetition detector would
  not catch this.
- Character of the garbage vs. real speech: RMS -25.9 vs -19.6 dB, crest
  22.1 vs 15.2 dB, zero crossings 3776 vs 2810 /s. Sparse clicks and hiss,
  same peak level, much lower energy.

**Useful empirical constant:** frame count scales tightly with input length,
~**0.70 frames per character** of Russian text (727 chars → 508 frames;
4067 chars → ~2890 frames average). Good enough to derive a per-request
budget instead of the global 6144.

**Ruled out: the repetition penalty.** Re-running the same 15 seeds with
`--repetition-penalty 1.0` gave the same 1-in-15 rate (a different seed failed,
as expected from a different sampling stream). Separately worth knowing: the
penalty at `tts_transformer.cpp:3033` is applied over *every* CB0 token
generated so far, where HuggingFace uses a sliding window — on a 3000-frame
generation that flattens a large part of the codec vocabulary. A correctness
nit, not this bug.

**Ruled out: mixed script.** Upstream #318 blames Latin/digits inside another
script. 60 runs here across plain Russian / Latin proper nouns / digits / all
mixed, 12 seeds each: zero runaways. See #12 — that hunt found a bug in our
guard instead.

**Upstream:** this is a known defect of the model, not of this fork.
[QwenLM/Qwen3-TTS#118](https://github.com/QwenLM/Qwen3-TTS/issues/118) reports
the same symptom on 1.7B-Base and 0.6B-Base at default sampling, estimates
~0.5% of calls (1 in 200), finds no pattern in the triggering inputs, and was
closed as "not planned".
[Discussion #211](https://github.com/QwenLM/Qwen3-TTS/discussions/211) adds the
conditions that make it more likely — long input, reference audio over 20–30 s,
no explicit token cap — and describes the same truncated-ending symptom.
[#318](https://github.com/QwenLM/Qwen3-TTS/issues/318) is the extreme case:
mixed-script input (Thai with stray Latin/Cyrillic) hung 27 of 30 samples. The
recommendation everywhere is the same: cap the token count from a plausible
speech duration. So a guard on our side is the only available fix.

**What was done:**

1. `audio_token_budget()` (`qwen3_tts.h`) derives a per-request frame budget
   from the input: 1.4 frames per character, 8 per codepoint that is spoken as
   a whole word (digits, Han, kana, hangul — see #12), plus 128 frames of
   slack, clamped to `MAX_AUDIO_TOKENS`. Roughly 1.8x the
   worst case measured, because a false positive on a legitimately slow voice
   would be worse than a rare runaway running longer.
   `QWEN3_TTS_FRAME_BUDGET=0` disables it.
2. `tts_result::hit_token_budget` reports a generation that stopped on the
   budget rather than on EOS. That audio is not usable — the tail is noise and
   the end of the text is missing — so it is never reported as success.
3. The server retries once with a fresh sampling stream, then returns 500 with
   an explicit message. Live streaming cannot retry (bytes are already on the
   wire) and only logs a warning.
4. The CLI reports and exits non-zero; it deliberately does not retry, so the
   failure rate stays visible.

Measured effect on a 70-char line: budget 226 frames instead of 6144, so a
runaway costs ~9 s instead of ~5 min. On a 4067-char line the budget is 5821
frames — barely under the global cap, so there the retry is the whole fix.

**Side benefit:** the KV cache is sized from the budget
(`n_ctx = prefill + budget + 8`), so a short request now allocates n_ctx 494
instead of 6412 — most of a gigabyte of VRAM that a co-resident game gets to
keep.

**Still open:** the guard is length-based, so it fires late on long input. A
level-based detector would catch the collapse ~250 s in instead of ~466 s (the
runaway drops ~6 dB and stays there), but it only works where the vocoder runs
concurrently with generation — CUDA and ROCm, not Vulkan. Not implemented.

---

<a id="12"></a>
## 12. Frame budget counted a digit as a letter

**Status:** fixed 2026-08-20
**Severity:** correctness (rejected valid input)

The #11 guard budgeted 1.4 frames per letter, 8 per CJK codepoint. Digits fell
in the letter bucket. They should not: `25` is two characters spoken "двадцать
пять", the same way one han character is spoken as a whole word.

Measured on Russian NPC lines, 1.7B, cloned voice, 12 seeds each:

| line | chars | digits | frames | budget used |
|---|---|---|---|---|
| plain Russian | 145 | 0 | 103 | 31% |
| + Latin proper nouns | 161 | 0 | 114 | 32% |
| + a few numbers | 140 | 7 | 112 | 35% |
| Latin and numbers | 163 | 6 | 136 | 38% |
| inventory list | 159 | 27 | 224 | **64%** |

A letter costs 0.71 frames, a digit 2.5–4.8 — under-counted about fourfold.

**Not theoretical.** `Опись склада: 12, 47, 8, 56, ...` (171 chars, 78 digits)
got a 367-frame budget and needed 370–394: two of three seeds were cut off
mid-list and returned a 500. Fixed by moving digits (ASCII and Arabic-Indic)
into the CJK class; the line now budgets 882 and completes on all three seeds.
**Text without digits is unaffected by a single frame.**

Found while checking upstream #318's claim that mixed script raises the runaway
risk. It does not — zero runaways in 60 runs. The bug was ours.

---

---

<a id="13"></a>
## 13. The vocoder never ran on the GPU

**Status:** fixed 2026-08-24
**Found:** 2026-08-24
**Severity:** performance (3x on the dominant stage), and it invalidated the
profile everything else was planned around

`AudioTokenizerDecoder::load_model` asked for its weight buffer with
`GGML_BACKEND_DEVICE_TYPE_IGPU` alone (`audio_tokenizer_decoder.cpp:289`,
introduced upstream in `87a169b`). `load_tensor_data_from_file` had no ladder:
if the exact device class was missing it fell straight to the CPU. There is no
integrated GPU on a desktop with a discrete card, so the vocoder weights landed
in a CPU buffer — and `ggml_backend_sched` pins a node to the buffer its weights
live in, so **the entire vocoder graph ran on the CPU** while the log cheerfully
reported `AudioTokenizerDecoder backend: CUDA0`.

The tell was there all along and was misread as evidence of a GPU limit: the
vocoder took the same time on cards that differ 4x in compute, and reached
"12% of FP32 peak". Neither card was doing the work.

**Reproducer** (before the fix), CUDA build, 61 frames:

| `TTS_THREADS` | decode |
|---|---|
| 1 | 28 301 ms |
| 8 | 5 619 ms |

A 5x swing from CPU thread count is not something a GPU does.
`GGML_SCHED_DEBUG=2` confirmed it: `IM2COL`, `SIN`, `CONCAT`,
`CONV_TRANSPOSE_1D` and every `MUL_MAT` of the vocoder graph assigned to CPU.

**Fixed** by giving `load_tensor_data_from_file` the same IGPU → GPU → ACCEL →
CPU ladder `init_preferred_backend` already used, and honouring
`QWEN3_TTS_FORCE_CPU` there.

Two things surfaced only once the graph was actually on the GPU:

- **ICL warm-up had to be chunked.** It fed all ~150 reference frames to
  `stream_decode` in one call; that graph's im2col intermediates ask for
  ~1.5 GiB, which will not allocate next to the talker. It now uses the same
  batch the live path does. `stream_decode` is incremental and appends, so
  only the working set changed.
- **F16 accumulation** — see #14.

**Numbers** (RX 6800 XT, same seed, 68 frames both runs, `QWEN3_TTS_PIPELINE=0`):

| vocoder | decode |
|---|---|
| CPU (before) | 6 754 ms |
| GPU (after) | 1 979 ms |

`docs/ggml-notes.md` was rewritten: its conv1d section was built on the
mis-attributed profile above.

---

<a id="14"></a>
## 14. GPU vocoder accumulated the whole conv tower in F16

**Status:** fixed 2026-08-24
**Severity:** correctness (30 dB of accuracy, failed streaming parity)

Fixing #13 made `streaming_parity_test` fail. Every matmul in the vocoder has an
F16 left-hand side — `ggml_conv_1d` lowers to im2col + `mul_mat` and keeps the
im2col in F16, and the pre-transformer's weights are F16 in the GGUF. With an
F16 `src0` the CUDA/HIP backends select `CUBLAS_COMPUTE_16F`
(`ggml-cuda.cu:1394`), so a 25-layer convolution tower accumulates in half
precision.

This is not streaming-specific: the *one-shot* GPU decode already diverges from
the CPU reference. Same codes, dumped and compared outside the process
(`test_streaming_parity --dump`):

| backend | one-shot vs CPU | streaming vs one-shot |
|---|---|---|
| CPU | — | −55.5 dB (pass) |
| CUDA, F16 accum | 32.3 dB SNR | −30.0 dB (**fail**) |
| ROCm, F16 accum | 22.4 dB SNR | −24.8 dB (**fail**) |
| CUDA, F32 accum | 51.6 dB SNR | −50.0 dB (pass) |
| ROCm, F32 accum | 53.0 dB SNR | −61.3 dB (pass) |

Worst single sample before the fix: CPU `0.2278` vs ROCm `0.0048`. Not rounding.

**Fixed** by walking the finished vocoder graph and marking every `MUL_MAT`
`GGML_PREC_F32` (`force_f32_matmuls`, `audio_tokenizer_decoder.cpp`). Scoped to
this graph on purpose — F16 accumulation is the right default for the talker.
`GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32` reproduces the same effect process-wide and
was how the cause was isolated.

**It is also faster.** On a 1660 SUPER (Turing TU116, no tensor cores) F16 GEMM
buys nothing and the F32 path is better optimised: decode 4 089 ms → 2 729 ms.
Do not assume this trade costs speed without measuring it on the target card.

**Ruled out:** the individual kernels. `test-backend-ops` passes for `IM2COL`,
`CONV_TRANSPOSE_1D`, `SIN`, `CONCAT`, `SQR` and `EXP` on ROCm — the ops are
correct, the accumulator type was not.

---

<a id="15"></a>
## 15. Voice cloning spent 40 s in a hand-rolled O(n²) DFT

**Status:** fixed 2026-08-24
**Severity:** performance (61x on the encode stage)

`compute_mel_spectrogram` in the speaker encoder called `compute_dft`, a naive
O(n²) transform with `cosf`/`sinf` in the inner loop, single-threaded. With
`n_fft = 1024`, hop 256 and a 60 s reference that is ~5600 frames x ~1M
iterations x 2 transcendentals: **~12 billion trig calls**.

It was mistaken for a backend problem at first. It is not: the giveaway is that
it did **not** scale with `TTS_THREADS` (41 s at 1 thread, 40 s at 8), which no
ggml CPU graph does. It was plain scalar C++ that no backend would ever touch.

Replaced with an iterative radix-2 Cooley-Tukey FFT (`compute_fft_radix2`);
`compute_spectrum` still falls back to the naive path for a non-power-of-two
`n_fft`. 60 s reference, 1660 SUPER host:

| | encode |
|---|---|
| naive DFT | 39 913 ms |
| radix-2 FFT | **657 ms** |

**Accuracy.** The FFT is the more accurate of the two — the naive version sums
n floats per bin and forms `k*t/n` in float. Magnitudes agree to 3.5e-5
relative; the resulting speaker embedding agrees to 3e-6 relative in L2 norm
and ~1.5e-5 per component. Comparing generated *audio* proves nothing here:
generation is autoregressive, so any perturbation changes the first sampled
token and the whole sequence diverges. Compare the embedding.

**The encoder had #13 and #14 too, and was fixed the same way.** Its weights
were CPU-resident (no device type passed, so the default won), and ECAPA-TDNN
is a conv tower over F16 weights, so the GPU path hit the same half-precision
accumulator. Measured against a CPU reference on a 60 s clip, embeddings of
1024 floats:

| speaker encoder | encode | cosine vs CPU | mean component error |
|---|---|---|---|
| CPU (weights in RAM) | 650 ms | — | — |
| GPU, F16 accumulator | 481 ms | 0.999999046 | 2.8e-4 |
| GPU, F32 accumulator | **478 ms** | **1.000000238** | **2.2e-5** |

F32 accumulation is ~12x more accurate here and costs nothing in time. The
weights are 16.9 MB, so the VRAM added is noise.

Note what the right metric is. Comparing generated *audio* proves nothing:
generation is autoregressive, so any perturbation changes the first sampled
token and the sequence diverges — a correct change and a broken one both look
like "completely different audio". For a speaker embedding the meaningful
question is direction, so compare cosine similarity, and compare the embedding
rather than anything downstream of it.

`force_f32_matmuls` moved to `gguf_loader.{h,cpp}` so both models call the same
helper. Talker graphs deliberately do not use it: F16 accumulation is the right
default for LLM-shaped matmuls, and only these deep conv towers compound it.

The Mimi codec encoder is still CPU-resident, and has no trig and no deep conv
tower — not investigated further.

---

<a id="16"></a>
## 16. An F16 talker runs away every time; Q8_0 and F32 do not

**Status:** fixed 2026-08-25 — `--type bf16` added, `--type f16` kept but warns
**Found:** 2026-08-24
**Severity:** correctness — `--type f16` produced an unusable talker

`--type f16` produced a GGUF whose talker never emitted end-of-speech. Every
generation ran to the frame budget. Measured on the 0.6B Base with `ward.txt`
and ICL cloning:

| talker weights | seeds | runaways |
|---|---|---|
| Q8_0 | 10 | 0 |
| **F16** | **10** | **10** |
| F32 | 2 | 0 |

**Root cause: the activations, not the weights.** The weights were all in range;
nobody had looked at the activations. In ggml the weight type picks the type the
activation side is converted to, and F16 is the only one of the three with a
ceiling — so 185587 became inf in `code_pred.blk.2.ffn_down` on frame 0 of every
request. Full mechanism and the type table: **`quantisation.md`**.

**The output was never speech.** The CLI discards a runaway's audio, which is
why this looked like "speech that will not stop" for a day — nobody had heard
it. With `QWEN3_TTS_KEEP_RUNAWAY=1`: RMS −34.5 dB and zero-crossing rate 0.332,
against Q8_0's −24.6 and 0.130. Noise from the first second. So it was **not**
#11 at a higher rate, and the original "it degenerates into #11" reading was
wrong.

**Corroboration.** The reference PyTorch pipeline fails the same way in the same
place: it runs bf16 only, because in fp16 *its* code predictor emits NaN logits
and `torch.multinomial` dies. A property of the model, not of our port.

**Fixed** by adding `--type bf16` — 2 bytes like F16 but F32's exponent range,
and bit-identical to the checkpoint, which is already bf16. 10/10 seeds
terminate. `f16` is kept so this stays reproducible, but warns before converting
and is marked broken in `--help`.

**Diagnostic worth keeping:** `QWEN3_TTS_PROBE_NUM=1` reports every graph node
that cannot survive a cast to F16, and `QWEN3_TTS_KEEP_RUNAWAY=1` saves a
runaway's audio so it can be listened to instead of only counted.

<a id="17"></a>
## 17. A vocoder OOM segfaults instead of failing — upstream ggml

**Status:** fixed in our ggml fork, branch `qwen3-tts`; **deliberately not
reported upstream** — Oleg's call, 2026-08-24, revisit alongside the kernel work
**Found:** 2026-08-24
**Severity:** availability — an out-of-memory kills the process, server included

`QWEN3_TTS_DECODE_BATCH=400` on the 1660 SUPER needs a 4089 MiB compute buffer,
which does not fit. Instead of the clean error our code is ready to return, the
process died with SIGSEGV:

```
#0  ggml_gallocr_alloc_graph ()
#1  ggml_backend_sched_alloc_graph ()
#2  qwen3_tts::AudioTokenizerDecoder::stream_decode(...)
```

**Root cause**, `ggml/src/ggml-backend.cpp` in
`ggml_backend_sched_alloc_splits()`:

```c
ggml_gallocr_reserve_n(sched->galloc, &sched->graph, ...);   // result discarded
if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
```

`ggml_gallocr_reserve_n` has already rewritten `galloc->node_allocs` to point
into buffers by the time the allocation fails, and on failure it leaves those
buffers NULL. Discarding its return value means `ggml_gallocr_alloc_graph` then
walks the stale assignments and dereferences NULL. Our own check on
`ggml_backend_sched_alloc_graph` (`audio_tokenizer_decoder.cpp:1167`) is
correct; it simply never gets to run.

**Fix** — check the return value:

```c
if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph,
                            sched->node_backend_ids, sched->leaf_backend_ids)) {
    GGML_LOG_ERROR("%s: failed to reserve graph\n", __func__);
    return false;
}
```

Verified: the same run now exits 1 with `Failed to decode speech codes: Failed
to allocate streaming graph`.

Reproduce with any `QWEN3_TTS_DECODE_BATCH` large enough to exhaust the card.

The patch lives in the fork as commit `f0aeec2` on `qwen3-tts`, so a plain
`git submodule update` now restores it rather than removing it. It used to be
an uncommitted working-tree edit, which is why the diff is written out in full
above; that copy is now redundant and kept only because it reads well here.

Worth noting for the eventual upstream report: `ggml_backend_sched_reserve()`
in the same file already checks this exact call. The patch makes the two paths
agree rather than introducing a new convention.

Reporting it upstream was considered and deferred on 2026-08-24: worth doing
together with the `CONV_TRANSPOSE_1D` work, which touches the same project, so
there is one conversation rather than two.

---

<a id="25"></a>
## 25. `Dockerfile.vulkan` does not build — ggml now needs SPIRV-Headers

**Status:** fixed 2026-08-27
**Found:** 2026-08-27
**Severity:** major — the Vulkan image could not be produced at all

```
CMake Error at ggml/src/ggml-vulkan/CMakeLists.txt:14 (find_package):
  Could not find a package configuration file provided by "SPIRV-Headers"
```

`ggml/src/ggml-vulkan/CMakeLists.txt` calls `find_package(SPIRV-Headers CONFIG
REQUIRED)`. The builder stage installed `libvulkan-dev` and `glslc`, which was
enough for the ggml the image was last built against and is not enough now.

It went unnoticed because **the host builds work**: on Arch, `spirv-headers` is
already present as a dependency of the Vulkan stack, so `build-vk-native`
configures fine and nothing in the repo builds the image on a schedule.

**Fix:** `spirv-headers` in the builder stage's apt list.

**The general shape is worth remembering:** a host build passing says nothing
about the image building, because the image starts from a bare base and gets
only the packages it names. The reverse also holds and is the reason this was
being chased at all — the image ships Debian's mesa 25.0.7 while this host runs
26.2.1, so a Vulkan driver bug measured on one says nothing about the other.

**Found alongside:** `.dockerignore` did not exclude `.venv/` and `.venv-rocm/`,
21 GB between them, so every image build spent ~13 minutes walking them before
sending 357 MB. Now excluded.

---

<a id="rough-edges"></a>
## Open rough edges

Not bugs, and none of them bite today. Kept so they are not rediscovered from
scratch. Verified against the code on 2026-08-24, pruned 2026-08-26.

**Three of the four closed on 2026-08-27** — the duplicated sampler, the C ABI
lagging the core, and the env-var sprawl. They are struck through below with
what replaced them, because the reasoning ("this divergence is a bug") turned
out to be wrong in one case and worth recording. **One is open: the two
unreported ggml findings.**

- ~~**Sampling logic exists twice.**~~ **Fixed 2026-08-27** — it existed three
  times, in fact: `generate()`, `predict_codes_autoregressive` and the CoreML
  path each carried the same temperature → top-k → softmax → multinomial draw.
  All three now call `TTSTransformer::sample_token`. Verified as a pure
  refactor: same seed, same voice, byte-identical WAV before and after on both
  benchmark texts.

  **The divergence this entry worried about turned out to be correct and is
  kept.** The suppression window and the repetition penalty stay in
  `generate()` alone, because that is where the reference puts them — they ride
  in `talker_kwargs`, while `code_predictor.generate()` is given only
  do_sample/top_k/top_p/temperature (`modeling_qwen3_tts.py`, the `talker_kwargs`
  dict). Both call sites now say so, so the asymmetry does not read as a bug.
- ~~**21 `QWEN3_TTS_*` env vars read by `getenv()` from 6 files**~~ **Fixed
  2026-08-27.** All 21 are now fields of one struct in `src/env_config.h`, read
  once on first use (`qwen3_tts::env()`), and all 21 are documented in
  `docs/server.md` — the ten diagnostics that were only discoverable by grep
  now have a table of their own. That header is the list: a switch that is not
  in it does not exist.

  Two things this surfaced. Each site had invented its own parsing, so
  "unset", "empty" and "0" meant different things in different files; the
  struct keeps the exact old meaning per variable and says which are
  presence-only (`SKIP_REF_CODES`, `DUMP_LOGITS` — any value, including 0,
  enables them) and which are tri-state (`PIPELINE`, `CONV_T_F32`, where unset
  is a third answer, not a default). And `QWEN3_TTS_DUMP_CODES` never fired on
  the pipelined decode path, which is the one every GPU backend uses — it
  needs `QWEN3_TTS_PIPELINE=0`. That predates the refactor; the docs now say
  so.

  Verified as a pure refactor: byte-identical audio on both benchmark texts,
  and the switches still bite (`PREFIX_CACHE=0` → "0 of 187 tokens from
  cache", `PIPELINE=0` → the sequential path and its dump).
- ~~**The C ABI (`qwen3tts_c_api`) lags the core.**~~ **Caught up 2026-08-27.**
  It now has ICL cloning (`qwen3_tts_voice_from_file` + `..._synthesize_request`),
  live PCM through a callback, `n_codebooks`/`seed`/`instructions`, and the
  frame cap the CLI and server use — the old 4096 silently truncated long
  requests. A voice can be copied out as parts and rebuilt, which is what a
  caller needs to cache voices the way the server does.

  **The ABI broke to do it** (the params struct grew), so anything built
  against the old header must be rebuilt. Every struct now leads with
  `struct_size` and every entry point validates it, so the next addition is
  refused rather than read as garbage. `top_p` is still present and still
  deliberately unused.

  Verified against the server: same voice, same text, same seed, byte-identical
  audio — and streaming matches one-shot to within vocoder noise (#29).
  `tests/test_c_api.c`,
  wired into ctest, skips without models like the other model-dependent tests.
- **Three ggml findings are sitting unreported.** #17 (OOM segfault) is a
  one-line fix with a verified repro; `CONV_TRANSPOSE_1D` — ggml's own ops
  compose into something 6x faster than its dedicated CUDA kernel — is measured
  on four backends; and a bf16 conv kernel aborts ggml-vulkan's `mul_mat`
  instead of falling back (#28). All three go to `ggml-org/llama.cpp` rather
  than to the ggml mirror, and the order to send them in is in `ggml-notes.md`.

  **#8 (RADV multi-add) is no longer one of them.** It was a mesa regression,
  not a ggml bug: gone in mesa 26.2.1, never present in the 25.0.7 the container
  ships, and our `GGML_VK_DISABLE_MULTI_ADD=1` workaround is now a measured
  no-op. Nothing to report; see #8's 2026-08-27 update.

- ~~**`scripts/run_all_tests.sh` has not run for a long time.**~~ **Deleted
  2026-08-31.** Measured before deciding: **0 passed, 1 failed, 6 skipped**.
  Every path in it was hard-wired to a `./build/` directory and to
  `models/qwen3-tts-0.6b-f16.gguf`, neither of which the repo uses any more.

  Read section by section it turned out to be worth less than its 296 lines:
  section 1 re-ran the three binaries ctest already runs, section 2 exercised an
  F16 talker — the one type known to run away (#16) — sections 3 and 5 printed
  file sizes, and section 6 wrapped `compare_e2e.py`, which runs on its own.

  **One idea in it was real and is now a ctest entry.** Section 4's CLI
  invocations were the only automated cover the `qwen3-tts-cli` binary had, and
  it had been skipping itself. `tests/test_cli.cpp` runs the actual binary
  through cloning, streaming, seed reproducibility, mp3/opus dispatch and
  argument refusal, and skips like every other model-dependent test.

### Dismissed after checking

- **"Repetition penalty diverges from HuggingFace — it should use a sliding
  window."** It should not. HF's `RepetitionPenaltyLogitsProcessor` applies to
  the whole sequence, which is what `tts_transformer.cpp` already does; the
  sliding window (`repeat_last_n`) is llama.cpp's. Adding one would move *away*
  from the reference. #11 also rules the penalty out as a runaway cause by
  measurement. Raised by an external review, recorded here because the same
  suggestion looks plausible on a quick read.

<a id="18"></a>
## 18. The converter's default output type is the one that does not work

**Status:** fixed 2026-08-25
**Found:** 2026-08-25
**Severity:** correctness — the no-argument path produces an unusable model

`scripts/convert_tts_to_gguf.py` declares `--type` with `default="f16"`, and
its own usage example in the module docstring passes `--type f16`. Per #16 an
F16 talker never emits end-of-speech and generates noise from the first frame.

So the obvious way to run the converter — no `--type` at all, or copying the
example — silently produces a broken GGUF. Everything shipped is Q8_0 only
because whoever converted those files happened to pass `--type q8_0`.

This is the answer to "where would a bad GGUF even come from": from here, by
default.

**Fixed 2026-08-25.** `default="q8_0"` — what every shipped file uses and the
fastest option on both cards. The docstring example follows it, `--type f16` now
prints a warning naming #16 before it converts anything, and the help text marks
f16 as broken. f16 is kept rather than removed so that anyone reproducing #16
still can.

<a id="19"></a>
## 19. Nothing checks the vocoder's output for non-finite samples

**Status:** fixed 2026-08-25
**Found:** 2026-08-25
**Severity:** robustness — a numerically broken vocoder fails silently

`06cd5fc` guards the talker and the code predictor: their logits are checked
for non-finite values on every frame. The vocoder has no such check anywhere in
`audio_tokenizer_decoder.cpp` — and #14 was precisely a numerical failure of
the vocoder, caught only because someone measured SNR by hand.

If the conv tower goes non-finite again the samples reach the encoder as-is,
and the user gets silence or noise with a clean log.

**Fixed.** Both sample-output sites in `audio_tokenizer_decoder.cpp` now scan
the decoded block and fail with the stage named, matching the logit guard's
reporting style. One scan is ~675k floats for a 28 s clip against ~495 ms of
decode.

**Verified by injecting an inf** into the decoded samples: the streaming path —
the one production actually uses — reports it and aborts the request. Note what
that showed: the failure surfaced during the *vocoder warm-up on the reference
codes*, before any generated audio, which is the earliest point it could.

`decode()`, the one-shot path, is called only from `tests/`; production always
goes through `stream_decode` (chunked decode is mandatory, ~15 MiB/frame). Its
guard is the same three lines. At the time of writing the only test that
exercised it could not run — see #20, which ends with that test deleted and
`test_streaming_parity` established as the thing that does exercise `decode()`.

<a id="20"></a>
## 20. The decoder tests cannot run — their reference dumps are not in the repo

**Status:** fixed 2026-08-26 — the test was deleted, not repaired
**Found:** 2026-08-25 (while verifying #19)
**Severity:** process — a whole test binary was dead weight

`tests/test_decoder.cpp` reads `reference/speech_codes.bin` and
`reference/decoded_audio.bin`. Neither is in the repository, and `reference/`
holds only the three JSON metadata files. Pointing `QWEN3_TTS_TEST_MODEL` and
`QWEN3_TTS_TEST_VOCODER` at local ggufs does not help — the dumps are the
missing part, and the test exits with its "not part of the repository" notice.

So `test_decoder` builds, is listed as a target, and has never run for anyone
who did not generate those dumps themselves. It surfaced while verifying #19:
the one-shot `decode()` guard could not be exercised, because the only caller
of that path is a test that cannot start.

**Deleted instead of repaired**, with the reasoning worth keeping:

* The path it uniquely covered turns out not to be unique. `test_streaming_parity`
  generates its own codes, calls the one-shot `decode()` as the reference for the
  streaming comparison, and needs no dumps — so `decode()` breaking does turn a
  test red today.
* What `test_decoder` added beyond that was a golden-audio comparison, and that
  is the most brittle shape available here. It would have gone red twice in
  August alone on *correct* changes — the `conv_transpose` rewrite and the
  prefill split — each time demanding a regenerated reference, which is a test
  that asks for maintenance without asserting anything.
* A target that builds, appears in the test list, and has never run for anyone
  is worse than no target: it reads as coverage.

If absolute correctness cover is ever wanted for the vocoder, the shape that
has actually caught bugs here is SNR against ggml's own op or against the
PyTorch pipeline, run as a script — not a committed binary dump.

<a id="21"></a>
## 21. 4-bit: `q4_k` never worked at all, and `q4_0` broke on GPU

**Status:** fixed 2026-08-25
**Found:** 2026-08-25
**Severity:** was correctness (silent broken output), now closed

Two separate things, found while asking whether a 4-bit quant would be faster.

### `--type q4_k` produced an F16 file, silently

The `gguf` Python package implements K-quants for **dequantisation only**, so
every one of the 271 quantisable tensors raised `NotImplementedError` — and
`_convert_dtype` caught it and fell back to F16. The output was byte-for-byte an
F16 file, i.e. exactly the model #16 says cannot work, while `--help` promised
"~70% size reduction".

**The blanket `except -> F16` was the real bug**, because on this model F16 is
not a safe degradation, it is a broken model. Removed. `q4_k` is gone from
`choices` (an option that cannot work should not be offered) and `q4_0` is
offered instead. A row that is not a whole number of blocks still falls back to
F16 — legitimate, what llama.cpp does, affects a few speaker-encoder
convolutions, and logged. Everything else raises. Verified no regression: q8_0
reconverts byte for byte identical.

### `q4_0` returned inf on CUDA and ROCm, and worked on CPU

Same node as #16, different mechanism, and backend-dependent: those backends
pack activations as `block_q8_1`, whose block sum is F16, so the effective
ceiling is `65504/32 = 2047`. Mechanism and the affected-type table:
**`quantisation.md`** and `ggml-notes.md`.

**Fixed** by scaling `ffn_down`'s input down by 128 and the result back up,
gated on the weight type. 10/10 seeds on CUDA and 3/3 on ROCm for the 0.6B, 3/3
and 3/3 for the 1.7B; **21.3 ms/frame against q8_0's 24.9** on the 0.6B, 28.8
against 33.0 on the 1.7B.

**The scale is not free** — `d` is F16 too, so small blocks drift toward
subnormals. Frame 0 is bit-identical; from frame 1 logits move ~0.5% with token
ranking preserved. Same order as reduction-order noise. Gated rather than
unconditional for that reason.

**The two model sizes hid the problem in different places** — 0.6B peaks at
185587 in the code predictor, 1.7B at 9495 in the talker. Scoping the fix to the
one node the 0.6B pointed at would have left the 1.7B broken; it is applied at
every `ffn_down` site for that reason. **A magnitude measured on one model size
says nothing about the other.**

**Still open, and it is the quality question, not the speed one:** Q4_0
coarsens fine acoustic detail audibly (established in August on the code
predictor). Everything measured here is signal statistics. See `quantisation.md`
before shipping 4-bit anywhere.

<a id="22"></a>
## 22. A 1.7B bf16 talker does not fit on a 6 GB card

**Status:** open — a hardware limit, recorded so it is not rediscovered
**Found:** 2026-08-25
**Severity:** capacity — bf16 is unusable on the 1660 SUPER at 1.7B

`--type bf16` doubles the weight bytes against q8_0: the 1.7B comes out at
3.86 GB, and loading it asks CUDA for a 3656 MiB buffer. The GTX 1660 SUPER has
6144 MiB total, and with the vocoder and compute buffers on top it does not fit:

```
ggml_backend_cuda_buffer_type_alloc_buffer: allocating 3656.04 MiB on device 0:
cudaMalloc failed: out of memory
```

It fails cleanly rather than crashing — that is #17's fix doing its job — and
the same file runs fine on the 6800 XT's 16 GB (3/3 seeds).

So the recommendation from #16, "use bf16 as the half-precision type", holds for
the 0.6B on any card and for the 1.7B only on a card with headroom. q8_0 remains
the default and the only thing that fits everywhere.

**Found only because the 1.7B was tested at all** — the 0.6B bf16 is 1.8 GB and
fits anywhere, so nothing about it would have surfaced this.

<a id="23"></a>
## 23. A reference clip that did not match its transcript

**Status:** fixed 2026-08-26 — both files deleted
**Found:** 2026-08-24
**Severity:** process — it wasted an afternoon and would have wasted more

`examples/readme_clone_input.wav` was **60.000 s** of audio. The transcript
that three scripts paired it with, `reference_text.txt`, covers about **eight
seconds** of English speech. Fed to the reference PyTorch pipeline as an ICL
prompt, that pair drives generation to the token cap — 655 s of audio out of a
one-line request — because the model is being told the reference says something
it does not say.

Nothing in the README referenced either wav any more; the pairing survived only
in two usage docstrings and one hardcoded path.

**Deleted**, along with `examples/readme_example_clone.wav` (an output sample
nothing referenced) and the now-empty directory. The three scripts point at
`benchmarks/voice/` instead — 8.9 s of speech this model generated *from* the
transcript beside it, so the two match by construction, and it is the same pair
`bench_speed.sh` already uses.

**`reference_text.txt` stays and is correct.** It is the transcript of the
model card's `clone.wav`, which the reference-dump generators
(`scripts/generate_reference_outputs.py`,
`scripts/generate_deterministic_reference.py`) expect at the repository root and
which is deliberately not committed. It only ever looked like an orphan because
the wrong wav had been paired with it.

**The rule worth keeping:** an ICL reference is a *pair*. A clip whose
transcript does not match it is not a slightly worse reference, it is a broken
one, and the failure mode is a request that runs for minutes rather than one
that sounds off.

<a id="24"></a>
## 24. Upstream leftovers: a build plan, three manifests, two dead scripts

**Status:** fixed 2026-08-26
**Found:** 2026-08-26
**Severity:** process — none of it did harm, all of it read as current

A sweep for material inherited from before this fork, all of it dated at the
import and none of it referenced by anything still alive:

* **`.sisyphus/`** — the plan an agent wrote to build this project, before the
  project existed. "Estimated Effort: XL", task checkboxes, a file tree listing
  `test_decoder.cpp`. Referenced by nothing but two `.gitignore` lines for its
  own scratch directories, which went with it.
* **`reference/*.json`** — three manifests describing binary dumps, recorded on
  `/Users/andyye/dev/qwen3-tts.cpp/` with paths to a `clone.wav` and a model
  directory nobody here has. The dumps they describe were never committed, and
  both generator scripts rewrite these files on every run, so the committed
  copies were stale output from someone else's machine. `reference/` is now
  gitignored whole.
* **`scripts/benchmark_pytorch_vs_cpp.py`** — macOS-only (`/usr/bin/time -l`,
  CoreML, a `build/` path this repo does not use), superseded by the pair
  `bench_torch_vs_ggml.py` + `bench_ggml_cli.py` that `optimization.md`
  actually cites.
* **`scripts/debug_decoder.py`** — a bring-up aid for dumping intermediate
  decoder tensors, from the era when the decoder was being written.
* **`docs/model_inspection.txt`** — a 2226-line tensor dump of the 0.6B with no
  header saying which checkpoint it came from or when, written for a GGUF
  conversion that finished long ago. `docs/tensor_mapping.md` is the maintained
  summary of the same knowledge and now points at `scripts/inspect_models.py`,
  which regenerates the dump in one command against whatever checkpoint is
  actually on disk.
* **`scripts/setup_pipeline_models.py`** — a one-shot downloader/converter that
  wrote into a `models/` layout this repo no longer uses, overlapping the two
  documented paths (`--hf-repo` auto-download, or
  `scripts/convert_tts_to_gguf.py` — both in `docs/models.md`).

**One near-miss worth recording.** `scripts/debug_speaker_encoder.py` looked
identically dead — nothing in any `.md`, `.sh` or `.py` mentions it. It is
called out from `tests/test_encoder.cpp:318`, which tells the reader to run it
to produce `reference/debug/audio_resampled.bin`. It was deleted and restored.
**When deciding whether a script is dead, grep the C++ too**; a `git grep` over
the whole tree is the cheap version of this and would have caught it first
time.


## 26. `q2_k` runs away on any paragraph

**Status: open** (2026-08-27). Not a bug in the quantiser — a quality floor.

Found while benchmarking the rebuilt ladder for speed. `q2_k` was the one type
that produced no row at all: nine timed requests out of nine on `bench_ru.txt`
returned an error instead of audio, on **both** ROCm/6800XT and CUDA/1660S, at
a pinned seed. `bench_speed.sh` refused to write a row rather than average
nine failures, which is what its "a request produced no server log line" guard
is for.

The CLI shows what happens:

```
decode: frame 900/924 ...
WARN generation hit the 924-frame budget without an end-of-speech token -
     the model ran away (see docs/known-issues.md #11)
Error: the model did not signal end of speech and ran to the 924-frame budget
```

**It is not a load or numerics failure.** The same file, same build, same
voice, given one short sentence (`Он прочитал Шопенгауэра...`) produces 212
frames and correct-sounding audio at ~18 ms/frame. 2 bits is simply below what
this model needs to decide when to stop.

`q3_k` is the warning shot: it does not run away, but it generated 51.8 s of
audio for a text the neighbouring types render in 44 s, on the same seed — the
same failure mode, not yet fatal.

**What to do:** nothing, unless someone wants 2-bit badly. `q3_k` is already
*slower* than `q4_k` on CUDA while being smaller — see `quantisation.md`,
*Whole-request, which says the same thing* — so the bottom of the ladder has no
user. The types worth shipping stop at `q4_0`/`q4_k`.

Related: [#11](#11), the runaway itself, which this is one trigger for.

---

<a id="27"></a>
## 27. The server rounded every request up to a multiple of 200 ms

**Status: fixed** 2026-08-27.

The non-streaming `/v1/audio/speech` handler starts a side thread that polls
`req.is_connection_closed()` every 200 ms so a client that hangs up stops the
generation, and joins that thread on the way out. The thread waited with
`sleep_for(200ms)`, and httplib does not write the response until the handler
returns — so the join sat on the caller's clock, waiting out the rest of the
current sleep. Every response left late by however much of a tick was left:
0–200 ms, 100 ms on average.

Twenty runs, `bench_ru_short.txt`, 1.7B Q8_0, CUDA 1660S — the server logged
2015–2033 ms for itself while curl measured **2207 ms on all twenty**. A wall
time that never moves while the work underneath it varies by 18 ms is the
whole diagnosis.

This is where the "periodic ~3% hiccup" in `bench_speed.sh` and
`optimization.md` came from — it was described as every fourth request, ~300 ms,
inside the generation loop. None of that was right: it was every request, up to
200 ms, and outside the model entirely. Synthesis time drifting across a tick
boundary is what made it look periodic.

**Fix:** a `condition_variable::wait_for` with the same 200 ms cadence,
notified when the handler stops it. Disconnect detection is unchanged — a
client killed 3.0 s into a request still gets 499 at 3009 ms, and a client that
gives up while queued behind another request still gets 499 the moment the
mutex frees.

Wall time on the short benchmark went 2.21 s → 2.05 s (−7%); on the 42 s
paragraph 15.61 s → 15.51 s (−0.6%), because the cost is flat, not
proportional. Live streaming (`stream_format=sse|audio`) never had this thread
and never paid it.

**Every row in `benchmarks/speed.tsv` written before the fix carries the
quantisation** and reads in 0.2 s steps; the first two without it carry the
note "watcher join no longer waits out its 200ms sleep tick". Full write-up in
`optimization.md`,
"The server added 200 ms to every request".

---

<a id="28"></a>
## 28. The Vulkan server aborts warming any voice

**Status: fixed** 2026-08-31, the same day it was found. What follows is in the
order it happened — the symptom first, the diagnosis below it.

A Vulkan build cannot load a voice at all. The library warm-up calls the
speaker encoder, and ggml's Vulkan `mul_mat` asserts:

```
ggml/src/ggml-vulkan/ggml-vulkan.cpp:9221:
GGML_ASSERT(y_non_contig || !qy_needs_dequant) failed
```

The stack is `qwen3_tts_voice_from_file` → `extract_speaker_embedding` →
`AudioTokenizerEncoder::encode` → `ggml_backend_sched_graph_compute`. It takes
the whole server down, not just that voice.

Repro, on the 6800 XT:

```
mkdir -p /tmp/v/bench && cp benchmarks/voice/sample.{mp3,txt} /tmp/v/bench/
GGML_VK_VISIBLE_DEVICES=0 TTS_VOICES_DIR=/tmp/v ./build-vk-native/qwen3-tts-server
```

`ctest -R c_api_test` fails the same way on a Vulkan build, and passes on ROCm
and CUDA. Both reproduce on a clean `68c32b1` with nothing in the working
tree, so it is not the graph cache that found it — the cache work is only what
tripped over it, when `scripts/bench_speed.sh` could not raise a Vulkan server.

**Status: fixed** 2026-08-31, later the same day.

**It was never a code change, and never the driver.** A bisect over the fifteen
commits since the last good Vulkan bench pointed at `915ecdf`, which touches
only `benchmarks/`, `docs/` and `scripts/` — no C++ at all. That result is
void: it means the "good" end was already bad, and testing `20594ee` directly
confirmed it. None of the `GGML_VK_DISABLE_*` switches change anything either,
so it is not a device capability the driver flipped.

The offending op, printed from a temporary probe at the assert:

```
src0 = (im2col output)          f32
src1 = spk_enc.conv0.weight     bf16
```

`ggml_conv_1d` feeds the kernel in as the **second** `mul_mat` operand, and
ggml-vulkan cannot take a bf16 second operand against an f32 first one:
`f16_type` is F16 because src0 is not bf16, src1 is neither F32 nor F16, so
`qy_needs_dequant` is true with a contiguous y — exactly the case the assert
says is not implemented.

**Why the weight is bf16.** The speaker encoder's 70 convolutions have rows 1,
3 or 5 values long, so no block type fits and `quantize.cpp` skips them — and a
skipped tensor keeps its **source** type. Every model file in `MODELS/TTS` was
rebuilt on 2026-08-27 *from the bf16 release*, so those 70 weights went from
f16 to bf16 in every file, Q8_0 and Q4_K included. The Vulkan bench rows at
11:01 and 11:05 that looked like proof of a working build were run **before**
that rebuild, which happened around 12:47. Nothing in the repository changed;
the inputs did.

**The fix** widens those weights to F32 as they are read — exact, since bf16 is
a subset of f32, and the shared loader already does this for the vocoder's
`conv_transpose` weights. It is applied **only on Vulkan**: widening changes
which matmul kernel runs, and on CUDA and ROCm that moves the speaker embedding
in its last bits, which would make every cached voice come out subtly different
for no gain. Verified: ROCm and CUDA cloned output byte-identical before and
after; Vulkan goes from abort to audio that whisper transcribes back to the
input text word for word, at -23.9 dB mean against ROCm's -22.7.

With the server able to hold a voice again, the first Vulkan speed row since
2026-08-27: **6.36 s** where that day's row read 10.21 s, on the same text,
model and environment.

---

<a id="29"></a>
## 29. Streamed audio differed from one-shot — the test was wrong, not the code

**Status: closed** 2026-08-31, same day. Nothing in the decoder changed.

Found the moment #28 stopped aborting: `test_c_api` got past loading, the voice
and ICL synthesis, and then failed its last check —

```
FAIL: streaming audio differs from non-streaming
```

The text printed after it, about `struct_size` being 32, was a **stale
last_error** from the deliberate rejection earlier in the same test. That was a
real bug of its own and is fixed: every C entry point that can fail now clears
the message first, so an empty string after a call means it succeeded and a
non-empty one always belongs to the call that just returned.

### What the difference actually was

Same length, same code stream, and a difference spread evenly over 99% of the
samples — not the localised click a mis-stitched chunk boundary makes:

| compared | max abs | rel. RMS |
|---|---|---|
| Vulkan one-shot vs Vulkan streamed | 7.5e-4 | 6.2e-4 |
| **CPU** one-shot vs **CPU** streamed | 5.2e-4 | 4.8e-4 |
| Vulkan one-shot vs CPU one-shot | 6.2e-4 | 6.1e-4 |

Peak of the waveform is 0.41, so all of it is ~0.2% of peak, about −63 dB.

The CPU row is the one that settles it. **The chunk size changes the vocoder's
output everywhere, the CPU included** — the conv tower's arithmetic is not
chunk-invariant, and re-chunking perturbs the result by exactly as much as
swapping the backend does. The one-shot path decodes in 100-frame chunks
(`sequential_decode_batch_frames()`); the streaming request asked for 16.

Proof: set `QWEN3_TTS_DECODE_BATCH=16` so both paths chunk the same way, and
the two are byte-identical on Vulkan again.

So `test_c_api` was asserting something the arithmetic never promised. CUDA and
ROCm passed it by luck — their kernels happen to give the same answer at both
shapes; Vulkan's pick a different one, which is allowed.

**Fixed by fixing the claim.** The test now requires the streamed waveform to
be within 1% of peak of the one-shot one — 5x the noise measured above, and two
to three orders below anything a real streaming-state bug would produce, since
a dropped conv tail or a botched overlap corrupts samples at signal level. The
`stream_decode` header comment no longer promises bit-identical PCM.

---

<a id="30"></a>
## 30. Vulkan on NVIDIA died on the first frame — an index view four bytes in

**Status: fixed** 2026-08-31, found and closed within the hour.

Found while benchmarking every backend, which is the only reason it was found
at all: a Vulkan build on the 6800 XT is fine, and the same binary on the
GTX 1660 SUPER aborts after prefill, on the first generated frame.

```
ggml/src/ggml-vulkan/ggml-vulkan.cpp:11861:
GGML_ASSERT(dst->op != GGML_OP_GET_ROWS ||
            (a_offset == 0 && b_offset == 0 && d_offset == 0)) failed
```

**Ours, and new that day.** The on-device frame gather added in `b1694aa`
sends the frame's sixteen codebook indices to the device as one `I32` tensor
and reads each one back as a one-element `ggml_view_1d` at `cb * 4` bytes.
ggml-vulkan requires every operand of a `GET_ROWS` to start on
`minStorageBufferOffsetAlignment` and asserts rather than handling a
misaligned one.

That alignment is a device property, and the two cards in this machine
disagree:

| device | minStorageBufferOffsetAlignment |
|---|---|
| AMD RX 6800 XT (RADV) | **4** |
| NVIDIA GTX 1660 SUPER | 16 |
| llvmpipe | 16 |

Four-byte spacing is aligned when the requirement is 4 and misaligned for
three views out of four when it is 16. So the bug was invisible on the card it
was written on and fatal on every other Vulkan device — NVIDIA, llvmpipe, and
by the look of that table most non-RADV drivers.

**Fix:** space the index slots by the backend buffer type's own alignment
(`ggml_backend_buft_get_alignment`) instead of by `sizeof(int32_t)`, so every
view lands on it by construction, on every backend. The frame still ships in
one upload — the codes are scattered into the padded layout host-side first,
because sixteen small uploads would put sixteen times the host work into the
one loop where host work is what dominates. The same pattern in the dead
`build_code_pred_graph` path was fixed alongside it.

**The lesson, which is the expensive half:** "it works on Vulkan" means it
works on *that* Vulkan device. Backend coverage is not device coverage, and a
`GGML_ASSERT` on a device property is exactly the kind of thing that hides
behind one vendor's generous limit.

---

<a id="31"></a>
## 31. `QWEN3_TTS_FORCE_CPU=1` could not clone a voice — #28 again, other end

**Status: fixed** 2026-08-31.

Found while adding a CPU row to the cross-backend sweep. Cloning on the CPU
backend aborts in the scheduler:

```
ggml/src/ggml-backend.cpp:1283: GGML_ASSERT(*cur_backend_id != -1) failed
  ggml_backend_sched_split_graph
  ggml_backend_sched_alloc_graph
  qwen3_tts::AudioTokenizerEncoder::encode
```

**Same root cause as #28.** The speaker encoder's convolutions are the only
bf16 weights a quantised file keeps — rows of 1, 3 or 5 values, too short for
any block type, so the quantiser leaves them at the source type.
`ggml_conv_1d` feeds the kernel in as the *second* mul_mat operand, and the CPU
backend accepts a second operand only when it is f32 or the vec-dot type of the
first (`ggml-cpu.cpp`, `GGML_OP_MUL_MAT`). bf16 against f32 is neither.

The two backends fail in opposite styles, which is why fixing #28 did not fix
this:

| backend | what it does with a bf16 second operand |
|---|---|
| ggml-vulkan | `supports_op` says yes, then the kernel asserts (#28) |
| ggml-cpu | `supports_op` says no — honestly |

Declining is the correct behaviour and normally harmless: the scheduler moves
the node to another backend. Under `QWEN3_TTS_FORCE_CPU=1` there is no other
backend, so pass 4 leaves the node unassigned and pass 4's closing assert
fires. Asking `ggml_backend_supports_op` up front would have caught the CPU and
missed Vulkan, so it is no answer either.

**Fix:** the widening is now a whitelist. CUDA and ROCm keep the bf16 weights;
everything else — Vulkan, CPU, and any backend not yet met — gets them widened
to f32 at load. Widening is exact, since every bf16 value is an f32 value, but
it changes which matmul kernel runs and that moves the speaker embedding in its
last bits, so the two backends that never had the problem stay on the narrow
path and every voice a deployment has cached keeps decoding the same.

Neither this nor #28 would have surfaced without running the sweep on a
backend nobody was using.

---

<a id="32"></a>
## 32. Live streams bypassed `--max-queue` and ran for clients that had left

**Status: fixed** 2026-12-24.

Eight simultaneous requests with the default limit of 2: one-shot gave 3 × 200
and 5 × 429, live streams gave 8 × 200. The slot was released when the handler
returned, but a live stream synthesizes *after* that, inside httplib's content
provider, so it was never counted while it was working or waiting.

Past 15 waiting streams this also took `/health` down: each one holds an
httplib worker thread, and with none left a probe timed out at 5 s.

**Fix:** the slot is reference-counted and travels with the provider, so it is
released when the response is destroyed.

Same path, second bug: a stream whose client hung up while queued was still
started, and only stopped when its first batch failed to send. It now checks
the connection once, after it gets the model and before it does any work.

---

<a id="33"></a>
## 33. A field of the wrong type was a 500 with an empty body

**Status: fixed** 2026-12-24.

`"instructions": null` is enough. `json::value()` returns the default only when
the key is absent; when it is present with another type it throws, and httplib
turns an escaped exception into a bare 500. The client saw a server fault with
no message for what was its own malformed request.

Types are now checked up front and answered with a 400 that names the field.
`null` is refused rather than read as "use the default".

---

<a id="34"></a>
## 34. The server ignored SIGTERM as PID 1

**Status: fixed** 2026-12-24.

`docker stop` took 11.7 s: the 10 s grace period, then SIGKILL. The server had
no signal handler, which on a host means the default action kills it, but in a
container it is PID 1, and the kernel discards signals PID 1 has not asked for.
The tidy shutdown code after `listen()` had therefore never run anywhere.

SIGTERM and SIGINT now close the listening socket and raise a flag the abort
callback reads, so a synthesis in flight stops within a frame.

`tests/test_server.cpp` covers all three; against the previous binary it fails
nine of its ten checks.

---

<a id="35"></a>
## 35. Reference clips were resampled with no low-pass

**Status: fixed** 2026-12-24.
**Severity:** fidelity to the reference implementation; not shown to be audible

A 44.1 or 48 kHz reference clip was brought to 24 kHz by linear interpolation,
in two separate copies. With no low-pass, everything above 12 kHz folds back
into the speech band. The error against a band-limited resampler was -32 dB in
the median over twelve voices and -16 dB in the worst.

The reference uses `librosa.resample()`, which is soxr at its HQ preset, so
both copies are now one call to libsoxr with the same preset. Share of
reference codes that differ from what PyTorch computes from the same file,
median of twelve voices:

| | first codebook | all sixteen |
|---|---|---|
| linear interpolation | 5.0% | 56.0% |
| soxr | 0.0% | 6.1% |

**Read that with the scale in mind.** The codes are hypersensitive: adding
-90 dB of noise, which nobody can hear, changes 28% of them in PyTorch itself.
The generated speech did not measurably move either. Its speaker similarity to
the original clip differs by less than the seed-to-seed spread, and which side
wins depends on which embedding is taken as the truth. The change is worth
having because it removes the largest known difference from the reference in
the cloning path, not because it was proven to sound better.

`CACHE_VERSION` went to 2, so every voice is re-encoded once on first use.
Clips already at 24 kHz take no resampling and come out the same.

<a id="36"></a>
## 36. Everything that touched a voice waited for the whole library to warm up

**Status: fixed** 2026-12-24.
**Severity:** latency, and only while voices are being encoded: the first start
with a library, or the first one after a `CACHE_VERSION` bump or a model switch

Found in production right after #35 bumped the cache version: every
`GET /v1/audio/voices` sent during the 17.6 s sweep was answered at its end, all
in the same millisecond. `preload_all()` did take the map mutex per voice, as
documented, but it held it through the encode and took it again at once.
`std::mutex` is not fair, so nobody waiting on it ever got in. `get()` uses the
same mutex, so a request for a library voice waited just as long, even if that
voice was already loaded.

The map mutex now guards the maps and nothing else. An id being loaded sits in
a set, and a second caller after the same voice waits for the first instead of
encoding it twice. On a copy of the production library (11 voices, no caches,
1.7B Q8_0, Vulkan):

| time to answer, asked as the port opened | before | after |
|---|---|---|
| voice list | 19.2 s | 0.0 s |
| last voice in the library, two requests | 20.0 and 20.3 s | 8.8 and 9.1 s |
| another voice | 21.0 s | 9.8 s |

The requests ran together, so the rest is their own encodes sharing one GPU
with the sweep. A lone request for a cold voice waits for one or two voices of
the sweep. A 10 ms pause between voices, to let waiting requests take the synth
mutex first, was tried and changed nothing (three runs each way).

`server_test` covers both cases; the previous binary fails them.
