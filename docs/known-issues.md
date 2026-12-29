# Known issues

What is wrong or limited right now, and the index of everything that ever was.

**A number is permanent.** Code comments and commit messages cite `#13` or
`known-issues.md #13`; find it here and follow the link. Closed entries are in
[history/fixed-issues.md](history/fixed-issues.md) with their full diagnosis.

**Adding one:** next free number, an `<a id="N"></a>` line, a row in the table,
and what is known: how it shows, how to reproduce it, what was ruled out. When
it is fixed, move the entry to the history file whole and move its row down.

## Open

| # | Issue | Status |
|---|---|---|
| [11](#11) | Generation does not stop — runs to the 6144-frame cap on long text | mitigated by a frame budget and one retry; the cause is in the model |
| [22](#22) | A 1.7B bf16 talker does not fit on a 6 GB card | hardware limit |
| [26](#26) | `q2_k` runs away on any paragraph — no end-of-speech, hits the frame budget | quality floor, not a bug |
| [—](#rough-edges) | ggml findings not reported upstream | open |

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

---

<a id="26"></a>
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
*Speed depends on the backend* — so the bottom of the ladder has no user. The types worth shipping stop at `q4_0`/`q4_k`.

Related: [#11](#11), the runaway itself, which this is one trigger for.

---

<a id="rough-edges"></a>
## Not reported upstream

Three findings about ggml itself are still ours alone: an out-of-memory that
segfaults ([17](history/fixed-issues.md#17), a one-line fix with a repro), a
bf16 conv kernel that aborts ggml-vulkan ([28](history/fixed-issues.md#28)), and
`CONV_TRANSPOSE_1D` losing 6x to ggml's own ops on CUDA. They go to
`ggml-org/llama.cpp`; the order to send them in is in
[ggml-notes.md](ggml-notes.md#worth-reporting-upstream).

## Closed

| # | Issue | Status |
|---|---|---|
| [1](history/fixed-issues.md#1) | Streaming decoder is not fully causal — `test_streaming_parity` fails | closed 2026-08-20 |
| [2](history/fixed-issues.md#2) | Voice cache is not invalidated across model variants | fixed 2026-08-20 |
| [3](history/fixed-issues.md#3) | `--temperature 0` degenerates | fixed 2026-08-20 (budget catches it, both front ends warn) |
| [4](history/fixed-issues.md#4) | Vendored ggml could not build against CUDA 13 | fixed (ggml 0.9.11 → 0.20.2) |
| [5](history/fixed-issues.md#5) | Two ggml Vulkan backend instances serialise on one device | closed 2026-12-25: no longer collapses, nothing to gain |
| [6](history/fixed-issues.md#6) | Stale architecture numbers in `AGENTS.md` | fixed 2026-08-20 |
| [7](history/fixed-issues.md#7) | Codebook truncation breaks generation, not just fidelity | wontfix 2026-08-20 |
| [8](history/fixed-issues.md#8) | ggml Vulkan multi-add fusion is pathological on RADV / RDNA2 | upstream mesa regression in 26.1.x; gone in 26.2.1 and never in 25.0.7 (2026-08-27) |
| [9](history/fixed-issues.md#9) | ROCm is no longer the slow option on gfx1030 | resolved |
| [10](history/fixed-issues.md#10) | Why CUDA used to measure slower than Vulkan | explained; fixed by the KV window |
| [12](history/fixed-issues.md#12) | Frame budget counted a digit as a letter | fixed 2026-08-20 |
| [13](history/fixed-issues.md#13) | The vocoder never ran on the GPU | fixed 2026-08-24 |
| [14](history/fixed-issues.md#14) | GPU vocoder accumulated the whole conv tower in F16 | fixed 2026-08-24 |
| [15](history/fixed-issues.md#15) | Voice cloning spent 40 s in a hand-rolled O(n²) DFT | fixed 2026-08-24 |
| [16](history/fixed-issues.md#16) | An F16 talker runs away every time; Q8_0 and F32 do not | fixed 2026-08-25 (bf16 added) |
| [17](history/fixed-issues.md#17) | A vocoder OOM segfaults instead of failing — upstream ggml | fixed locally 2026-08-24; upstreaming deliberately deferred |
| [18](history/fixed-issues.md#18) | The converter's default output type is the one that does not work | fixed 2026-08-25 |
| [19](history/fixed-issues.md#19) | Nothing checks the vocoder's output for non-finite samples | fixed 2026-08-25 |
| [20](history/fixed-issues.md#20) | The decoder tests cannot run — their reference dumps are not in the repo | fixed 2026-08-26 (test deleted, not repaired) |
| [21](history/fixed-issues.md#21) | 4-bit: `q4_k` never worked at all, and `q4_0` broke on GPU | fixed 2026-08-25 |
| [23](history/fixed-issues.md#23) | A 60 s reference clip paired with an 8 s transcript | fixed 2026-08-26 (clip deleted) |
| [24](history/fixed-issues.md#24) | Material inherited from before the fork | fixed 2026-08-26 (swept) |
| [25](history/fixed-issues.md#25) | `Dockerfile.vulkan` does not build — ggml now needs SPIRV-Headers | fixed 2026-08-27 |
| [27](history/fixed-issues.md#27) | The server rounded every request up to a multiple of 200 ms | fixed 2026-08-27 |
| [28](history/fixed-issues.md#28) | The Vulkan server aborts warming any voice — `ggml-vulkan` assert in the speaker encoder | fixed 2026-08-31 |
| [29](history/fixed-issues.md#29) | Streamed audio differed from one-shot — the test was wrong, not the code | fixed 2026-08-31 |
| [30](history/fixed-issues.md#30) | Vulkan on NVIDIA died on the first frame — an index view four bytes in | fixed 2026-08-31 |
| [31](history/fixed-issues.md#31) | `QWEN3_TTS_FORCE_CPU=1` could not clone a voice — #28 again, other end | fixed 2026-08-31 |
| [32](history/fixed-issues.md#32) | Live streams bypassed `--max-queue` and ran for clients that had already left | fixed 2026-12-24 |
| [33](history/fixed-issues.md#33) | A field of the wrong type was a 500 with an empty body | fixed 2026-12-24 |
| [34](history/fixed-issues.md#34) | The server ignored SIGTERM as PID 1, so `docker stop` had to kill it | fixed 2026-12-24 |
| [35](history/fixed-issues.md#35) | Reference clips were resampled by linear interpolation, with no low-pass | fixed 2026-12-24 |
| [36](history/fixed-issues.md#36) | Everything that touched a voice waited for the whole library to warm up | fixed 2026-12-24 |
| [37](history/fixed-issues.md#37) | Some lines were cut off on their last sound | fixed 2026-12-29 |
| [38](history/fixed-issues.md#38) | After one out-of-memory error the next request crashed the server | fixed 2026-12-29 |
