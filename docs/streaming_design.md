# The streaming vocoder

How `stream_decode()` turns codes into audio a few frames at a time without
audible seams, and how that reaches the client. Code:
`src/audio_tokenizer_decoder.cpp`, `src/qwen3_tts.cpp`, `src/server.cpp`.

**Every production path goes through it**, not only live streaming. Decoding a
whole utterance in one graph needs ~15 MB of VRAM per frame and does not fit.
One-shot `decode()` is what the tests compare against.

(This replaces the June 2026 implementation plan. The plan itself, phase by
phase, is in git: `git show 46175c7:docs/streaming_design.md`.)

## What has to be carried between chunks

The decoder is causal: no sample depends on a later frame. So a chunk needs only
what came before it, and there are three kinds of that.

| state | where it comes from | size |
|---|---|---|
| **attention KV** | 8 `pre_tfm` layers, each looking at every earlier frame | 64 KB per frame, grows with the utterance |
| **conv tails** | every causal conv needs the last `(k-1)·dilation` input samples | fixed |
| **transpose overlaps** | the unfinished right edge of four transposed convs | fixed |

All of it lives in host memory between calls (`past_k_hosts_`, `tail_rings_`,
`conv_t_overlap_hosts_`, `n_past_`) and is copied to the device and back for
every chunk. `stream_reset()` clears it, and must be called between utterances.

### Conv tails

One-shot decoding pads each causal conv with zeros on the left. Streaming puts
the end of the previous chunk there instead: `make_causal_tail()` concatenates a
`tail_*` input in front of the signal and emits the last samples of the result
as `next_tail_*`, which the driver stores for the next call. With zeros in the
tail the graph is the one-shot graph, so both modes share one `build_graph()`.

| conv | tail length |
|---|---|
| `pre_conv` | 2 |
| `upsample.0/1` depthwise, `dec.0`, `dec.6` | 6 |
| residual blocks in `dec.1..4`, dilation 1 / 3 / 9 | 6 / 18 / 54 |

Seventeen tails in all.

### Transpose overlaps

The four decoder blocks upsample with a transposed conv whose kernel is twice
its stride `s`. Neighbouring inputs therefore overlap by `s` output samples, and
the last `s` samples of a chunk are incomplete: the next input still has to add
to them.

So `apply_decoder_block()` holds them back. The next chunk adds them onto its own
first `s` samples and emits the sum. The first chunk also drops its leading `s`
samples, which is the trim one-shot decoding does. Trimming every chunk the
one-shot way would lose `2s` samples at each boundary, which is audible.

The two `upsample` blocks have kernel equal to stride. Nothing overlaps there.

### Attention

RoPE positions and the mask continue from `n_past`, so a frame gets the same
position and sees the same past whichever chunk it lands in.

## Is it the same audio?

The same speech, not the same bits. Attention over a different number of keys
sums its terms in a different order, and the conv tower amplifies the last bit
to about 0.2% of peak. That happens on the CPU as much as on a GPU, and between
two chunk sizes as much as between chunked and one-shot
([29](history/fixed-issues.md#29)). **Same chunk size, same bytes.**

`streaming_parity_test` therefore checks for an error 45 dB below the signal and
no sample further off than 5% of the peak. Healthy builds measure around -55 dB
on its random codes. Broken state shows up as a burst at a chunk boundary, tens
of dB louder. If the test fails, compare one-shot on that backend with one-shot
on the CPU before suspecting the state: twice it was the backend's arithmetic
([1](history/fixed-issues.md#1), [14](history/fixed-issues.md#14)).

## From the talker to the client

`TTSTransformer::generate()` calls back after every frame.
`Qwen3TTS::synthesize_internal()` collects frames into batches and decodes each
one as it fills:

- **CUDA, ROCm, Metal**: on a worker thread (`decode_pipeline`), overlapped with
  generation. Batches of 16 by default, so decoding starts early.
- **Vulkan, CPU**: a live stream uses the same worker thread. A one-shot request
  decodes after generation instead, 100 frames at a time: on Vulkan the overlap
  works but wins nothing ([5](history/fixed-issues.md#5)).

PCM is always delivered from the calling thread, in order. For a live stream the
server runs synthesis inside httplib's content provider and writes each batch as
it arrives: raw bytes, Ogg pages or MP3 frames for `stream_format=audio`,
base64 `speech.audio.delta` events for `sse`. A client that hangs up makes the
write fail, which stops generation.

## Cloned voices: the warm-up

With an ICL voice the vocoder first decodes the ~150 reference frames and throws
the audio away, so that the speech starts already in that voice. The state after
it depends only on the reference, so `warmup_decoder_for_icl()` keeps a snapshot
per voice (~10 MB, 16 voices at most) and restores it on later requests. The
cache is process-wide on purpose: the server destroys `Qwen3TTS` on idle unload.
