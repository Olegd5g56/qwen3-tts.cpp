// test_out_of_memory.cpp — a failed KV cache allocation must cost one request,
// not the process (known-issues.md #38).
//
// The linker sends every ggml_backend_alloc_ctx_tensors() call here first (see
// --wrap in CMakeLists.txt), so the allocator can be told to fail without
// filling a real card.
//
// Needs QWEN3_TTS_TEST_MODEL and QWEN3_TTS_TEST_VOCODER; exits 77 (ctest
// "skipped") without them.

#include "qwen3_tts.h"
#include "test_fixtures.h"

#include "ggml-alloc.h"

#include <cstdio>
#include <string>

namespace {
int  skip_allocs = 0;      // let this many through before failing
bool failing     = false;
int  failures    = 0;
}

extern "C" ggml_backend_buffer_t __real_ggml_backend_alloc_ctx_tensors(ggml_context * ctx, ggml_backend_t backend);
extern "C" ggml_backend_buffer_t __wrap_ggml_backend_alloc_ctx_tensors(ggml_context * ctx, ggml_backend_t backend) {
    if (failing && skip_allocs-- <= 0) return nullptr;
    return __real_ggml_backend_alloc_ctx_tensors(ctx, backend);
}

int main() {
    const std::string model   = qwen3_tts_test::model_path_from_env("QWEN3_TTS_TEST_MODEL", "");
    const std::string vocoder = qwen3_tts_test::model_path_from_env("QWEN3_TTS_TEST_VOCODER", "");
    if (!qwen3_tts_test::fixtures_present({model, vocoder})) {
        return qwen3_tts_test::SKIP_EXIT_CODE;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);   // a crash must not eat the results

    qwen3_tts::Qwen3TTS tts;
    if (!tts.load_model_files(model, vocoder)) {
        printf("FAIL load: %s\n", tts.get_error().c_str());
        return 1;
    }

    auto expect = [&](const char * name, const std::string & text, bool want_ok) {
        qwen3_tts::tts_params p;
        p.seed           = 1;
        p.print_progress = false;
        p.print_timing   = false;
        const auto r  = tts.synthesize(text, p);
        const bool ok = r.success == want_ok && r.audio.empty() == !want_ok;
        printf("%s %-42s %s\n", ok ? "ok  " : "FAIL", name,
               r.success ? "spoke" : r.error_msg.c_str());
        if (!ok) failures++;
    };

    const std::string shorter = "One two three.";
    std::string       longer;
    for (int i = 0; i < 12; ++i) longer += "One two three four five six seven. ";

    // The first request allocates the talker's cache, then the code predictor's.
    failing = true;  skip_allocs = 1;
    expect("code predictor cache: allocation fails", shorter, false);
    skip_allocs = 0;
    expect("code predictor cache: still no memory", shorter, false);
    failing = false;
    expect("code predictor cache: memory is back", shorter, true);

    // A longer text needs a larger talker cache than the one now held.
    failing = true;  skip_allocs = 0;
    expect("talker cache: allocation fails", longer, false);
    expect("talker cache: still no memory", longer, false);
    failing = false;
    expect("talker cache: memory is back", shorter, true);

    printf(failures ? "\nFAIL: %d check(s) failed\n" : "\nPASS\n", failures);
    return failures ? 1 : 0;
}
