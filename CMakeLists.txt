cmake_minimum_required(VERSION 3.14)
project(qwen3-tts-ggml VERSION 0.1.0 LANGUAGES C CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build for the machine doing the building. OFF by default: a -march=native
# binary run on a different CPU dies with SIGILL and no useful message, and
# "built on the workstation, deployed on the mini-PC" is a normal thing to do.
# Turn it on when the build host and the run host are the same machine.
#
# This governs ggml too (see below). Splitting the two would produce a binary
# that is portable in our sources and not in ggml's, which is no kind of
# portable at all.
option(QWEN3_TTS_NATIVE "Optimize for the build machine's CPU (-march=native)" OFF)

# Compiler flags
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")
    if(QWEN3_TTS_NATIVE)
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
    endif()
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
endif()

# Timing instrumentation option
option(QWEN3_TTS_TIMING "Enable detailed timing instrumentation" OFF)
if(QWEN3_TTS_TIMING)
    add_compile_definitions(QWEN3_TTS_TIMING)
endif()

# CoreML code predictor bridge (macOS only)
option(QWEN3_TTS_COREML "Enable CoreML code predictor bridge on macOS" ON)
if(APPLE AND QWEN3_TTS_COREML)
    enable_language(OBJCXX)
endif()

# Find threads
find_package(Threads REQUIRED)

# System pkg-config deps shared across targets
find_package(PkgConfig REQUIRED)

# Audio codec dependencies — used by both the CLI (save_audio_file ext sniffing) and the server.
# libmpg123: MP3 decoding for reference audio (CLI --reference *.mp3, voice library sample.mp3).
# libopusenc: Ogg/Opus encoding for output (-o foo.opus, server response_format=opus).
# lame: MP3 encoding for output (-o foo.mp3, server response_format=mp3) — pkg-config module is `lame`,
#       library is libmp3lame; VBR -V 4 (~70 kbps mono speech), no client-facing knob.
pkg_check_modules(MPG123  REQUIRED IMPORTED_TARGET libmpg123)
pkg_check_modules(OPUSENC REQUIRED IMPORTED_TARGET libopusenc)
pkg_check_modules(LAME    REQUIRED IMPORTED_TARGET lame)
pkg_check_modules(SOXR    REQUIRED IMPORTED_TARGET soxr)

# Server dependencies (header-only, fetched at configure time)
option(QWEN3_TTS_SERVER "Build the OpenAI-compatible TTS server" ON)
if(QWEN3_TTS_SERVER)
    include(FetchContent)
    FetchContent_Declare(httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG        v0.20.0
    )
    FetchContent_Declare(nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG        v3.11.3
    )
    FetchContent_MakeAvailable(httplib nlohmann_json)
endif()

# PIC is needed for the shared library — set globally so GGML libs get it too
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# GGML as subdirectory — options like GGML_VULKAN, GGML_METAL pass through
# automatically. GGML_NATIVE is the exception: it defaults to ON in ggml, so it
# has to be pinned to ours before the subdirectory is added, or the CPU backend
# is built for this machine no matter what QWEN3_TTS_NATIVE says.
set(GGML_NATIVE ${QWEN3_TTS_NATIVE} CACHE BOOL "ggml: optimize for the build machine" FORCE)
set(GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ggml")
add_subdirectory(${GGML_DIR})

# Shared stderr logger — tiny library that every other lib pulls in, so
# log_info/log_warn/log_error resolve no matter which combination of libraries
# a binary (CLI, server, individual test) links against. It also carries the
# other two things every layer needs and nobody should own: the op profiler and
# env_config (the single place the QWEN3_TTS_* switches are read). Depends on ggml for
# the install_ggml_log_bridge() routine that funnels ggml_vulkan: / ggml_metal:
# chatter through the same formatter.
add_library(qwen3_log STATIC src/log.cpp src/op_profiler.cpp src/env_config.cpp)
target_include_directories(qwen3_log PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(qwen3_log PUBLIC ggml)

# Text tokenizer library
add_library(text_tokenizer STATIC
    src/text_tokenizer.cpp
    src/tokenizer_unicode.cpp
    src/tokenizer_unicode_data.cpp
    src/gguf_loader.cpp
)
target_include_directories(text_tokenizer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(text_tokenizer PUBLIC
    ggml
    Threads::Threads
    qwen3_log
)

# TTS Transformer library (GGML-based + optional CoreML bridge)
set(TTS_TRANSFORMER_SOURCES
    src/gguf_loader.cpp
    src/tts_transformer.cpp
)
if(APPLE AND QWEN3_TTS_COREML)
    list(APPEND TTS_TRANSFORMER_SOURCES src/coreml_code_predictor.mm)
    set_source_files_properties(src/coreml_code_predictor.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
    list(APPEND TTS_TRANSFORMER_SOURCES src/coreml_code_predictor_stub.cpp)
endif()

add_library(tts_transformer STATIC
    ${TTS_TRANSFORMER_SOURCES}
)
target_include_directories(tts_transformer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(tts_transformer PUBLIC
    ggml
    Threads::Threads
    qwen3_log
)
if(APPLE AND QWEN3_TTS_COREML)
    target_link_libraries(tts_transformer PUBLIC
        "-framework Foundation"
        "-framework CoreML"
    )
endif()

# Audio tokenizer encoder library (GGML-based)
add_library(audio_tokenizer_encoder STATIC
    src/audio_tokenizer_encoder.cpp
    src/gguf_loader.cpp
)
target_include_directories(audio_tokenizer_encoder PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(audio_tokenizer_encoder PUBLIC
    ggml
    Threads::Threads
    qwen3_log
)

# Audio codec encoder library (Mimi encoder for ICL voice cloning)
add_library(audio_codec_encoder STATIC
    src/audio_codec_encoder.cpp
    src/gguf_loader.cpp
)
target_include_directories(audio_codec_encoder PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(audio_codec_encoder PUBLIC
    ggml
    Threads::Threads
    qwen3_log
)

# Audio tokenizer decoder library (GGML-based)
add_library(audio_tokenizer_decoder STATIC
    src/audio_tokenizer_decoder.cpp
    src/gguf_loader.cpp
)
target_include_directories(audio_tokenizer_decoder PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(audio_tokenizer_decoder PUBLIC
    ggml
    Threads::Threads
    qwen3_log
)

# Qwen3 TTS library (full pipeline)
add_library(qwen3_tts STATIC
    src/qwen3_tts.cpp
    src/audio_streamers.cpp
)
target_include_directories(qwen3_tts PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GGML_DIR}/include
)
target_link_libraries(qwen3_tts PUBLIC
    text_tokenizer
    tts_transformer
    audio_tokenizer_encoder
    audio_codec_encoder
    audio_tokenizer_decoder
    Threads::Threads
)
target_link_libraries(qwen3_tts PRIVATE
    PkgConfig::MPG123
    PkgConfig::SOXR
)
# OPUSENC + LAME are PUBLIC because the streamer types declared in
# audio_streamers.h embed lame_t / OggOpusEnc* members, so any consumer
# that includes that header (e.g. server.cpp) needs the include paths.
target_link_libraries(qwen3_tts PUBLIC
    PkgConfig::OPUSENC
    PkgConfig::LAME
)

# Shared library with C API (for Nim FFI)
add_library(qwen3tts_shared SHARED
    src/qwen3tts_c_api.cpp
)
set_target_properties(qwen3tts_shared PROPERTIES
    OUTPUT_NAME "qwen3tts"
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)
target_include_directories(qwen3tts_shared PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(qwen3tts_shared PRIVATE
    qwen3_tts
)

# CLI executable
add_executable(qwen3-tts-cli
    src/main.cpp
    src/voice_store.cpp
)
target_link_libraries(qwen3-tts-cli PRIVATE
    qwen3_tts
)

# Quantiser: re-quantises a GGUF to a type the Python converter cannot write.
# Links ggml only - it never loads the model, it walks the file tensor by tensor.
add_executable(qwen3-tts-quantize
    src/quantize.cpp
)
target_link_libraries(qwen3-tts-quantize PRIVATE
    ggml
    Threads::Threads
)

# Test executable for tokenizer
add_executable(test_tokenizer
    tests/test_tokenizer.cpp
)
target_link_libraries(test_tokenizer PRIVATE
    text_tokenizer
    Threads::Threads
)

# Test executable for audio encoder
add_executable(test_encoder
    tests/test_encoder.cpp
)
target_link_libraries(test_encoder PRIVATE
    audio_tokenizer_encoder
    Threads::Threads
)

# Test executable for transformer
add_executable(test_transformer
    tests/test_transformer.cpp
)
target_link_libraries(test_transformer PRIVATE
    tts_transformer
    Threads::Threads
)

# Streaming-vs-oneshot parity test for the audio decoder
add_executable(test_streaming_parity
    tests/test_streaming_parity.cpp
)
target_link_libraries(test_streaming_parity PRIVATE
    audio_tokenizer_decoder
    Threads::Threads
)

# ICL diagnostic dump
add_executable(test_icl_dump
    tests/test_icl_dump.cpp
)
target_link_libraries(test_icl_dump PRIVATE
    qwen3_tts
    Threads::Threads
)

# C ABI smoke test. Built as C on purpose: the header has to compile the way an
# FFI consumer will compile it, and linking the real .so is what proves the
# library exports what the header promises.
# Runs the CLI binary as a subprocess, so it links nothing of its own.
add_executable(test_cli
    tests/test_cli.cpp
)
target_link_libraries(test_cli PRIVATE
    Threads::Threads
)

add_executable(test_c_api
    tests/test_c_api.c
)
target_link_libraries(test_c_api PRIVATE
    qwen3tts_shared
)
if(NOT APPLE)
    # libqwen3tts.so leaves the CUDA/HIP driver entry points (cuMemMap and
    # friends) to be resolved at load time from the driver's own libcuda.so.1.
    # A build container has the CUDA toolkit but no driver — only the stub — so
    # without this the linker fails here, and only here, because this is the
    # one target that links the shared library. The symbols are real and
    # resolve at runtime on any machine that has a GPU to use.
    target_link_options(test_c_api PRIVATE -Wl,--allow-shlib-undefined)
endif()

# Makes KV cache allocations fail on demand. --wrap is a GNU ld / lld option.
if(NOT APPLE)
    add_executable(test_out_of_memory
        tests/test_out_of_memory.cpp
    )
    target_link_libraries(test_out_of_memory PRIVATE
        qwen3_tts
        Threads::Threads
    )
    target_link_options(test_out_of_memory PRIVATE -Wl,--wrap=ggml_backend_alloc_ctx_tensors)
endif()

# Server executable (OpenAI-compatible TTS API)
if(QWEN3_TTS_SERVER)
    add_executable(qwen3-tts-server
        src/server.cpp
        src/server_args.cpp
        src/server_audio.cpp
        src/voice_store.cpp
    )
    target_link_libraries(qwen3-tts-server PRIVATE
        qwen3_tts
        httplib::httplib
        nlohmann_json::nlohmann_json
    )

    # Talks HTTP to the server binary, so it links the client side only.
    add_executable(test_server
        tests/test_server.cpp
    )
    target_link_libraries(test_server PRIVATE
        httplib::httplib
        nlohmann_json::nlohmann_json
        Threads::Threads
    )
endif()

# Install targets
# collect installable targets
set(_install_targets text_tokenizer tts_transformer audio_tokenizer_encoder audio_codec_encoder audio_tokenizer_decoder qwen3_tts qwen3tts_shared qwen3-tts-cli)
if(QWEN3_TTS_SERVER)
    list(APPEND _install_targets qwen3-tts-server)
endif()
install(TARGETS ${_install_targets}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(FILES
    src/gguf_loader.h
    src/text_tokenizer.h
    src/tts_transformer.h
    src/coreml_code_predictor.h
    src/audio_tokenizer_encoder.h
    src/audio_codec_encoder.h
    src/audio_tokenizer_decoder.h
    src/qwen3_tts.h
    src/qwen3tts_c_api.h
    src/env_config.h
    DESTINATION include
)

# CTest support
enable_testing()
add_test(NAME tokenizer_test
    COMMAND test_tokenizer
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME encoder_test
    COMMAND test_encoder --tokenizer models/qwen3-tts-0.6b-f16.gguf --audio clone.wav --reference reference/ref_audio_embedding.bin
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME transformer_test
    COMMAND test_transformer
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME streaming_parity_test
    COMMAND test_streaming_parity
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME c_api_test
    COMMAND test_c_api
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
# The CLI is passed in by path: the test runs the real binary, not a copy of
# its logic, and the working directory is the source tree so the reference clip
# in benchmarks/voice resolves.
add_test(NAME cli_test
    COMMAND test_cli $<TARGET_FILE:qwen3-tts-cli>
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
if(NOT APPLE)
    add_test(NAME out_of_memory_test
        COMMAND test_out_of_memory
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
    set_tests_properties(out_of_memory_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(QWEN3_TTS_SERVER)
    add_test(NAME server_test
        COMMAND test_server $<TARGET_FILE:qwen3-tts-server>
                ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/voice
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    )
    set_tests_properties(server_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# The reference tests need model ggufs and binary dumps from the original
# Python implementation, none of which are in the repo. Without them the tests
# report themselves as skipped (exit 77) rather than failed, so a red ctest run
# still means something. Set QWEN3_TTS_TEST_MODEL / QWEN3_TTS_TEST_VOCODER to
# local ggufs to run the ones that need only a model.
set_tests_properties(
    encoder_test transformer_test streaming_parity_test c_api_test cli_test
    PROPERTIES SKIP_RETURN_CODE 77
)
