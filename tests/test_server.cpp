// test_server.cpp — runs the real qwen3-tts-server binary and talks to it.
//
// Nothing else in ctest starts the server. It covers what only shows up with a
// live process: admission control, a client that leaves the queue, how a
// malformed field is reported, whether SIGTERM ends it cleanly, and whether it
// answers while the voice library is still being encoded
// (known-issues.md #32-#34, #36).
//
// Needs QWEN3_TTS_TEST_MODEL and QWEN3_TTS_TEST_VOCODER; exits 77 (ctest
// "skipped") without them. Runs in the build directory and leaves
// test_server.log there.

#include "test_fixtures.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

using json = nlohmann::json;

namespace {

const char * const LOG  = "test_server.log";
const char * const TEXT = "One two three four five six seven eight nine ten, "
                          "and then some more words to speak.";
const char * const VOICES = "test_server_voices";
const int          N_VOICES = 8;
int failures = 0;
int port     = 0;

void check(bool ok, const std::string & name, const std::string & detail) {
    printf("%s %-34s %s\n", ok ? "ok  " : "FAIL", name.c_str(), detail.c_str());
    if (!ok) failures++;
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family      = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(a);
    bind(fd, (sockaddr *) &a, len);
    getsockname(fd, (sockaddr *) &a, &len);
    close(fd);
    return ntohs(a.sin_port);
}

pid_t start_server(const std::string & bin, const std::string & model, const std::string & vocoder) {
    const pid_t pid = fork();
    if (pid == 0) {
        const int fd = open(LOG, O_CREAT | O_TRUNC | O_WRONLY, 0644);
        dup2(fd, 1);
        dup2(fd, 2);
        const std::string p = std::to_string(port);
        execl(bin.c_str(), bin.c_str(), "-m", model.c_str(), "-v", vocoder.c_str(),
              "-p", p.c_str(), "--max-queue", "1", "--voices-dir", VOICES,
              (char *) nullptr);
        _exit(127);
    }
    return pid;
}

std::string server_log() {
    std::ifstream f(LOG);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Status, or -1 when there was no answer. The client is closed on return.
int speak(json body, std::string * reply = nullptr, int timeout_ms = 120000) {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(timeout_ms / 1000, (timeout_ms % 1000) * 1000);
    auto res = cli.Post("/v1/audio/speech", body.dump(), "application/json");
    if (!res) return -1;
    if (reply) *reply = res->body;
    return res->status;
}

json request(bool live) {
    json b = {{"input", TEXT}, {"language", "en"}, {"seed", 1}, {"response_format", "pcm"}};
    if (live) {
        b["stream_format"]     = "audio";
        b["stream_batch_size"] = 16;
    }
    return b;
}

// A library with no caches, so that starting the server means encoding it.
bool make_voices(const std::string & sample_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (int i = 1; i <= N_VOICES; ++i) {
        const std::string dir = std::string(VOICES) + "/v" + std::to_string(i);
        fs::create_directories(dir, ec);
        fs::remove(dir + "/cache.bin", ec);
        for (const char * f : {"/sample.mp3", "/sample.txt"}) {
            fs::copy_file(sample_dir + f, dir + f, fs::copy_options::overwrite_existing, ec);
            if (ec) return false;
        }
    }
    return true;
}

json warm_state() {
    httplib::Client cli("127.0.0.1", port);
    auto res = cli.Get("/health");
    const json h = json::parse(res ? res->body : "", nullptr, false);
    return h.is_object() ? h.value("voices", json::object()) : json::object();
}

// Runs right after start. Neither the voice list nor a request for the last
// voice may wait for the whole library: warming is still on when they return.
void test_warmup() {
    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(120, 0);
    auto list = cli.Get("/v1/audio/voices");
    json w = warm_state();
    const std::string last = "v" + std::to_string(N_VOICES);
    check(list && list->status == 200 && list->body.find(last) != std::string::npos &&
          w.value("warming", false), "voice list during warm-up", w.dump());

    json b = request(false);
    b["input"] = "One two three.";
    b["voice"] = last;
    const int st = speak(b);
    w = warm_state();
    check(st == 200 && w.value("warming", false), "cold voice during warm-up",
          std::to_string(st) + " " + w.dump());

    for (int i = 0; i < 1200 && w.value("warming", false); ++i) {
        sleep_ms(100);
        w = warm_state();
    }
    check(!w.value("warming", true) && w.value("warmed", 0) == N_VOICES, "warm-up finishes", w.dump());
}

// Six at once against one running plus one waiting: exactly two get in.
void test_queue_limit(bool live) {
    std::atomic<int> n200{0}, n429{0}, other{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 6; ++i) {
        threads.emplace_back([&] {
            const int st = speak(request(live));
            (st == 200 ? n200 : st == 429 ? n429 : other)++;
        });
    }
    for (auto & t : threads) t.join();
    check(n200 == 2 && n429 == 4, live ? "queue limit, live stream" : "queue limit, one-shot",
          "200: " + std::to_string(n200) + ", 429: " + std::to_string(n429) +
          ", other: " + std::to_string(other));
}

void test_bad_types() {
    const std::vector<std::pair<const char *, json>> cases = {
        {"instructions", nullptr}, {"voice", {{"id", "x"}}}, {"input", 123}, {"temperature", "0.9"},
    };
    for (const auto & [field, value] : cases) {
        json b = request(false);
        b[field] = value;
        std::string reply;
        const int st = speak(b, &reply);
        const json e = json::parse(reply, nullptr, false);
        const bool named = e.is_object() && e.contains("error") &&
            e["error"].value("message", "").find(field) != std::string::npos;
        check(st == 400 && named, std::string("wrong type for '") + field + "'",
              std::to_string(st) + " " + reply);
    }
    check(speak(json::array({1})) == 400, "body is not an object", "");
}

// A stream abandoned while it waits must not be synthesized.
void test_leave_queue() {
    std::thread first([] { speak(request(true)); });
    sleep_ms(200);
    speak(request(true), nullptr, 200);   // gives up while the first one runs
    first.join();
    bool seen = false;
    for (int i = 0; i < 50 && !seen; ++i) {
        seen = server_log().find("gave up while queued") != std::string::npos;
        if (!seen) sleep_ms(100);
    }
    check(seen, "stream abandoned in the queue", seen ? "skipped" : "was synthesized anyway");
}

// SIGTERM with one request running and one waiting: both are answered, the
// process exits by itself, and it does not sit through the work first.
void test_sigterm(pid_t pid) {
    json b = request(false);
    std::string text;
    for (int i = 0; i < 12; ++i) text += std::string(TEXT) + " ";
    b["input"] = text;
    int st[2] = {0, 0};
    std::thread t0([&] { st[0] = speak(b); });
    std::thread t1([&] { st[1] = speak(b); });
    sleep_ms(700);

    const auto begin = std::chrono::steady_clock::now();
    kill(pid, SIGTERM);
    int   status = 0;
    pid_t done   = 0;
    long long ms = 0;
    while (done == 0 && ms < 9000) {   // docker's default grace period is 10 s
        sleep_ms(20);
        done = waitpid(pid, &status, WNOHANG);
        ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - begin).count();
    }
    if (done == 0) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
    }
    t0.join();
    t1.join();
    check(done == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0, "SIGTERM mid-synthesis",
          (done == pid ? "exited" : "had to be killed") + std::string(" after ") +
          std::to_string(ms) + " ms, wait status " + std::to_string(status));
    check(st[0] == 503 && st[1] == 503, "requests cut off by SIGTERM",
          std::to_string(st[0]) + " and " + std::to_string(st[1]));
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <qwen3-tts-server> <reference voice dir>\n", argv[0]);
        return 1;
    }
    const std::string model   = qwen3_tts_test::model_path_from_env("QWEN3_TTS_TEST_MODEL", "");
    const std::string vocoder = qwen3_tts_test::model_path_from_env("QWEN3_TTS_TEST_VOCODER", "");
    if (!qwen3_tts_test::fixtures_present({argv[1], model, vocoder})) {
        return qwen3_tts_test::SKIP_EXIT_CODE;
    }

    if (!make_voices(argv[2])) {
        printf("FAIL cannot copy the reference voice from %s\n", argv[2]);
        return 1;
    }
    port = free_port();
    const pid_t pid = start_server(argv[1], model, vocoder);
    bool up = false;
    for (int i = 0; i < 600 && !up; ++i) {
        if (waitpid(pid, nullptr, WNOHANG) != 0) break;
        httplib::Client cli("127.0.0.1", port);
        auto res = cli.Get("/health");
        up = res && res->status == 200;
        if (!up) sleep_ms(100);
    }
    if (!up) {
        printf("FAIL server did not start\n%s\n", server_log().c_str());
        kill(pid, SIGKILL);
        return 1;
    }

    test_warmup();
    test_bad_types();
    test_queue_limit(false);
    test_queue_limit(true);
    test_leave_queue();
    test_sigterm(pid);

    if (failures) {
        printf("\nFAIL: %d check(s) failed, server log in %s\n", failures, LOG);
        return 1;
    }
    printf("\nPASS\n");
    return 0;
}
