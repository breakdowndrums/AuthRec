// Text → look with a small LLM (llama.cpp): the fixed part of the prompt (system prompt and
// examples) is evaluated once when the model loads; each request rolls the cache back to it, adds
// the user's words and samples JSON under a grammar. Used by the app (lookgen_jni.cpp) and by
// lookgen_cli.cpp (Mac and adb tests).
#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;

namespace lookgen {

struct Stats {
    int64_t loadMs = 0, prefixTokens = 0, prefixMs = 0;
    int64_t promptTokens = 0, promptMs = 0, genTokens = 0, genMs = 0, forcedTokens = 0, steps = 0;
};

// What a load or a request is doing, read by the UI from another thread, and its cancel switch.
// One per caller; load() and generate() reset it as they start (cancel included).
struct Progress {
    enum Stage { IDLE = 0, LOADING = 1, READING_PROMPT = 2, READING_WORDS = 3, WRITING = 4 };
    std::atomic<int> stage{IDLE};
    std::atomic<int> done{0}, total{0};  // LOADING: per mille; READING_*: tokens; WRITING: tokens so far
    std::atomic<bool> cancel{false};
    std::atomic<bool> fromState{false};  // the prompt's evaluation came from the saved state file

    void set(int s, int d, int t) { total = t; done = d; stage = s; }
    void setText(const std::string& t) { std::lock_guard<std::mutex> l(m); text = t; }
    std::string getText() { std::lock_guard<std::mutex> l(m); return text; }

private:
    std::mutex m;
    std::string text;  // the answer so far (WRITING)
};

class Llm {
public:
    // Null on failure or cancel (error says why: "cancelled" for a cancel). `statePath`: where the
    // evaluated prefix is kept between loads (empty: not kept); used when its tokens match.
    static Llm* load(const std::string& path, const std::string& prefix, int threads, int ctx,
                     const std::string& statePath, Progress* progress, std::string& error);
    ~Llm();
    // `prompt` is everything after the prefix. Empty on failure or cancel (error says why).
    // `keys`/`entryKeys`: the object's keys in the grammar's fixed order, and those of the mixer's
    // entries; when the model writes the comma (or brace) before a key, the key itself is fed in
    // one batch instead of a token at a time (empty: no fast-forward).
    std::string generate(const std::string& prompt, const std::string& grammar, const std::vector<std::string>& keys,
                         const std::vector<std::string>& entryKeys, int maxTokens, float temperature, uint32_t seed,
                         Progress* progress, std::string& error);
    Stats stats;

private:
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    int nPrefix = 0;
    // Tokens [pos0, pos0 + n) in steps of at most `step` (0: the context's batch); counts them in
    // `progress` and stops between steps on its cancel.
    bool decode(const int32_t* tokens, int n, int pos0, Progress* progress = nullptr, int step = 0);
};

}  // namespace lookgen
