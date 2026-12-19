// Text → look with a small LLM (llama.cpp): the fixed part of the prompt (system prompt and
// examples) is evaluated once when the model loads; each request rolls the cache back to it, adds
// the user's words and samples JSON under a grammar. Used by the app (lookgen_jni.cpp) and by
// lookgen_cli.cpp (Mac and adb tests).
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;

namespace lookgen {

struct Stats {
    int64_t loadMs = 0, prefixTokens = 0, prefixMs = 0;
    int64_t promptTokens = 0, promptMs = 0, genTokens = 0, genMs = 0, forcedTokens = 0, steps = 0;
};

class Llm {
public:
    // Null on failure (error says why).
    static Llm* load(const std::string& path, const std::string& prefix, int threads, int ctx, std::string& error);
    ~Llm();
    // `prompt` is everything after the prefix. Empty on failure or cancel (error says why).
    // `keys`/`entryKeys`: the object's keys in the grammar's fixed order, and those of the mixer's
    // entries; when the model writes the comma (or brace) before a key, the key itself is fed in
    // one batch instead of a token at a time (empty: no fast-forward).
    std::string generate(const std::string& prompt, const std::string& grammar, const std::vector<std::string>& keys,
                         const std::vector<std::string>& entryKeys, int maxTokens, float temperature, uint32_t seed,
                         std::string& error);
    void cancel() { cancelled = true; }
    Stats stats;

private:
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    int nPrefix = 0;
    std::atomic<bool> cancelled{false};
    bool decode(const int32_t* tokens, int n, int pos0);
};

}  // namespace lookgen
