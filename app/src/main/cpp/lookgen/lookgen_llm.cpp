#include "lookgen_llm.h"

#include <chrono>
#include <vector>

#include "llama.h"

namespace lookgen {

static int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text) {
    // The text carries its own special tokens (<bos>, <|turn>…): parse them, add none.
    int n = -llama_tokenize(vocab, text.data(), (int32_t)text.size(), nullptr, 0, false, true);
    std::vector<llama_token> out(n);
    if (llama_tokenize(vocab, text.data(), (int32_t)text.size(), out.data(), n, false, true) < 0) out.clear();
    return out;
}

bool Llm::decode(const int32_t* tokens, int n, int pos0) {
    const int step = (int)llama_n_batch(ctx);
    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    bool ok = true;
    for (int s = 0; s < n && ok; s += step) {
        const int m = std::min(step, n - s);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < m; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[s + i]);
            const llama_pos pos = pos0 + s + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        llama_batch_ext_set_output_logits(batch, m - 1, s + m == n);
        ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    }
    llama_batch_ext_free(batch);
    return ok;
}

Llm* Llm::load(const std::string& path, const std::string& prefix, int threads, int ctxSize, std::string& error) {
    static bool init = [] { llama_backend_init(); return true; }();
    (void)init;
    const int64_t t0 = nowMs();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) { error = "could not load the model file"; return nullptr; }
    auto cp = llama_context_default_params();
    cp.n_ctx = ctxSize;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.swa_full = true;  // each request rolls back to the prefix: the sliding-window layers must keep it all
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) { llama_model_free(model); error = "could not create a context"; return nullptr; }
    auto* llm = new Llm();
    llm->model = model;
    llm->ctx = ctx;
    llm->stats.loadMs = nowMs() - t0;
    auto toks = tokenize(llama_model_get_vocab(model), prefix);
    const int64_t t1 = nowMs();
    if (toks.empty() || !llm->decode(toks.data(), (int)toks.size(), 0)) {
        delete llm;
        error = "could not evaluate the prompt";
        return nullptr;
    }
    llm->nPrefix = (int)toks.size();
    llm->stats.prefixTokens = llm->nPrefix;
    llm->stats.prefixMs = nowMs() - t1;
    return llm;
}

Llm::~Llm() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
}

// Which key text is forced after `out` (json.dumps layout, as in the grammar): the rest of
// ` "key":` once the model has written the comma before it (or the brace before the first key).
// Not the space after the colon: the model writes it merged with the value (" -", " false",
// " [{\""), and a lone space token pushes it away from negative numbers and from the mixer.
// Tracks nesting: top level, inside the mixer array, inside one of its entries.
struct Forcer {
    const std::vector<std::string>& keys;
    const std::vector<std::string>& entryKeys;
    int depth = 0;       // 0 outside, 1 top object, 2 mixer array, 3 entry object
    int key = 0, entryKey = 0;
    bool inString = false;

    std::string pending;  // forced text not yet written

    // Feed text the model or we produced; returns the text now forced (or ""). A piece that
    // already holds the start of it (", " before a key) leaves only the rest.
    std::string feed(const std::string& text) {
        for (char c : text) {
            if (!pending.empty()) {
                if (c == pending[0]) pending.erase(0, 1); else pending.clear();
            }
            if (inString) { if (c == '"') inString = false; continue; }
            switch (c) {
                case '"': inString = true; break;
                case '{':
                    if (depth == 0) { depth = 1; key = 0; if (!keys.empty()) pending = "\"" + keys[0] + "\":"; }
                    else if (depth == 2) { depth = 3; entryKey = 0; if (!entryKeys.empty()) pending = "\"" + entryKeys[0] + "\":"; }
                    break;
                case '[': if (depth == 1) depth = 2; break;
                case ']': if (depth == 2) depth = 1; break;
                case '}': if (depth == 3) depth = 2; else if (depth == 1) depth = 0; break;
                case ',':
                    if (depth == 1 && key + 1 < (int)keys.size()) pending = " \"" + keys[++key] + "\":";
                    else if (depth == 3 && entryKey + 1 < (int)entryKeys.size()) pending = " \"" + entryKeys[++entryKey] + "\":";
                    break;
            }
        }
        return pending;
    }
};

std::string Llm::generate(const std::string& prompt, const std::string& grammar, const std::vector<std::string>& keys,
                          const std::vector<std::string>& entryKeys, int maxTokens, float temperature, uint32_t seed,
                          std::string& error) {
    cancelled = false;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    llama_memory_seq_rm(llama_get_memory(ctx), 0, nPrefix, -1);
    auto toks = tokenize(vocab, prompt);
    int64_t t = nowMs();
    if (toks.empty() || !decode(toks.data(), (int)toks.size(), nPrefix)) { error = "could not evaluate the request"; return {}; }
    stats.promptTokens = (int64_t)toks.size();
    stats.promptMs = nowMs() - t;
    llama_sampler* chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler* g = llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
    if (!g) { llama_sampler_free(chain); error = "bad grammar"; return {}; }
    llama_sampler_chain_add(chain, g);
    llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    Forcer forcer{keys, entryKeys};
    std::string out;
    int pos = nPrefix + (int)toks.size();
    int n = 0, forced = 0, steps = 0;
    t = nowMs();
    while (n < maxTokens) {
        if (cancelled) { error = "cancelled"; out.clear(); break; }
        llama_token id = llama_sampler_sample(chain, ctx, -1);  // also accepts it into the grammar
        if (llama_vocab_is_eog(vocab, id)) break;
        char buf[256];
        const int k = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        std::string piece = k > 0 ? std::string(buf, k) : std::string();
        out += piece;
        std::vector<llama_token> batch{id};
        ++n;
        // Text the grammar forces next goes in with this token, in one step.
        for (std::string lit = keys.empty() ? std::string() : forcer.feed(piece); !lit.empty();) {
            auto ft = tokenize(vocab, lit);
            for (llama_token f : ft) llama_sampler_accept(chain, f);
            batch.insert(batch.end(), ft.begin(), ft.end());
            out += lit;
            forced += (int)ft.size();
            n += (int)ft.size();
            lit = forcer.feed(lit);
        }
        ++steps;
        if (!decode(batch.data(), (int)batch.size(), pos)) { error = "decode failed"; out.clear(); break; }
        pos += (int)batch.size();
    }
    if (n >= maxTokens) error = "too long";
    stats.genTokens = n;
    stats.forcedTokens = forced;
    stats.steps = steps;
    stats.genMs = nowMs() - t;
    llama_sampler_free(chain);
    return out;
}

}  // namespace lookgen
