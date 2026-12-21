// Test tool for lookgen_llm (not in the app): lookgen_cli <model.gguf> <dir> <threads> <fast 0|1> "<words>" […]
// Reads prefix/suffix/grammar from the files export_android.py's prompt.json was split into
// (prefix.txt, suffix.txt, look.gbnf) and prints each answer with its timings.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "llama.h"
#include "lookgen_llm.h"

static std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s model dir threads fast words…\n", argv[0]); return 2; }
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    std::string dir = argv[2];
    std::string prefix = slurp(dir + "/prefix.txt"), suffix = slurp(dir + "/suffix.txt"), grammar = slurp(dir + "/look.gbnf");
    std::vector<std::string> keys, entryKeys;
    if (atoi(argv[4])) {
        keys = {"mono", "exposure", "contrast", "highlights", "shadows", "fade", "temperature", "tint", "saturation",
                "vibrance", "shadowHue", "shadowTint", "highlightHue", "highlightTint", "mixer", "texture", "clarity",
                "haze", "grain"};
        entryKeys = {"band", "hue", "sat", "lum"};
    }
    std::string error;
    // LOOKGEN_STATE=<file>: keep the evaluated prefix there between runs (as the app does).
    const char* state = getenv("LOOKGEN_STATE");
    lookgen::Progress progress;
    lookgen::Llm* llm = lookgen::Llm::load(argv[1], prefix, atoi(argv[3]), 2560, state ? state : "", &progress, error);
    if (!llm) { fprintf(stderr, "load: %s\n", error.c_str()); return 1; }
    printf("load %lld ms; prefix %lld tokens in %lld ms%s\n", (long long)llm->stats.loadMs,
           (long long)llm->stats.prefixTokens, (long long)llm->stats.prefixMs, progress.fromState ? " (from the state file)" : "");
    for (int i = 5; i < argc; ++i) {
        std::string p = suffix;
        p.replace(p.find("{prompt}"), 8, argv[i]);
        std::string out = llm->generate(p, grammar, keys, entryKeys, 400, getenv("LOOKGEN_TEMP") ? atof(getenv("LOOKGEN_TEMP")) : 0.2f, getenv("LOOKGEN_SEED") ? atoi(getenv("LOOKGEN_SEED")) : 1, &progress, error);
        const auto& s = llm->stats;
        printf("%s\n  %s\n  prompt %lld tok %lld ms; generated %lld tok (%lld forced) in %lld steps, %lld ms%s%s\n", argv[i],
               out.c_str(), (long long)s.promptTokens, (long long)s.promptMs, (long long)s.genTokens,
               (long long)s.forcedTokens, (long long)s.steps, (long long)s.genMs, error.empty() ? "" : " error: ",
               error.c_str());
        fflush(stdout);
        error.clear();
    }
    delete llm;
}
