// homeo-resstats: per-layer residual statistics for neuron-lens's weight edges (their 16_edges.residual_stats; port
// plan section 8): over the documents of a token file (non-overlapping --window windows, each decoded on its own), at
// positions >= 1,
//   rms_mid:   the RMS of the residual entering each block's MLP norm (the "ffn_inp-N" tensor), sqrt(mean(x^2))
//   mlp_scale: the scale of the norm after each block's MLP (post_ffw_norm), rsqrt(mean(y^2) + eps) of the MLP
//              output (the "ffn_out-N" tensor), which the LN rule holds at its typical value
// and writes per layer the median, mean, 10th and 90th percentile of each (TSV). Runs on whatever backend is
// visible (CUDA_VISIBLE_DEVICES="" -ngl 0: the CPU).
//
// usage: homeo-resstats -m model.gguf --tokens FILE --out STATS.tsv [--window 256] [--eps 1e-5] [-t threads] [-ngl N]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

static void die(const char * msg) {
    fprintf(stderr, "homeo-resstats: %s\n", msg);
    exit(1);
}

struct capture {
    std::unordered_map<std::string, int> slot_of; // "ffn_inp-N" -> 2N, "ffn_out-N" -> 2N + 1
    std::vector<std::vector<float>>      buf;     // per slot: [n_embd, rows] of the last decode
    std::vector<int64_t>                 rows;
    int64_t                              n_embd = 0;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * c  = (capture *) ud;
    auto   it = c->slot_of.find(t->name);
    if (it == c->slot_of.end()) return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != c->n_embd || !ggml_is_contiguous(t)) die("unexpected ffn_inp / ffn_out layout");
    const int s = it->second;
    c->rows[s] = ggml_nrows(t);
    c->buf[s].resize((size_t) c->rows[s] * c->n_embd);
    ggml_backend_tensor_get(t, c->buf[s].data(), 0, ggml_nbytes(t));
    return true;
}

static void quantiles(std::vector<float> v, double & med, double & mean, double & p10, double & p90) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    auto q = [&](double p) { const double x = p * (n - 1); const size_t i = (size_t) x; const double f = x - i;
                             return i + 1 < n ? v[i] * (1 - f) + v[i + 1] * f : (double) v[i]; };
    med = q(0.5); p10 = q(0.1); p90 = q(0.9);
    double s = 0;
    for (float x : v) s += x;
    mean = s / n;
}

int main(int argc, char ** argv) {
    std::string model_path, out_path, tokens_path;
    int window = 256, n_threads = 32, n_gpu_layers = 0;
    double eps = 1e-5;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return std::string(argv[++i]); };
        if (a == "-m") model_path = next();
        else if (a == "--tokens") tokens_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--window") window = atoi(next().c_str());
        else if (a == "--eps") eps = atof(next().c_str());
        else if (a == "-t") n_threads = atoi(next().c_str());
        else if (a == "-ngl") n_gpu_layers = atoi(next().c_str());
        else die(("unknown argument " + a).c_str());
    }
    if (model_path.empty() || out_path.empty() || tokens_path.empty()) die("usage: -m model --tokens FILE --out STATS.tsv");

    std::vector<int32_t> ids;
    {
        FILE * fp = fopen(tokens_path.c_str(), "rb");
        if (!fp) die(("cannot open " + tokens_path).c_str());
        fseek(fp, 0, SEEK_END);
        ids.resize(ftell(fp) / 4);
        fseek(fp, 0, SEEK_SET);
        if (fread(ids.data(), 4, ids.size(), fp) != ids.size()) die("short read");
        fclose(fp);
    }
    const uint64_t n_docs = ids.size() / window;
    if (n_docs == 0) die("no full window in the token file");

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("model load failed");
    const int n_layer = llama_model_n_layer(model);

    capture cap;
    cap.n_embd = llama_model_n_embd(model);
    cap.buf.resize(2 * n_layer);
    cap.rows.resize(2 * n_layer);
    for (int il = 0; il < n_layer; ++il) {
        cap.slot_of["ffn_inp-" + std::to_string(il)] = 2 * il;
        cap.slot_of["ffn_out-" + std::to_string(il)] = 2 * il + 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = window;
    cp.n_batch = window;
    cp.n_ubatch = window;
    cp.n_seq_max = 1;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cap;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("context init failed");
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(window, 0, 1);

    const int64_t d = cap.n_embd;
    std::vector<std::vector<float>> rms(n_layer), scale(n_layer);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t doc = 0; doc < n_docs; ++doc) {
        llama_memory_clear(mem, true);
        batch.n_tokens = window;
        for (int t = 0; t < window; ++t) {
            batch.token[t] = ids[doc * window + t];
            batch.pos[t] = t;
            batch.n_seq_id[t] = 1;
            batch.seq_id[t][0] = 0;
            batch.logits[t] = true; // outputs everywhere: otherwise the last block keeps only the output rows
        }
        std::fill(cap.rows.begin(), cap.rows.end(), 0);
        if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
        for (int s = 0; s < 2 * n_layer; ++s) if (cap.rows[s] != window) die("missing ffn_inp / ffn_out capture");
        for (int il = 0; il < n_layer; ++il) {
            const float * x = cap.buf[2 * il].data();
            const float * y = cap.buf[2 * il + 1].data();
            for (int t = 1; t < window; ++t) {
                double sx = 0, sy = 0;
                for (int64_t i = 0; i < d; ++i) {
                    sx += (double) x[t * d + i] * x[t * d + i];
                    sy += (double) y[t * d + i] * y[t * d + i];
                }
                rms[il].push_back((float) std::sqrt(sx / d));
                scale[il].push_back((float) (1.0 / std::sqrt(sy / d + eps)));
            }
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "homeo-resstats: doc %llu/%llu, %.0f s\n", (unsigned long long) doc + 1, (unsigned long long) n_docs, el);
    }

    FILE * fo = fopen(out_path.c_str(), "w");
    if (!fo) die("cannot write --out");
    fprintf(fo, "# homeo-resstats: %s, %llu documents of %d (positions >= 1), eps %g\n", tokens_path.c_str(),
            (unsigned long long) n_docs, window, eps);
    fprintf(fo, "layer\trms_mid_median\trms_mid_mean\trms_mid_p10\trms_mid_p90\tmlp_scale_median\tmlp_scale_mean\tmlp_scale_p10\tmlp_scale_p90\n");
    for (int il = 0; il < n_layer; ++il) {
        double a[4], b[4];
        quantiles(rms[il], a[0], a[1], a[2], a[3]);
        quantiles(scale[il], b[0], b[1], b[2], b[3]);
        fprintf(fo, "%d\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\t%.6g\n", il, a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]);
    }
    fclose(fo);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
