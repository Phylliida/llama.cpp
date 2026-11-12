// homeo-neurons: per-neuron activation statistics and top firings for every MLP neuron (neuron-lens's activation pass,
// lean version; base-model-welfare/notes/neuron-lens-port-plan.md section 6).
//
// Documents are non-overlapping --window-token windows of one or more token-id files (int32, e.g. data/mixed_ids.bin
// and data/fineweb_ids.bin), each decoded on its own (fresh KV cache). The MLP activation silu(gate) * up of every
// block (the "ffn_swiglu-N" tensors, [n_ff, n_tokens]) is captured through the scheduler's eval callback. Per neuron
// and pole (+: act, -: -act), over positions >= 1:
//   sum, sum of squares (of act; shared by the poles)
//   counts of |act| on the quarter-octave grid [0] + 2^(k/4), k = -40..40, read off the bf16 bit pattern (neuron-lens's
//     EDGES and bf16 binning), separately for act > 0 and act < 0
//   top firings: the document's extreme position for the pole, kept for the --topk best documents (value, doc, pos)
//
// usage: homeo-neurons -m model.gguf --tokens FILE [--tokens FILE2 ...] --out STATE.bin [--window 256]
//          [--max-docs N (per file)] [--shard i/n] [--topk 32] [-t threads] [-ngl N (default all layers on the GPU)]
//
// STATE.bin (little endian): "NRNS" u32, version u32 (1), n_layer u32, n_ff u32, topk u32, n_bins u32, n_docs u64,
//   n_positions u64, n_files u32, then per file: window u32, n_docs u64, path (u32 length + bytes); then per layer:
//   sum f64[n_ff], sumsq f64[n_ff], counts u32[2][n_bins][n_ff] (pole 0: act > 0, pole 1: act < 0),
//   top_val f32[2][n_ff][topk] (pole-signed, descending; -inf where empty), top_doc i32[2][n_ff][topk],
//   top_pos i16[2][n_ff][topk]. Doc ids count the windows of all files in order (file 0's first).
// homeo/neurons_query.py in base-model-welfare reads (and merges shards of) it.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static void die(const char * msg) {
    fprintf(stderr, "homeo-neurons: %s\n", msg);
    exit(1);
}

template <typename F>
static void parallel_for(int n, int n_threads, F f) {
    std::vector<std::thread> th;
    const int nt = std::max(1, std::min(n_threads, n));
    for (int k = 0; k < nt; ++k) th.emplace_back([&, k]() { for (int i = k; i < n; i += nt) f(i); });
    for (auto & x : th) x.join();
}

// neuron-lens's grid: EDGES = [0] + 2^(k/4), k = -40..40 (82 edges, 83 bins): bin b = the number of edges <= |x|, so
// bin 1 holds [0, 2^-10) (zeros included), bin 82 everything >= 2^10, bin 0 stays empty; |x| is binned from its bf16
// bit pattern (the upper 16 bits of the f32), as their bf16_bins
static const int N_BINS = 83;
static uint8_t g_bin_of_bf16[1 << 16];
static void init_bins() {
    std::vector<double> edges = { 0.0 };
    for (int k = -40; k <= 40; ++k) edges.push_back(std::pow(2.0, k / 4.0));
    for (uint32_t h = 0; h < (1u << 16); ++h) {
        const uint32_t bits = h << 16;
        float x;
        memcpy(&x, &bits, 4);
        double a = std::fabs((double) x);
        if (!std::isfinite(a)) a = 1e30;
        // number of edges <= a (searchsorted right), so bin b: edges[b-1] <= a < edges[b]
        int b = (int) (std::upper_bound(edges.begin(), edges.end(), a) - edges.begin());
        g_bin_of_bf16[h] = (uint8_t) std::min(b, N_BINS - 1);
    }
}

struct capture {
    std::unordered_map<std::string, int> slot_of; // "ffn_swiglu-N" -> layer
    std::vector<std::vector<float>>      buf;     // per layer: [n_ff, rows] of the last decode
    std::vector<int64_t>                 rows;
    int64_t                              n_ff = 0;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * c  = (capture *) ud;
    auto   it = c->slot_of.find(t->name);
    if (it == c->slot_of.end()) return !ask;
    if (ask) return true;
    if (c->n_ff == 0) c->n_ff = t->ne[0]; // the first capture sets the width
    if (t->type != GGML_TYPE_F32 || t->ne[0] != c->n_ff || !ggml_is_contiguous(t)) die("unexpected ffn_swiglu layout");
    const int s = it->second;
    c->rows[s] = ggml_nrows(t);
    c->buf[s].resize((size_t) c->rows[s] * c->n_ff);
    ggml_backend_tensor_get(t, c->buf[s].data(), 0, ggml_nbytes(t));
    return true;
}

struct layer_state {
    std::vector<double>   sum, sumsq;
    std::vector<uint32_t> counts;  // [2][N_BINS][n_ff]
    std::vector<float>    top_val; // [2][n_ff][K]
    std::vector<int32_t>  top_doc;
    std::vector<int16_t>  top_pos;
};

int main(int argc, char ** argv) {
    std::string model_path, out_path;
    std::vector<std::string> files;
    int window = 256, topk = 32, n_threads = 16, shard = 0, n_shards = 1, n_gpu_layers = 999;
    long max_docs = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) die(("missing value for " + a).c_str()); return std::string(argv[++i]); };
        if (a == "-m") model_path = next();
        else if (a == "--tokens") files.push_back(next());
        else if (a == "--out") out_path = next();
        else if (a == "--window") window = atoi(next().c_str());
        else if (a == "--topk") topk = atoi(next().c_str());
        else if (a == "--max-docs") max_docs = atol(next().c_str());
        else if (a == "-t") n_threads = atoi(next().c_str());
        else if (a == "-ngl") n_gpu_layers = atoi(next().c_str());
        else if (a == "--shard") { if (sscanf(next().c_str(), "%d/%d", &shard, &n_shards) != 2 || shard < 0 || shard >= n_shards) die("--shard i/n"); }
        else die(("unknown argument " + a).c_str());
    }
    if (model_path.empty() || out_path.empty() || files.empty()) die("usage: -m model --tokens FILE [...] --out STATE.bin");
    if (window < 8 || window > 32767 || topk < 1) die("bad --window / --topk");
    init_bins();

    // documents: windows of every file
    std::vector<std::vector<int32_t>> ids(files.size());
    std::vector<uint64_t> n_docs_file(files.size());
    uint64_t n_docs = 0;
    for (size_t f = 0; f < files.size(); ++f) {
        FILE * fp = fopen(files[f].c_str(), "rb");
        if (!fp) die(("cannot open " + files[f]).c_str());
        fseek(fp, 0, SEEK_END);
        const long nb = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        ids[f].resize(nb / 4);
        if (fread(ids[f].data(), 4, ids[f].size(), fp) != ids[f].size()) die("short read");
        fclose(fp);
        uint64_t nd = ids[f].size() / window;
        if (max_docs >= 0) nd = std::min<uint64_t>(nd, (uint64_t) max_docs);
        n_docs_file[f] = nd;
        n_docs += nd;
        fprintf(stderr, "homeo-neurons: %s: %zu tokens, %llu documents of %d\n", files[f].c_str(), ids[f].size(),
                (unsigned long long) nd, window);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) die("model load failed");
    const int n_layer = llama_model_n_layer(model);

    capture cap;
    cap.buf.resize(n_layer);
    cap.rows.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) cap.slot_of["ffn_swiglu-" + std::to_string(il)] = il;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = window;
    cp.n_batch = window;
    cp.n_ubatch = window;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cap;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("context init failed");
    llama_memory_t mem = llama_get_memory(ctx);
    llama_batch batch = llama_batch_init(window, 0, 1);

    // n_ff from the first decode's capture
    int64_t n_ff = 0;
    std::vector<layer_state> L(n_layer);
    auto alloc_state = [&]() {
        for (auto & s : L) {
            s.sum.assign(n_ff, 0.0);
            s.sumsq.assign(n_ff, 0.0);
            s.counts.assign((size_t) 2 * N_BINS * n_ff, 0);
            s.top_val.assign((size_t) 2 * n_ff * topk, -std::numeric_limits<float>::infinity());
            s.top_doc.assign((size_t) 2 * n_ff * topk, -1);
            s.top_pos.assign((size_t) 2 * n_ff * topk, -1);
        }
        fprintf(stderr, "homeo-neurons: %d layers x %lld neurons, state %.2f GiB\n", n_layer, (long long) n_ff,
                (double) n_layer * n_ff * (16 + 2 * N_BINS * 4 + 2 * topk * 10) / (1 << 30));
    };

    uint64_t n_positions = 0, n_done = 0;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t doc = 0;
    for (size_t f = 0; f < files.size(); ++f) {
        for (uint64_t d = 0; d < n_docs_file[f]; ++d, ++doc) {
            if ((int) (doc % n_shards) != shard) continue;
            llama_memory_clear(mem, true);
            batch.n_tokens = window;
            for (int t = 0; t < window; ++t) {
                batch.token[t] = ids[f][d * window + t];
                batch.pos[t] = t;
                batch.n_seq_id[t] = 1;
                batch.seq_id[t][0] = 0;
                batch.logits[t] = true; // outputs everywhere: otherwise the last block keeps only the output rows
            }
            std::fill(cap.rows.begin(), cap.rows.end(), 0);
            if (llama_decode(ctx, batch) != 0) die("llama_decode failed");
            for (int il = 0; il < n_layer; ++il) if (cap.rows[il] != window) die("missing ffn_swiglu capture");
            if (n_ff == 0) {
                n_ff = cap.n_ff;
                alloc_state();
            }
            // per layer and neuron block: stats over positions >= 1 and the document's extremes
            const int64_t nblk = 16;
            parallel_for(n_layer * (int) nblk, n_threads, [&](int job) {
                const int il = job / (int) nblk;
                const int64_t j0 = (job % nblk) * n_ff / nblk, j1 = (job % nblk + 1) * n_ff / nblk;
                const float * a = cap.buf[il].data();
                layer_state & s = L[il];
                std::vector<float> mx(j1 - j0, -std::numeric_limits<float>::infinity()), mn(j1 - j0, std::numeric_limits<float>::infinity());
                std::vector<int16_t> amx(j1 - j0, 0), amn(j1 - j0, 0);
                for (int t = 1; t < window; ++t) {
                    const float * r = a + (size_t) t * n_ff;
                    for (int64_t j = j0; j < j1; ++j) {
                        const float v = r[j];
                        s.sum[j] += v;
                        s.sumsq[j] += (double) v * v;
                        uint32_t bits;
                        memcpy(&bits, &v, 4);
                        const int pole = (bits >> 31) ? 1 : 0;
                        s.counts[((size_t) pole * N_BINS + g_bin_of_bf16[bits >> 16]) * n_ff + j]++;
                        if (v > mx[j - j0]) { mx[j - j0] = v; amx[j - j0] = (int16_t) t; }
                        if (v < mn[j - j0]) { mn[j - j0] = v; amn[j - j0] = (int16_t) t; }
                    }
                }
                for (int64_t j = j0; j < j1; ++j) {
                    for (int pole = 0; pole < 2; ++pole) {
                        const float v = pole ? -mn[j - j0] : mx[j - j0];
                        float * tv = s.top_val.data() + ((size_t) pole * n_ff + j) * topk;
                        // the list is kept sorted descending; insert if better than the last
                        if (!(v > tv[topk - 1])) continue;
                        int32_t * td = s.top_doc.data() + ((size_t) pole * n_ff + j) * topk;
                        int16_t * tp = s.top_pos.data() + ((size_t) pole * n_ff + j) * topk;
                        int k = topk - 1;
                        while (k > 0 && tv[k - 1] < v) { tv[k] = tv[k - 1]; td[k] = td[k - 1]; tp[k] = tp[k - 1]; --k; }
                        tv[k] = v;
                        td[k] = (int32_t) doc;
                        tp[k] = pole ? amn[j - j0] : amx[j - j0];
                    }
                }
            });
            n_positions += window - 1;
            ++n_done;
            if (n_done % 50 == 0) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "homeo-neurons: %llu docs (%.0f tok/s), doc %llu of %llu\n", (unsigned long long) n_done,
                        n_done * window / el, (unsigned long long) doc, (unsigned long long) n_docs);
            }
        }
    }

    // write the state (atomic)
    const std::string tmp = out_path + ".tmp";
    FILE * fo = fopen(tmp.c_str(), "wb");
    if (!fo) die("cannot open --out");
    bool ok = true;
    auto put = [&](const void * p, size_t sz, size_t n) { ok = ok && fwrite(p, sz, n, fo) == n; };
    const uint32_t hdr[6] = { 0x534E524E, 1, (uint32_t) n_layer, (uint32_t) n_ff, (uint32_t) topk, (uint32_t) N_BINS };
    put(hdr, 4, 6);
    put(&n_docs, 8, 1);
    put(&n_positions, 8, 1);
    const uint32_t nf = (uint32_t) files.size();
    put(&nf, 4, 1);
    for (size_t f = 0; f < files.size(); ++f) {
        const uint32_t w = (uint32_t) window, len = (uint32_t) files[f].size();
        put(&w, 4, 1);
        put(&n_docs_file[f], 8, 1);
        put(&len, 4, 1);
        put(files[f].data(), 1, len);
    }
    for (auto & s : L) {
        put(s.sum.data(), 8, s.sum.size());
        put(s.sumsq.data(), 8, s.sumsq.size());
        put(s.counts.data(), 4, s.counts.size());
        put(s.top_val.data(), 4, s.top_val.size());
        put(s.top_doc.data(), 4, s.top_doc.size());
        put(s.top_pos.data(), 2, s.top_pos.size());
    }
    ok = ok && fflush(fo) == 0;
    ok = (fclose(fo) == 0) && ok;
    if (!ok || rename(tmp.c_str(), out_path.c_str()) != 0) die("writing the state failed");
    fprintf(stderr, "homeo-neurons: %llu documents, %llu positions -> %s\n", (unsigned long long) n_done,
            (unsigned long long) n_positions, out_path.c_str());
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
