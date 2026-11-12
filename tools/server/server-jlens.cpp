#include "server-jlens.h"

#include "jlens.h"

#include "ggml-alloc.h"
#include "ggml-cuda.h"

#include "llama.h"
#include "src/llama-model.h"
#include "src/llama-vocab.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

// adapter exposing the server's already-loaded model weights through the
// jlens_weights interface used by the hand-built graphs
namespace {

struct server_jlens_weights : jlens_weights {
    std::unordered_map<std::string, ggml_tensor *> map;

    explicit server_jlens_weights(const llama_model * lm) {
        for (const auto & p : lm->tensors_by_name) {
            map[p.first] = p.second;
        }
        const auto & hp = lm->hparams;
        hparams.n_embd      = hp.n_embd;
        hparams.n_layer     = hp.n_layer();
        hparams.n_head      = hp.n_head();
        hparams.n_head_kv   = hp.n_head_kv();
        hparams.n_embd_head = hp.n_embd_head_k();
        hparams.n_ff        = hp.n_ff();
        hparams.n_rot       = hp.n_rot();
        hparams.n_ctx_train = hp.n_ctx_train;
        hparams.rope_freq_base = hp.rope_freq_base_train;
        hparams.norm_eps       = hp.f_norm_rms_eps;
        hparams.n_vocab        = get("output.weight")->ne[1];
    }

    ggml_tensor * get(const std::string & name) const override {
        auto it = map.find(name);
        return it == map.end() ? nullptr : it->second;
    }
};

struct server_jlens_state {
    std::mutex mutex;

    std::unique_ptr<server_jlens_weights> weights;

    // transport matrices in host RAM, already normalized (J = M / n_positions)
    int64_t n_embd  = 0;
    int64_t n_layer = 0;
    std::vector<std::vector<float>> J;
    std::vector<char>             fitted; // per layer: matrix is nonzero

    ggml_backend_t backend = nullptr; // on the CUDA device holding the weights
    int            device  = -1;

    // head decode graph (fixed shape [n_embd] -> [n_vocab]), built once
    ggml_context * hctx  = nullptr;
    ggml_tensor *  x_in  = nullptr;
    ggml_cgraph *  hgf   = nullptr;
    ggml_tensor *  hlogits = nullptr;

    // dedicated allocator for the head graph so its transients can never
    // overlap forward-graph l_out storage
    ggml_gallocr_t hgalloc = nullptr;

    // staging buffer for one layer's J matrix on device (all-positions mode)
    ggml_context *         jctx = nullptr;
    ggml_backend_buffer_t  jbuf = nullptr;
    ggml_tensor *          jt   = nullptr;
    int                    jt_layer = -1;
    std::vector<float>     jt_host; // host scratch for the transpose before upload
};

server_jlens_state g_jlens;

// linear readouts (value-lens probes); model-independent, so not cleared by deinit.
// guarded by g_jlens.mutex
struct server_jlens_readout_state {
    int                      layer  = -1;
    int64_t                  n_embd = 0;
    std::vector<std::string> names;
    std::vector<float>       W; // [n][n_embd]
    std::vector<float>       b; // [n]
};

server_jlens_readout_state g_readout;

// direction probes (one layer per direction); model-independent like the readouts. guarded by g_jlens.mutex
struct server_jlens_dirs_state {
    int64_t                  n_embd = 0;
    std::vector<std::string> names;
    std::vector<int>         layers;
    std::vector<float>       h_norms; // [n] mean |h| at each direction's layer (empty if absent)
    std::vector<float>       W; // [n][n_embd]
};

server_jlens_dirs_state g_dirs;

// linear probes on all block outputs (homeo/lin_probes_export.py in base-model-welfare): host weights are
// model-independent; the per-layer device copies are dropped by deinit and re-uploaded on first use. guarded by
// g_jlens.mutex
struct server_jlens_lin_state {
    int64_t                  n_embd  = 0;
    int64_t                  n_layer = 0;
    std::vector<std::string> names;
    std::vector<float>       W; // [n][n_layer][n_embd]
    std::vector<float>       b; // [n]
    ggml_context *              ctx = nullptr; // per-layer device tensors [n_embd, n]
    ggml_backend_buffer_t       buf = nullptr;
    std::vector<ggml_tensor *>  w_dev;
};

server_jlens_lin_state g_lin;

void lin_free_device() {
    if (g_lin.buf) { ggml_backend_buffer_free(g_lin.buf); g_lin.buf = nullptr; }
    if (g_lin.ctx) { ggml_free(g_lin.ctx);                g_lin.ctx = nullptr; }
    g_lin.w_dev.clear();
}

// caller holds g_jlens.mutex and g_jlens is initialized
bool lin_upload(std::string & err) {
    if (g_lin.buf) return true;
    const int64_t n = (int64_t) g_lin.names.size(), E = g_lin.n_embd, NLy = g_lin.n_layer;
    ggml_init_params ip = { (size_t) NLy * ggml_tensor_overhead(), nullptr, true };
    g_lin.ctx = ggml_init(ip);
    g_lin.w_dev.assign(NLy, nullptr);
    for (int64_t L = 0; L < NLy; ++L) g_lin.w_dev[L] = ggml_new_tensor_2d(g_lin.ctx, GGML_TYPE_F32, E, n);
    g_lin.buf = ggml_backend_alloc_ctx_tensors_from_buft(g_lin.ctx, ggml_backend_cuda_buffer_type(g_jlens.device));
    if (!g_lin.buf) {
        lin_free_device();
        err = "jlens: cannot allocate linear probe weights on the device";
        return false;
    }
    std::vector<float> tmp((size_t) E * n);
    for (int64_t L = 0; L < NLy; ++L) {
        for (int64_t r = 0; r < n; ++r) {
            std::memcpy(tmp.data() + r * E, g_lin.W.data() + ((size_t) r * NLy + L) * E, E * sizeof(float));
        }
        ggml_backend_tensor_set(g_lin.w_dev[L], tmp.data(), 0, tmp.size() * sizeof(float));
    }
    return true;
}

// fn(q) for q in [0, n) on up to 32 threads
template <typename F>
void parallel_for_rows(int n, F && fn) {
    const int nt = (int) std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    const int per = (n + nt - 1) / nt;
    std::vector<std::thread> ts;
    for (int t = 0; t < nt; ++t) {
        const int q0 = t * per, q1 = std::min(n, q0 + per);
        if (q0 >= q1) break;
        ts.emplace_back([&fn, q0, q1] { for (int q = q0; q < q1; ++q) fn(q); });
    }
    for (auto & t : ts) t.join();
}

// caller must hold g_jlens.mutex
void server_jlens_deinit_locked() {
    g_jlens.weights.reset(); // drop raw tensor pointers before the model dies
    g_jlens.J.clear();
    g_jlens.fitted.clear();
    g_jlens.n_embd  = 0;
    g_jlens.n_layer = 0;
    if (g_jlens.hgalloc) { ggml_gallocr_free(g_jlens.hgalloc);      g_jlens.hgalloc = nullptr; }
    if (g_jlens.hctx)    { ggml_free(g_jlens.hctx);                 g_jlens.hctx    = nullptr; }
    if (g_jlens.jbuf)    { ggml_backend_buffer_free(g_jlens.jbuf);  g_jlens.jbuf    = nullptr; }
    if (g_jlens.jctx)    { ggml_free(g_jlens.jctx);                 g_jlens.jctx    = nullptr; }
    if (g_jlens.backend) { ggml_backend_free(g_jlens.backend);      g_jlens.backend = nullptr; }
    lin_free_device();
    g_jlens.x_in     = nullptr;
    g_jlens.hgf      = nullptr;
    g_jlens.hlogits  = nullptr;
    g_jlens.jt       = nullptr;
    g_jlens.jt_layer = -1;
    g_jlens.jt_host.clear();
    g_jlens.device   = -1;
}

} // namespace

void server_jlens_deinit() {
    // blocks until any in-flight /jlens compute finishes
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    server_jlens_deinit_locked();
}

bool server_jlens_init(const llama_model * model, const std::string & jlens_path, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    server_jlens_deinit_locked(); // idempotent: safe re-init after model reload

    auto weights = std::make_unique<server_jlens_weights>(model);

    // every tensor the hand-built graphs need must exist and live on a single
    // CUDA device; compute runs there (buffer pointers are device-local)
    int dev = -1;
    auto check_tensor = [&](const std::string & name) -> bool {
        ggml_tensor * t = weights->get(name);
        if (!t) {
            err = "jlens: model is missing tensor " + name;
            return false;
        }
        if (!t->buffer) {
            err = "jlens: tensor has no backend buffer: " + name;
            return false;
        }
        const char * bn = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
        if (strncmp(bn, "CUDA", 4) != 0) {
            err = "jlens: tensor is not on a CUDA device: " + name;
            return false;
        }
        const int d = atoi(bn + 4);
        if (dev < 0) {
            dev = d;
        } else if (dev != d) {
            err = "jlens: model weights span multiple CUDA devices";
            return false;
        }
        return true;
    };
    static const char * blk_names[] = {
        "blk.%d.attn_norm.weight",       "blk.%d.attn_q.weight",
        "blk.%d.attn_k.weight",          "blk.%d.attn_v.weight",
        "blk.%d.attn_output.weight",     "blk.%d.post_attention_norm.weight",
        "blk.%d.ffn_norm.weight",        "blk.%d.ffn_up.weight",
        "blk.%d.ffn_down.weight",        "blk.%d.post_ffw_norm.weight",
    };
    for (const char * n : {"token_embd.weight", "output_norm.weight", "output.weight"}) {
        if (!check_tensor(n)) {
            return false;
        }
    }
    for (int64_t il = 0; il < weights->hparams.n_layer; ++il) {
        for (const char * fmt : blk_names) {
            char buf[64];
            snprintf(buf, sizeof(buf), fmt, (int) il);
            if (!check_tensor(buf)) {
                return false;
            }
        }
    }

    // load + normalize the accumulators
    FILE * f = fopen(jlens_path.c_str(), "rb");
    if (!f) {
        err = "cannot open jlens file: " + jlens_path;
        return false;
    }
    uint32_t hdr[4];
    uint64_t n_probes = 0, n_positions = 0;
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x4A4C4E53 || hdr[1] < 1 || hdr[1] > 2) {
        fclose(f);
        err = "bad jlens header: " + jlens_path;
        return false;
    }
    if (fread(&n_probes, 8, 1, f) != 1 || fread(&n_positions, 8, 1, f) != 1) {
        fclose(f);
        err = "bad jlens header: " + jlens_path;
        return false;
    }
    if (n_positions == 0) {
        fclose(f);
        err = "jlens file has 0 positions: " + jlens_path;
        return false;
    }
    const int64_t n_embd  = hdr[2];
    const int64_t n_layer = hdr[3];
    if (n_embd != weights->hparams.n_embd || n_layer != weights->hparams.n_layer) {
        fclose(f);
        err = "jlens/model shape mismatch";
        return false;
    }
    g_jlens.J.resize(n_layer);
    g_jlens.fitted.clear();
    // J = M / n_positions: each probe contributes n_valid rank-1 samples (valid
    // source positions), so the positions counter already spans all probes
    {
        int site = 0;
        const int kind = jlens_file_kind(f, n_embd, n_layer, &site);
        if (kind == 2 || kind == 3) {
            fclose(f);
            g_jlens.J.clear();
            err = "jlens: " + jlens_path + " is an S/K-lens file (input embeddings -> h_l), not a J/R-lens transport";
            return false;
        }
        if (site != 0) {
            fclose(f);
            g_jlens.J.clear();
            err = "jlens: " + jlens_path + " is fitted at the MLP inputs (--mid), not at the block outputs the readouts use";
            return false;
        }
    }
    const double scale = 1.0 / (double) n_positions;
    for (int64_t il = 0; il < n_layer; ++il) {
        g_jlens.J[il].resize((size_t) n_embd * n_embd);
        if (fread(g_jlens.J[il].data(), sizeof(float), g_jlens.J[il].size(), f) != g_jlens.J[il].size()) {
            fclose(f);
            g_jlens.J.clear();
    g_jlens.fitted.clear();
            err = "short jlens file";
            return false;
        }
        for (auto & x : g_jlens.J[il]) {
            x = (float) (x * scale);
        }
        double norm2 = 0;
        for (const auto & x : g_jlens.J[il]) norm2 += (double) x * x;
        g_jlens.fitted.push_back(norm2 > 0);
        if (norm2 == 0) {
            fprintf(stderr, "srv jlens: layer %lld is all zeros (not fitted; above the fitter's --target-layer?) - excluding\n",
                    (long long) il);
        }
    }
    fclose(f);
    g_jlens.n_embd  = n_embd;
    g_jlens.n_layer = n_layer;

    g_jlens.backend = ggml_backend_cuda_init(dev);
    if (!g_jlens.backend) {
        err = "jlens: cuda init failed";
        return false;
    }
    g_jlens.device = dev;
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(dev);

    // head decode graph, fixed shape
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g_jlens.hctx = ggml_init(ip);
    g_jlens.hgf  = jlens_build_head(*weights, g_jlens.hctx, &g_jlens.x_in);
    if (!g_jlens.hgf) {
        err = "jlens: head graph build failed";
        return false;
    }
    g_jlens.hlogits = ggml_graph_get_tensor(g_jlens.hgf, "jlens_head_logits");
    g_jlens.hgalloc = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(g_jlens.hgalloc, g_jlens.hgf)) {
        err = "jlens: head graph alloc failed";
        return false;
    }

    // staging tensor for one layer's J (6144^2 f32 = 151 MB), uploaded on demand
    ggml_init_params jp = { 4 * ggml_tensor_overhead(), nullptr, true };
    g_jlens.jctx = ggml_init(jp);
    g_jlens.jt   = ggml_new_tensor_2d(g_jlens.jctx, GGML_TYPE_F32, n_embd, n_embd);
    g_jlens.jbuf = ggml_backend_alloc_ctx_tensors_from_buft(g_jlens.jctx, buft);
    if (!g_jlens.jbuf) {
        err = "jlens: J staging alloc failed";
        return false;
    }

    g_jlens.weights = std::move(weights);

    fprintf(stderr, "srv  jlens: loaded %" PRId64 " layers x [%" PRId64 " x %" PRId64 "], %" PRIu64 " positions (CUDA%d)\n",
            n_layer, n_embd, n_embd, n_positions, dev);
    return true;
}

bool server_jlens_load_readouts(const std::string & path, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    nlohmann::json meta;
    {
        std::ifstream f(path + ".json");
        if (!f) {
            err = "cannot open " + path + ".json";
            return false;
        }
        try {
            f >> meta;
        } catch (const std::exception & e) {
            err = std::string("bad readout json: ") + e.what();
            return false;
        }
    }
    server_jlens_readout_state r;
    r.layer  = meta.value("layer", -1);
    r.n_embd = meta.value("n_embd", (int64_t) 0);
    r.names  = meta.value("names", std::vector<std::string>());
    if (g_jlens.n_layer > 0 && (r.layer < 0 || r.layer >= g_jlens.n_layer)) {
        err = "readout layer out of range";
        return false;
    }
    if (g_jlens.n_embd > 0 && r.n_embd != g_jlens.n_embd) {
        err = "readout n_embd does not match the model";
        return false;
    }
    if (r.names.empty()) {
        err = "readout json has no names";
        return false;
    }
    const size_t n = r.names.size();
    std::vector<float> buf(n * r.n_embd + n);
    std::ifstream f(path + ".f32", std::ios::binary | std::ios::ate);
    if (!f || (size_t) f.tellg() != buf.size() * sizeof(float)) {
        err = "readout weights missing or wrong size: " + path + ".f32";
        return false;
    }
    f.seekg(0);
    f.read((char *) buf.data(), buf.size() * sizeof(float));
    r.W.assign(buf.begin(), buf.begin() + n * r.n_embd);
    r.b.assign(buf.begin() + n * r.n_embd, buf.end());
    g_readout = std::move(r);
    return true;
}

bool server_jlens_readouts_enabled() {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    return g_readout.layer >= 0;
}

bool server_jlens_readout_get(const std::string & name, int & layer, std::vector<float> & w, float & b) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    const auto it = std::find(g_readout.names.begin(), g_readout.names.end(), name);
    if (it == g_readout.names.end()) return false;
    const size_t r = (size_t) (it - g_readout.names.begin());
    layer = g_readout.layer;
    w.assign(g_readout.W.begin() + r * g_readout.n_embd, g_readout.W.begin() + (r + 1) * g_readout.n_embd);
    b = g_readout.b[r];
    return true;
}

bool server_jlens_load_dirs(const std::string & path, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    nlohmann::json meta;
    {
        std::ifstream f(path + ".json");
        if (!f) {
            err = "cannot open " + path + ".json";
            return false;
        }
        try {
            f >> meta;
        } catch (const std::exception & e) {
            err = std::string("bad probe-dirs json: ") + e.what();
            return false;
        }
    }
    server_jlens_dirs_state d;
    d.n_embd = meta.value("n_embd", (int64_t) 0);
    d.names  = meta.value("names", std::vector<std::string>());
    d.layers = meta.value("layers", std::vector<int>());
    d.h_norms = meta.value("h_norms", std::vector<float>());
    if (d.names.empty() || d.layers.size() != d.names.size()) {
        err = "probe-dirs json needs \"names\" and one entry of \"layers\" per name";
        return false;
    }
    if (!d.h_norms.empty() && d.h_norms.size() != d.names.size()) {
        err = "probe-dirs json: \"h_norms\" needs one entry per name";
        return false;
    }
    if (g_jlens.n_embd > 0 && d.n_embd != g_jlens.n_embd) {
        err = "probe-dirs n_embd does not match the model";
        return false;
    }
    for (int L : d.layers) {
        if (L < 0 || (g_jlens.n_layer > 0 && L >= g_jlens.n_layer)) {
            err = "probe-dirs layer out of range: " + std::to_string(L);
            return false;
        }
    }
    d.W.resize(d.names.size() * d.n_embd);
    std::ifstream f(path + ".f32", std::ios::binary | std::ios::ate);
    if (!f || (size_t) f.tellg() != d.W.size() * sizeof(float)) {
        err = "probe-dirs weights missing or wrong size: " + path + ".f32";
        return false;
    }
    f.seekg(0);
    f.read((char *) d.W.data(), d.W.size() * sizeof(float));
    g_dirs = std::move(d);
    return true;
}

bool server_jlens_dirs_enabled() {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    return !g_dirs.names.empty();
}

bool server_jlens_load_lin(const std::string & path, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    nlohmann::json meta;
    {
        std::ifstream f(path + ".json");
        if (!f) {
            err = "cannot open " + path + ".json";
            return false;
        }
        try {
            f >> meta;
        } catch (const std::exception & e) {
            err = std::string("bad lin-probes json: ") + e.what();
            return false;
        }
    }
    lin_free_device();
    server_jlens_lin_state l;
    l.n_embd  = meta.value("n_embd", (int64_t) 0);
    l.n_layer = meta.value("n_layer", (int64_t) 0);
    l.names   = meta.value("names", std::vector<std::string>());
    if (l.names.empty() || l.n_embd <= 0 || l.n_layer <= 0) {
        err = "lin-probes json needs \"names\", \"n_embd\" and \"n_layer\"";
        return false;
    }
    if (g_jlens.n_embd > 0 && (l.n_embd != g_jlens.n_embd || l.n_layer != g_jlens.n_layer)) {
        err = "lin-probes n_embd / n_layer do not match the model";
        return false;
    }
    const size_t n = l.names.size();
    std::vector<float> buf(n * l.n_layer * l.n_embd + n);
    std::ifstream f(path + ".f32", std::ios::binary | std::ios::ate);
    if (!f || (size_t) f.tellg() != buf.size() * sizeof(float)) {
        err = "lin-probes weights missing or wrong size: " + path + ".f32";
        return false;
    }
    f.seekg(0);
    f.read((char *) buf.data(), buf.size() * sizeof(float));
    l.W.assign(buf.begin(), buf.begin() + n * l.n_layer * l.n_embd);
    l.b.assign(buf.begin() + n * l.n_layer * l.n_embd, buf.end());
    g_lin.n_embd  = l.n_embd;
    g_lin.n_layer = l.n_layer;
    g_lin.names   = std::move(l.names);
    g_lin.W       = std::move(l.W);
    g_lin.b       = std::move(l.b);
    return true;
}

bool server_jlens_lin_enabled() {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    return !g_lin.names.empty();
}

bool server_jlens_lin_get(const std::string & name, std::vector<float> & w, float & b) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    const auto it = std::find(g_lin.names.begin(), g_lin.names.end(), name);
    if (it == g_lin.names.end()) return false;
    const size_t r = (size_t) (it - g_lin.names.begin()), n = (size_t) (g_lin.n_layer * g_lin.n_embd);
    w.assign(g_lin.W.begin() + r * n, g_lin.W.begin() + (r + 1) * n);
    b = g_lin.b[r];
    return true;
}

float server_jlens_layer_h_norm(int layer) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    for (size_t r = 0; r < g_dirs.layers.size(); ++r) {
        if (g_dirs.layers[r] == layer && !g_dirs.h_norms.empty()) return g_dirs.h_norms[r];
    }
    return 0.0f;
}

bool server_jlens_dir_get(const std::string & name, int & layer, float & h_norm, std::vector<float> & u) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    const auto it = std::find(g_dirs.names.begin(), g_dirs.names.end(), name);
    if (it == g_dirs.names.end()) return false;
    const size_t r = (size_t) (it - g_dirs.names.begin());
    layer  = g_dirs.layers[r];
    h_norm = g_dirs.h_norms.empty() ? 0.0f : g_dirs.h_norms[r];
    u.assign(g_dirs.W.begin() + r * g_dirs.n_embd, g_dirs.W.begin() + (r + 1) * g_dirs.n_embd);
    return true;
}

bool server_jlens_enabled() {
    return g_jlens.weights != nullptr;
}

bool server_jlens_compute(
        const llama_vocab * vocab,
        const std::vector<int32_t> & tokens,
        int pos,
        int topk,
        const std::vector<int> * layers_in,
        bool all_positions,
        std::vector<server_jlens_layer_result> & out_layers,
        std::vector<std::pair<std::string, float>> & out_model_topk,
        std::string & err,
        server_jlens_readouts * readouts,
        bool readouts_only,
        server_jlens_token_stats * stats,
        server_jlens_dirs * dirs,
        const std::vector<int> * dir_layers,
        server_jlens_lin * lin) {

    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    if (lin && g_lin.names.empty()) {
        err = "jlens: linear probes not loaded (--lin-probes)";
        return false;
    }
    if (readouts && g_readout.layer < 0) {
        err = "jlens: readouts not loaded (--value-probe)";
        return false;
    }
    if (dirs && g_dirs.names.empty()) {
        err = "jlens: direction probes not loaded (--probe-dirs)";
        return false;
    }
    if (!readouts && !stats && !dirs && !lin) {
        readouts_only = false;
    }
    // selected direction probes (all, or those at dir_layers) and the layers they need
    std::vector<int> dir_sel, dir_need;
    if (dirs) {
        for (size_t r = 0; r < g_dirs.names.size(); ++r) {
            const int L = g_dirs.layers[r];
            if (dir_layers && !dir_layers->empty() && std::find(dir_layers->begin(), dir_layers->end(), L) == dir_layers->end()) {
                continue;
            }
            dir_sel.push_back((int) r);
            if (std::find(dir_need.begin(), dir_need.end(), L) == dir_need.end()) dir_need.push_back(L);
        }
        if (dir_sel.empty()) {
            err = "jlens: no direction probes at the requested layers";
            return false;
        }
        if (g_dirs.n_embd != g_jlens.n_embd) {
            err = "jlens: probe-dirs n_embd does not match the model";
            return false;
        }
    }
    if (!g_jlens.weights) {
        err = "jlens: not initialized (model reloading?)";
        return false;
    }

    const int n_tokens = (int) tokens.size();
    if (n_tokens == 0 || n_tokens > 8192) {
        err = "jlens: n_tokens out of range (1..8192)";
        return false;
    }
    if (pos < 0) {
        pos += n_tokens;
    }
    if (pos < 0 || pos >= n_tokens) {
        err = "jlens: pos out of range";
        return false;
    }
    if (topk < 1) {
        err = "jlens: topk must be >= 1";
        return false;
    }

    std::vector<int> layers;
    if (layers_in && !layers_in->empty()) {
        layers = *layers_in;
    } else {
        for (int il = 0; il < g_jlens.n_layer; il += 5) layers.push_back(il);
        if (layers.back() != (int) g_jlens.n_layer - 1) {
            layers.push_back((int) g_jlens.n_layer - 1);
        }
    }
    // drop unfitted layers (all-zero matrices, e.g. above a penultimate-target fit)
    // so clients that request every layer don't decode garbage rows
    layers.erase(std::remove_if(layers.begin(), layers.end(),
        [](int il) { return il >= 0 && il < (int) g_jlens.fitted.size() && !g_jlens.fitted[il]; }),
        layers.end());
    if (readouts_only) {
        layers.clear();
    } else if (layers.empty()) {
        err = "jlens: no fitted layers in the requested set";
        return false;
    }
    for (int il : layers) {
        if (il < 0 || il >= (int) g_jlens.n_layer) {
            err = "jlens: layer out of range [0, " + std::to_string(g_jlens.n_layer) + ")";
            return false;
        }
    }

    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(g_jlens.device);

    // forward pass exposing block outputs (flash attention, forward only).
    // with_head=false: skip the full-sequence logits GEMM + [n_vocab, n_tokens]
    // tensor; the model reference is decoded per-position through the head graph.
    if (lin && !lin_upload(err)) {
        return false;
    }
    jlens_forward fwd;
    if (!jlens_build_forward(*g_jlens.weights, n_tokens, /*with_grad_flags=*/false, fwd,
                             -1, /*use_flash_attn=*/true, /*with_head=*/false, lin ? &g_lin.w_dev : nullptr)) {
        err = "jlens: graph build failed";
        return false;
    }
    if (lin) ggml_set_output(fwd.lin);
    // pin only the activations we actually fetch: every ggml_set_output'd tensor
    // is retained by the allocator for the whole graph lifetime
    for (int il : layers) ggml_set_output(fwd.l_out[il]);
    if (readouts) ggml_set_output(fwd.l_out[g_readout.layer]);
    for (int L : dir_need) ggml_set_output(fwd.l_out[L]);
    if (!readouts_only || stats) ggml_set_output(fwd.l_out.back()); // model_topk reference decode, token stats

    ggml_gallocr_t galloc = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(galloc, fwd.gf)) {
        ggml_gallocr_free(galloc);
        ggml_free(fwd.gctx);
        err = "jlens: graph alloc failed (out of VRAM?)";
        return false;
    }

    {
        std::vector<int32_t> posv(n_tokens);
        for (int i = 0; i < n_tokens; ++i) posv[i] = i;
        std::vector<float> mask((size_t) n_tokens * n_tokens);
        for (int j = 0; j < n_tokens; ++j)
            for (int i = 0; i < n_tokens; ++i)
                mask[i + (size_t) j * n_tokens] = (i <= j) ? 0.0f : -FLT_MAX;
        ggml_backend_tensor_set(fwd.tokens, tokens.data(), 0, n_tokens * sizeof(int32_t));
        ggml_backend_tensor_set(fwd.pos,    posv.data(),   0, n_tokens * sizeof(int32_t));
        ggml_backend_tensor_set(fwd.mask,   mask.data(),   0, mask.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(g_jlens.backend, fwd.gf) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        ggml_free(fwd.gctx);
        err = "jlens: forward compute failed";
        return false;
    }

    const int64_t n_embd  = g_jlens.n_embd;

    if (lin) {
        // sum over layers of W_L^T h_L (computed in the forward graph) + bias
        const int n_l = (int) g_lin.names.size();
        std::vector<float> v((size_t) n_l * n_tokens);
        ggml_backend_tensor_get(fwd.lin, v.data(), 0, v.size() * sizeof(float));
        lin->names = g_lin.names;
        lin->values.assign(n_tokens, std::vector<float>(n_l));
        for (int q = 0; q < n_tokens; ++q) {
            for (int r = 0; r < n_l; ++r) lin->values[q][r] = v[(size_t) q * n_l + r] + g_lin.b[r];
        }
    }
    if (readouts) {
        // W h + b at every position, on the CPU (n_names dot products of n_embd per position)
        const int64_t L = g_readout.layer;
        const int n_r = (int) g_readout.names.size();
        std::vector<float> h((size_t) n_embd * n_tokens);
        ggml_backend_tensor_get(fwd.l_out[L], h.data(), 0, h.size() * sizeof(float));
        readouts->layer = (int) L;
        readouts->names = g_readout.names;
        readouts->values.assign(n_tokens, std::vector<float>(n_r));
        parallel_for_rows(n_tokens, [&](int q) {
            const float * hq = h.data() + (size_t) q * n_embd;
            for (int r = 0; r < n_r; ++r) {
                const float * w = g_readout.W.data() + (size_t) r * n_embd;
                double acc = g_readout.b[r];
                for (int64_t e = 0; e < n_embd; ++e) acc += (double) w[e] * hq[e];
                readouts->values[q][r] = (float) acc;
            }
        });
    }
    if (dirs) {
        // u.h and |h| at every position, one selected layer at a time, on the CPU
        const int n_sel = (int) dir_sel.size();
        dirs->names.clear();
        dirs->layers.clear();
        for (int r : dir_sel) {
            dirs->names.push_back(g_dirs.names[r]);
            dirs->layers.push_back(g_dirs.layers[r]);
        }
        dirs->values.assign(n_tokens, std::vector<float>(n_sel));
        dirs->cos.assign(n_tokens, std::vector<float>(n_sel));
        std::vector<float> h((size_t) n_embd * n_tokens);
        for (int L : dir_need) {
            ggml_backend_tensor_get(fwd.l_out[L], h.data(), 0, h.size() * sizeof(float));
            parallel_for_rows(n_tokens, [&](int q) {
                const float * hq = h.data() + (size_t) q * n_embd;
                double nn = 0.0;
                for (int64_t e = 0; e < n_embd; ++e) nn += (double) hq[e] * hq[e];
                const double norm = std::sqrt(nn);
                for (int k = 0; k < n_sel; ++k) {
                    if (dirs->layers[k] != L) continue;
                    const float * w = g_dirs.W.data() + (size_t) dir_sel[k] * n_embd;
                    double acc = 0.0;
                    for (int64_t e = 0; e < n_embd; ++e) acc += (double) w[e] * hq[e];
                    dirs->values[q][k] = (float) acc;
                    dirs->cos[q][k]    = norm > 0.0 ? (float) (acc / norm) : 0.0f;
                }
            });
        }
    }
    const int64_t n_vocab = g_jlens.weights->hparams.n_vocab;
    const int     n_real  = llama_vocab_n_tokens(vocab); // logits may be padded

    if (stats) {
        // full head over all positions in chunks, then log-softmax stats on the CPU
        stats->surprisal.assign(n_tokens, NAN);
        stats->entropy.assign(n_tokens, NAN);
        stats->branches.assign(n_tokens, NAN);
        stats->runner_up.assign(n_tokens, NAN);
        ggml_tensor * out_norm = g_jlens.weights->get("output_norm.weight");
        ggml_tensor * out_w    = g_jlens.weights->get("output.weight");
        ggml_gallocr_t galloc_s = ggml_gallocr_new(buft);
        const int chunk = 512;
        const int nt = (int) std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
        std::vector<float> lg;
        for (int p0 = 0; p0 < n_tokens; p0 += chunk) {
            const int np = std::min(chunk, n_tokens - p0);
            ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * c = ggml_init(ip);
            // leaf aliasing the final block output columns (see the all-positions path below)
            ggml_tensor * av = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd, np);
            av->data   = (char *) fwd.l_out.back()->data + (size_t) p0 * fwd.l_out.back()->nb[1];
            av->buffer = fwd.l_out.back()->buffer;
            ggml_tensor * logits = ggml_mul_mat(c, out_w, ggml_mul(c, ggml_rms_norm(c, av, g_jlens.weights->hparams.norm_eps), out_norm));
            ggml_cgraph * gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, logits);
            const bool ok = ggml_gallocr_alloc_graph(galloc_s, gf) && ggml_backend_graph_compute(g_jlens.backend, gf) == GGML_STATUS_SUCCESS;
            if (ok) {
                lg.resize((size_t) n_vocab * np);
                ggml_backend_tensor_get(logits, lg.data(), 0, lg.size() * sizeof(float));
            }
            ggml_free(c);
            if (!ok) {
                ggml_gallocr_free(galloc_s);
                ggml_gallocr_free(galloc);
                ggml_free(fwd.gctx);
                err = "jlens: token stats compute failed";
                return false;
            }
            std::vector<std::thread> ts;
            const int per = (np + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                const int q0 = t * per, q1 = std::min(np, q0 + per);
                if (q0 >= q1) break;
                ts.emplace_back([&, q0, q1] {
                    for (int q = q0; q < q1; ++q) {
                        const float * z = lg.data() + (size_t) q * n_vocab;
                        float mx = -INFINITY, mx2 = -INFINITY;
                        for (int x = 0; x < n_real; ++x) {
                            if (z[x] > mx) { mx2 = mx; mx = z[x]; } else if (z[x] > mx2) { mx2 = z[x]; }
                        }
                        double se = 0.0, sze = 0.0, se2 = 0.0;
                        for (int x = 0; x < n_real; ++x) {
                            const double e = std::exp((double) z[x] - mx);
                            se += e;
                            sze += e * ((double) z[x] - mx);
                            se2 += e * e;
                        }
                        const double lse = std::log(se);
                        const int s = p0 + q;
                        stats->entropy[s]   = (float) (lse - sze / se); // -sum p log p
                        stats->branches[s]  = (float) (se * se / se2);  // 1 / sum p^2
                        stats->runner_up[s] = (float) std::exp((double) mx2 - mx);
                        if (s + 1 < n_tokens) {
                            stats->surprisal[s] = (float) (lse - ((double) z[tokens[s + 1]] - mx));
                        }
                    }
                });
            }
            for (auto & t : ts) t.join();
        }
        ggml_gallocr_free(galloc_s);
    }
    if (readouts_only) {
        out_layers.clear();
        out_model_topk.clear();
        ggml_gallocr_free(galloc);
        ggml_free(fwd.gctx);
        return true;
    }

    // display text for a token id: detokenize (inverts the byte->unicode display
    // mapping, so multi-byte UTF-8 tokens like 巴黎 render correctly) with a
    // fallback to the raw piece for tokens that don't decode standalone
    auto piece_of = [&](int id) {
        char buf[256];
        const llama_token t = (llama_token) id;
        const int nb = llama_detokenize(vocab, &t, 1, buf, (int32_t) sizeof(buf), false, false);
        return nb > 0 ? std::string(buf, nb) : std::string(llama_vocab_get_text(vocab, id));
    };

    auto topk_of = [&](const std::vector<float> & logits) {
        std::vector<int> idx(logits.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
        const int n = std::min(topk, (int) idx.size());
        std::partial_sort(idx.begin(), idx.begin() + n, idx.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        std::vector<std::pair<std::string, float>> out;
        for (int i = 0; i < n && idx[i] < n_real; ++i) {
            out.emplace_back(piece_of(idx[i]), logits[idx[i]]);
        }
        return out;
    };

    // decode one [n_embd] activation through the head graph (rms norm + lm_head)
    auto head_decode = [&](const float * a, std::vector<float> & logits) -> bool {
        ggml_backend_tensor_set(g_jlens.x_in, a, 0, (size_t) n_embd * sizeof(float));
        if (ggml_backend_graph_compute(g_jlens.backend, g_jlens.hgf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(g_jlens.hlogits, logits.data(), 0, (size_t) n_vocab * sizeof(float));
        return true;
    };

    // full-model reference at pos: final block output through the head
    {
        std::vector<float> a(n_embd), full_logits(n_vocab);
        ggml_backend_tensor_get(fwd.l_out.back(), a.data(),
                                ((size_t) pos * n_embd) * sizeof(float), n_embd * sizeof(float));
        if (!head_decode(a.data(), full_logits)) {
            ggml_gallocr_free(galloc);
            ggml_free(fwd.gctx);
            err = "jlens: head compute failed";
            return false;
        }
        out_model_topk = topk_of(full_logits);
    }

    const int n_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    out_layers.clear();

    if (all_positions) {
        // batched: for each layer, y = J_l . a_l for ALL positions on the GPU in
        // position chunks, decode through the head, top-k on CPU.
        ggml_tensor * out_norm = g_jlens.weights->get("output_norm.weight");
        ggml_tensor * out_w    = g_jlens.weights->get("output.weight");
        // separate allocator: chunk graphs must not reuse the buffer holding fwd.l_out
        ggml_gallocr_t galloc2 = ggml_gallocr_new(buft);
        const int chunk = 512;
        std::vector<float> lg;
        for (int il : layers) {
            if (g_jlens.jt_layer != il) {
                // mul_mat(A, x)[i] = sum_k A[k + i*n_embd] * x[k], but the JLNS
                // file stores J[i,j] at i + j*n_embd — so upload J transposed to
                // get y = J·a (matching the axpy form in the single-position path)
                const std::vector<float> & Jl = g_jlens.J[il];
                g_jlens.jt_host.resize(Jl.size());
                {
                    std::vector<std::thread> ts;
                    const int64_t rows_per = (n_embd + n_threads - 1) / n_threads;
                    for (int t = 0; t < n_threads; ++t) {
                        const int64_t r0 = t * rows_per, r1 = std::min(n_embd, r0 + rows_per);
                        if (r0 >= r1) break;
                        ts.emplace_back([&, r0, r1] {
                            for (int64_t i = r0; i < r1; ++i)
                                for (int64_t j = 0; j < n_embd; ++j)
                                    g_jlens.jt_host[(size_t) j * n_embd + i] = Jl[(size_t) i * n_embd + j];
                        });
                    }
                    for (auto & t : ts) t.join();
                }
                ggml_backend_tensor_set(g_jlens.jt, g_jlens.jt_host.data(), 0,
                                        g_jlens.jt_host.size() * sizeof(float));
                g_jlens.jt_layer = il;
            }
            server_jlens_layer_result lr;
            lr.layer = il;
            lr.positions.resize(n_tokens);
            for (int p0 = 0; p0 < n_tokens; p0 += chunk) {
                const int np = std::min(chunk, n_tokens - p0);
                ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * c = ggml_init(ip);
                // leaf aliasing the forward activation slice (l_out is contiguous
                // [n_embd, n_tokens] f32, so a column range is contiguous too).
                // gallocr skips tensors with pre-set data (ggml-alloc.c:594), so
                // this reads the forward buffer in place; crucially, a plain
                // ggml_view_2d would make build_forward_expand pull the ENTIRE
                // forward graph (~2000 nodes) into this tiny chunk graph.
                ggml_tensor * av = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd, np);
                av->data   = (char *) fwd.l_out[il]->data + (size_t) p0 * fwd.l_out[il]->nb[1];
                av->buffer = fwd.l_out[il]->buffer;
                ggml_tensor * y  = ggml_mul_mat(c, g_jlens.jt, av);
                ggml_tensor * yn = ggml_rms_norm(c, y, g_jlens.weights->hparams.norm_eps);
                yn = ggml_mul(c, yn, out_norm);
                ggml_tensor * logits = ggml_mul_mat(c, out_w, yn);
                ggml_cgraph * gf = ggml_new_graph(c);
                ggml_build_forward_expand(gf, logits);
                if (!ggml_gallocr_alloc_graph(galloc2, gf)) {
                    ggml_free(c);
                    ggml_gallocr_free(galloc2);
                    ggml_gallocr_free(galloc);
                    ggml_free(fwd.gctx);
                    err = "jlens: chunk graph alloc failed";
                    return false;
                }
                if (ggml_backend_graph_compute(g_jlens.backend, gf) != GGML_STATUS_SUCCESS) {
                    ggml_free(c);
                    ggml_gallocr_free(galloc2);
                    ggml_gallocr_free(galloc);
                    ggml_free(fwd.gctx);
                    err = "jlens: chunk compute failed";
                    return false;
                }
                lg.resize((size_t) n_vocab * np);
                ggml_backend_tensor_get(logits, lg.data(), 0, lg.size() * sizeof(float));
                ggml_free(c);
                // per-position top-k, positions spread across threads
                {
                    std::vector<std::thread> ts;
                    const int per = (np + n_threads - 1) / n_threads;
                    for (int t = 0; t < n_threads; ++t) {
                        const int q0 = t * per, q1 = std::min(np, q0 + per);
                        if (q0 >= q1) break;
                        ts.emplace_back([&, q0, q1] {
                            std::vector<int> idx(n_vocab);
                            for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
                            for (int q = q0; q < q1; ++q) {
                                const float * col = lg.data() + (size_t) q * n_vocab;
                                const int k = std::min(topk, (int) n_vocab);
                                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                                  [&](int a2, int b2) { return col[a2] > col[b2]; });
                                auto & dst = lr.positions[p0 + q];
                                for (int i = 0; i < k && idx[i] < n_real; ++i) {
                                    dst.emplace_back(piece_of(idx[i]), col[idx[i]]);
                                }
                            }
                        });
                    }
                    for (auto & t : ts) t.join();
                }
            }
            out_layers.push_back(std::move(lr));
        }
        ggml_gallocr_free(galloc2);
    } else {
        // single position: y = J_l . a_l[:, pos] on CPU, decode through the head on GPU
        std::vector<float> a(n_embd), y(n_embd), lens_logits(n_vocab);
        for (int il : layers) {
            ggml_backend_tensor_get(fwd.l_out[il], a.data(),
                                    ((size_t) pos * n_embd) * sizeof(float), n_embd * sizeof(float));
            const std::vector<float> & Jl = g_jlens.J[il];
            // J is stored in ggml column-major layout: J[i,j] at offset
            // i + j*n_embd, so y = J·a is a column-wise axpy (row-wise dots
            // would compute Jᵀ·a)
            std::fill(y.begin(), y.end(), 0.0f);
            {
                std::vector<std::thread> ts;
                const int64_t rows_per = (n_embd + n_threads - 1) / n_threads;
                for (int t = 0; t < n_threads; ++t) {
                    const int64_t r0 = t * rows_per, r1 = std::min(n_embd, r0 + rows_per);
                    if (r0 >= r1) break;
                    ts.emplace_back([&, r0, r1] {
                        for (int64_t j = 0; j < n_embd; ++j) {
                            const float * col = Jl.data() + (size_t) j * n_embd;
                            const float aj = a[j];
                            for (int64_t i = r0; i < r1; ++i) y[i] += col[i] * aj;
                        }
                    });
                }
                for (auto & t : ts) t.join();
            }
            if (!head_decode(y.data(), lens_logits)) {
                ggml_gallocr_free(galloc);
                ggml_free(fwd.gctx);
                err = "jlens: head compute failed";
                return false;
            }

            server_jlens_layer_result lr;
            lr.layer = il;
            lr.topk  = topk_of(lens_logits);
            out_layers.push_back(std::move(lr));
        }
    }

    ggml_gallocr_free(galloc);
    ggml_free(fwd.gctx);
    return true;
}

bool server_jlens_value_exact(const std::vector<int32_t> & tokens, int slot_layer, int chunk,
                              std::vector<float> & fut_norm, std::vector<float> & now_norm, double & sec, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    if (!g_jlens.weights) {
        err = "jlens: not initialized (model reloading?)";
        return false;
    }
    if (tokens.size() < 2 || tokens.size() > 8192) {
        err = "value_exact: n_tokens out of range (2..8192)";
        return false;
    }
    jlens_value_result r;
    if (!jlens_value_exact(*g_jlens.weights, g_jlens.backend, ggml_backend_cuda_buffer_type(g_jlens.device),
                           tokens, slot_layer, chunk, /*keep_vectors=*/false, r, err)) {
        return false;
    }
    fut_norm = std::move(r.fut_norm);
    now_norm = std::move(r.now_norm);
    sec = r.sec_fwd + r.sec_main + r.sec_now;
    fprintf(stderr, "srv  jlens: value_exact %zu tokens, chunk %d: forward %.2f s, sweep %.2f s, now %.2f s\n",
            tokens.size(), r.chunk, r.sec_fwd, r.sec_main, r.sec_now);
    return true;
}

bool server_jlens_branch_grad(const llama_vocab * vocab, const std::vector<int32_t> & tokens, int topk, int chunk,
                              server_jlens_branch & out, std::string & err) {
    std::lock_guard<std::mutex> lock(g_jlens.mutex);
    if (!g_jlens.weights) {
        err = "jlens: not initialized (model reloading?)";
        return false;
    }
    if (tokens.size() < 3 || tokens.size() > 8192) {
        err = "branch_grad: n_tokens out of range (3..8192)";
        return false;
    }
    jlens_branch_result r;
    if (!jlens_branch_grad(*g_jlens.weights, g_jlens.backend, ggml_backend_cuda_buffer_type(g_jlens.device),
                           tokens, topk, chunk, llama_vocab_n_tokens(vocab), r, err)) {
        return false;
    }
    auto piece_of = [&](int id) {
        char buf[256];
        const llama_token t = (llama_token) id;
        const int nb = llama_detokenize(vocab, &t, 1, buf, (int32_t) sizeof(buf), false, false);
        return nb > 0 ? std::string(buf, nb) : std::string(llama_vocab_get_text(vocab, id));
    };
    const size_t N = tokens.size();
    out.k = r.k;
    out.spread = r.spread;
    out.cand.assign(N, {});
    for (size_t s = 0; s < N; ++s) {
        for (int j = 0; j < r.k; ++j) {
            const int32_t id = r.cand[s * r.k + j];
            if (id < 0) continue;
            out.cand[s].push_back({ piece_of(id), r.prob[s * r.k + j], r.delta[s * r.k + j] });
        }
    }
    out.sec = r.sec_fwd + r.sec_bwd;
    fprintf(stderr, "srv  jlens: branch_grad %zu tokens, chunk %d: forward %.2f s, backward %.2f s\n",
            N, r.chunk, r.sec_fwd, r.sec_bwd);
    return true;
}
