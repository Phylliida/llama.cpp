// jlens-firings: stage 5 of the neuron-lens port (firings and sources) for GLM-4 dense on the jspace stack
// (base-model-welfare/notes/neuron-lens-port-plan.md section 9, stage5-progress.md, stage5-run.md).
//
// Port of stdlogits/neuron-lens `scripts/17_firings.py`, `neuron_lens/firings.py` and `neuron_lens/sources.py`
// (MIT License, Copyright (c) 2026 a9lim and treetowntree), on our own ggml graph and quantized weights.
//
// One forward pass over every document holding a top firing (the plan's documents: 256-token windows, positions from
// 0, no BOS), with per-layer taps kept on the device: z (the heads' outputs before attn_output, [n_embd, T]), s_pa
// (post_attention_norm's scale), h_mid (the residual entering ffn_norm), a (silu(gate) * up, [n_ff, T]), s_pf
// (post_ffw_norm's scale), mlp (post_ffw_norm's output) and the last block's output. The post norms are computed as
// x * s * gamma with the tapped s, so the split below uses the forward's own scales. Then, per document:
//
//   records (every top firing of the rec layers): r_g.x, r_u.x (the neuron's gate / up row times ffn_norm's gamma,
//     against h_mid at the firing, in float64 from rows dequantized on the host), mean(x^2), s_pf. Python turns these
//     into `parallel`, `orthogonal` (firings.self_map) and `neg_lobe` (06_activations: the activation-weighted share
//     of top firings with gate < 0).
//   firing sums (firing layers): per pole, sums over its firings of h_mid/rms(h_mid), mlp/rms(h_mid) and
//     h_final/rms(h_final) (rms without eps, as theirs), f32.
//   sources (source layers, M >= 1, a pole's first n_ctx top firings): the residual entering ffn_norm at layer M is the
//     embedding + every head's write at layers <= M + every neuron's write at layers < M, each as it reaches x (times
//     the post norm's gamma and scale). With the norm scale and phi(g)/g held, source X contributes
//     1/2 s (g u_X + u g_X) to a = phi(g) u, a share of 1/2 (g_X/g + u_X/u) = c . X with
//     c = 1/2 (r_g/(r_g.x) + r_u/(r_u.x)) (the norm scale cancels); the shares sum to c . x = 1. One covector per
//     firing, so one product per source instead of their two. On the device, per chunk of source firings sorted by
//     layer (descending) and per source layer l: out_prod(W_down_l, c * gamma_pf_l) * a_l(t) * s_pf_l(t) (the neurons),
//     out_prod(W_O_l, c * gamma_pa_l) * z_l(t) * s_pa_l(t) summed per head (the heads); the embedding on the host.
//     Kept: per pole the sums of the emb / neuron / head shares and the largest |sum - 1|; per firing the top `rank`
//     (256) neuron sources by |share| (pole by the source's activation sign) and the fires-with candidates (the
//     `rank_with` = 1024 poles of earlier layers active at >= act_top/4 with the smallest rate).
//
// Exactness: the split is exact only if the forward's writes are the products the split decomposes. llama.cpp's
// quantized matmuls round their input to int8 blocks (split error up to 1e-1 at a small activation), so by default
// (--writes deq) the forward runs the attn_output / ffn_down products on those weights dequantized in-graph (get_rows
// of every row, F32; +~0.3 s per document on a 3090, +0.6 GiB); the source products dequantize the same weights in
// out_prod. With F32 math (on CUDA: NVIDIA_TF32_OVERRIDE=0, else cuBLAS uses TF32) the shares then sum to 1 within
// ~1e-6. --writes q8 keeps the quantized kernels and feeds them the int8 round-trip of their input instead.
// The other projections (q, k, v, gate, up) keep llama.cpp's quantized kernels: the forward is the model as our stack
// runs it, the split is exact for that forward.
//
// Outputs are raw arrays in --out DIR (base-model-welfare/homeo/neuronlens/stage5_io.py documents and reads them; put
// DIR on /dev/shm: the sums are 3.4 GB per firing layer). A document's results are committed at once and marked in
// done.u8, so a stopped run (SIGINT / SIGTERM: it finishes the current documents) resumes where it was.
//
// usage: jlens-firings -m model.gguf --plan plan.bin --out DIR [--devices cpu|0|0,1] [-t threads]
//          [--rec-layers all] [--firing-layers all] [--source-layers 1-60] [--docs a-b,c] [--chunk 1024]
//          [--src-per-layer N (test: per document and layer)] [--writes deq|q8|raw] [--fwd-group 16]
//          [--share-f16 0|1] [--f16-products 0|1] [--f32-writes N (test: stored F32 copies of the first N layers' writes)]
//          [--dump DIR (test: taps and per-firing details)] [--fresh]

#include "jlens.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "jlens-firings: %s\n", msg.c_str());
    exit(1);
}

static const int   RANK      = 256;  // neuron sources kept per firing (theirs)
static const int   RANK_WITH = 1024; // fires-with candidates per firing (theirs)
static const float FIRE      = 0.25f; // of act_top: active (theirs)

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop = true; }

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------------------------------------------
// small utilities

struct tpool {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv_start, cv_done;
    const std::function<void(int64_t)> * job = nullptr;
    int64_t n_items = 0;
    std::atomic<int64_t> next{0};
    int active = 0;
    uint64_t gen = 0;
    bool quit = false;

    explicit tpool(int n) {
        for (int i = 0; i < n; ++i) th.emplace_back([this] { loop(); });
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv_start.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
            const auto * f = job;
            const int64_t n = n_items;
            lk.unlock();
            for (int64_t i; (i = next.fetch_add(1)) < n;) (*f)(i);
            lk.lock();
            if (--active == 0) cv_done.notify_all();
        }
    }
    void run(int64_t n, const std::function<void(int64_t)> & f) {
        if (n <= 0) return;
        if (th.empty() || n == 1) {
            for (int64_t i = 0; i < n; ++i) f(i);
            return;
        }
        std::unique_lock<std::mutex> lk(mu);
        job = &f;
        n_items = n;
        next = 0;
        active = (int) th.size();
        ++gen;
        cv_start.notify_all();
        cv_done.wait(lk, [&] { return active == 0; });
    }
    ~tpool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv_start.notify_all();
        for (auto & t : th) t.join();
    }
};

static const int N_STRIPES = 1 << 14;
static std::mutex g_stripes[N_STRIPES];

static std::vector<int> parse_layers(const std::string & s, int n_layer) {
    std::vector<int> out;
    if (s == "none" || s.empty()) return out;
    if (s == "all") {
        for (int i = 0; i < n_layer; ++i) out.push_back(i);
        return out;
    }
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        std::string part = s.substr(p, q - p);
        size_t d = part.find('-');
        int a = atoi(part.substr(0, d).c_str()), b = d == std::string::npos ? a : atoi(part.substr(d + 1).c_str());
        for (int i = a; i <= b; ++i) {
            if (i < 0 || i >= n_layer) die("layer out of range in " + s);
            out.push_back(i);
        }
        p = q + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static std::string layers_str(const std::vector<int> & v) {
    if (v.empty()) return "none";
    std::string s;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j + 1 < v.size() && v[j + 1] == v[j] + 1) ++j;
        if (!s.empty()) s += ",";
        s += std::to_string(v[i]);
        if (j > i) s += "-" + std::to_string(v[j]);
        i = j + 1;
    }
    return s;
}

struct mfile {
    void * p = nullptr;
    size_t n = 0;
};

static mfile map_file(const std::string & path, size_t size) {
    int fd = open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) die("cannot open " + path);
    struct stat st;
    fstat(fd, &st);
    if ((size_t) st.st_size != size) {
        if (st.st_size != 0) die(path + ": exists with another size (use --fresh, or another --out)");
        if (ftruncate(fd, (off_t) size) != 0) die("ftruncate failed for " + path);
    }
    mfile m;
    m.n = size;
    m.p = size ? mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : nullptr;
    close(fd);
    if (size && m.p == MAP_FAILED) die("mmap failed for " + path);
    return m;
}

// ---------------------------------------------------------------------------------------------------------------
// host access to the GGUF's weights (rows dequantized with ggml's own to_float)

struct host_weights {
    gguf_context * gguf = nullptr;
    uint8_t * map = nullptr;
    size_t size = 0;
    struct info { ggml_type type; int64_t ne0, ne1; const uint8_t * data; };
    std::map<std::string, info> t;

    void open_file(const std::string & path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) die("cannot open " + path);
        struct stat st;
        fstat(fd, &st);
        size = st.st_size;
        map = (uint8_t *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (map == MAP_FAILED) die("mmap failed: " + path);
        gguf_init_params gp = { true, nullptr };
        gguf = gguf_init_from_file(path.c_str(), gp);
        if (!gguf) die("gguf_init_from_file failed");
        const size_t base = gguf_get_data_offset(gguf);
        for (int64_t i = 0; i < gguf_get_n_tensors(gguf); ++i) {
            const int64_t * ne = gguf_get_tensor_ne(gguf, i);
            t[gguf_get_tensor_name(gguf, i)] = { gguf_get_tensor_type(gguf, i), ne[0], ne[1],
                                                 map + base + gguf_get_tensor_offset(gguf, i) };
        }
    }
    const info & get(const std::string & name) const {
        auto it = t.find(name);
        if (it == t.end()) die("tensor not in gguf: " + name);
        return it->second;
    }
    void row(const std::string & name, int64_t r, float * out) const {
        const info & x = get(name);
        const size_t rs = ggml_row_size(x.type, x.ne0);
        const uint8_t * src = x.data + (size_t) r * rs;
        if (x.type == GGML_TYPE_F32) memcpy(out, src, x.ne0 * 4);
        else ggml_get_type_traits(x.type)->to_float(src, out, x.ne0);
    }
    std::vector<float> vec(const std::string & name) const {
        const info & x = get(name);
        std::vector<float> v(x.ne0);
        row(name, 0, v.data());
        return v;
    }
};

static std::string blk(const char * fmt, int il) {
    char b[128];
    snprintf(b, sizeof(b), fmt, il);
    return b;
}

// ---------------------------------------------------------------------------------------------------------------
// the plan (stage5_io.py)

struct plan_t {
    uint8_t * map = nullptr;
    size_t size = 0;
    uint32_t n_layer = 0, n_ff = 0, K = 0, n_ctx = 0, window = 0;
    uint64_t n_docs = 0, n_positions = 0, n_tokens = 0;
    std::vector<std::pair<std::string, uint64_t>> files;
    size_t off = 0, per_layer = 0;

    const int32_t * top_doc(int L) const { return (const int32_t *) (map + off + L * per_layer); }
    const int16_t * top_pos(int L) const { return (const int16_t *) (map + off + L * per_layer + (size_t) 2 * n_ff * K * 4); }
    const float * top_val(int L) const { return (const float *) (map + off + L * per_layer + (size_t) 2 * n_ff * K * 6); }
    const float * act_top(int L) const { return (const float *) (map + off + L * per_layer + (size_t) 2 * n_ff * K * 10); }
    const float * rate(int L) const { return (const float *) (map + off + L * per_layer + (size_t) 2 * n_ff * K * 10 + (size_t) 2 * n_ff * 4); }

    void load(const std::string & path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) die("cannot open plan " + path);
        struct stat st;
        fstat(fd, &st);
        size = st.st_size;
        map = (uint8_t *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (map == MAP_FAILED) die("mmap plan failed");
        uint32_t h[8];
        memcpy(h, map, 32);
        if (h[0] != 0x35504C4E || h[1] != 1) die("not a stage-5 plan (version 1)");
        n_layer = h[2]; n_ff = h[3]; K = h[4]; n_ctx = h[5]; window = h[6];
        const uint32_t n_files = h[7];
        uint64_t q[3];
        memcpy(q, map + 32, 24);
        n_docs = q[0]; n_positions = q[1]; n_tokens = q[2];
        size_t p = 56;
        for (uint32_t i = 0; i < n_files; ++i) {
            uint64_t nd;
            uint32_t ln;
            memcpy(&nd, map + p, 8);
            memcpy(&ln, map + p + 8, 4);
            files.push_back({ std::string((const char *) map + p + 12, ln), nd });
            p += 12 + ln;
        }
        off = p + ((64 - p % 64) % 64);
        per_layer = (size_t) 2 * n_ff * K * 10 + (size_t) 2 * n_ff * 8;
        if (off + n_layer * per_layer != size) die("plan size mismatch");
    }
};

// one firing: a (layer, pole row, list slot) entry of the plan whose document is this one
struct firing_t {
    uint16_t row;
    uint8_t  L;
    uint8_t  k;
    int16_t  pos;
    uint16_t pad;
};

// ---------------------------------------------------------------------------------------------------------------
// settings and shared state

struct settings {
    std::string model_path, plan_path, out_dir, dump_dir;
    std::vector<int> rec_layers, firing_layers, source_layers;
    std::vector<uint8_t> is_rec, is_fire, is_src;
    int chunk = 1024, src_per_layer = -1, f32_writes = 0, n_threads = 16;
    int share_f16 = -1;                    // download the shares as F16 (-1: on for GPUs, off on the CPU)
    int f16_products = 0;                  // F16 tensor-core products on GPUs (2x TF32/FP32, 10-bit mantissa)
    int fwd_group = 16;                    // layers per forward graph
    // how the forward computes the two writes (attn_output, ffn_down products) the split decomposes:
    //   deq: on the weights dequantized in-graph (get_rows of every row) as F32 products: exact on every backend
    //   q8:  the quantized kernels, fed the int8 round-trip of their input (roundtrip()): exact on the CPU; on CUDA
    //        MMQ keeps each q8_1 block's sum in half precision for the K-quants' min term (~1e-4 of a write)
    //   raw: the quantized kernels as llama.cpp runs them (split error up to 1e-1: for comparison only)
    std::string writes = "deq";
    int max_src = -1;                      // the largest source layer (-1: none)
};

struct shared_state {
    const settings * S = nullptr;
    const plan_t * P = nullptr;
    const host_weights * HW = nullptr;
    int n_layer = 0, n_ff = 0, n_embd = 0, n_head = 0, hd = 0, T = 0;
    std::vector<uint64_t> doc_off;     // CSR over documents
    std::vector<firing_t> fires;
    std::vector<int32_t> tokens;       // [n_docs][T]
    std::vector<std::vector<float>> g_ffn, g_pa, g_pf; // gammas per layer (host)
    // outputs
    mfile rec, done;
    std::vector<mfile> sums;           // per layer (n == 0 if not a firing layer)
    std::vector<mfile> dense, driven, with_, slot;
    // work queue
    std::vector<int> todo;
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> n_done_docs{0}, n_done_tokens{0}, n_src_done{0}, n_fire_done{0};
    std::mutex log_mu;
    double t0 = 0;
    std::vector<double> err_max;       // per layer
    std::mutex err_mu;
};

// ---------------------------------------------------------------------------------------------------------------
// the forward graph with taps

// The forward runs as a few graphs of consecutive layers (--fwd-group), sharing one allocator. What the source graphs
// need on the device (z~, a~, s_pa, s_pf of every layer) is copied into persistent tensors; what only the host needs
// (h_mid, mlp, the raw activations, the last output) is an output of its group's graph, downloaded right after it.
struct fwd_group {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    int l0 = 0, l1 = 0;
};

struct fwd_graph {
    std::vector<fwd_group> groups;
    ggml_gallocr_t gal = nullptr;
    std::vector<ggml_tensor *> hmid, mlp, araw;   // per layer: outputs of its group's graph
    ggml_tensor * hfinal = nullptr;               // output of the last group
    ggml_context * pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    std::vector<ggml_tensor *> z, a, spa, spf;    // persistent: z~ [d, T], a~ [f, T], s_pa, s_pf [1, T]
    ggml_tensor * resid = nullptr;                // persistent [d, T]: the residual between groups
};

struct worker {
    int id = 0;
    bool gpu = false;
    std::string name;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_backend_dev_t dev = nullptr;
    jlens_model model;
    std::vector<ggml_tensor *> wo, wd;        // attn_output / ffn_down per layer (F32 copies for --f32-writes)
    ggml_context * wctx32 = nullptr;
    ggml_backend_buffer_t wbuf32 = nullptr;
    // persistent inputs
    ggml_context * ictx = nullptr;
    ggml_backend_buffer_t ibuf = nullptr;
    ggml_tensor * tokens = nullptr, * pos = nullptr, * mask = nullptr, * ones = nullptr, * eps = nullptr;
    ggml_tensor * C = nullptr, * idx = nullptr, * scale = nullptr;
    ggml_tensor * rows = nullptr;             // i32 [n_embd]: 0..n_embd-1 (every row of attn_output / ffn_down)
    fwd_graph fwd;
    ggml_gallocr_t sgal = nullptr;
    bool share_f16 = false, f16_products = false;
    // host buffers (pinned on GPUs)
    ggml_backend_buffer_t hbuf = nullptr;
    float * h_hmid = nullptr, * h_mlp = nullptr, * h_a = nullptr, * h_spf = nullptr, * h_hf = nullptr;
    uint8_t * h_shares = nullptr;
    float * h_nsum = nullptr, * h_heads = nullptr, * h_C = nullptr, * h_scale = nullptr;
    int32_t * h_idx = nullptr;
    std::vector<float> emb;                   // [T][d] the document's token embeddings
    tpool * pool = nullptr;
    double t_fwd = 0, t_down = 0, t_hostA = 0, t_srcgpu = 0, t_srchost = 0, t_with = 0, t_fin = 0;
};

static ggml_tensor * W_O(const worker & w, int l) { return w.wo[l]; }
static ggml_tensor * W_D(const worker & w, int l) { return w.wd[l]; }

// 1/sqrt(mean(x^2) + eps), [1, T]
static ggml_tensor * rms_scale(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ones, ggml_tensor * eps) {
    return ggml_div(ctx, ones, ggml_sqrt(ctx, ggml_add(ctx, ggml_mean(ctx, ggml_sqr(ctx, x)), eps)));
}

// --writes q8: llama.cpp's attn_output / ffn_down products quantize their input (z, a) to int8 blocks: Q8_K (256
// values, f32 scale) for K-quant weights on the CPU, q8_1 (32 values, f16 scale) in CUDA's MMQ kernels. So the writes
// are W x~ with x~ the dequantized blocks, not W x, and a split over W x misses by that rounding (~1e-3 of the residual,
// up to 1e-1 of a small activation). This mode feeds the products x~ = dequant(quant(x)) itself, computed in-graph:
// requantizing x~ gives back the same integers (the block maximum maps to +-127 again), so the product is unchanged and
// the taps hold x~, the values the split must use (the raw a stays the host's tap: at L0 the round-trip zeroes small
// activations next to a massive one). CPU: a custom op through ggml's own Q8_K quantizer (exact); CUDA: a copy through
// Q8_0 (block 32, f16 scale: MMQ's q8_1 values), but MMQ also keeps each block's sum in half precision for the K-quants'
// min term, which leaves ~1e-4 of a write: hence the default --writes deq.
static void q8k_roundtrip_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void *) {
    const int64_t nb = ggml_nelements(a) / 256;
    const auto from = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    uint8_t buf[512];
    for (int64_t b = ith; b < nb; b += nth) {
        const float * x = (const float *) a->data + b * 256;
        float * y = (float *) dst->data + b * 256;
        from(x, buf, 256);
        float d;
        memcpy(&d, buf, 4); // block_q8_K: float d; int8_t qs[256]; int16_t bsums[16]
        const int8_t * q = (const int8_t *) (buf + 4);
        for (int i = 0; i < 256; ++i) y[i] = d * q[i];
    }
}

static ggml_tensor * roundtrip(ggml_context * ctx, const worker & w, ggml_tensor * x, const ggml_tensor * W) {
    if (!ggml_is_quantized(W->type)) return x;
    if (w.gpu) return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_Q8_0), GGML_TYPE_F32);
    const ggml_type vt = ggml_get_type_traits_cpu(W->type)->vec_dot_type;
    if (vt == GGML_TYPE_Q8_K) return ggml_map_custom1(ctx, x, q8k_roundtrip_op, GGML_N_TASKS_MAX, nullptr);
    if (vt == GGML_TYPE_Q8_0) return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_Q8_0), GGML_TYPE_F32);
    return x;
}

static void build_forward(worker & w, const shared_state & G, const settings & S) {
    const auto & hp = w.model.hparams;
    const int T = G.T, L = (int) hp.n_layer;
    const int64_t d = hp.n_embd, H = hp.n_head, Hkv = hp.n_head_kv, hd = hp.n_embd_head, f = hp.n_ff;
    const float kq_scale = 1.0f / sqrtf((float) hd);
    fwd_graph & F = w.fwd;
    const int Ldev = S.max_src;                                         // device taps for layers 0..max_src
    const int Ldump = S.dump_dir.empty() ? -1 : std::max(S.max_src, 0); // dumped layers 0..Ldump
    {
        ggml_init_params ip = { (size_t) (4 * L + 4) * ggml_tensor_overhead(), nullptr, true };
        F.pctx = ggml_init(ip);
        F.z.assign(L, nullptr); F.a.assign(L, nullptr); F.spa.assign(L, nullptr); F.spf.assign(L, nullptr);
        for (int il = 0; il < L; ++il) {
            const bool dev = il <= std::max(Ldev, Ldump);
            if (dev) {
                F.z[il] = ggml_new_tensor_2d(F.pctx, GGML_TYPE_F32, d, T);
                F.a[il] = ggml_new_tensor_2d(F.pctx, GGML_TYPE_F32, f, T);
                F.spa[il] = ggml_new_tensor_2d(F.pctx, GGML_TYPE_F32, 1, T);
            }
            F.spf[il] = ggml_new_tensor_2d(F.pctx, GGML_TYPE_F32, 1, T);
        }
        F.resid = ggml_new_tensor_2d(F.pctx, GGML_TYPE_F32, d, T);
        F.pbuf = ggml_backend_alloc_ctx_tensors_from_buft(F.pctx, w.buft);
        if (!F.pbuf) die("persistent tap allocation failed");
        fprintf(stderr, "jlens-firings[%s]: persistent device taps %.2f GiB\n", w.name.c_str(),
                ggml_backend_buffer_get_size(F.pbuf) / 1073741824.0);
    }
    F.hmid.assign(L, nullptr); F.mlp.assign(L, nullptr); F.araw.assign(L, nullptr);
    for (int l0 = 0; l0 < L; l0 += S.fwd_group) {
        fwd_group g;
        g.l0 = l0;
        g.l1 = std::min(L, l0 + S.fwd_group);
        const int gsize = (g.l1 - g.l0) * 112 + 64;
        ggml_init_params ip = { (size_t) gsize * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false), nullptr, true };
        g.ctx = ggml_init(ip);
        ggml_context * ctx = g.ctx;
        g.gf = ggml_new_graph_custom(ctx, gsize, false);
        ggml_tensor * cur = l0 == 0 ? ggml_get_rows(ctx, w.model.get("token_embd.weight"), w.tokens) : F.resid; // [d, T]
        auto keep = [&](ggml_tensor * src, ggml_tensor * dst) { ggml_build_forward_expand(g.gf, ggml_cpy(ctx, src, dst)); };
        auto wprod = [&](ggml_tensor * W, ggml_tensor * x) {
            if (S.writes == "deq" && ggml_is_quantized(W->type)) W = ggml_get_rows(ctx, W, w.rows); // [ne0, n_embd] F32
            ggml_tensor * r = ggml_mul_mat(ctx, W, x);
            ggml_prec_set_acc(r, GGML_PREC_F32);
            return r;
        };
        for (int il = g.l0; il < g.l1; ++il) {
            ggml_tensor * x = ggml_mul(ctx, ggml_rms_norm(ctx, cur, hp.norm_eps), w.model.blk("blk.%d.attn_norm.weight", il));
            ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.model.blk("blk.%d.attn_q.weight", il), x), hd, H, T);
            ggml_tensor * k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.model.blk("blk.%d.attn_k.weight", il), x), hd, Hkv, T);
            ggml_tensor * v = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w.model.blk("blk.%d.attn_v.weight", il), x), hd, Hkv, T);
            q = ggml_rope_ext(ctx, q, w.pos, nullptr, hp.n_rot, 0, hp.n_ctx_train, hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            k = ggml_rope_ext(ctx, k, w.pos, nullptr, hp.n_rot, 0, hp.n_ctx_train, hp.rope_freq_base, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);                 // [hd, T, H]
            ggml_tensor * kp = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3)); // [hd, T, Hkv]
            ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);                        // [T, T, H]
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_soft_max_ext(ctx, kq, w.mask, kq_scale, 0.0f);
            ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [T, hd, Hkv]
            ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                       // [hd, T, H]
            ggml_tensor * z = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)), d, T);
            if (S.writes == "q8") z = roundtrip(ctx, w, z, W_O(w, il));
            ggml_tensor * att = wprod(W_O(w, il), z);
            ggml_tensor * spa = rms_scale(ctx, att, w.ones, w.eps);
            ggml_tensor * hmid = ggml_add(ctx, ggml_mul(ctx, ggml_mul(ctx, att, spa), w.model.blk("blk.%d.post_attention_norm.weight", il)), cur);
            ggml_tensor * y = ggml_mul(ctx, ggml_rms_norm(ctx, hmid, hp.norm_eps), w.model.blk("blk.%d.ffn_norm.weight", il));
            ggml_tensor * upo = ggml_mul_mat(ctx, w.model.blk("blk.%d.ffn_up.weight", il), y); // [2f, T]
            ggml_tensor * gate = ggml_cont(ctx, ggml_view_2d(ctx, upo, f, T, upo->nb[1], 0));
            ggml_tensor * up = ggml_cont(ctx, ggml_view_2d(ctx, upo, f, T, upo->nb[1], f * upo->nb[0]));
            ggml_tensor * araw = ggml_swiglu_split(ctx, gate, up); // [f, T]
            ggml_tensor * a = S.writes == "q8" ? roundtrip(ctx, w, araw, W_D(w, il)) : araw;
            ggml_tensor * mr = wprod(W_D(w, il), a);
            ggml_tensor * spf = rms_scale(ctx, mr, w.ones, w.eps);
            ggml_tensor * mlp = ggml_mul(ctx, ggml_mul(ctx, mr, spf), w.model.blk("blk.%d.post_ffw_norm.weight", il));
            cur = ggml_add(ctx, mlp, hmid);
            if (F.z[il]) { keep(z, F.z[il]); keep(a, F.a[il]); keep(spa, F.spa[il]); }
            keep(spf, F.spf[il]);
            if (S.is_rec[il] || il <= Ldump) { ggml_set_output(hmid); F.hmid[il] = hmid; ggml_build_forward_expand(g.gf, hmid); }
            if (S.is_fire[il] || il <= Ldump) { ggml_set_output(mlp); F.mlp[il] = mlp; ggml_build_forward_expand(g.gf, mlp); }
            if (il < S.max_src || il <= Ldump) { ggml_set_output(araw); F.araw[il] = araw; ggml_build_forward_expand(g.gf, araw); }
        }
        if (g.l1 < L) keep(cur, F.resid);
        else {
            ggml_set_output(cur);
            F.hfinal = cur;
            ggml_build_forward_expand(g.gf, cur);
        }
        F.groups.push_back(g);
    }
    F.gal = ggml_gallocr_new(w.buft);
    size_t worst = 0;
    for (auto & g : F.groups) {
        if (!ggml_gallocr_reserve(F.gal, g.gf)) die("forward graph allocation failed");
        worst = std::max(worst, ggml_gallocr_get_buffer_size(F.gal, 0));
    }
    fprintf(stderr, "jlens-firings[%s]: forward in %zu graphs of <= %d layers, compute buffer %.2f GiB\n", w.name.c_str(),
            F.groups.size(), S.fwd_group, worst / 1073741824.0);
}

struct src_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * shares = nullptr, * nsum = nullptr, * heads = nullptr;
};

// the products of chunk columns [0, nl) with layer l's neuron writes and [0, nh) with its head writes
static void build_src(worker & w, const shared_state & G, int l, int nl, int nh, src_graph & g) {
    const int64_t d = G.n_embd, H = G.n_head, hd = G.hd;
    const int gsize = 64;
    ggml_init_params ip = { (size_t) gsize * ggml_tensor_overhead() + ggml_graph_overhead_custom(gsize, false), nullptr, true };
    g.ctx = ggml_init(ip);
    ggml_context * ctx = g.ctx;
    g.gf = ggml_new_graph_custom(ctx, gsize, false);
    auto prod = [&](ggml_tensor * W, ggml_tensor * gamma, int n) {
        // [d, n] covectors times the post norm's gamma, then W^T of them: [W->ne0, n]
        ggml_tensor * cv = ggml_view_2d(ctx, w.C, d, n, w.C->nb[1], 0);
        ggml_tensor * b = ggml_mul(ctx, cv, gamma);
        ggml_tensor * bt = ggml_transpose(ctx, b); // [n, d]
        if (w.f16_products) bt = ggml_cast(ctx, bt, GGML_TYPE_F16);
        return ggml_out_prod(ctx, W, bt);
    };
    if (nl > 0) {
        ggml_tensor * P = prod(W_D(w, l), w.model.blk("blk.%d.post_ffw_norm.weight", l), nl); // [f, nl]
        ggml_tensor * idx = ggml_view_1d(ctx, w.idx, nl, 0);
        ggml_tensor * A = ggml_get_rows(ctx, w.fwd.a[l], idx);                   // [f, nl]
        ggml_tensor * s = ggml_get_rows(ctx, w.fwd.spf[l], idx);                 // [1, nl]
        s = ggml_mul(ctx, s, ggml_view_2d(ctx, w.scale, 1, nl, w.scale->nb[1], 0));
        ggml_tensor * Sh = ggml_mul(ctx, ggml_mul(ctx, P, A), s);
        g.nsum = ggml_sum_rows(ctx, Sh); // [1, nl]
        g.shares = w.share_f16 ? ggml_cast(ctx, Sh, GGML_TYPE_F16) : Sh;
        ggml_set_output(g.nsum);
        ggml_set_output(g.shares);
        ggml_build_forward_expand(g.gf, g.nsum);
        ggml_build_forward_expand(g.gf, g.shares);
    }
    if (nh > 0) {
        ggml_tensor * Q = prod(W_O(w, l), w.model.blk("blk.%d.post_attention_norm.weight", l), nh); // [d, nh]
        ggml_tensor * idx = ggml_view_1d(ctx, w.idx, nh, 0);
        ggml_tensor * Z = ggml_get_rows(ctx, w.fwd.z[l], idx);                          // [d, nh]
        ggml_tensor * s = ggml_get_rows(ctx, w.fwd.spa[l], idx);                        // [1, nh]
        s = ggml_mul(ctx, s, ggml_view_2d(ctx, w.scale, 1, nh, w.scale->nb[1], 0));
        ggml_tensor * Hh = ggml_mul(ctx, ggml_mul(ctx, Q, Z), s);
        Hh = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, Hh, hd, H, nh)); // [1, H, nh]
        g.heads = Hh;
        ggml_set_output(g.heads);
        ggml_build_forward_expand(g.gf, g.heads);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// worker setup

static void worker_init(worker & w, shared_state & G, const settings & S, ggml_backend_dev_t dev) {
    w.dev = dev;
    if (!dev) {
        w.gpu = false;
        w.name = "cpu";
        w.backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(w.backend, S.n_threads);
        w.buft = ggml_backend_cpu_buffer_type();
    } else {
        w.gpu = true;
        w.name = ggml_backend_dev_name(dev);
        w.backend = ggml_backend_dev_init(dev, nullptr);
        w.buft = ggml_backend_dev_buffer_type(dev);
    }
    if (!w.backend) die("backend init failed");
    w.share_f16 = S.share_f16 < 0 ? w.gpu : S.share_f16 > 0;
    w.f16_products = S.f16_products > 0;
    if (w.f16_products && !w.gpu) die("--f16-products needs a GPU (the CPU out_prod reads F32 only)");
    if (w.gpu && !w.f16_products) {
        const char * tf = getenv("NVIDIA_TF32_OVERRIDE");
        if (!tf || strcmp(tf, "0") != 0)
            fprintf(stderr, "jlens-firings[%s]: warning: ggml-cuda's cuBLAS handle runs F32 products at TF32 (10-bit mantissa; "
                            "split error ~1e-3); NVIDIA_TF32_OVERRIDE=0 makes them FP32 (same peak rate on a 3090)\n", w.name.c_str());
    }
    if (!jlens_model_load(S.model_path.c_str(), w.buft, w.model, /*with_head=*/false)) die("model load failed");
    const auto & hp = w.model.hparams;
    const int L = (int) hp.n_layer;
    w.wo.resize(L);
    w.wd.resize(L);
    for (int l = 0; l < L; ++l) {
        w.wo[l] = w.model.blk("blk.%d.attn_output.weight", l);
        w.wd[l] = w.model.blk("blk.%d.ffn_down.weight", l);
    }
    if (S.f32_writes > 0) {
        const int n = std::min(S.f32_writes, L);
        ggml_init_params ip = { (size_t) 2 * n * ggml_tensor_overhead(), nullptr, true };
        w.wctx32 = ggml_init(ip);
        std::vector<ggml_tensor *> o(n), dn(n);
        for (int l = 0; l < n; ++l) {
            o[l] = ggml_new_tensor_2d(w.wctx32, GGML_TYPE_F32, w.wo[l]->ne[0], w.wo[l]->ne[1]);
            dn[l] = ggml_new_tensor_2d(w.wctx32, GGML_TYPE_F32, w.wd[l]->ne[0], w.wd[l]->ne[1]);
        }
        w.wbuf32 = ggml_backend_alloc_ctx_tensors_from_buft(w.wctx32, w.buft);
        if (!w.wbuf32) die("--f32-writes: allocation failed");
        std::vector<float> rowbuf;
        for (int l = 0; l < n; ++l) {
            for (int which = 0; which < 2; ++which) {
                ggml_tensor * dst = which ? dn[l] : o[l];
                const std::string nm = blk(which ? "blk.%d.ffn_down.weight" : "blk.%d.attn_output.weight", l);
                const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1];
                rowbuf.resize(ne0 * ne1);
                G.HW->row(nm, 0, rowbuf.data()); // warm
                for (int64_t r = 0; r < ne1; ++r) G.HW->row(nm, r, rowbuf.data() + r * ne0);
                ggml_backend_tensor_set(dst, rowbuf.data(), 0, ggml_nbytes(dst));
            }
            w.wo[l] = o[l];
            w.wd[l] = dn[l];
        }
        fprintf(stderr, "jlens-firings[%s]: attn_output and ffn_down of layers 0-%d in F32\n", w.name.c_str(), n - 1);
    }
    // persistent inputs
    const int T = G.T;
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    w.ictx = ggml_init(ip);
    w.tokens = ggml_new_tensor_1d(w.ictx, GGML_TYPE_I32, T);
    w.pos = ggml_new_tensor_1d(w.ictx, GGML_TYPE_I32, T);
    w.mask = ggml_new_tensor_2d(w.ictx, GGML_TYPE_F32, T, T);
    w.ones = ggml_new_tensor_2d(w.ictx, GGML_TYPE_F32, 1, T);
    w.eps = ggml_new_tensor_1d(w.ictx, GGML_TYPE_F32, 1);
    w.C = ggml_new_tensor_2d(w.ictx, GGML_TYPE_F32, hp.n_embd, S.chunk);
    w.idx = ggml_new_tensor_1d(w.ictx, GGML_TYPE_I32, S.chunk);
    w.scale = ggml_new_tensor_2d(w.ictx, GGML_TYPE_F32, 1, S.chunk);
    w.rows = ggml_new_tensor_1d(w.ictx, GGML_TYPE_I32, hp.n_embd);
    w.ibuf = ggml_backend_alloc_ctx_tensors_from_buft(w.ictx, w.buft);
    if (!w.ibuf) die("input allocation failed");
    {
        std::vector<int32_t> p(T);
        for (int i = 0; i < T; ++i) p[i] = i;
        ggml_backend_tensor_set(w.pos, p.data(), 0, T * 4);
        std::vector<int32_t> r(hp.n_embd);
        for (int i = 0; i < (int) hp.n_embd; ++i) r[i] = i;
        ggml_backend_tensor_set(w.rows, r.data(), 0, r.size() * 4);
        std::vector<float> m((size_t) T * T);
        for (int q = 0; q < T; ++q)
            for (int k = 0; k < T; ++k) m[(size_t) q * T + k] = k <= q ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(w.mask, m.data(), 0, m.size() * 4);
        std::vector<float> one(T, 1.0f);
        ggml_backend_tensor_set(w.ones, one.data(), 0, T * 4);
        const float e = hp.norm_eps;
        ggml_backend_tensor_set(w.eps, &e, 0, 4);
    }
    build_forward(w, G, S);
    w.sgal = ggml_gallocr_new(w.buft);
    if (S.max_src >= 1) { // reserve the largest source graph once
        src_graph g;
        build_src(w, G, 0, S.chunk, S.chunk, g);
        if (!ggml_gallocr_reserve(w.sgal, g.gf)) die("source graph reservation failed");
        fprintf(stderr, "jlens-firings[%s]: source graph (chunk %d) compute buffer %.2f GiB, products %s, shares %s\n",
                w.name.c_str(), S.chunk, ggml_gallocr_get_buffer_size(w.sgal, 0) / 1073741824.0,
                w.f16_products ? "F16" : "F32", w.share_f16 ? "F16" : "F32");
        ggml_free(g.ctx);
    }
    // host buffers
    const size_t d = hp.n_embd, f = hp.n_ff;
    const size_t n_hmid = (size_t) L * T * d, n_a = (size_t) L * T * f, n_spf = (size_t) L * T, n_hf = (size_t) T * d;
    const size_t n_sh = (size_t) f * S.chunk * (w.share_f16 ? 2 : 4), n_ns = S.chunk, n_he = (size_t) hp.n_head * S.chunk;
    const size_t n_C = d * S.chunk;
    const size_t bytes = 4 * (2 * n_hmid + n_a + n_spf + n_hf + n_ns + n_he + n_C + S.chunk * 2) + n_sh + 4096;
    uint8_t * base = nullptr;
    if (w.gpu) {
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        if (hb) w.hbuf = ggml_backend_buft_alloc_buffer(hb, bytes);
        if (w.hbuf) base = (uint8_t *) ggml_backend_buffer_get_base(w.hbuf);
    }
    if (!base) {
        base = (uint8_t *) aligned_alloc(4096, (bytes + 4095) / 4096 * 4096);
        if (!base) die("host buffer allocation failed");
    }
    fprintf(stderr, "jlens-firings[%s]: host buffers %.2f GiB%s\n", w.name.c_str(), bytes / 1073741824.0, w.hbuf ? " (pinned)" : "");
    uint8_t * p = base;
    auto take = [&](size_t n) { uint8_t * r = p; p += (n + 63) / 64 * 64; return r; };
    w.h_hmid = (float *) take(4 * n_hmid);
    w.h_mlp = (float *) take(4 * n_hmid);
    w.h_a = (float *) take(4 * n_a);
    w.h_spf = (float *) take(4 * n_spf);
    w.h_hf = (float *) take(4 * n_hf);
    w.h_shares = take(n_sh);
    w.h_nsum = (float *) take(4 * n_ns);
    w.h_heads = (float *) take(4 * n_he);
    w.h_C = (float *) take(4 * n_C);
    w.h_scale = (float *) take(4 * S.chunk);
    w.h_idx = (int32_t *) take(4 * S.chunk);
    w.emb.resize((size_t) T * d);
}

// ---------------------------------------------------------------------------------------------------------------
// per-document work

struct src_firing {
    int idx = 0;      // index into the document's firings
    int M = 0, row = 0, k = 0, pos = 0;
    double dg = 0, du = 0;
    float scale = 0;  // |c|
    double emb = 0, nsum = 0;
    std::vector<float> heads;  // [(M+1) H]
    std::vector<std::pair<float, int32_t>> cand; // (share, pole id), |share| ranked
    float thr = -1.0f;
};

static inline void cand_compact(src_firing & s) {
    auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        return std::fabs(a.first) > std::fabs(b.first);
    };
    std::nth_element(s.cand.begin(), s.cand.begin() + RANK - 1, s.cand.end(), cmp);
    s.cand.resize(RANK);
    float m = INFINITY;
    for (auto & c : s.cand) m = std::min(m, std::fabs(c.first));
    s.thr = m;
}

// --dump: per layer 0..Ldump z~ [T][d], s_pa [T], h_mid [T][d], a~ [T][f], s_pf [T], mlp [T][d], raw a [T][f]; then the
// last block's output [T][d] (test_stage5.py reads it)
static void write_dump_taps(worker & w, const shared_state & G, const settings & S, int doc) {
    const int Ldump = std::max(S.max_src, 0), T = G.T, d = G.n_embd, f = G.n_ff;
    const std::string path = S.dump_dir + "/doc" + std::to_string(doc) + ".taps.f32";
    FILE * fp = fopen(path.c_str(), "wb");
    if (!fp) die("cannot write " + path);
    std::vector<float> buf;
    auto put = [&](ggml_tensor * t) {
        buf.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        fwrite(buf.data(), 4, buf.size(), fp);
    };
    for (int l = 0; l <= Ldump; ++l) {
        put(w.fwd.z[l]); put(w.fwd.spa[l]);
        fwrite(w.h_hmid + (size_t) l * T * d, 4, (size_t) T * d, fp);
        put(w.fwd.a[l]); put(w.fwd.spf[l]);
        fwrite(w.h_mlp + (size_t) l * T * d, 4, (size_t) T * d, fp);
        fwrite(w.h_a + (size_t) l * T * f, 4, (size_t) T * f, fp);
    }
    fwrite(w.h_hf, 4, (size_t) T * d, fp);
    fclose(fp);
}

static void process_doc(worker & w, shared_state & G, int doc) {
    const settings & S = *G.S;
    const plan_t & P = *G.P;
    const int T = G.T, L = G.n_layer, d = G.n_embd, f = G.n_ff, H = G.n_head, K = P.K, f2 = 2 * f;
    const firing_t * fr = G.fires.data() + G.doc_off[doc];
    const int n_fr = (int) (G.doc_off[doc + 1] - G.doc_off[doc]);
    // done.u8: 0 to do, 2 in progress (its firing sums may be partly added), 1 done. A crash (not SIGINT / SIGTERM,
    // which finish the current documents) leaves a 2, and the next run refuses to resume over it
    ((uint8_t *) G.done.p)[doc] = 2;

    // source firings of this document
    std::vector<src_firing> src;
    {
        std::vector<int> per_layer(L, 0);
        for (int i = 0; i < n_fr; ++i) {
            const firing_t & e = fr[i];
            if (!S.is_src[e.L] || e.L < 1 || e.k >= (int) P.n_ctx) continue;
            if (S.src_per_layer >= 0 && per_layer[e.L] >= S.src_per_layer) continue;
            per_layer[e.L]++;
            src_firing s;
            s.idx = i; s.M = e.L; s.row = e.row; s.k = e.k; s.pos = e.pos;
            src.push_back(std::move(s));
        }
    }
    int maxM = 0;
    for (auto & s : src) maxM = std::max(maxM, s.M);
    std::vector<int> src_of(n_fr, -1);
    for (size_t i = 0; i < src.size(); ++i) src_of[src[i].idx] = (int) i;

    // forward, group by group, each group's host taps downloaded right after it
    bool any_fire = false;
    std::vector<uint8_t> need_rec(L, 0);
    for (int i = 0; i < n_fr; ++i) {
        need_rec[fr[i].L] = 1;
        if (S.is_fire[fr[i].L]) any_fire = true;
    }
    const bool dump = !S.dump_dir.empty();
    const int Ldump = dump ? std::max(S.max_src, 0) : -1;
    ggml_backend_tensor_set(w.tokens, G.tokens.data() + (size_t) doc * T, 0, T * 4);
    for (auto & g : w.fwd.groups) {
        double t = now_s();
        if (!ggml_gallocr_alloc_graph(w.fwd.gal, g.gf)) die("forward graph allocation failed");
        if (ggml_backend_graph_compute(w.backend, g.gf) != GGML_STATUS_SUCCESS) die("forward compute failed");
        w.t_fwd += now_s() - t;
        t = now_s();
        for (int l = g.l0; l < g.l1; ++l) {
            if ((need_rec[l] && S.is_rec[l]) || l <= Ldump)
                ggml_backend_tensor_get(w.fwd.hmid[l], w.h_hmid + (size_t) l * T * d, 0, (size_t) T * d * 4);
            if ((need_rec[l] && S.is_fire[l]) || l <= Ldump)
                ggml_backend_tensor_get(w.fwd.mlp[l], w.h_mlp + (size_t) l * T * d, 0, (size_t) T * d * 4);
            if (l < maxM || l <= Ldump)
                ggml_backend_tensor_get(w.fwd.araw[l], w.h_a + (size_t) l * T * f, 0, (size_t) T * f * 4);
            ggml_backend_tensor_get(w.fwd.spf[l], w.h_spf + (size_t) l * T, 0, (size_t) T * 4);
        }
        if (g.l1 == L && (any_fire || dump)) ggml_backend_tensor_get(w.fwd.hfinal, w.h_hf, 0, (size_t) T * d * 4);
        w.t_down += now_s() - t;
    }
    if (dump) write_dump_taps(w, G, S, doc);
    double t;

    // host A: records, firing sums, covectors
    t = now_s();
    std::vector<double> ms_hf(T, 0.0);
    if (any_fire) {
        for (int p = 0; p < T; ++p) {
            double s = 0;
            const float * h = w.h_hf + (size_t) p * d;
            for (int i = 0; i < d; ++i) s += (double) h[i] * h[i];
            ms_hf[p] = s / d;
        }
    }
    if (!src.empty()) {
        for (int p = 0; p < T; ++p) G.HW->row("token_embd.weight", G.tokens[(size_t) doc * T + p], w.emb.data() + (size_t) p * d);
    }
    std::vector<float> c_all(src.size() * (size_t) d);
    w.pool->run(n_fr, [&](int64_t i) {
        const firing_t & e = fr[i];
        const int l = e.L, n = e.row % f;
        thread_local std::vector<float> rg, ru;
        rg.resize(d); ru.resize(d);
        const std::string up = blk("blk.%d.ffn_up.weight", l);
        G.HW->row(up, n, rg.data());
        G.HW->row(up, f + n, ru.data());
        const float * gam = G.g_ffn[l].data();
        const float * x = w.h_hmid + ((size_t) l * T + e.pos) * d;
        double dg = 0, du = 0, ms = 0;
        for (int j = 0; j < d; ++j) {
            rg[j] *= gam[j];
            ru[j] *= gam[j];
            dg += (double) rg[j] * x[j];
            du += (double) ru[j] * x[j];
            ms += (double) x[j] * x[j];
        }
        ms /= d;
        const float spf = w.h_spf[(size_t) l * T + e.pos];
        float * r = (float *) G.rec.p + (((size_t) l * f2 + e.row) * K + e.k) * 4;
        r[0] = (float) dg; r[1] = (float) du; r[2] = (float) ms; r[3] = spf;
        if (S.is_fire[l]) {
            const float k = 1.0f / sqrtf((float) std::max(ms, 1e-12));
            const float kp = 1.0f / sqrtf((float) std::max(ms_hf[e.pos], 1e-12));
            const float * m = w.h_mlp + ((size_t) l * T + e.pos) * d;
            const float * hf = w.h_hf + (size_t) e.pos * d;
            float * sb = (float *) G.sums[l].p + (size_t) e.row * d;
            float * sm = sb + (size_t) f2 * d;
            float * sp = sm + (size_t) f2 * d;
            std::lock_guard<std::mutex> lk(g_stripes[((size_t) l * f2 + e.row) & (N_STRIPES - 1)]);
            for (int j = 0; j < d; ++j) {
                sb[j] += x[j] * k;
                sm[j] += m[j] * k;
                sp[j] += hf[j] * kp;
            }
        }
        const int si = src_of[i];
        if (si >= 0) {
            src_firing & s = src[si];
            s.dg = dg; s.du = du;
            float * c = c_all.data() + (size_t) si * d;
            double nrm = 0, e_sh = 0;
            const float * em = w.emb.data() + (size_t) e.pos * d;
            for (int j = 0; j < d; ++j) {
                const double cj = 0.5 * ((double) rg[j] / dg + (double) ru[j] / du);
                c[j] = (float) cj;
                nrm += cj * cj;
                e_sh += cj * em[j];
            }
            s.scale = (float) sqrt(nrm);
            s.emb = e_sh;
            const float inv = s.scale > 0 ? 1.0f / s.scale : 0.0f;
            for (int j = 0; j < d; ++j) c[j] *= inv;
            s.heads.assign((size_t) (s.M + 1) * H, 0.0f);
            s.cand.reserve(2 * RANK);
        }
    });
    w.t_hostA += now_s() - t;

    if (!src.empty()) {
        // sources on the device, chunk by chunk (layer descending: firings with M > l are a prefix)
        std::vector<int> order(src.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int) i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return src[a].M > src[b].M; });
        for (size_t c0 = 0; c0 < order.size(); c0 += S.chunk) {
            const int nc = (int) std::min<size_t>(S.chunk, order.size() - c0);
            const int* ord = order.data() + c0;
            for (int j = 0; j < nc; ++j) {
                const src_firing & s = src[ord[j]];
                memcpy(w.h_C + (size_t) j * d, c_all.data() + (size_t) ord[j] * d, (size_t) d * 4);
                w.h_idx[j] = s.pos;
                w.h_scale[j] = s.scale;
            }
            ggml_backend_tensor_set(w.C, w.h_C, 0, (size_t) nc * d * 4);
            ggml_backend_tensor_set(w.idx, w.h_idx, 0, (size_t) nc * 4);
            ggml_backend_tensor_set(w.scale, w.h_scale, 0, (size_t) nc * 4);
            const int Mtop = src[ord[0]].M;
            for (int l = 0; l <= Mtop; ++l) {
                int nl = 0, nh = 0;
                while (nl < nc && src[ord[nl]].M > l) ++nl;
                nh = nl;
                while (nh < nc && src[ord[nh]].M >= l) ++nh;
                if (nh == 0) break;
                double tg = now_s();
                src_graph g;
                build_src(w, G, l, nl, nh, g);
                if (!ggml_gallocr_alloc_graph(w.sgal, g.gf)) die("source graph allocation failed");
                if (ggml_backend_graph_compute(w.backend, g.gf) != GGML_STATUS_SUCCESS) die("source compute failed");
                if (nl > 0) {
                    ggml_backend_tensor_get(g.shares, w.h_shares, 0, ggml_nbytes(g.shares));
                    ggml_backend_tensor_get(g.nsum, w.h_nsum, 0, (size_t) nl * 4);
                }
                ggml_backend_tensor_get(g.heads, w.h_heads, 0, (size_t) nh * H * 4);
                ggml_free(g.ctx);
                w.t_srcgpu += now_s() - tg;
                tg = now_s();
                const bool f16 = w.share_f16;
                const float * a_l = w.h_a + (size_t) l * T * f;
                w.pool->run(nh, [&](int64_t j) {
                    src_firing & s = src[ord[j]];
                    memcpy(s.heads.data() + (size_t) l * H, w.h_heads + (size_t) j * H, (size_t) H * 4);
                    if (j >= nl) return;
                    s.nsum += w.h_nsum[j];
                    const float * av = a_l + (size_t) s.pos * f;
                    const int32_t base = l * f2;
                    if (f16) {
                        const ggml_fp16_t * v = (const ggml_fp16_t *) w.h_shares + (size_t) j * f;
                        for (int n = 0; n < f; ++n) {
                            const float x = ggml_fp16_to_fp32(v[n]);
                            if (std::fabs(x) > s.thr || s.thr < 0) {
                                s.cand.push_back({ x, base + n + (av[n] < 0 ? f : 0) });
                                if ((int) s.cand.size() >= 2 * RANK) cand_compact(s);
                            }
                        }
                    } else {
                        const float * v = (const float *) w.h_shares + (size_t) j * f;
                        for (int n = 0; n < f; ++n) {
                            const float x = v[n];
                            if (std::fabs(x) > s.thr || s.thr < 0) {
                                s.cand.push_back({ x, base + n + (av[n] < 0 ? f : 0) });
                                if ((int) s.cand.size() >= 2 * RANK) cand_compact(s);
                            }
                        }
                    }
                });
                w.t_srchost += now_s() - tg;
            }
        }

        // fires-with: per position, the active poles of every layer below the largest M there, rarest first
        t = now_s();
        std::vector<int> pos_list, pos_slot(T, -1), pos_maxM(T, 0);
        for (auto & s : src) {
            if (pos_slot[s.pos] < 0) { pos_slot[s.pos] = (int) pos_list.size(); pos_list.push_back(s.pos); }
            pos_maxM[s.pos] = std::max(pos_maxM[s.pos], s.M);
        }
        const float floor_rate = 1.0f / (float) P.n_tokens;
        std::vector<std::vector<std::pair<float, int32_t>>> active(pos_list.size());
        w.pool->run((int64_t) pos_list.size(), [&](int64_t pi) {
            const int p = pos_list[pi];
            auto & lst = active[pi];
            lst.clear();
            for (int l = 0; l < pos_maxM[p]; ++l) {
                const float * av = w.h_a + ((size_t) l * T + p) * f;
                const float * at = P.act_top(l);
                const float * rt = P.rate(l);
                for (int n = 0; n < f; ++n) {
                    const float x = av[n];
                    const int row = n + (x < 0 ? f : 0);
                    const float top = at[row];
                    if (top > 0 && std::fabs(x) >= FIRE * top) lst.push_back({ std::max(rt[row], floor_rate), l * f2 + row });
                }
            }
            std::sort(lst.begin(), lst.end(), [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                return a.first < b.first || (a.first == b.first && a.second < b.second);
            });
        });
        w.t_with += now_s() - t;

        // finalize: per-firing slots, per-pole sums (locked)
        t = now_s();
        FILE * dfp = nullptr;
        std::mutex dmu;
        if (!S.dump_dir.empty()) {
            dfp = fopen((S.dump_dir + "/doc" + std::to_string(doc) + ".src.txt").c_str(), "w");
            if (!dfp) die("cannot write the dump");
        }
        w.pool->run((int64_t) src.size(), [&](int64_t i) {
            src_firing & s = src[i];
            const int M = s.M;
            if ((int) s.cand.size() > RANK) cand_compact(s);
            std::sort(s.cand.begin(), s.cand.end(), [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                return std::fabs(a.first) > std::fabs(b.first);
            });
            // driven slot
            int32_t * dv = (int32_t *) G.driven[M].p + (((size_t) s.row * P.n_ctx) + s.k) * RANK * 2;
            for (int r = 0; r < RANK; ++r) {
                if (r < (int) s.cand.size()) { dv[2 * r] = s.cand[r].second; memcpy(&dv[2 * r + 1], &s.cand[r].first, 4); }
                else { const float nanv = NAN; dv[2 * r] = -1; memcpy(&dv[2 * r + 1], &nanv, 4); }
            }
            // with slot
            int32_t * wv = (int32_t *) G.with_[M].p + (((size_t) s.row * P.n_ctx) + s.k) * RANK_WITH;
            int nw = 0;
            for (auto & e : active[pos_slot[s.pos]]) {
                if (nw >= RANK_WITH) break;
                if (e.second / f2 < M) wv[nw++] = e.second;
            }
            for (int r = nw; r < RANK_WITH; ++r) wv[r] = -1;
            ((uint8_t *) G.slot[M].p)[(size_t) s.row * P.n_ctx + s.k] = 1;
            // sums
            double hs = 0;
            for (float h : s.heads) hs += h;
            const double err = std::fabs(s.emb + hs + s.nsum - 1.0);
            const int width = 4 + (M + 1) * H;
            float * row = (float *) G.dense[M].p + (size_t) s.row * width;
            {
                std::lock_guard<std::mutex> lk(g_stripes[((size_t) M * f2 + s.row) & (N_STRIPES - 1)]);
                row[0] += 1.0f;
                row[1] += (float) s.emb;
                row[2] += (float) s.nsum;
                row[3] = std::max(row[3], (float) err);
                for (int h = 0; h < (M + 1) * H; ++h) row[4 + h] += s.heads[h];
            }
            {
                std::lock_guard<std::mutex> lk(G.err_mu);
                G.err_max[M] = std::max(G.err_max[M], err);
            }
            if (dfp) {
                std::string line = "firing L " + std::to_string(M) + " row " + std::to_string(s.row) + " k " + std::to_string(s.k) +
                                   " pos " + std::to_string(s.pos);
                char b[256];
                snprintf(b, sizeof(b), " dg %.9g du %.9g scale %.9g emb %.9g heads %.9g neurons %.9g err %.3g", s.dg, s.du,
                         s.scale, s.emb, hs, s.nsum, err);
                line += b;
                line += "\nheads";
                for (float h : s.heads) { snprintf(b, sizeof(b), " %.7g", h); line += b; }
                line += "\ndriven";
                for (auto & c : s.cand) { snprintf(b, sizeof(b), " %d:%.7g", c.second, c.first); line += b; }
                line += "\nwith";
                for (int r = 0; r < nw; ++r) { snprintf(b, sizeof(b), " %d", wv[r]); line += b; }
                line += "\n";
                std::lock_guard<std::mutex> lk(dmu);
                fputs(line.c_str(), dfp);
            }
        });
        if (dfp) fclose(dfp);
        w.t_fin += now_s() - t;
    }
    ((uint8_t *) G.done.p)[doc] = 1;
    G.n_done_docs++;
    G.n_done_tokens += T;
    G.n_src_done += src.size();
    G.n_fire_done += n_fr;
}

static void worker_loop(worker & w, shared_state & G) {
    for (;;) {
        if (g_stop) break;
        const size_t i = G.next.fetch_add(1);
        if (i >= G.todo.size()) break;
        process_doc(w, G, G.todo[i]);
        const uint64_t nd = G.n_done_docs.load();
        if (nd % 20 == 0 || nd == G.todo.size()) {
            std::lock_guard<std::mutex> lk(G.log_mu);
            const double el = now_s() - G.t0;
            const double rate = nd / std::max(el, 1e-9);
            fprintf(stderr, "jlens-firings: %llu/%zu documents, %.2f doc/s (%.0f tok/s), %llu firings, %llu source firings, "
                            "ETA %.1f h | [%s] fwd %.1f down %.1f hostA %.1f srcgpu %.1f srchost %.1f with %.1f fin %.1f s\n",
                    (unsigned long long) nd, G.todo.size(), rate, rate * G.T, (unsigned long long) G.n_fire_done.load(),
                    (unsigned long long) G.n_src_done.load(), (G.todo.size() - nd) / std::max(rate, 1e-9) / 3600.0,
                    w.name.c_str(), w.t_fwd, w.t_down, w.t_hostA, w.t_srcgpu, w.t_srchost, w.t_with, w.t_fin);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------

int main(int argc, char ** argv) {
    // ggml-cuda's cuBLAS handles run F32 products at TF32 unless this is 0 (read when cuBLAS initializes); the split
    // needs FP32 for its shares to sum to 1 within ~1e-6. An explicit NVIDIA_TF32_OVERRIDE=1 still wins (with a warning)
    setenv("NVIDIA_TF32_OVERRIDE", "0", 0);
    settings S;
    std::string devices = "cpu", rec_s = "all", fire_s = "all", src_s = "1-60", docs_s;
    bool fresh = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) die("missing value for " + a); return std::string(argv[++i]); };
        if (a == "-m") S.model_path = next();
        else if (a == "--plan") S.plan_path = next();
        else if (a == "--out") S.out_dir = next();
        else if (a == "--devices") devices = next();
        else if (a == "-t") S.n_threads = atoi(next().c_str());
        else if (a == "--rec-layers") rec_s = next();
        else if (a == "--firing-layers") fire_s = next();
        else if (a == "--source-layers") src_s = next();
        else if (a == "--docs") docs_s = next();
        else if (a == "--chunk") S.chunk = atoi(next().c_str());
        else if (a == "--src-per-layer") S.src_per_layer = atoi(next().c_str());
        else if (a == "--f32-writes") S.f32_writes = atoi(next().c_str());
        else if (a == "--share-f16") S.share_f16 = atoi(next().c_str());
        else if (a == "--f16-products") S.f16_products = atoi(next().c_str());
        else if (a == "--dump") S.dump_dir = next();
        else if (a == "--writes") S.writes = next();
        else if (a == "--fwd-group") S.fwd_group = std::max(1, atoi(next().c_str()));
        else if (a == "--fresh") fresh = true;
        else die("unknown argument " + a);
    }
    if (S.model_path.empty() || S.plan_path.empty() || S.out_dir.empty()) die("usage: -m model.gguf --plan plan.bin --out DIR [...]");
    if (S.chunk < 1) die("--chunk must be >= 1");
    if (S.writes != "deq" && S.writes != "q8" && S.writes != "raw") die("--writes must be deq, q8 or raw");
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    plan_t P;
    P.load(S.plan_path);
    host_weights HW;
    HW.open_file(S.model_path);
    shared_state G;
    G.S = &S; G.P = &P; G.HW = &HW;
    {
        const auto & e = HW.get("token_embd.weight");
        G.n_embd = (int) e.ne0;
        G.n_layer = (int) P.n_layer;
        G.n_ff = (int) P.n_ff;
        const int kid = gguf_find_key(HW.gguf, "glm4.attention.head_count");
        if (kid < 0) die("not a GLM-4 gguf");
        G.n_head = (int) gguf_get_val_u32(HW.gguf, kid);
        G.hd = G.n_embd / G.n_head;
        G.T = (int) P.window;
        if (HW.get("blk.0.ffn_down.weight").ne0 != G.n_ff) die("plan n_ff does not match the model");
    }
    const int L = G.n_layer, f = G.n_ff, f2 = 2 * f, d = G.n_embd, K = (int) P.K, T = G.T;
    S.rec_layers = parse_layers(rec_s, L);
    S.firing_layers = parse_layers(fire_s, L);
    S.source_layers = parse_layers(src_s, L);
    S.source_layers.erase(std::remove(S.source_layers.begin(), S.source_layers.end(), 0), S.source_layers.end());
    S.is_rec.assign(L, 0); S.is_fire.assign(L, 0); S.is_src.assign(L, 0);
    for (int l : S.firing_layers) { S.is_fire[l] = 1; S.is_rec[l] = 1; }
    for (int l : S.source_layers) { S.is_src[l] = 1; S.is_rec[l] = 1; S.max_src = std::max(S.max_src, l); }
    for (int l : S.rec_layers) S.is_rec[l] = 1;
    S.rec_layers.clear();
    for (int l = 0; l < L; ++l) if (S.is_rec[l]) S.rec_layers.push_back(l);
    for (int l = 0; l < L; ++l) {
        G.g_ffn.push_back(HW.vec(blk("blk.%d.ffn_norm.weight", l)));
    }

    // tokens
    G.tokens.resize((size_t) P.n_docs * T);
    {
        size_t at = 0;
        for (auto & fl : P.files) {
            std::string path = fl.first;
            FILE * fp = fopen(path.c_str(), "rb");
            if (!fp) die("cannot open token file " + path + " (run from ~/prog/llm-tests)");
            const size_t n = (size_t) fl.second * T;
            if (fread(G.tokens.data() + at, 4, n, fp) != n) die("short token file " + path);
            fclose(fp);
            at += n;
        }
    }

    // firing index (CSR over documents), rec layers only
    G.doc_off.assign(P.n_docs + 1, 0);
    for (int l : S.rec_layers) {
        const int32_t * td = P.top_doc(l);
        const float * tv = P.top_val(l);
        for (size_t i = 0; i < (size_t) f2 * K; ++i) if (tv[i] > 0) G.doc_off[td[i] + 1]++;
    }
    for (uint64_t i = 0; i < P.n_docs; ++i) G.doc_off[i + 1] += G.doc_off[i];
    G.fires.resize(G.doc_off[P.n_docs]);
    {
        std::vector<uint64_t> fill(G.doc_off.begin(), G.doc_off.end() - 1);
        for (int l : S.rec_layers) {
            const int32_t * td = P.top_doc(l);
            const int16_t * tp = P.top_pos(l);
            const float * tv = P.top_val(l);
            for (int r = 0; r < f2; ++r)
                for (int k = 0; k < K; ++k) {
                    const size_t i = (size_t) r * K + k;
                    if (!(tv[i] > 0)) continue;
                    if (td[i] < 0 || (uint64_t) td[i] >= P.n_docs || tp[i] < 1 || tp[i] >= T) die("bad firing in the plan");
                    G.fires[fill[td[i]]++] = { (uint16_t) r, (uint8_t) l, (uint8_t) k, tp[i], 0 };
                }
        }
    }

    // output store
    mkdir(S.out_dir.c_str(), 0755);
    if (!S.dump_dir.empty()) mkdir(S.dump_dir.c_str(), 0755);
    const std::string meta_path = S.out_dir + "/meta.txt";
    char meta[4096];
    snprintf(meta, sizeof(meta),
             "n_layer=%d\nn_ff=%d\nn_embd=%d\nn_head=%d\nK=%d\nn_ctx=%u\nrank=%d\nrank_with=%d\nn_docs=%llu\nwindow=%d\n"
             "rec_layers=%s\nfiring_layers=%s\nsource_layers=%s\nsrc_per_layer=%d\nf32_writes=%d\nwrites=%s\nplan=%s\nmodel=%s\n"
             "share_f16=%d\nf16_products=%d\n",
             L, f, d, G.n_head, K, P.n_ctx, RANK, RANK_WITH, (unsigned long long) P.n_docs, T, layers_str(S.rec_layers).c_str(),
             layers_str(S.firing_layers).c_str(), layers_str(S.source_layers).c_str(), S.src_per_layer, S.f32_writes,
             S.writes.c_str(), S.plan_path.c_str(), S.model_path.c_str(), S.share_f16, S.f16_products);
    {
        struct stat st;
        const bool exists = stat(meta_path.c_str(), &st) == 0;
        if (exists && fresh) {
            const char * names[] = { "meta.txt", "done.u8", "rec.f32" };
            for (const char * n : names) unlink((S.out_dir + "/" + n).c_str());
            for (int l = 0; l < L; ++l) {
                char b[64];
                snprintf(b, sizeof(b), "/sums.L%02d.f32", l); unlink((S.out_dir + b).c_str());
                snprintf(b, sizeof(b), "/src.L%02d.dense.f32", l); unlink((S.out_dir + b).c_str());
                snprintf(b, sizeof(b), "/src.L%02d.driven.bin", l); unlink((S.out_dir + b).c_str());
                snprintf(b, sizeof(b), "/src.L%02d.with.i32", l); unlink((S.out_dir + b).c_str());
                snprintf(b, sizeof(b), "/src.L%02d.slot.u8", l); unlink((S.out_dir + b).c_str());
            }
        } else if (exists) {
            FILE * fp = fopen(meta_path.c_str(), "r");
            std::string old(8192, '\0');
            old.resize(fread(&old[0], 1, old.size(), fp));
            fclose(fp);
            if (old != meta) die(meta_path + " was written with other settings: resume with the same ones, or --fresh");
            fprintf(stderr, "jlens-firings: resuming in %s\n", S.out_dir.c_str());
        }
        FILE * fp = fopen(meta_path.c_str(), "w");
        if (!fp) die("cannot write " + meta_path);
        fputs(meta, fp);
        fclose(fp);
    }
    G.done = map_file(S.out_dir + "/done.u8", P.n_docs);
    G.rec = map_file(S.out_dir + "/rec.f32", (size_t) L * f2 * K * 16);
    G.sums.resize(L);
    G.dense.resize(L);
    G.driven.resize(L);
    G.with_.resize(L);
    G.slot.resize(L);
    double gib = 0;
    for (int l : S.firing_layers) {
        char b[64];
        snprintf(b, sizeof(b), "/sums.L%02d.f32", l);
        G.sums[l] = map_file(S.out_dir + b, (size_t) 3 * f2 * d * 4);
        gib += G.sums[l].n;
    }
    for (int M : S.source_layers) {
        char b[64];
        snprintf(b, sizeof(b), "/src.L%02d.dense.f32", M);
        G.dense[M] = map_file(S.out_dir + b, (size_t) f2 * (4 + (M + 1) * G.n_head) * 4);
        snprintf(b, sizeof(b), "/src.L%02d.driven.bin", M);
        G.driven[M] = map_file(S.out_dir + b, (size_t) f2 * P.n_ctx * RANK * 8);
        snprintf(b, sizeof(b), "/src.L%02d.with.i32", M);
        G.with_[M] = map_file(S.out_dir + b, (size_t) f2 * P.n_ctx * RANK_WITH * 4);
        snprintf(b, sizeof(b), "/src.L%02d.slot.u8", M);
        G.slot[M] = map_file(S.out_dir + b, (size_t) f2 * P.n_ctx);
        gib += G.dense[M].n + G.driven[M].n + G.with_[M].n;
    }
    gib += G.rec.n;
    G.err_max.assign(L, 0.0);

    // documents to do
    std::vector<int> docs;
    if (!docs_s.empty()) docs = parse_layers(docs_s, (int) P.n_docs);
    else for (uint64_t i = 0; i < P.n_docs; ++i) if (G.doc_off[i + 1] > G.doc_off[i]) docs.push_back((int) i);
    size_t n_skip = 0, n_broken = 0;
    for (uint64_t i = 0; i < P.n_docs; ++i) n_broken += ((uint8_t *) G.done.p)[i] == 2;
    if (n_broken) die(std::to_string(n_broken) + " documents were interrupted by a crash mid-document (done.u8 = 2), so the firing "
                      "sums may hold part of them twice on a resume; rerun with --fresh (or redo the firing layers' sums)");
    for (int dd : docs) {
        if (((uint8_t *) G.done.p)[dd]) { ++n_skip; continue; }
        G.todo.push_back(dd);
    }
    fprintf(stderr, "jlens-firings: plan %u layers x %d poles x K=%d over %llu documents; rec layers %s, firing layers %s, "
                    "source layers %s; %zu firings indexed; %zu documents to do (%zu done before); output %.1f GiB in %s\n",
            P.n_layer, f2, K, (unsigned long long) P.n_docs, layers_str(S.rec_layers).c_str(), layers_str(S.firing_layers).c_str(),
            layers_str(S.source_layers).c_str(), G.fires.size(), G.todo.size(), n_skip, gib / 1073741824.0, S.out_dir.c_str());

    // workers
    // workers: "cpu" (repeatable, e.g. cpu,cpu to test two workers) or GPU indices among the GPU devices
    std::vector<ggml_backend_dev_t> devs;
    {
        std::vector<ggml_backend_dev_t> gpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dv = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dv) == GGML_BACKEND_DEVICE_TYPE_GPU) gpus.push_back(dv);
        }
        size_t p = 0;
        while (p < devices.size()) {
            size_t q = devices.find(',', p);
            if (q == std::string::npos) q = devices.size();
            const std::string tok = devices.substr(p, q - p);
            if (tok == "cpu") devs.push_back(nullptr);
            else {
                const int i = atoi(tok.c_str());
                if (i < 0 || i >= (int) gpus.size()) die("no GPU " + tok + " (" + std::to_string(gpus.size()) + " found)");
                devs.push_back(gpus[i]);
            }
            p = q + 1;
        }
        if (devs.empty()) die("--devices: none");
    }
    std::vector<worker> W(devs.size());
    const int host_threads = std::max(1, S.n_threads / (int) devs.size());
    for (size_t i = 0; i < devs.size(); ++i) {
        W[i].id = (int) i;
        worker_init(W[i], G, S, devs[i]);
        W[i].pool = new tpool(host_threads);
    }
    G.t0 = now_s();
    std::vector<std::thread> th;
    for (auto & w : W) th.emplace_back([&w, &G] { worker_loop(w, G); });
    for (auto & t : th) t.join();

    // flush
    auto sync = [](mfile & m) { if (m.p && m.n) msync(m.p, m.n, MS_SYNC); };
    sync(G.rec); sync(G.done);
    for (int l = 0; l < L; ++l) { sync(G.sums[l]); sync(G.dense[l]); sync(G.driven[l]); sync(G.with_[l]); sync(G.slot[l]); }
    std::string errs;
    for (int M : S.source_layers) {
        if (G.err_max[M] > 0) {
            char b[64];
            snprintf(b, sizeof(b), " L%d %.2e", M, G.err_max[M]);
            errs += b;
        }
    }
    fprintf(stderr, "jlens-firings: %llu documents in %.0f s%s; largest |emb + heads + neurons - 1| this run:%s\n",
            (unsigned long long) G.n_done_docs.load(), now_s() - G.t0, g_stop ? " (stopped: resume with the same command)" : "",
            errs.empty() ? " -" : errs.c_str());
    for (auto & w : W) {
        delete w.pool;
        if (w.hbuf) ggml_backend_buffer_free(w.hbuf);
        ggml_gallocr_free(w.fwd.gal);
        ggml_gallocr_free(w.sgal);
        for (auto & g : w.fwd.groups) ggml_free(g.ctx);
        ggml_backend_buffer_free(w.fwd.pbuf);
        ggml_free(w.fwd.pctx);
        ggml_backend_buffer_free(w.ibuf);
        ggml_free(w.ictx);
        if (w.wbuf32) ggml_backend_buffer_free(w.wbuf32);
        if (w.wctx32) ggml_free(w.wctx32);
        jlens_model_free(w.model);
        ggml_backend_free(w.backend);
    }
    return g_stop ? 2 : 0;
}
