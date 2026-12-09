// jlens-fit: fit J-lens transport matrices for a GLM-4 dense GGUF.
//
// The transport matrix for block l is the corpus-averaged Jacobian
//   J_l = E_{prompt,position} [ d h_L,t / d a_l,t ]        (h_L = final block output)
// estimated with Gaussian random probes:
//   seed the backward pass at h_L with V ~ N(0, I) ([n_embd, n_tokens]),
//   read the VJP U_l = d(V . h_L)/d(a_l) at each block output,
//   accumulate  M_l += V U_l^T  ->  E[M_l] = E[J_l].
// Cross-position Jacobian terms (t' != t) vanish in expectation because the
// probe vectors are independent across positions, so all positions of a
// prompt are probed in a single backward pass.
//
// usage:
//   jlens-fit -m model.gguf --tokens "1,2,3,..." [options]
//     --backend cuda|cpu   compute backend (default cuda)
//     --n-probes N         number of probe backward passes (default 8)
//     --seed S             RNG seed for probes (default 42)
//     --out jlens.bin      write raw accumulator sums + counts (enables fitting)
//     --in  jlens.bin      load accumulators first (continue a run)
//     --xpos               cross-position mode: same probe vector at every
//                          valid position, so E[M_l] sums the Jacobian over all
//                          (source t, target t') pairs, not just t'=t
//                          (anthropics/jacobian-lens reference estimator)
//     --skip-first N       exclude the first N positions and the last position
//                          from both the seed and the source mean (default 16,
//                          matching the reference's attention-sink handling)
//     --target-layer N     seed the VJP at block N's output instead of the
//                          final block (paper default: penultimate layer)
//     --dump-grads path    after probe 0, write all per-layer VJPs U_l and exit
//     --compare path       after probe 0, compare U_l against a --dump-grads file
//     --lrp                fit the R-lens (LRP backward rules) instead of the J-lens
//     --slens / --klens    fit the input-side lens instead (forward mode, every block in one pass):
//                            K_l = E[ sum_{s<=t} d h_l,t / d e_s ]  (e = input embeddings)
//                          seeded with Gaussian probes V at the embeddings, reading the tangent D_l at every
//                          block and accumulating M_l += D_l V^T (same layout and normalization as the J-lens:
//                          M_l[i,j] for h_l component i and embedding component j). --slens uses the R-lens
//                          rules (the exact transpose of the --lrp backward: the S-lens), --klens true
//                          derivatives (the transpose of the J-lens backward: the K-lens). A direction c at
//                          block l reads token v as c . K_l (W_E[v] - mean W_E). --xpos / --skip-first as above
//                          (sources and targets both in the valid range)
//     --dim-batch B        S/K: probe directions per pass (default 8; --n-probes per chunk must be a multiple)
//     --acc-batch K        J/R on CUDA: stage the VJPs of K probes on the GPU and fold them into the accumulators
//                          with one out_prod and one download per layer (default 4, ~190 MB of VRAM per probe slot at
//                          a 128-token window); the per-probe download otherwise costs ~2x the backward itself
//     --shard i/n          fit only the chunks c with c % n == i (one process per GPU; add the files with
//                          homeo/jlns_merge.py in base-model-welfare). Probes are seeded per chunk from (seed, c), so
//                          the shards together draw exactly the probes of one unsharded run
//     --tangent-check      S/K: instead of fitting, check u . D_l(v) = v . VJP_l(u) at l = --target-layer against
//                          the --lrp (S) or plain (K) backward graph for a few random u, v, and exit
//
//     --qk-norm-true       R-lens rules (--slens / --lrp): queries and keys read the pre-attention norm's true
//                          derivative, values keep the LN rule (neuron-lens 0e2b6c8: for attention without q/k norms, as
//                          GLM-4's, the LN rule makes the scores quadratic in the residual). Recorded in the trailer;
//                          --in must match
//
//     --mid                also fit the lens at every block's MLP input (the residual after attention): a second
//                          file, the --out path with ".mid" before ".jlns" (--in likewise). R: the VJP at the MLP
//                          inputs from the same backward; S/K: the tangent there from the same pass
//     --basis              exact probing (needs --xpos): every window sees all n_embd basis directions (S/K in passes of
//                          --dim-batch, R one backward each), so a window's summed Jacobian is exact and only the
//                          window sample is noise; --n-probes is ignored. Accumulation only needs each pass's sum over
//                          positions per block, reduced in-graph
//
// the config trailer also records the lens kind (0 J, 1 R, 2 S, 3 K), the shard (i, n) and the site (0 block outputs,
// 1 MLP inputs); files from before have none of them
//
// file format (little endian): "JLNS" u32, version u32, n_embd u32, n_layer u32,
//   n_probes u64, n_positions u64, then n_layer * n_embd * n_embd f32 in ggml
//   column-major layout (element [i,j] at offset i + j*n_embd, so y = J·h is a
//   column-wise axpy; a ggml mul_mat with the raw data gives the same result).
//   J_l = M_l / n_positions is left to the readout side (n_positions accumulates
//   the number of VALID source positions per probe, so it already spans all
//   probes and gives the reference estimator's mean over source positions).

#include "jlens.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <mutex>
#include <thread>
#include <vector>

// next_chunk value homeo/jlns_merge.py writes when the merged parts' progress does not end at one window boundary
static const uint64_t ACC_NOT_RESUMABLE = 0x7fffffff;

static void die(const char * msg) {
    fprintf(stderr, "jlens-fit: %s\n", msg);
    exit(1);
}

// ---- accumulator file ----

// estimator configuration recorded in a trailer after the matrix data (version
// 2 files), so resumed runs can't silently mix incompatible estimators. v1
// files have no trailer; readouts ignore trailing bytes.
struct acc_config {
    int32_t  skip_first   = -1; // -1: unknown (v1 file without trailer)
    int32_t  xpos         = -1;
    int32_t  target_layer = -1;
    int32_t  n_tokens     = -1;
    uint64_t next_chunk   = 0;  // first chunk index NOT yet accumulated
    int32_t  kind         = -1; // 0 J-lens, 1 R-lens, 2 S-lens, 3 K-lens (-1: not recorded)
    int32_t  shard        = 0;  // --shard i/n: this file holds only chunks c % n_shards == shard
    int32_t  n_shards     = 1;
    int32_t  site         = 0;  // 0: the block outputs, 1: the MLP inputs (residual after attention; --mid)
    int32_t  rules        = 0;  // R/S rules: 0 the LN rule at every norm (or not recorded), 1 --qk-norm-true
    bool     has_trailer  = false;
};

// writes one accumulator file to tmp; false (and no file left) if any write fails
static bool acc_write(const std::string & tmp, const std::vector<std::vector<float>> & M,
                      int64_t n_embd, uint64_t n_probes, uint64_t n_positions,
                      const acc_config & cfg) {
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const uint32_t magic = 0x4A4C4E53; // "JLNS"
    const uint32_t version = 2;
    const uint32_t ne = (uint32_t) n_embd;
    const uint32_t nl = (uint32_t) M.size();
    // every write is checked: a short file (disk full) must never be renamed over the last good checkpoint
    bool ok = true;
    auto put = [&](const void * p, size_t sz, size_t n) { ok = ok && fwrite(p, sz, n, f) == n; };
    put(&magic,   4, 1);
    put(&version, 4, 1);
    put(&ne,      4, 1);
    put(&nl,      4, 1);
    put(&n_probes,    8, 1);
    put(&n_positions, 8, 1);
    for (const auto & m : M) put(m.data(), sizeof(float), m.size());
    const uint32_t tmagic = 0x544C4E53; // "TLNS" config trailer
    put(&tmagic,           4, 1);
    put(&cfg.skip_first,   4, 1);
    put(&cfg.xpos,         4, 1);
    put(&cfg.target_layer, 4, 1);
    put(&cfg.n_tokens,     4, 1);
    put(&cfg.next_chunk,   8, 1);
    put(&cfg.kind,         4, 1); // after the v2 trailer fields: older readers stop before them
    put(&cfg.shard,        4, 1);
    put(&cfg.n_shards,     4, 1);
    put(&cfg.site,         4, 1);
    put(&cfg.rules,        4, 1);
    ok = ok && fflush(f) == 0;
    ok = (fclose(f) == 0) && ok;
    if (!ok) remove(tmp.c_str());
    return ok;
}

// the lens targets ("sites") of one fit, each with its own accumulators and file: the block outputs (site 0, at the
// --out / --in path) and, with --mid, the MLP inputs (site 1, the same path with ".mid" before ".jlns")
static std::string site_path(const std::string & path, int site) {
    if (site == 0) return path;
    const size_t n = path.size();
    if (n > 5 && path.compare(n - 5, 5, ".jlns") == 0) return path.substr(0, n - 5) + ".mid.jlns";
    return path + ".mid";
}

struct acc_sites {
    std::vector<int> sites;                         // {0}, or {0, 1} with --mid
    std::vector<std::vector<std::vector<float>>> M; // [site index][layer] n_embd^2
    uint64_t probes = 0, positions = 0;             // shared by the sites
    void init(bool mid, int64_t n_embd, int64_t n_layer) {
        sites = mid ? std::vector<int>{ 0, 1 } : std::vector<int>{ 0 };
        M.assign(sites.size(), std::vector<std::vector<float>>(n_layer, std::vector<float>((size_t) n_embd * n_embd, 0.0f)));
    }
};

// all the sites' files or none: every .tmp is written before any is renamed over its checkpoint, so the files never
// end up at different progress
static bool acc_save(const std::string & out, const acc_sites & A, int64_t n_embd, acc_config cfg) {
    std::vector<std::string> tmps;
    for (size_t k = 0; k < A.sites.size(); ++k) {
        cfg.site = A.sites[k];
        const std::string tmp = site_path(out, A.sites[k]) + ".tmp";
        if (!acc_write(tmp, A.M[k], n_embd, A.probes, A.positions, cfg)) {
            for (const auto & t : tmps) remove(t.c_str());
            return false;
        }
        tmps.push_back(tmp);
    }
    for (size_t k = 0; k < A.sites.size(); ++k)
        if (rename(tmps[k].c_str(), site_path(out, A.sites[k]).c_str()) != 0) return false;
    return true;
}

// a failed checkpoint (e.g. a transiently full disk) keeps the previous one and the run goes on; the final save
// retries for up to ~30 minutes before giving up
static void acc_checkpoint(const std::string & out, const acc_sites & A, int64_t n_embd, const acc_config & cfg,
                           int chunk, bool final) {
    const uint64_t n_probes = A.probes, n_positions = A.positions;
    for (int attempt = 0; ; ++attempt) {
        if (acc_save(out, A, n_embd, cfg)) break;
        if (!final) {
            fprintf(stderr, "jlens-fit: WARNING: checkpoint at chunk %d failed (%s); keeping the previous one\n", chunk,
                    strerror(errno));
            return;
        }
        if (attempt == 30) die("failed to save accumulators");
        fprintf(stderr, "jlens-fit: final save failed (%s); retrying in 60 s\n", strerror(errno));
        std::this_thread::sleep_for(std::chrono::seconds(60));
    }
    if (!final) fprintf(stderr, "jlens-fit: checkpoint at chunk %d (%llu probes, %llu positions)\n", chunk,
                        (unsigned long long) n_probes, (unsigned long long) n_positions);
}

static bool acc_load(const char * path, std::vector<std::vector<float>> & M,
                     int64_t n_embd, int64_t n_layer, uint64_t & n_probes, uint64_t & n_positions,
                     acc_config & cfg) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    uint32_t magic, version, ne, nl;
    if (fread(&magic, 4, 1, f) != 1 || magic != 0x4A4C4E53)      { fclose(f); return false; }
    if (fread(&version, 4, 1, f) != 1 || version < 1 || version > 2) { fclose(f); return false; }
    if (fread(&ne, 4, 1, f) != 1 || ne != (uint32_t) n_embd)     { fclose(f); return false; }
    if (fread(&nl, 4, 1, f) != 1 || nl != (uint32_t) n_layer)    { fclose(f); return false; }
    if (fread(&n_probes, 8, 1, f) != 1 || fread(&n_positions, 8, 1, f) != 1) { fclose(f); return false; }
    M.resize(nl);
    for (auto & m : M) {
        m.resize((size_t) n_embd * n_embd);
        if (fread(m.data(), sizeof(float), m.size(), f) != m.size()) { fclose(f); return false; }
    }
    // optional v2 config trailer
    uint32_t tmagic;
    if (fread(&tmagic, 4, 1, f) == 1 && tmagic == 0x544C4E53) {
        if (fread(&cfg.skip_first,   4, 1, f) != 1 ||
            fread(&cfg.xpos,         4, 1, f) != 1 ||
            fread(&cfg.target_layer, 4, 1, f) != 1 ||
            fread(&cfg.n_tokens,     4, 1, f) != 1 ||
            fread(&cfg.next_chunk,   8, 1, f) != 1) { fclose(f); return false; }
        cfg.has_trailer = true;
        int32_t kind, sh[2], site;
        if (fread(&kind, 4, 1, f) == 1) cfg.kind = kind;
        if (fread(sh, 4, 2, f) == 2) { cfg.shard = sh[0]; cfg.n_shards = sh[1]; }
        if (fread(&site, 4, 1, f) == 1) cfg.site = site;
        int32_t rules;
        if (fread(&rules, 4, 1, f) == 1) cfg.rules = rules;
    }
    fclose(f);
    return true;
}

// loads every site's accumulators from --in (site 1 from its .mid path); the files must agree on progress. Returns
// site 0's trailer for the caller's estimator checks.
static acc_config acc_load_sites(const std::string & in, acc_sites & A, int64_t n_embd, int64_t n_layer) {
    acc_config prev0;
    for (size_t k = 0; k < A.sites.size(); ++k) {
        acc_config prev;
        uint64_t pr = 0, po = 0;
        const std::string p = site_path(in, A.sites[k]);
        if (!acc_load(p.c_str(), A.M[k], n_embd, n_layer, pr, po, prev)) die(("failed to load --in accumulator " + p).c_str());
        if (prev.site != A.sites[k]) die(("--in file " + p + " holds another site (block outputs / MLP inputs)").c_str());
        if (k == 0) {
            prev0 = prev;
            A.probes = pr;
            A.positions = po;
        } else if (prev.next_chunk != prev0.next_chunk || pr != A.probes || po != A.positions) {
            die("--in: the block-output and MLP-input files are at different progress");
        }
    }
    return prev0;
}

// M[row-major d x d] += P, multithreaded over rows
static void acc_add(std::vector<float> & M, const float * P, int64_t d, int n_threads) {
    const int64_t rows_per = (d + n_threads - 1) / n_threads;
    std::vector<std::thread> ts;
    std::vector<int64_t> nonfinite(n_threads, 0);
    for (int t = 0; t < n_threads; ++t) {
        const int64_t r0 = t * rows_per;
        const int64_t r1 = std::min<int64_t>(d, r0 + rows_per);
        if (r0 >= r1) break;
        ts.emplace_back([&, r0, r1, t] {
            float * __restrict m = M.data() + r0 * d;
            const float * __restrict p = P + r0 * d;
            const int64_t n = (r1 - r0) * d;
            for (int64_t i = 0; i < n; ++i) m[i] += p[i];
            // a non-finite tangent / VJP component i fills P[i, j] for every j, i.e. one element of every contiguous
            // row of the update: checking the range's first full row catches any of them
            int64_t bad = 0;
            for (int64_t i = 0; i < std::min<int64_t>(n, d); ++i) bad += !std::isfinite(p[i]);
            nonfinite[t] = bad;
        });
    }
    for (auto & t : ts) t.join();
    for (int64_t b : nonfinite) if (b) die("non-finite values in an accumulator update (the fit would be poisoned); stopping");
}

// the tangent seed is TANGENT_SCALE x the N(0, I) probe (results scaled back exactly: the map is linear and the factor a
// power of 2). It keeps tangents near the size of the activations (unit probes are ~50x GLM's input embeddings); the
// weight matmuls on tangents (tmm in jlens-graph.cpp) scale each column themselves, so it is no longer load-bearing
static constexpr float TANGENT_SCALE = 1.0f / 64.0f;

// inputs and constants of a tangent graph in dedicated storage (outside gallocr, as for the backward graphs below),
// static inputs set; then the graph's own gallocr
struct tangent_setup {
    jlens_tangent_forward tf;
    ggml_context *  ictx   = nullptr;
    ggml_gallocr_t  galloc = nullptr;
    ggml_tensor *   one = nullptr, * eps = nullptr;
    ggml_tensor *   sel = nullptr;               // basis: [nb, n_tokens nb], 1 at direction b's valid positions
    std::vector<std::vector<ggml_tensor *>> red; // basis: [site index][layer] per-direction position sums [n_embd, nb]
};

// sites: the lens sites the caller reads (0 block outputs, 1 MLP inputs); their tangents are the graph's outputs.
// basis: instead, each site's tangent is reduced in-graph to its sum over the valid positions [skip_first,
// n_tokens - 1) per direction (out_prod with sel), and only the first and last blocks' tangents stay as outputs (for
// the fit's one-time check of the reduction); that also frees the ~3 GB the 61 kept tangents take at 16 directions
static void tangent_init(const jlens_model & model, ggml_backend_buffer_type_t buft, int n_tokens, int nb, bool lrp,
                         tangent_setup & ts, const std::vector<int> & sites = { 0 }, bool basis = false,
                         int skip_first = 0, int n_blocks = -1) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cctx = ggml_init(ip);
    ts.one = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, 1, n_tokens);
    ts.eps = ggml_new_tensor_1d(cctx, GGML_TYPE_F32, 1);
    if (basis) ts.sel = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, nb, (int64_t) n_tokens * nb);
    const bool has_mid = std::find(sites.begin(), sites.end(), 1) != sites.end();
    if (!jlens_build_forward_tangent(model, n_tokens, nb, lrp, ts.one, ts.eps, ts.tf, ts.sel, has_mid, n_blocks))
        die("tangent graph build failed");
    const int64_t n_built = (int64_t) ts.tf.dl_out.size();
    ts.red.assign(sites.size(), {});
    for (size_t k = 0; k < sites.size(); ++k) {
        const auto & dl = sites[k] ? ts.tf.dl_mid : ts.tf.dl_out;
        for (int64_t il = 0; il < n_built; ++il)
            if (!basis || il == 0 || il == n_built - 1) ggml_set_output(dl[il]);
        if (basis) ts.red[k] = sites[k] ? ts.tf.red_mid : ts.tf.red_out;
    }
    ts.ictx = cctx;
    ggml_tensor * t_tokens = ggml_dup_tensor(cctx, ts.tf.tokens);
    ggml_tensor * t_pos    = ggml_dup_tensor(cctx, ts.tf.pos);
    ggml_tensor * t_pos_b  = ggml_dup_tensor(cctx, ts.tf.pos_b);
    ggml_tensor * t_mask   = ggml_dup_tensor(cctx, ts.tf.mask);
    ggml_tensor * t_dembd  = ggml_dup_tensor(cctx, ts.tf.dembd);
    if (!ggml_backend_alloc_ctx_tensors_from_buft(cctx, buft)) die("tangent input alloc failed");
    auto wire = [](ggml_tensor * dst, const ggml_tensor * src) { dst->data = src->data; dst->buffer = src->buffer; };
    wire(ts.tf.tokens, t_tokens);
    wire(ts.tf.pos,    t_pos);
    wire(ts.tf.pos_b,  t_pos_b);
    wire(ts.tf.mask,   t_mask);
    wire(ts.tf.dembd,  t_dembd);
    ts.galloc = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(ts.galloc, ts.tf.gf)) die("tangent galloc failed");
    fprintf(stderr, "jlens-fit: tangent graph (%d directions per pass) compute buffer %.2f GiB, nodes %d\n", nb,
            ggml_gallocr_get_buffer_size(ts.galloc, 0) / (1024.0 * 1024.0 * 1024.0), ggml_graph_n_nodes(ts.tf.gf));
    std::vector<float> ones(n_tokens, 1.0f);
    const float e = model.hparams.norm_eps;
    ggml_backend_tensor_set(ts.one, ones.data(), 0, ones.size() * sizeof(float));
    ggml_backend_tensor_set(ts.eps, &e, 0, sizeof(float));
    std::vector<int32_t> posv(n_tokens), posb((size_t) n_tokens * nb);
    for (int i = 0; i < n_tokens; ++i) posv[i] = i;
    for (size_t i = 0; i < posb.size(); ++i) posb[i] = (int32_t) (i % n_tokens);
    std::vector<float> mask((size_t) n_tokens * n_tokens);
    for (int j = 0; j < n_tokens; ++j)
        for (int i = 0; i < n_tokens; ++i)
            mask[i + (size_t) j * n_tokens] = (i <= j) ? 0.0f : -FLT_MAX;
    ggml_backend_tensor_set(ts.tf.pos,   posv.data(), 0, posv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ts.tf.pos_b, posb.data(), 0, posb.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ts.tf.mask,  mask.data(), 0, mask.size() * sizeof(float));
    if (basis) {
        std::vector<float> sel((size_t) nb * n_tokens * nb, 0.0f); // element (b, c) at b + c nb
        for (int b = 0; b < nb; ++b)
            for (int t = skip_first; t < n_tokens - 1; ++t) sel[b + (size_t) (t + b * n_tokens) * nb] = 1.0f;
        ggml_backend_tensor_set(ts.sel, sel.data(), 0, sel.size() * sizeof(float));
    }
}

struct tangent_fit_params {
    std::vector<int32_t> ids;
    int  n_tokens = 0, n_chunks = 0, stride = 0, start_chunk = 0, save_every = 50;
    int  n_probes = 8, nb = 8, seed = 42, skip_first = 16, n_threads = 1, shard = 0, n_shards = 1;
    bool xpos = false, lrp = true, extend = false, from_file = false, mid = false, basis = false;
    int  max_block = -1; // --max-block: fit blocks [0, max_block] only (-1: all)
    std::string out_path, in_path;
};

// the S-lens / K-lens fit: per chunk, forward-mode passes of nb probe directions each (n_probes random ones, or with
// --basis all n_embd basis directions)
static int fit_tangent(const jlens_model & model, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                       const tangent_fit_params & p) {
    const int64_t n_embd = model.hparams.n_embd, n_layer = model.hparams.n_layer;
    const int n_tokens = p.n_tokens, nb = p.nb;
    const int64_t n_valid = n_tokens - p.skip_first - 1;
    // directions per chunk (JLENS_BASIS_DIRS caps the basis for tests; the fit is then not exact)
    const int n_dirs = p.basis ? (getenv("JLENS_BASIS_DIRS") ? atoi(getenv("JLENS_BASIS_DIRS")) : (int) n_embd) : p.n_probes;
    if (p.basis && !p.xpos) die("--basis needs --xpos");
    if (n_dirs % nb != 0) die(p.basis ? "--dim-batch must divide n_embd with --basis" : "--n-probes must be a multiple of --dim-batch");
    if (!p.xpos) fprintf(stderr, "jlens-fit: WARNING: without --xpos only same-position terms (s = t) are estimated; the "
                                 "S/K-lens sums over all sources s <= t\n");
    if (p.out_path.empty()) fprintf(stderr, "jlens-fit: WARNING: no --out, the fit is not saved\n");
    acc_sites A;
    A.init(p.mid, n_embd, n_layer);
    tangent_setup ts;
    tangent_init(model, buft, n_tokens, nb, p.lrp, ts, A.sites, p.basis, p.skip_first, p.max_block < 0 ? -1 : p.max_block + 1);
    if (!p.from_file) ggml_backend_tensor_set(ts.tf.tokens, p.ids.data(), 0, n_tokens * sizeof(int32_t));
    const int nbk = (int) ts.tf.dl_out.size(); // blocks fitted (the file keeps all n_layer, zero above)

    // random probing, the accumulator update for a whole pass: P = out_prod(D_l, V) = sum over the nb directions and
    // all positions of D_l(:,k) V(:,k)^T; V is zero outside the valid positions, which also drops invalid targets.
    // Both operands are rewired onto device memory (the tangent output and the seed), so only P crosses PCIe, once
    // per block and site per pass
    ggml_tensor * av = nullptr, * aP = nullptr;
    ggml_cgraph * agf = nullptr;
    if (!p.basis) {
        ggml_init_params ap = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * actx = ggml_init(ap);
        av = ggml_new_tensor_2d(actx, GGML_TYPE_F32, n_embd, (int64_t) n_tokens * nb);
        ggml_tensor * au = ggml_new_tensor_2d(actx, GGML_TYPE_F32, n_embd, (int64_t) n_tokens * nb);
        aP = ggml_scale(actx, ggml_out_prod(actx, av, au), 1.0f / (TANGENT_SCALE * TANGENT_SCALE)); // seed is a V
        agf = ggml_new_graph_custom(actx, 8, false);
        ggml_build_forward_expand(agf, aP);
        au->data = ts.tf.dembd->data; au->buffer = ts.tf.dembd->buffer;
        av->data = ts.tf.dl_out[0]->data; av->buffer = ts.tf.dl_out[0]->buffer;
        ggml_gallocr_t agal = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(agal, agf)) die("acc galloc failed");
    }

    acc_config cfg;
    cfg.skip_first = p.skip_first; cfg.xpos = p.xpos ? 1 : 0; cfg.n_tokens = n_tokens;
    cfg.target_layer = nbk < n_layer ? nbk - 1 : -1; // S/K: the last fitted block, -1 for all
    cfg.kind = p.lrp ? 2 : 3;
    cfg.shard = p.shard; cfg.n_shards = p.n_shards;
    cfg.rules = model.hparams.qk_norm_true ? 1 : 0;
    int start_chunk = p.start_chunk;
    if (!p.in_path.empty()) {
        const acc_config prev = acc_load_sites(p.in_path, A, n_embd, n_layer);
        if (!prev.has_trailer || prev.kind != cfg.kind) die("--in is not a fit of the same lens kind");
        if (prev.rules != cfg.rules) die("--in was fit with different rules (--qk-norm-true)");
        if (prev.skip_first != cfg.skip_first || prev.xpos != cfg.xpos || prev.n_tokens != cfg.n_tokens)
            die("--in was fit with different --skip-first / --xpos / --chunk-len");
        if (prev.target_layer != cfg.target_layer) die("--in was fit with a different --max-block");
        if (prev.shard != cfg.shard || prev.n_shards != cfg.n_shards) die("--in holds a different --shard");
        if (p.extend) {
            if (start_chunk == 0) die("--extend requires an explicit --start-chunk (region to add)");
        } else if (prev.next_chunk >= ACC_NOT_RESUMABLE) {
            die("--in merges shards at uneven progress and cannot be resumed");
        } else if (start_chunk == 0 && prev.next_chunk > 0) {
            start_chunk = (int) prev.next_chunk;
            fprintf(stderr, "jlens-fit: auto-resuming at chunk %d from checkpoint\n", start_chunk);
        } else if ((uint64_t) start_chunk != prev.next_chunk) {
            die("--start-chunk does not match checkpoint progress");
        }
        fprintf(stderr, "jlens-fit: continuing from %s (%llu probes)\n", p.in_path.c_str(), (unsigned long long) A.probes);
    }
    cfg.next_chunk = (uint64_t) start_chunk;
    fprintf(stderr, "jlens-fit: %s fit, all %lld blocks%s, %d %s probes per chunk in passes of %d, accumulators %.2f GiB\n",
            p.lrp ? "S-lens" : "K-lens", (long long) n_layer, p.mid ? " (outputs and MLP inputs)" : "", n_dirs,
            p.basis ? "basis" : "random", nb, (double) A.sites.size() * n_layer * n_embd * n_embd * 4 / (1024.0 * 1024.0 * 1024.0));

    std::vector<float> v_host((size_t) n_embd * n_tokens * nb), p_host((size_t) n_embd * n_embd);
    std::vector<float> r_host(p.basis ? (size_t) n_embd * nb : 0);
    bool basis_checked = false;
    // probes are seeded per chunk from (seed, chunk): a resumed or sharded run draws exactly the probes an
    // uninterrupted single run would (no probe sequence is reused across chunks)
    std::mt19937 rng;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    if (p.n_shards > 1) fprintf(stderr, "jlens-fit: shard %d/%d (chunks c %% %d == %d)\n", p.shard, p.n_shards, p.n_shards, p.shard);
    for (int chunk = start_chunk; chunk < p.n_chunks; ++chunk) {
        if (chunk % p.n_shards != p.shard) continue;
        std::seed_seq sq{ (uint32_t) p.seed, (uint32_t) chunk };
        rng.seed(sq);
        gauss.reset();
        if (p.from_file) ggml_backend_tensor_set(ts.tf.tokens, p.ids.data() + (size_t) chunk * p.stride, 0, n_tokens * sizeof(int32_t));
        for (int pass = 0; pass < n_dirs / nb; ++pass) {
            // seed: direction b in columns [b n_tokens, (b + 1) n_tokens), only at valid positions; --xpos: one vector
            // per direction at all of them (sums the Jacobian over source and target positions), else iid per position;
            // --basis: direction b is basis vector pass nb + b
            std::fill(v_host.begin(), v_host.end(), 0.0f);
            for (int b = 0; b < nb; ++b) {
                float * vb = v_host.data() + (size_t) b * n_tokens * n_embd;
                if (p.basis) {
                    for (int t = p.skip_first; t < n_tokens - 1; ++t) vb[(size_t) t * n_embd + pass * nb + b] = TANGENT_SCALE;
                } else if (p.xpos) {
                    std::vector<float> probe(n_embd);
                    for (auto & x : probe) x = gauss(rng);
                    for (auto & x : probe) x *= TANGENT_SCALE;
                    for (int t = p.skip_first; t < n_tokens - 1; ++t) memcpy(vb + (size_t) t * n_embd, probe.data(), n_embd * sizeof(float));
                } else {
                    for (int t = p.skip_first; t < n_tokens - 1; ++t)
                        for (int64_t d = 0; d < n_embd; ++d) vb[(size_t) t * n_embd + d] = TANGENT_SCALE * gauss(rng);
                }
            }
            ggml_backend_tensor_set(ts.tf.dembd, v_host.data(), 0, v_host.size() * sizeof(float));
            const int64_t t0 = ggml_time_us();
            if (ggml_backend_graph_compute(backend, ts.tf.gf) != GGML_STATUS_SUCCESS) die("tangent compute failed");
            const int64_t t1 = ggml_time_us();
            for (size_t k = 0; k < A.sites.size(); ++k) {
                const auto & dl = A.sites[k] ? ts.tf.dl_mid : ts.tf.dl_out;
                for (int il = 0; il < nbk; ++il) {
                    if (p.basis) {
                        // column pass nb + b of M_l is direction b's position sum (the seed's scale undone)
                        ggml_backend_tensor_get(ts.red[k][il], r_host.data(), 0, r_host.size() * sizeof(float));
                        for (float x : r_host) if (!std::isfinite(x)) die("non-finite tangent sum (overflow?)");
                        for (int b = 0; b < nb; ++b) {
                            float * col = A.M[k][il].data() + (size_t) (pass * nb + b) * n_embd;
                            const float * r = r_host.data() + (size_t) b * n_embd;
                            for (int64_t i = 0; i < n_embd; ++i) col[i] += r[i] / TANGENT_SCALE;
                        }
                        if (!basis_checked && (il == 0 || il == nbk - 1)) {
                            // one-time check of the in-graph reduction against the tangent summed on the host
                            std::vector<float> d((size_t) n_embd * n_tokens * nb);
                            ggml_backend_tensor_get(dl[il], d.data(), 0, d.size() * sizeof(float));
                            double e = 0, nrm = 0;
                            for (int b = 0; b < nb; ++b)
                                for (int64_t i = 0; i < n_embd; ++i) {
                                    double acc = 0;
                                    for (int t = p.skip_first; t < n_tokens - 1; ++t) acc += d[i + (size_t) (t + b * n_tokens) * n_embd];
                                    const double df = acc - r_host[i + (size_t) b * n_embd];
                                    e += df * df; nrm += acc * acc;
                                }
                            fprintf(stderr, "jlens-fit: basis reduction check, site %d block %d: rel err %.2e\n", A.sites[k], il,
                                    sqrt(e / nrm));
                            if (!(sqrt(e / nrm) < 1e-2)) die("in-graph position sum does not match the tangent");
                        }
                    } else {
                        av->data = dl[il]->data;
                        av->buffer = dl[il]->buffer;
                        if (ggml_backend_graph_compute(backend, agf) != GGML_STATUS_SUCCESS) die("acc compute failed");
                        ggml_backend_tensor_get(aP, p_host.data(), 0, p_host.size() * sizeof(float));
                        acc_add(A.M[k][il], p_host.data(), n_embd, p.n_threads);
                    }
                }
            }
            basis_checked = true;
            A.probes += nb;
            if (!p.basis) A.positions += (uint64_t) n_valid * nb;
            const int64_t t2 = ggml_time_us();
            fprintf(stderr, "chunk %d/%d pass %d/%d (%d probes): compute %.1f ms, accumulate %.1f ms\n", chunk + 1, p.n_chunks,
                    pass + 1, n_dirs / nb, nb, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
        }
        // basis: the chunk's n_embd directions together give its summed Jacobian once, so it counts its valid positions once
        if (p.basis) A.positions += (uint64_t) n_valid;
        cfg.next_chunk = (uint64_t) (chunk + 1);
        if (!p.out_path.empty() && p.save_every > 0 && (chunk / p.n_shards + 1) % p.save_every == 0) {
            acc_checkpoint(p.out_path, A, n_embd, cfg, chunk + 1, false);
        }
    }
    if (!p.out_path.empty()) {
        acc_checkpoint(p.out_path, A, n_embd, cfg, p.n_chunks, true);
        printf("saved accumulators (%llu probes, %llu positions) to %s%s\n", (unsigned long long) A.probes,
               (unsigned long long) A.positions, p.out_path.c_str(), p.mid ? " (+ .mid)" : "");
    }
    return 0;
}

// --window-norms (S/K): per window, one pass of nb random --xpos probes; for every block, the probes' mean
// ||sum over valid t of D_l(t)||^2 is an unbiased estimate of ||K_w||_F^2, K_w the window's position-summed Jacobian.
// Writes "chunk  |K_w|/n_valid for block 0 .. n-1" per line: the per-window spread and its outliers
static int window_norms_tangent(const jlens_model & model, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                                const tangent_fit_params & p, const std::string & path) {
    const int64_t n_embd = model.hparams.n_embd;
    const int n_tokens = p.n_tokens, nb = p.nb;
    const int64_t n_valid = n_tokens - p.skip_first - 1;
    if (!p.xpos) die("--window-norms needs --xpos");
    tangent_setup ts;
    tangent_init(model, buft, n_tokens, nb, p.lrp, ts, { 0 }, /*basis=*/true, p.skip_first,
                 p.max_block < 0 ? -1 : p.max_block + 1); // the in-graph position sums, with random seeds
    const int nbk = (int) ts.tf.dl_out.size();
    FILE * f = fopen(path.c_str(), "a");
    if (!f) die("cannot open --window-norms file");
    std::vector<float> v_host((size_t) n_embd * n_tokens * nb), r_host((size_t) n_embd * nb), probe(n_embd);
    std::mt19937 rng;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (int chunk = p.start_chunk; chunk < p.n_chunks; ++chunk) {
        if (chunk % p.n_shards != p.shard) continue;
        std::seed_seq sq{ (uint32_t) p.seed, (uint32_t) chunk };
        rng.seed(sq);
        gauss.reset();
        ggml_backend_tensor_set(ts.tf.tokens, p.ids.data() + (size_t) chunk * p.stride, 0, n_tokens * sizeof(int32_t));
        std::fill(v_host.begin(), v_host.end(), 0.0f);
        for (int b = 0; b < nb; ++b) {
            for (auto & x : probe) x = TANGENT_SCALE * gauss(rng);
            for (int t = p.skip_first; t < n_tokens - 1; ++t)
                memcpy(v_host.data() + ((size_t) b * n_tokens + t) * n_embd, probe.data(), n_embd * sizeof(float));
        }
        ggml_backend_tensor_set(ts.tf.dembd, v_host.data(), 0, v_host.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, ts.tf.gf) != GGML_STATUS_SUCCESS) die("tangent compute failed");
        fprintf(f, "%d", chunk);
        for (int il = 0; il < nbk; ++il) {
            ggml_backend_tensor_get(ts.red[0][il], r_host.data(), 0, r_host.size() * sizeof(float));
            double ss = 0;
            for (float x : r_host) ss += (double) x * x;
            fprintf(f, "\t%.5g", sqrt(ss / nb) / TANGENT_SCALE / n_valid);
        }
        fprintf(f, "\n");
        fflush(f);
        if (chunk % 100 < p.n_shards) fprintf(stderr, "window-norms: chunk %d/%d\n", chunk + 1, p.n_chunks);
    }
    fclose(f);
    return 0;
}

// gb's nodes after the forward's: the backward alone (all an LRP fit computes per probe, see bwd_only in main)
static ggml_cgraph * backward_only(ggml_cgraph * gb, ggml_cgraph * gf) {
    const int n = ggml_graph_n_nodes(gb) - ggml_graph_n_nodes(gf);
    ggml_init_params ip = { ggml_graph_overhead_custom(n, false), nullptr, true };
    ggml_cgraph * g = ggml_new_graph_custom(ggml_init(ip), n, false);
    for (int i = ggml_graph_n_nodes(gf); i < ggml_graph_n_nodes(gb); ++i) ggml_graph_add_node(g, ggml_graph_node(gb, i));
    return g;
}

// the R-lens dt graph (the true forward, emitting every leaf the LRP backward reads) on its own inputs, and the wiring of
// a set of LRP leaf tensors onto its outputs (the leaves then alias the dt outputs; a dt compute refreshes them)
struct dt_setup {
    jlens_forward  dt;
    ggml_tensor *  one = nullptr, * eps = nullptr;
    ggml_gallocr_t galloc = nullptr;
};

static void dt_init(const jlens_model & model, ggml_backend_buffer_type_t buft, int n_tokens, dt_setup & s) {
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cctx = ggml_init(ip);
    s.one = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, 1, n_tokens); // [1, n]: ggml_div keeps the numerator's shape
    s.eps = ggml_new_tensor_1d(cctx, GGML_TYPE_F32, 1);
    if (!jlens_build_forward_dt(model, n_tokens, s.dt, s.one, s.eps)) die("dt graph build failed");
    ggml_tensor * t_tokens = ggml_dup_tensor(cctx, s.dt.tokens);
    ggml_tensor * t_pos    = ggml_dup_tensor(cctx, s.dt.pos);
    ggml_tensor * t_mask   = ggml_dup_tensor(cctx, s.dt.mask);
    if (!ggml_backend_alloc_ctx_tensors_from_buft(cctx, buft)) die("dt input alloc failed");
    auto wire = [](ggml_tensor * dst, const ggml_tensor * src) { dst->data = src->data; dst->buffer = src->buffer; };
    wire(s.dt.tokens, t_tokens);
    wire(s.dt.pos,    t_pos);
    wire(s.dt.mask,   t_mask);
    s.galloc = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(s.galloc, s.dt.gf)) die("dt galloc failed");
    fprintf(stderr, "jlens-fit: dt compute buffer %.2f GiB\n", ggml_gallocr_get_buffer_size(s.galloc, 0) / (1024.0 * 1024.0 * 1024.0));
    std::vector<float> ones(n_tokens, 1.0f);
    const float e = model.hparams.norm_eps;
    ggml_backend_tensor_set(s.one, ones.data(), 0, ones.size() * sizeof(float));
    ggml_backend_tensor_set(s.eps, &e, 0, sizeof(float));
    std::vector<int32_t> posv(n_tokens);
    for (int i = 0; i < n_tokens; ++i) posv[i] = i;
    std::vector<float> mask((size_t) n_tokens * n_tokens);
    for (int j = 0; j < n_tokens; ++j)
        for (int i = 0; i < n_tokens; ++i) mask[i + (size_t) j * n_tokens] = (i <= j) ? 0.0f : -FLT_MAX;
    ggml_backend_tensor_set(s.dt.pos,  posv.data(), 0, posv.size() * sizeof(int32_t));
    ggml_backend_tensor_set(s.dt.mask, mask.data(), 0, mask.size() * sizeof(float));
}

static void dt_wire(const dt_setup & s, std::vector<jlens_lrp_leaves> & leaves) {
    auto get = [&](const char * name, const ggml_tensor * like) {
        ggml_tensor * t = ggml_graph_get_tensor(s.dt.gf, name);
        if (!t || !ggml_are_same_shape(t, like)) die("dt leaf output missing or misshapen");
        return t;
    };
    for (size_t il = 0; il < leaves.size(); ++il) {
        jlens_lrp_leaves & lv = leaves[il];
        char name[64];
        ggml_tensor * dst[10] = { lv.rms_inv[0], lv.rms_inv[1], lv.rms_inv[2], lv.rms_inv[3], lv.sig_up, lv.silu_gate,
                                  lv.qp, lv.kp, lv.vt, lv.P };
        const char * suf[10] = { "rmsinv_0", "rmsinv_1", "rmsinv_2", "rmsinv_3", "sigup", "silu", "qp", "kp", "vt", "P" };
        for (int k = 0; k < 10; ++k) {
            snprintf(name, sizeof(name), "jlens_dt_%d_%s", (int) il, suf[k]);
            const ggml_tensor * src = get(name, dst[k]);
            dst[k]->data = src->data;
            dst[k]->buffer = src->buffer;
        }
        if (lv.xhat) {
            snprintf(name, sizeof(name), "jlens_dt_%d_xhat", (int) il);
            const ggml_tensor * src = get(name, lv.xhat);
            lv.xhat->data = src->data;
            lv.xhat->buffer = src->buffer;
        }
    }
}

// run f(0 .. n-1) on up to n_threads threads
template <typename F> static void par_for(int n, int n_threads, F f) {
    const int nt = std::max(1, std::min(n_threads, n));
    std::vector<std::thread> pool;
    for (int t = 0; t < nt; ++t)
        pool.emplace_back([&, t]() { for (int i = t; i < n; i += nt) f(i); });
    for (auto & th : pool) th.join();
}

// transpose every accumulator matrix in place (blocked swaps)
static void transpose_all(acc_sites & A, int64_t n, int n_threads) {
    std::vector<float *> mats;
    for (auto & site : A.M)
        for (auto & m : site) if (!m.empty()) mats.push_back(m.data());
    const int64_t T = 64;
    par_for((int) mats.size(), n_threads, [&](int k) {
        float * a = mats[k];
        for (int64_t i0 = 0; i0 < n; i0 += T)
            for (int64_t j0 = i0; j0 < n; j0 += T)
                for (int64_t i = i0; i < std::min(i0 + T, n); ++i)
                    for (int64_t j = (j0 == i0 ? i + 1 : j0); j < std::min(j0 + T, n); ++j)
                        std::swap(a[i + j * n], a[j + i * n]);
    });
}

// --r-int8: transposed Q8_0 copies of blocks [b0, b1]'s weights ([out, in] in ggml order), so the adjoint's weight
// products are plain mul_mats on ggml-cuda's int8 MMQ kernels. Each weight is dequantized on the host, transposed and
// requantized (Q8_0 along the contraction dimension: ~0.2% weight error on top of the model's own quantization)
static std::vector<jlens_wT> make_wT(const jlens_model & model, ggml_backend_buffer_type_t buft, int b0, int b1,
                                     int n_threads) {
    const int64_t n_ff = model.hparams.n_ff;
    std::vector<jlens_wT> wT(model.hparams.n_layer);
    ggml_init_params ip = { (size_t) (7 * (b1 - b0 + 1) + 1) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    struct job { ggml_tensor * src; int64_t row0, rows; ggml_tensor * dst; };
    std::vector<job> jobs;
    for (int il = b0; il <= b1; ++il) {
        auto add = [&](const char * name, int64_t row0, int64_t rows, ggml_tensor ** dst) {
            ggml_tensor * w = model.blk(name, il);
            if (rows < 0) rows = w->ne[1];
            *dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, rows, w->ne[0]);
            jobs.push_back({ w, row0, rows, *dst });
        };
        add("blk.%d.attn_q.weight",      0,    -1,   &wT[il].q);
        add("blk.%d.attn_k.weight",      0,    -1,   &wT[il].k);
        add("blk.%d.attn_v.weight",      0,    -1,   &wT[il].v);
        add("blk.%d.attn_output.weight", 0,    -1,   &wT[il].o);
        add("blk.%d.ffn_up.weight",      0,    n_ff, &wT[il].gate);
        add("blk.%d.ffn_up.weight",      n_ff, n_ff, &wT[il].up);
        add("blk.%d.ffn_down.weight",    0,    -1,   &wT[il].down);
    }
    if (!ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)) die("transposed weight alloc failed (--r-int8 needs VRAM for them)");
    std::mutex io;
    const int64_t t0 = ggml_time_us();
    par_for((int) jobs.size(), std::min(n_threads, 8), [&](int j) {
        const job & J = jobs[j];
        const int64_t in = J.src->ne[0], rows = J.rows;
        const size_t rs = ggml_row_size(J.src->type, in);
        std::vector<uint8_t> raw(rows * rs);
        { std::lock_guard<std::mutex> lk(io); ggml_backend_tensor_get(J.src, raw.data(), J.row0 * rs, raw.size()); }
        std::vector<float> w((size_t) rows * in), t((size_t) rows * in);
        const auto * tt = ggml_get_type_traits(J.src->type);
        for (int64_t r = 0; r < rows; ++r) {
            if (J.src->type == GGML_TYPE_F32) memcpy(w.data() + r * in, raw.data() + r * rs, in * sizeof(float));
            else tt->to_float(raw.data() + r * rs, w.data() + r * in, in);
        }
        const int64_t T = 64; // transpose: t[o + i rows] = w[i + o in]
        for (int64_t o0 = 0; o0 < rows; o0 += T)
            for (int64_t i0 = 0; i0 < in; i0 += T)
                for (int64_t o = o0; o < std::min(o0 + T, rows); ++o)
                    for (int64_t i = i0; i < std::min(i0 + T, in); ++i) t[o + i * rows] = w[i + o * in];
        std::vector<uint8_t> q(ggml_nbytes(J.dst));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, t.data(), q.data(), 0, in, rows, nullptr);
        std::lock_guard<std::mutex> lk(io);
        ggml_backend_tensor_set(J.dst, q.data(), 0, q.size());
    });
    double bytes = 0;
    for (const auto & J : jobs) bytes += (double) ggml_nbytes(J.dst);
    fprintf(stderr, "jlens-fit: transposed Q8_0 weights for blocks %d-%d (%.2f GiB) in %.1f s\n", b0, b1,
            bytes / (1024.0 * 1024.0 * 1024.0), (ggml_time_us() - t0) / 1e6);
    return wT;
}

// --r-batch: the R-lens by the batched adjoint (jlens_build_adjoint). Per chunk one dt forward, then passes of nb
// cotangent directions, each block's VJP reduced in-graph to its sum over the valid source positions. --basis: all
// n_embd basis directions (row pass nb + b of M_l is direction b's sum, as the autodiff basis path writes it); with
// wn_path instead: per-window norms of nb random --xpos probes (one pass per window), no fit
static int fit_adjoint(const jlens_model & model, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                       const tangent_fit_params & p, int target, const std::string & wn_path, bool int8) {
    const int64_t n_embd = model.hparams.n_embd, n_layer = model.hparams.n_layer;
    const int n_tokens = p.n_tokens, nb = p.nb;
    const int64_t n_valid = n_tokens - p.skip_first - 1;
    const bool wn = !wn_path.empty();
    const int n_dirs = wn ? nb : (getenv("JLENS_BASIS_DIRS") ? atoi(getenv("JLENS_BASIS_DIRS")) : (int) n_embd);
    if (!p.xpos) die("--r-batch needs --xpos");
    if (!p.basis && !wn) die("--r-batch fits exact (--basis) lenses; random R fits use the autodiff path (drop --r-batch)");
    if (n_dirs % nb != 0) die("--r-batch must divide the directions per window (n_embd with --basis)");
    if (p.out_path.empty() && !wn) fprintf(stderr, "jlens-fit: WARNING: no --out, the fit is not saved\n");

    dt_setup ds;
    dt_init(model, buft, n_tokens, ds);
    acc_sites A;
    A.init(p.mid && !wn, n_embd, n_layer);
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cctx = ggml_init(ip);
    const int nl = n_tokens - 1 - p.skip_first; // the live (seeded) positions, the only ones the adjoint carries
    ggml_tensor * sel = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, nb, (int64_t) nl * nb);
    jlens_adjoint adj;
    const bool f16 = !getenv("JLENS_ADJ_F32"); // JLENS_ADJ_F32=1: F32 (TF32) weight products, as the autodiff backward
    std::vector<jlens_wT> wT;
    if (int8) wT = make_wT(model, buft, A.sites.size() > 1 ? 0 : 1, target, p.n_threads);
    if (!jlens_build_adjoint(model, n_tokens, nb, target, adj, sel, A.sites.size() > 1, f16, p.skip_first, int8 ? &wT : nullptr))
        die("adjoint graph build failed");
    ggml_tensor * t_pos_b = ggml_dup_tensor(cctx, adj.pos_b);
    ggml_tensor * t_seed  = ggml_dup_tensor(cctx, adj.seed);
    if (!ggml_backend_alloc_ctx_tensors_from_buft(cctx, buft)) die("adjoint input alloc failed");
    adj.pos_b->data = t_pos_b->data; adj.pos_b->buffer = t_pos_b->buffer;
    adj.seed->data  = t_seed->data;  adj.seed->buffer  = t_seed->buffer;
    dt_wire(ds, adj.leaves);
    ggml_gallocr_t gal = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(gal, adj.gf)) die("adjoint galloc failed (lower --r-batch)");
    fprintf(stderr, "jlens-fit: adjoint graph (%d directions per pass) compute buffer %.2f GiB, nodes %d\n", nb,
            ggml_gallocr_get_buffer_size(gal, 0) / (1024.0 * 1024.0 * 1024.0), ggml_graph_n_nodes(adj.gf));
    {
        std::vector<int32_t> posb((size_t) nl * nb);
        for (size_t i = 0; i < posb.size(); ++i) posb[i] = (int32_t) (p.skip_first + i % nl);
        ggml_backend_tensor_set(adj.pos_b, posb.data(), 0, posb.size() * sizeof(int32_t));
        std::vector<float> s((size_t) nb * nl * nb, 0.0f); // element (b, c) at b + c nb: direction b's columns
        for (int b = 0; b < nb; ++b)
            for (int t = 0; t < nl; ++t) s[b + (size_t) (t + b * nl) * nb] = 1.0f;
        ggml_backend_tensor_set(sel, s.data(), 0, s.size() * sizeof(float));
    }
    if (!p.from_file) ggml_backend_tensor_set(ds.dt.tokens, p.ids.data(), 0, n_tokens * sizeof(int32_t));

    acc_config cfg;
    cfg.skip_first = p.skip_first; cfg.xpos = 1; cfg.n_tokens = n_tokens; cfg.target_layer = target;
    cfg.kind = 1; cfg.shard = p.shard; cfg.n_shards = p.n_shards;
    cfg.rules = model.hparams.qk_norm_true ? 1 : 0;
    int start_chunk = p.start_chunk;
    if (!p.in_path.empty() && !wn) {
        const acc_config prev = acc_load_sites(p.in_path, A, n_embd, n_layer);
        if (!prev.has_trailer || prev.kind != cfg.kind) die("--in is not an R-lens fit with a lens kind");
        if (prev.rules != cfg.rules) die("--in was fit with different rules (--qk-norm-true)");
        if (prev.skip_first != cfg.skip_first || prev.xpos != cfg.xpos || prev.n_tokens != cfg.n_tokens)
            die("--in was fit with different --skip-first / --xpos / --chunk-len");
        if (prev.target_layer != cfg.target_layer) die("--in was fit with a different --target-layer");
        if (prev.shard != cfg.shard || prev.n_shards != cfg.n_shards) die("--in holds a different --shard");
        if (p.extend) {
            if (start_chunk == 0) die("--extend requires an explicit --start-chunk (region to add)");
        } else if (prev.next_chunk >= ACC_NOT_RESUMABLE) {
            die("--in merges shards at uneven progress and cannot be resumed");
        } else if (start_chunk == 0 && prev.next_chunk > 0) {
            start_chunk = (int) prev.next_chunk;
            fprintf(stderr, "jlens-fit: auto-resuming at chunk %d from checkpoint\n", start_chunk);
        } else if ((uint64_t) start_chunk != prev.next_chunk) {
            die("--start-chunk does not match checkpoint progress");
        }
        fprintf(stderr, "jlens-fit: continuing from %s (%llu probes)\n", p.in_path.c_str(), (unsigned long long) A.probes);
    }
    if (!wn) transpose_all(A, n_embd, p.n_threads); // the loop accumulates M^T (see the scatter)
    cfg.next_chunk = (uint64_t) start_chunk;
    if (!wn)
        fprintf(stderr, "jlens-fit: R-lens fit by the batched adjoint, target block %d%s, %d basis directions per chunk in "
                "passes of %d\n", target, A.sites.size() > 1 ? " (outputs and MLP inputs)" : "", n_dirs, nb);

    std::vector<float> v_host((size_t) n_embd * nl * nb), r_host((size_t) n_embd * nb);
    std::vector<float> rr_host(A.sites.size() * (target + 1) * (size_t) n_embd * nb);
    bool red_checked = false;
    std::mt19937 rng;
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    if (p.n_shards > 1) fprintf(stderr, "jlens-fit: shard %d/%d (chunks c %% %d == %d)\n", p.shard, p.n_shards, p.n_shards, p.shard);
    for (int chunk = start_chunk; chunk < p.n_chunks; ++chunk) {
        if (chunk % p.n_shards != p.shard) continue;
        std::seed_seq sq{ (uint32_t) p.seed, (uint32_t) chunk };
        rng.seed(sq);
        gauss.reset();
        if (p.from_file) ggml_backend_tensor_set(ds.dt.tokens, p.ids.data() + (size_t) chunk * p.stride, 0, n_tokens * sizeof(int32_t));
        const int64_t th0 = ggml_time_us();
        if (ggml_backend_graph_compute(backend, ds.dt.gf) != GGML_STATUS_SUCCESS) die("dt compute failed");
        const int64_t th1 = ggml_time_us();
        std::vector<double> wn_ss(target + 1, 0.0);
        int64_t t_comp = 0, t_acc = 0;
        for (int pass = 0; pass < n_dirs / nb; ++pass) {
            std::fill(v_host.begin(), v_host.end(), 0.0f);
            for (int b = 0; b < nb; ++b) {
                float * vb = v_host.data() + (size_t) b * nl * n_embd; // direction b, every live position
                if (wn) {
                    std::vector<float> probe(n_embd);
                    for (auto & x : probe) x = gauss(rng);
                    for (int t = 0; t < nl; ++t) memcpy(vb + (size_t) t * n_embd, probe.data(), n_embd * sizeof(float));
                } else {
                    for (int t = 0; t < nl; ++t) vb[(size_t) t * n_embd + pass * nb + b] = 1.0f;
                }
            }
            ggml_backend_tensor_set(adj.seed, v_host.data(), 0, v_host.size() * sizeof(float));
            const int64_t t0 = ggml_time_us();
            if (ggml_backend_graph_compute(backend, adj.gf) != GGML_STATUS_SUCCESS) die("adjoint compute failed");
            const int64_t t1 = ggml_time_us();
            // download every block's sums, then scatter them into the rows of M in parallel over blocks (a row is
            // strided in M's column-major layout: one cache line per element)
            const size_t per = (size_t) n_embd * nb;
            for (size_t k = 0; k < A.sites.size(); ++k) {
                const auto & red = A.sites[k] ? adj.red_mid : adj.red_out;
                for (int il = 0; il <= target; ++il)
                    ggml_backend_tensor_get(red[il], rr_host.data() + (k * (target + 1) + il) * per, 0, per * sizeof(float));
            }
            for (float x : rr_host) if (!std::isfinite(x)) die("non-finite VJP sum (overflow?)");
            if (wn) {
                for (int il = 0; il <= target; ++il)
                    for (size_t i = 0; i < per; ++i) wn_ss[il] += (double) rr_host[il * per + i] * rr_host[il * per + i];
            } else {
                // A.M holds M^T while the fit runs (row `pass nb + b` of M is a contiguous column of M^T)
                const int n_jobs = (int) A.sites.size() * (target + 1);
                par_for(n_jobs, p.n_threads, [&](int job) {
                    float * MT = A.M[job / (target + 1)][job % (target + 1)].data();
                    for (int b = 0; b < nb; ++b) {
                        const float * r = rr_host.data() + job * per + (size_t) b * n_embd;
                        float * dst = MT + ((size_t) pass * nb + b) * n_embd;
                        for (int64_t j = 0; j < n_embd; ++j) dst[j] += r[j];
                    }
                });
            }
            if (!red_checked) {
                // one-time check of the in-graph position sums against block 0's cotangent summed on the host
                std::vector<float> u((size_t) n_embd * nl * nb);
                ggml_backend_tensor_get(adj.u_out[0], u.data(), 0, u.size() * sizeof(float));
                ggml_backend_tensor_get(adj.red_out[0], r_host.data(), 0, r_host.size() * sizeof(float));
                double e = 0, nrm = 0;
                for (int b = 0; b < nb; ++b)
                    for (int64_t j = 0; j < n_embd; ++j) {
                        double acc = 0;
                        for (int t = 0; t < nl; ++t) acc += u[j + (size_t) (t + b * nl) * n_embd];
                        const double df = acc - r_host[j + (size_t) b * n_embd];
                        e += df * df; nrm += acc * acc;
                    }
                fprintf(stderr, "jlens-fit: adjoint reduction check, block 0: rel err %.2e\n", sqrt(e / nrm));
                if (!(sqrt(e / nrm) < 1e-2)) die("in-graph position sum does not match the cotangent");
                red_checked = true;
            }
            if (!wn) A.probes += nb;
            const int64_t t2 = ggml_time_us();
            t_comp += t1 - t0; t_acc += t2 - t1;
        }
        if (wn) {
            FILE * f = fopen(wn_path.c_str(), "a");
            if (!f) die("cannot open --window-norms file");
            fprintf(f, "%d", chunk);
            for (int il = 0; il <= target; ++il) fprintf(f, "\t%.5g", sqrt(wn_ss[il] / nb) / n_valid);
            fprintf(f, "\n");
            fclose(f);
        } else {
            A.positions += (uint64_t) n_valid; // the chunk's n_embd directions give its summed Jacobian once
        }
        fprintf(stderr, "chunk %d/%d: dt %.1f ms, %d passes of %d: compute %.1f ms (%.1f ms per direction), accumulate %.1f ms\n",
                chunk + 1, p.n_chunks, (th1 - th0) / 1000.0, n_dirs / nb, nb, t_comp / 1000.0, t_comp / 1000.0 / n_dirs,
                t_acc / 1000.0);
        cfg.next_chunk = (uint64_t) (chunk + 1);
        if (!wn && !p.out_path.empty() && p.save_every > 0 && (chunk / p.n_shards + 1) % p.save_every == 0) {
            transpose_all(A, n_embd, p.n_threads);
            acc_checkpoint(p.out_path, A, n_embd, cfg, chunk + 1, false);
            transpose_all(A, n_embd, p.n_threads);
        }
    }
    if (!wn && !p.out_path.empty()) {
        transpose_all(A, n_embd, p.n_threads);
        acc_checkpoint(p.out_path, A, n_embd, cfg, p.n_chunks, true);
        printf("saved accumulators (%llu probes, %llu positions) to %s%s\n", (unsigned long long) A.probes,
               (unsigned long long) A.positions, p.out_path.c_str(), A.sites.size() > 1 ? " (+ .mid)" : "");
    }
    return 0;
}

int main(int argc, char ** argv) {
    std::string model_path, tokens_str, out_path, in_path, dump_path, compare_path, tokens_file;
    std::string backend_name = "cuda";
    int n_probes = 8;
    int seed     = 42;
    int n_threads = std::max(1u, std::thread::hardware_concurrency());
    int fd_layer = -1, fd_block = -1, fd_k = 6;
    float fd_eps = 0.5f;
    int chunk_len = 128, n_chunks = 0, stride = 0; // stride 0 -> chunk_len (non-overlapping)
    int start_chunk = 0; // --start-chunk: resume a chunked run after a crash (with --in)
    int save_every = 50; // checkpoint accumulators every N chunks (0 = only at end)
    bool lrp = false; // --lrp: fit the R-lens (LRP backward rules) instead of the J-lens
    bool extend = false; // --extend: add a different chunk region to a loaded accumulator
    bool xpos = false; // --xpos: same probe at every valid position (cross-position Jacobian terms)
    int skip_first = 16; // --skip-first: positions excluded from seed + source mean (last position always excluded)
    int target_layer = -1; // --target-layer: VJP seed location (default: final block output)
    bool slens = false, klens = false; // --slens / --klens: input-side lens by forward mode
    bool mid = false, basis = false;   // --mid: also the MLP-input site; --basis: exact probing
    std::string window_norms;          // --window-norms: per-window Jacobian norm estimates (diagnostic), no fit
    int max_block = -1;                // --max-block (S/K): fit blocks [0, N] only
    int dim_batch = 8;                 // --dim-batch: probe directions per forward-mode pass
    int acc_batch = 4;                 // --acc-batch: J/R probes staged on the GPU per accumulator update
    bool tangent_check = false;        // --tangent-check: transpose check against the backward graph
    int shard = 0, n_shards = 1;       // --shard i/n
    int r_batch = 0;                   // --r-batch: R-lens directions per pass of the batched adjoint (0: autodiff path)
    bool adjoint_check = false;        // --adjoint-check: batched adjoint vs the autodiff backward, then exit
    bool r_int8 = false;               // --r-int8: adjoint weight products on transposed Q8_0 copies (int8 MMQ)
    bool qk_norm_true = false;         // --qk-norm-true: q/k read the pre-attention norm's true derivative (R/S rules)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-m")         model_path   = argv[++i];
        else if (a == "--tokens")   tokens_str   = argv[++i];
        else if (a == "--tokens-file") tokens_file = argv[++i];
        else if (a == "--chunk-len")   chunk_len = atoi(argv[++i]);
        else if (a == "--n-chunks")    n_chunks  = atoi(argv[++i]);
        else if (a == "--start-chunk") start_chunk = atoi(argv[++i]);
        else if (a == "--extend")      extend = true;
        else if (a == "--stride")      stride    = atoi(argv[++i]);
        else if (a == "--save-every")  save_every = atoi(argv[++i]);
        else if (a == "--backend")  backend_name = argv[++i];
        else if (a == "--n-probes") n_probes     = atoi(argv[++i]);
        else if (a == "--seed")     seed         = atoi(argv[++i]);
        else if (a == "--threads")  n_threads    = atoi(argv[++i]);
        else if (a == "--out")      out_path     = argv[++i];
        else if (a == "--in")       in_path      = argv[++i];
        else if (a == "--dump-grads") dump_path   = argv[++i];
        else if (a == "--compare")    compare_path = argv[++i];
        else if (a == "--fd-check")   fd_layer = atoi(argv[++i]);
        else if (a == "--fd-block")   fd_block = atoi(argv[++i]);
        else if (a == "--fd-k")       fd_k     = atoi(argv[++i]);
        else if (a == "--fd-eps")     fd_eps   = (float) atof(argv[++i]);
        else if (a == "--lrp")        lrp        = true;
        else if (a == "--xpos")       xpos       = true;
        else if (a == "--skip-first")   skip_first   = atoi(argv[++i]);
        else if (a == "--target-layer") target_layer = atoi(argv[++i]);
        else if (a == "--slens")         slens = true;
        else if (a == "--klens")         klens = true;
        else if (a == "--mid")           mid = true;
        else if (a == "--basis")         basis = true;
        else if (a == "--window-norms")  window_norms = argv[++i];
        else if (a == "--max-block")     max_block = atoi(argv[++i]);
        else if (a == "--dim-batch")     dim_batch = atoi(argv[++i]);
        else if (a == "--acc-batch")     acc_batch = atoi(argv[++i]);
        else if (a == "--tangent-check") tangent_check = true;
        else if (a == "--r-batch")       r_batch = atoi(argv[++i]);
        else if (a == "--adjoint-check") adjoint_check = true;
        else if (a == "--r-int8")        r_int8 = true;
        else if (a == "--qk-norm-true")  qk_norm_true = true;
        else if (a == "--shard") { if (sscanf(argv[++i], "%d/%d", &shard, &n_shards) != 2 || n_shards < 1 || shard < 0 || shard >= n_shards) die("--shard wants i/n with 0 <= i < n"); }
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || (tokens_str.empty() && tokens_file.empty())) {
        fprintf(stderr, "usage: jlens-fit -m model.gguf (--tokens \"1,2,3\" | --tokens-file ids.bin "
                        "[--chunk-len N] [--n-chunks N] [--stride N]) [--backend cuda|cpu] "
                        "[--n-probes N] [--out jlens.bin] [--dump-grads f | --compare f]\n"
                        "       --in acc.jlns resumes (auto-continues from the checkpointed chunk);\n"
                        "       --in acc.jlns --extend --start-chunk C --n-chunks D adds a different\n"
                        "       chunk region [C, D) of the stream to the loaded accumulators\n");
        return 1;
    }

    std::vector<int32_t> ids;
    int n_tokens = 0;
    if (!tokens_file.empty()) {
        // raw little-endian i32 token id stream (see jlens-prep)
        FILE * f = fopen(tokens_file.c_str(), "rb");
        if (!f) die("cannot open tokens file");
        fseek(f, 0, SEEK_END);
        const long nbytes = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (nbytes <= 0 || nbytes % 4 != 0) { fclose(f); die("tokens file size not a multiple of 4"); }
        ids.resize(nbytes / 4);
        if (fread(ids.data(), 4, ids.size(), f) != ids.size()) { fclose(f); die("short tokens file"); }
        fclose(f);
        n_tokens = chunk_len;
        if (stride == 0) stride = chunk_len;
        if ((int) ids.size() < n_tokens) die("tokens file shorter than one chunk");
        const int avail = (int) ((ids.size() - n_tokens) / stride) + 1;
        if (n_chunks == 0 || n_chunks > avail) n_chunks = avail;
        fprintf(stderr, "jlens-fit: %zu tokens from %s, chunk_len=%d stride=%d -> %d chunks\n",
                ids.size(), tokens_file.c_str(), n_tokens, stride, n_chunks);
    } else {
        char * s = strdup(tokens_str.c_str());
        for (char * t = strtok(s, ","); t; t = strtok(nullptr, ",")) ids.push_back(atoi(t));
        free(s);
        n_tokens = (int) ids.size();
        n_chunks = 1;
        stride   = 0;
    }
    if (n_tokens < 2) die("need at least 2 tokens");
    if (stride < 0) die("--stride must be >= 0");
    if (start_chunk < 0) die("--start-chunk must be >= 0");
    if (start_chunk > 0 && in_path.empty() && window_norms.empty())
        die("--start-chunk without --in would discard the earlier chunks' contributions; refusing");
    if (start_chunk >= n_chunks)
        die("--start-chunk >= --n-chunks: nothing to do");
    if (lrp && fd_layer >= 0) die("--lrp has no perturb input; use --fd-block or drop --fd-check");

    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    if (backend_name == "cuda") {
        backend = ggml_backend_cuda_init(0);
        buft = ggml_backend_cuda_buffer_type(0);
    } else if (backend_name == "cpu") {
        backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, n_threads);
        buft = ggml_backend_cpu_buffer_type();
    } else {
        die("--backend must be cuda or cpu");
    }
    if (!backend) die("backend init failed");

    if (qk_norm_true && !(slens || lrp))
        die("--qk-norm-true changes the R-lens rules: for --slens / --lrp (the K- and J-lenses take true derivatives already)");
    jlens_model model;
    if (!jlens_model_load(model_path.c_str(), buft, model, /*with_head=*/false)) die("model load failed");
    const int64_t n_embd  = model.hparams.n_embd;
    const int64_t n_layer = model.hparams.n_layer;
    model.hparams.qk_norm_true = qk_norm_true;
    if (qk_norm_true) fprintf(stderr, "jlens-fit: --qk-norm-true: queries and keys take the pre-attention norm's true derivative\n");
    if (fd_layer >= n_layer) die("--fd-check layer out of range");
    if (fd_block >  n_layer) die("--fd-block out of range");

    // valid position range for the estimator: [skip_first, n_tokens-1)
    // (reference: first positions are attention sinks, last has no target).
    // Clamp for short smoke-test inputs rather than failing outright.
    if (skip_first < 0) die("--skip-first must be >= 0");
    if (skip_first > n_tokens - 2) {
        fprintf(stderr, "jlens-fit: clamping --skip-first %d -> %d for n_tokens=%d\n",
                skip_first, n_tokens - 2, n_tokens);
        skip_first = n_tokens - 2;
    }
    const int64_t n_valid = n_tokens - skip_first - 1;

    if (slens && klens) die("--slens and --klens are exclusive");
    if (n_shards > 1 && extend) die("--shard and --extend do not mix");
    if (tangent_check && !(slens || klens)) die("--tangent-check needs --slens or --klens");
    if ((slens || klens) && lrp) die("--lrp is implied by --slens (and excluded by --klens); drop it");
    if ((slens || klens) && dim_batch < 1) die("--dim-batch must be >= 1");
    if (basis && !xpos) die("--basis needs --xpos (the same basis vector at every valid position)");
    if (basis && tangent_check) die("--basis is a fitting mode; drop it for --tangent-check");
    if (!window_norms.empty() && (basis || tangent_check || !out_path.empty() || tokens_file.empty()))
        die("--window-norms is its own mode: random --xpos probes over a --tokens-file, no --basis / --out / --tangent-check");
    if (max_block >= 0 && !(slens || klens)) die("--max-block is for --slens / --klens");
    if ((slens || klens) && !tangent_check) {
        tangent_fit_params tp;
        tp.ids = ids; tp.n_tokens = n_tokens; tp.n_chunks = n_chunks; tp.stride = stride; tp.start_chunk = start_chunk;
        tp.save_every = save_every; tp.n_probes = n_probes; tp.nb = dim_batch; tp.seed = seed; tp.skip_first = skip_first;
        tp.n_threads = n_threads; tp.xpos = xpos; tp.lrp = slens; tp.extend = extend; tp.from_file = !tokens_file.empty();
        tp.out_path = out_path; tp.in_path = in_path; tp.shard = shard; tp.n_shards = n_shards;
        tp.mid = mid; tp.basis = basis; tp.max_block = max_block;
        if (!window_norms.empty()) return window_norms_tangent(model, backend, buft, tp, window_norms);
        return fit_tangent(model, backend, buft, tp);
    }
    if (tangent_check) lrp = slens; // the S-lens is the transpose of the R-lens backward, the K-lens of the J-lens one
    if ((r_batch > 0 || adjoint_check) && !lrp) die("--r-batch / --adjoint-check are for the R-lens (--lrp)");
    if (r_batch > 0 && !adjoint_check) {
        if (target_layer < 0) target_layer = (int) n_layer - 1;
        if (target_layer >= n_layer) die("--target-layer out of range");
        tangent_fit_params tp;
        tp.ids = ids; tp.n_tokens = n_tokens; tp.n_chunks = n_chunks; tp.stride = stride; tp.start_chunk = start_chunk;
        tp.save_every = save_every; tp.n_probes = n_probes; tp.nb = r_batch; tp.seed = seed; tp.skip_first = skip_first;
        tp.n_threads = n_threads; tp.xpos = xpos; tp.lrp = true; tp.extend = extend; tp.from_file = !tokens_file.empty();
        tp.out_path = out_path; tp.in_path = in_path; tp.shard = shard; tp.n_shards = n_shards;
        tp.mid = mid; tp.basis = basis;
        return fit_adjoint(model, backend, buft, tp, target_layer, window_norms, r_int8);
    }

    // VJP seed location: final block output by default, or --target-layer
    // (the paper's default is the penultimate block).
    if (target_layer < 0) target_layer = (int) n_layer - 1;
    if (target_layer >= n_layer) die("--target-layer out of range");
    if (target_layer < n_layer - 1)
        fprintf(stderr, "jlens-fit: VJP target = block %d output (layers > %d receive no gradient)\n",
                target_layer, target_layer);
    // the fd validation paths compare against the final block output
    if (fd_layer >= 0 && target_layer != n_layer - 1) die("--fd-check requires the default (final) target layer");
    if (fd_block >= 1 && target_layer != n_layer - 1) die("--fd-block requires the default (final) target layer");

    jlens_forward fwd_plain;
    jlens_lrp_forward fwd_lrp;
    jlens_forward & fwd = lrp ? static_cast<jlens_forward &>(fwd_lrp) : fwd_plain;
    if (lrp) {
        if (!jlens_build_forward_lrp(model, n_tokens, fwd_lrp)) die("lrp graph build failed");
    } else {
        if (!jlens_build_forward(model, n_tokens, /*with_grad_flags=*/true, fwd_plain, fd_layer,
                                 /*use_flash_attn=*/false, /*with_head=*/false)) die("graph build failed");
    }
    if (!fwd.zero_pad) die("graph missing zero_pad param leaf");
    if (fd_layer >= 0 && !fwd.perturb) die("graph missing perturb input");

    // the VJP seed tensor: caller-provided grad accumulator for the loss node
    // (final block output), filled with a fresh Gaussian probe per pass
    ggml_init_params sparams = { 4 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
    ggml_context * sctx = ggml_init(sparams);
    ggml_tensor * vjp_seed = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_name(vjp_seed, "jlens_vjp_seed");
    if (!ggml_backend_alloc_ctx_tensors_from_buft(sctx, buft)) die("seed buffer alloc failed");

    // locate the loss node (VJP seed location) in the forward graph: the target block's output, or for the transpose
    // check of the MLP-input site (--tangent-check --mid) the target block's MLP input
    ggml_tensor * loss_node = (tangent_check && mid) ? fwd.l_mid[target_layer] : fwd.l_out[target_layer];
    std::vector<ggml_tensor *> grad_accs(ggml_graph_n_nodes(fwd.gf), nullptr);
    bool found_loss = false;
    for (int i = 0; i < ggml_graph_n_nodes(fwd.gf); ++i) {
        if (ggml_graph_node(fwd.gf, i) == loss_node) {
            grad_accs[i] = vjp_seed;
            found_loss = true;
            break;
        }
    }
    if (!found_loss) die("loss node not found in forward graph");

    // the builders always mark the final block output as the loss node; move the
    // flag when seeding upstream of it
    if (loss_node != fwd.l_out.back()) {
        fwd.l_out.back()->flags &= ~GGML_TENSOR_FLAG_LOSS;
        loss_node->flags |= GGML_TENSOR_FLAG_LOSS;
    }

    ggml_cgraph * gb = ggml_graph_dup(fwd.gctx, fwd.gf, /*force_grads=*/true);
    ggml_build_backward_expand(fwd.gctx, gb, grad_accs.data());
    if (getenv("JLENS_DOT")) ggml_graph_dump_dot(gb, nullptr, getenv("JLENS_DOT"));
    fprintf(stderr, "jlens-fit: graph nodes fwd=%d fwd+bwd=%d\n", ggml_graph_n_nodes(fwd.gf), ggml_graph_n_nodes(gb));

    // per-layer VJP result tensors (transient grads, recomputed every pass);
    // layers downstream of the target receive no gradient and are skipped
    // (--mid: also at every block's MLP input, u_m)
    std::vector<ggml_tensor *> u_t(n_layer, nullptr), u_m(n_layer, nullptr);
    for (int il = 0; il <= target_layer && !tangent_check; ++il) {
        u_t[il] = ggml_graph_get_grad(gb, fwd.l_out[il]);
        if (!u_t[il]) die("no grad tensor for a block output");
        // critical: nothing in the graph consumes these grads, so ggml_gallocr would
        // consider their lifetimes over and alias them all into one buffer slot
        ggml_set_output(u_t[il]);
        if (mid) {
            u_m[il] = ggml_graph_get_grad(gb, fwd.l_mid[il]);
            if (!u_m[il]) die("no grad tensor for an MLP input");
            ggml_set_output(u_m[il]);
        }
    }
    if (fd_layer >= 0) ggml_set_output(fwd.l_out.back()); // fetched in fd mode
    if (tangent_check) {
        ggml_tensor * ge = ggml_graph_get_grad(gb, fwd.inp_embd);
        if (!ge) die("no grad at the input embeddings");
        ggml_set_output(ge);
    }
    if (fd_block >= 1) ggml_set_output(fwd.l_out[fd_block - 1]); // reference fetch in fd-block mode

    // Give ALL graph inputs dedicated storage outside ggml_gallocr. We observed
    // gallocr placing a transient tensor exactly on the gallocr-allocated tokens
    // leaf (offset 0), corrupting token ids mid-compute — params not being
    // registered as leafs (ggml.c:7281) was one instance; rather than chase every
    // lifetime-analysis edge case in this ggml version, bypass it for inputs.
    ggml_init_params inparams = { (8 + 2) * ggml_tensor_overhead(), nullptr, true };
    ggml_context * inctx = ggml_init(inparams);
    ggml_tensor * t_tokens  = ggml_dup_tensor(inctx, fwd.tokens);
    ggml_tensor * t_pos     = ggml_dup_tensor(inctx, fwd.pos);
    ggml_tensor * t_mask    = ggml_dup_tensor(inctx, fwd.mask);
    ggml_tensor * t_zero    = ggml_dup_tensor(inctx, fwd.zero_pad);
    ggml_tensor * t_perturb = fwd.perturb ? ggml_dup_tensor(inctx, fwd.perturb) : nullptr;
    // lrp: constant leaves for the dt graph's in-graph transforms; the LRP
    // leaf inputs themselves alias the dt graph's pinned outputs (wired below
    // after dt galloc) instead of holding their own device copies.
    // dt_one must be [1, n_tokens]: ggml_div keeps the numerator's shape
    ggml_tensor * t_dt_one = lrp ? ggml_new_tensor_2d(inctx, GGML_TYPE_F32, 1, n_tokens) : nullptr;
    ggml_tensor * t_dt_eps = lrp ? ggml_new_tensor_1d(inctx, GGML_TYPE_F32, 1) : nullptr;
    if (!ggml_backend_alloc_ctx_tensors_from_buft(inctx, buft)) die("input buffer alloc failed");
    auto wire = [](ggml_tensor * dst, const ggml_tensor * src) {
        dst->data   = src->data;
        dst->buffer = src->buffer;
    };
    wire(fwd.tokens, t_tokens);
    wire(fwd.pos, t_pos);
    wire(fwd.mask, t_mask);
    wire(fwd.zero_pad, t_zero);
    if (fwd.perturb) wire(fwd.perturb, t_perturb);

    // dt graph (lrp): build + alloc BEFORE the main galloc so the leaf wiring
    // below lands before gallocr decides what it owns
    jlens_forward dt;
    ggml_gallocr_t dt_galloc = nullptr;
    std::vector<ggml_tensor *> dt_rmsinv; // [n_layer * 4]
    if (lrp) {
        if (!jlens_build_forward_dt(model, n_tokens, dt, t_dt_one, t_dt_eps)) die("dt graph build failed");
        if (fd_block >= 1) ggml_set_output(dt.l_out[fd_block - 1]); // the fd-block reference input
        // shares token/pos/mask storage with the main graph
        wire(dt.tokens, t_tokens);
        wire(dt.pos,    t_pos);
        wire(dt.mask,   t_mask);
        dt_galloc = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(dt_galloc, dt.gf)) die("dt galloc failed");
        fprintf(stderr, "jlens-fit: dt compute buffer %.2f GiB\n",
                ggml_gallocr_get_buffer_size(dt_galloc, 0) / (1024.0 * 1024.0 * 1024.0));
        for (int il = 0; il < n_layer; ++il) {
            jlens_lrp_leaves & lv = fwd_lrp.leaves[il];
            char name[64];
            for (int k = 0; k < 4; ++k) {
                snprintf(name, sizeof(name), "jlens_dt_%d_rmsinv_%d", il, k);
                ggml_tensor * t = ggml_graph_get_tensor(dt.gf, name);
                if (!t) die("dt rmsinv output missing");
                dt_rmsinv.push_back(t);
                wire(lv.rms_inv[k], t); // leaf aliases the dt output storage
            }
            snprintf(name, sizeof(name), "jlens_dt_%d_sigup", il);
            ggml_tensor * su = ggml_graph_get_tensor(dt.gf, name);
            snprintf(name, sizeof(name), "jlens_dt_%d_silu", il);
            ggml_tensor * sl = ggml_graph_get_tensor(dt.gf, name);
            if (!su || !sl) die("dt sigup/silu output missing");
            wire(lv.sig_up,    su);
            wire(lv.silu_gate, sl);
            ggml_tensor * lat[4] = { lv.qp, lv.kp, lv.vt, lv.P };
            const char *  suf[4] = { "qp", "kp", "vt", "P" };
            for (int k = 0; k < 4; ++k) {
                snprintf(name, sizeof(name), "jlens_dt_%d_%s", il, suf[k]);
                ggml_tensor * t = ggml_graph_get_tensor(dt.gf, name);
                if (!t || !ggml_are_same_shape(t, lat[k])) die("dt attention output missing or misshapen");
                wire(lat[k], t);
            }
            if (lv.xhat) {
                snprintf(name, sizeof(name), "jlens_dt_%d_xhat", il);
                ggml_tensor * t = ggml_graph_get_tensor(dt.gf, name);
                if (!t || !ggml_are_same_shape(t, lv.xhat)) die("dt xhat output missing or misshapen");
                wire(lv.xhat, t);
            }
        }
        // constants
        std::vector<float> ones(n_tokens, 1.0f);
        const float eps = model.hparams.norm_eps;
        ggml_backend_tensor_set(t_dt_one, ones.data(), 0, n_tokens * sizeof(float));
        ggml_backend_tensor_set(t_dt_eps, &eps, 0, sizeof(float));
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(galloc, gb)) die("galloc failed");
    fprintf(stderr, "jlens-fit: compute buffer %.2f GiB\n",
            ggml_gallocr_get_buffer_size(galloc, 0) / (1024.0 * 1024.0 * 1024.0));

    // static inputs
    {
        std::vector<int32_t> posv(n_tokens);
        for (int i = 0; i < n_tokens; ++i) posv[i] = i;
        std::vector<float> mask((size_t) n_tokens * n_tokens);
        for (int j = 0; j < n_tokens; ++j)
            for (int i = 0; i < n_tokens; ++i)
                mask[i + (size_t) j * n_tokens] = (i <= j) ? 0.0f : -FLT_MAX;
        ggml_backend_tensor_set(fwd.tokens, ids.data(),  0, n_tokens * sizeof(int32_t));
        ggml_backend_tensor_set(fwd.pos,    posv.data(), 0, posv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(fwd.mask,   mask.data(), 0, mask.size() * sizeof(float));
        const float zero = 0.0f;
        ggml_backend_tensor_set(fwd.zero_pad, &zero, 0, sizeof(float));
    }

    // ---- R-lens phase 1: detach-value harvest (per chunk, amortized over probes) ----
    // the dt graph (built above, before the main galloc) computes the final
    // detached leaf values in-graph; the LRP leaves alias its pinned outputs,
    // so harvesting is just a forward compute of dt.gf
    auto harvest = [&]() {
        if (ggml_backend_graph_compute(backend, dt.gf) != GGML_STATUS_SUCCESS) die("dt compute failed");
    };

    // --adjoint-check: the batched adjoint (jlens_build_adjoint, what --r-batch fits with) against this autodiff
    // backward, on the same leaves, for 2 random cotangents (iid per valid position) in one batch; then exit
    if (adjoint_check) {
        const int nbc = 2;
        ggml_init_params cip = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * cctx = ggml_init(cip);
        jlens_adjoint adj;
        const bool f16 = !getenv("JLENS_ADJ_F32");
        std::vector<jlens_wT> wT;
        if (r_int8) wT = make_wT(model, buft, mid ? 0 : 1, target_layer, n_threads);
        if (!jlens_build_adjoint(model, n_tokens, nbc, target_layer, adj, nullptr, mid, f16, skip_first, r_int8 ? &wT : nullptr))
            die("adjoint graph build failed");
        const int nl = adj.n_live;
        printf("adjoint weight products: %s\n", r_int8 ? "transposed Q8_0 (int8 MMQ)" : f16 ? "F16 inputs, F32 accumulation" : "F32 (TF32)");
        ggml_tensor * t_pos_b = ggml_dup_tensor(cctx, adj.pos_b);
        ggml_tensor * t_seed  = ggml_dup_tensor(cctx, adj.seed);
        if (!ggml_backend_alloc_ctx_tensors_from_buft(cctx, buft)) die("adjoint input alloc failed");
        wire(adj.pos_b, t_pos_b);
        wire(adj.seed,  t_seed);
        for (int il = 0; il <= target_layer; ++il) { // the dt outputs the LRP graph's leaves alias
            const jlens_lrp_leaves & src = fwd_lrp.leaves[il];
            jlens_lrp_leaves & dst = adj.leaves[il];
            for (int k = 0; k < 4; ++k) wire(dst.rms_inv[k], src.rms_inv[k]);
            wire(dst.sig_up, src.sig_up); wire(dst.silu_gate, src.silu_gate);
            wire(dst.qp, src.qp); wire(dst.kp, src.kp); wire(dst.vt, src.vt); wire(dst.P, src.P);
            if (dst.xhat) wire(dst.xhat, src.xhat);
        }
        ggml_gallocr_t cgal = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(cgal, adj.gf)) die("adjoint galloc failed");
        std::vector<int32_t> posb((size_t) nl * nbc);
        for (size_t i = 0; i < posb.size(); ++i) posb[i] = (int32_t) (skip_first + i % nl);
        ggml_backend_tensor_set(adj.pos_b, posb.data(), 0, posb.size() * sizeof(int32_t));
        harvest();
        std::mt19937 crng(seed);
        std::normal_distribution<float> cg(0.0f, 1.0f);
        const size_t col = (size_t) n_embd * n_tokens;
        std::vector<float> seeds(col * nbc, 0.0f);
        for (int b = 0; b < nbc; ++b)
            for (int t = skip_first; t < n_tokens - 1; ++t)
                for (int64_t d = 0; d < n_embd; ++d) seeds[b * col + (size_t) t * n_embd + d] = cg(crng);
        std::vector<int> blocks = { 0, 1, target_layer / 2, target_layer - 1, target_layer };
        std::vector<std::vector<float>> ref; // [b][block (+ mid)]
        for (int b = 0; b < nbc; ++b) {
            ggml_backend_tensor_set(vjp_seed, seeds.data() + b * col, 0, col * sizeof(float));
            if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
            for (int il : blocks) {
                ref.emplace_back(col);
                ggml_backend_tensor_get(u_t[il], ref.back().data(), 0, col * sizeof(float));
                if (mid) { ref.emplace_back(col); ggml_backend_tensor_get(u_m[il], ref.back().data(), 0, col * sizeof(float)); }
            }
        }
        // the adjoint's seed: the live positions of each direction (the autodiff seed is zero elsewhere)
        const size_t lcol = (size_t) n_embd * nl;
        std::vector<float> lseeds(lcol * nbc);
        for (int b = 0; b < nbc; ++b)
            memcpy(lseeds.data() + b * lcol, seeds.data() + b * col + (size_t) skip_first * n_embd, lcol * sizeof(float));
        ggml_backend_tensor_set(adj.seed, lseeds.data(), 0, lseeds.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, adj.gf) != GGML_STATUS_SUCCESS) die("adjoint compute failed");
        double worst = 0;
        size_t r = 0;
        std::vector<float> got(lcol * nbc);
        for (int b = 0; b < nbc; ++b)
            for (int il : blocks)
                for (int k = 0; k < (mid ? 2 : 1); ++k, ++r) {
                    ggml_backend_tensor_get(k ? adj.u_mid[il] : adj.u_out[il], got.data(), 0, got.size() * sizeof(float));
                    double e = 0, nrm = 0; // at the live positions (the lens's sources)
                    for (size_t i = 0; i < lcol; ++i) {
                        const double ref_i = ref[r][(size_t) skip_first * n_embd + i];
                        const double d = (double) got[b * lcol + i] - ref_i;
                        e += d * d; nrm += ref_i * ref_i;
                    }
                    const double rel = sqrt(e / nrm);
                    worst = std::max(worst, rel);
                    printf("direction %d, block %2d %s: |adjoint - autodiff| / |autodiff| = %.2e\n", b, il, k ? "MLP input" : "output   ", rel);
                }
        // timing: the adjoint pass vs the autodiff backward (forward nodes skipped), per direction
        const int reps = 3;
        int64_t ta = ggml_time_us();
        for (int i = 0; i < reps; ++i) ggml_backend_graph_compute(backend, adj.gf);
        ta = ggml_time_us() - ta;
        ggml_cgraph * gbo = backward_only(gb, fwd.gf);
        int64_t tb = ggml_time_us();
        for (int i = 0; i < reps; ++i) ggml_backend_graph_compute(backend, gbo);
        tb = ggml_time_us() - tb;
        printf("worst relative difference %.2e %s; per direction: adjoint %.1f ms, autodiff backward %.1f ms\n", worst,
               worst < (f16 ? 3e-3 : 1e-3) ? "(OK)" : "(TOO LARGE - investigate)", ta / 1000.0 / reps / nbc, tb / 1000.0 / reps);
        return 0;
    }

    // outer-product graph for the rank-n_tokens accumulator updates:
    //   P = out_prod(V, U)  [n_embd, n_embd],  P[i,j] = sum_k V[i,k]*U[j,k] = (V U^T)[i,j]
    // (ggml_out_prod contracts over ne[1] of both operands)
    //
    // On CUDA the operands are wired in place: av reads the seed buffer directly and
    // au is rewired per layer onto the grad tensor's memory inside the main compute
    // buffer, so the GPU does the 4.8-GFLOP product and only its 151-MB result
    // crosses PCIe once per layer. On CPU we memcpy V/U into av/au as before.
    const bool acc_on_gpu = (backend_name == "cuda");
    ggml_backend_t acc_backend = acc_on_gpu ? backend : ggml_backend_cpu_init();
    if (!acc_on_gpu) ggml_backend_cpu_set_n_threads(acc_backend, n_threads);
    // GPU: kb probes per update, staged in av (their seeds) and ustage[site][il] (their VJPs at block il), kb column
    // blocks of n_tokens each; au is rewired onto ustage[site][il] per layer (--basis needs none of this)
    const int n_sites = mid ? 2 : 1;
    const int kb = (acc_on_gpu && !basis) ? std::max(1, std::min(acc_batch, n_probes)) : 1;
    ggml_init_params aparams = { (size_t) (8 + 2 * n_sites * (target_layer + 1) * (kb + 1)) * ggml_tensor_overhead() +
                                 ggml_graph_overhead(), nullptr, true };
    ggml_context * actx = ggml_init(aparams);
    ggml_tensor * av = ggml_new_tensor_2d(actx, GGML_TYPE_F32, n_embd, (int64_t) n_tokens * kb);
    ggml_tensor * au = ggml_new_tensor_2d(actx, GGML_TYPE_F32, n_embd, (int64_t) n_tokens * kb);
    // source-position mask [1, n_tokens]: 1 at valid positions, 0 at the first
    // skip_first positions and the last position (reference-estimator behavior:
    // early positions are attention sinks, the last has no next-token target).
    // Applied to U before the outer product so invalid source positions do not
    // contribute to the mean.
    ggml_tensor * amask = ggml_new_tensor_2d(actx, GGML_TYPE_F32, 1, (int64_t) n_tokens * kb);
    ggml_set_name(amask, "jlens_pos_mask");
    std::vector<std::vector<ggml_tensor *>> ustage(n_sites); // [site][il]
    const bool staged = acc_on_gpu && !out_path.empty() && !basis;
    for (int k = 0; k < n_sites && staged; ++k)
        for (int il = 0; il <= target_layer; ++il)
            ustage[k].push_back(ggml_new_tensor_2d(actx, GGML_TYPE_F32, n_embd, (int64_t) n_tokens * kb));
    if (!ggml_backend_alloc_ctx_tensors_from_buft(actx, acc_on_gpu ? buft : ggml_backend_cpu_buffer_type())) {
        die("accumulator staging alloc failed (lower --acc-batch)");
    }
    if (staged)
        fprintf(stderr, "jlens-fit: staging %d probes per accumulator update (%.2f GiB)\n", kb,
                (double) (n_sites * (target_layer + 1) + 1) * n_embd * n_tokens * kb * 4 / (1024.0 * 1024.0 * 1024.0));
    // one n_tokens-column slot of a staging tensor, for the per-probe device copies
    auto slot_view = [&](ggml_tensor * t, int slot) {
        ggml_tensor * v = ggml_view_2d(actx, t, n_embd, n_tokens, t->nb[1], (size_t) slot * n_tokens * t->nb[1]);
        if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) die("staging view init failed");
        return v;
    };
    std::vector<std::vector<std::vector<ggml_tensor *>>> uslot(n_sites); // [site][il][slot]
    for (int k = 0; k < n_sites; ++k) {
        uslot[k].resize(ustage[k].size());
        for (size_t il = 0; il < ustage[k].size(); ++il)
            for (int j = 0; j < kb; ++j) uslot[k][il].push_back(slot_view(ustage[k][il], j));
    }
    {
        std::vector<float> mask_host((size_t) n_tokens * kb, 0.0f);
        for (int k = 0; k < kb; ++k)
            for (int t = skip_first; t < n_tokens - 1; ++t) mask_host[(size_t) k * n_tokens + t] = 1.0f;
        ggml_backend_tensor_set(amask, mask_host.data(), 0, mask_host.size() * sizeof(float));
    }
    ggml_tensor * aP = nullptr;
    ggml_cgraph * acc_gf = nullptr;
    if (!basis) {
        aP = ggml_out_prod(actx, av, ggml_mul(actx, au, amask));
        acc_gf = ggml_new_graph_custom(actx, 8, false);
        ggml_build_forward_expand(acc_gf, aP);
        ggml_gallocr_t acc_galloc = ggml_gallocr_new(acc_on_gpu ? buft : ggml_backend_cpu_buffer_type());
        if (!ggml_gallocr_alloc_graph(acc_galloc, acc_gf)) die("acc galloc failed");
    }

    // --basis: a backward pass seeded with basis vector e_i at every valid target position gives row i of the chunk's
    // summed Jacobian at each block as the VJP's sum over the valid source positions: out_prod with the [1, n_tokens]
    // position mask, in-graph on the VJP tensors themselves, then one 24-KB download per block and site
    std::vector<std::vector<ggml_tensor *>> bred(n_sites); // [site][il] [n_embd, 1]
    ggml_cgraph * bgf = nullptr;
    const bool wn = !window_norms.empty(); // R --window-norms: the same position sums, of random-probe VJPs
    if ((basis && !out_path.empty()) || wn) {
        if (!acc_on_gpu) die("--basis / --window-norms are implemented for --backend cuda only");
        ggml_init_params mp = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * mctx = ggml_init(mp);
        ggml_tensor * bmask = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, 1, n_tokens);
        if (!ggml_backend_alloc_ctx_tensors_from_buft(mctx, buft)) die("basis mask alloc failed");
        std::vector<float> mh(n_tokens, 0.0f);
        for (int t = skip_first; t < n_tokens - 1; ++t) mh[t] = 1.0f;
        ggml_backend_tensor_set(bmask, mh.data(), 0, mh.size() * sizeof(float));
        const int n_red = n_sites * (target_layer + 1);
        ggml_init_params bp = { (size_t) (2 * n_red + 4) * ggml_tensor_overhead() + ggml_graph_overhead_custom(2 * n_red + 8, false),
                                nullptr, true };
        ggml_context * bctx = ggml_init(bp);
        bgf = ggml_new_graph_custom(bctx, 2 * n_red + 8, false);
        for (int k = 0; k < n_sites; ++k)
            for (int il = 0; il <= target_layer; ++il) {
                const ggml_tensor * src = (k ? u_m : u_t)[il];
                ggml_tensor * leaf = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, n_embd, n_tokens);
                leaf->data = src->data; // the VJP in the main compute buffer (an output, so never reused)
                leaf->buffer = src->buffer;
                ggml_tensor * r = ggml_out_prod(bctx, leaf, bmask);
                ggml_set_output(r);
                ggml_build_forward_expand(bgf, r);
                bred[k].push_back(r);
            }
        ggml_gallocr_t bgal = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(bgal, bgf)) die("basis reduction galloc failed");
    }

    // host buffers
    std::vector<float> v_host((size_t) n_embd * n_tokens);
    std::vector<float> u_host((size_t) n_embd * n_tokens);
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // single-block fd validation: perturb the block input directly (short span ->
    // fp32 noise floor far below signal, unlike the full-model check above)
    if (fd_block >= 1) {
        // populate full-model activations, fetch the block input
        for (auto & x : v_host) x = gauss(rng);
        ggml_backend_tensor_set(vjp_seed, v_host.data(), 0, v_host.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
        std::vector<float> bin(u_host.size());
        // the block input from the true forward (the LRP graph's own forward values are first-order only)
        if (lrp) harvest();
        ggml_backend_tensor_get((lrp ? dt.l_out : fwd.l_out)[fd_block - 1], bin.data(), 0, bin.size() * sizeof(float));

        jlens_block blk;
        if (!jlens_build_block(model, fd_block, n_tokens, blk)) die("block graph build failed");

        ggml_init_params s2params = { 4 * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true };
        ggml_context * s2ctx = ggml_init(s2params);
        ggml_tensor * seed2 = ggml_new_tensor_2d(s2ctx, GGML_TYPE_F32, n_embd, n_tokens);
        if (!ggml_backend_alloc_ctx_tensors_from_buft(s2ctx, buft)) die("seed2 alloc failed");

        std::vector<ggml_tensor *> ga2(ggml_graph_n_nodes(blk.gf), nullptr);
        bool found2 = false;
        for (int i = 0; i < ggml_graph_n_nodes(blk.gf); ++i) {
            if (ggml_graph_node(blk.gf, i) == blk.h_out) { ga2[i] = seed2; found2 = true; break; }
        }
        if (!found2) die("block loss node not found");

        ggml_cgraph * gb2 = ggml_graph_dup(blk.gctx, blk.gf, /*force_grads=*/true);
        ggml_build_backward_expand(blk.gctx, gb2, ga2.data());
        ggml_tensor * ux = ggml_graph_get_grad(gb2, blk.x);
        if (!ux) die("no grad for block input");
        ggml_set_output(ux);
        ggml_set_output(blk.h_out);

        ggml_gallocr_t galloc2 = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(galloc2, gb2)) die("galloc2 failed");

        // dedicated storage for block inputs (same gallocr-aliasing workaround)
        ggml_init_params i2params = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * i2ctx = ggml_init(i2params);
        ggml_tensor * t2_h = ggml_dup_tensor(i2ctx, blk.h_in);
        ggml_tensor * t2_p = ggml_dup_tensor(i2ctx, blk.pos);
        ggml_tensor * t2_m = ggml_dup_tensor(i2ctx, blk.mask);
        ggml_tensor * t2_z = ggml_dup_tensor(i2ctx, blk.zero_pad);
        if (!ggml_backend_alloc_ctx_tensors_from_buft(i2ctx, buft)) die("block input alloc failed");
        auto wire2 = [](ggml_tensor * dst, const ggml_tensor * src) {
            dst->data = src->data; dst->buffer = src->buffer;
        };
        wire2(blk.h_in, t2_h); wire2(blk.pos, t2_p); wire2(blk.mask, t2_m); wire2(blk.zero_pad, t2_z);

        {   // static inputs
            std::vector<int32_t> posv(n_tokens);
            for (int i = 0; i < n_tokens; ++i) posv[i] = i;
            std::vector<float> mask((size_t) n_tokens * n_tokens);
            for (int j = 0; j < n_tokens; ++j)
                for (int i = 0; i < n_tokens; ++i)
                    mask[i + (size_t) j * n_tokens] = (i <= j) ? 0.0f : -FLT_MAX;
            ggml_backend_tensor_set(blk.pos, posv.data(), 0, posv.size() * sizeof(int32_t));
            ggml_backend_tensor_set(blk.mask, mask.data(), 0, mask.size() * sizeof(float));
            const float zero = 0.0f;
            ggml_backend_tensor_set(blk.zero_pad, &zero, 0, sizeof(float));
            ggml_backend_tensor_set(seed2, v_host.data(), 0, v_host.size() * sizeof(float));
        }

        // reference VJP at the unperturbed input
        ggml_backend_tensor_set(blk.h_in, bin.data(), 0, bin.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gb2) != GGML_STATUS_SUCCESS) die("block compute failed");
        // whiten the probe: divide V elementwise by |h_out| (floored at 1) so massive-
        // activation dims stop dominating the fd dot's fp32 rounding noise. U = J^T V
        // stays exact for whatever V we choose, so recompute the reference after.
        {
            std::vector<float> h0(u_host.size());
            ggml_backend_tensor_get(blk.h_out, h0.data(), 0, h0.size() * sizeof(float));
            for (size_t i = 0; i < v_host.size(); ++i)
                v_host[i] /= (fabsf(h0[i]) > 1.0f ? fabsf(h0[i]) : 1.0f);
            ggml_backend_tensor_set(seed2, v_host.data(), 0, v_host.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, gb2) != GGML_STATUS_SUCCESS) die("block compute failed");
        }
        ggml_backend_tensor_get(ux, u_host.data(), 0, u_host.size() * sizeof(float));

        std::vector<float> h_host(u_host.size());
        std::vector<float> pbuf(bin.size());
        std::vector<float> dir(bin.size());
        std::mt19937 frng(7);
        printf("fd-block %d: %d random directions (block-input VJP vs central difference)\n", fd_block, fd_k);
        int n_ok = 0;
        for (int k = 0; k < fd_k; ++k) {
            // dense random unit direction: fd signal is <U,u> ~ ||U|| (large), while the
            // fp32 dot noise stays constant -> high-SNR global check of the whole grad
            double nrm = 0;
            for (auto & x : dir) { x = gauss(frng); nrm += (double) x * x; }
            nrm = sqrt(nrm);
            for (auto & x : dir) x = (float) (x / nrm);

            double u_dot = 0; // <U, u>
            for (size_t i = 0; i < dir.size(); ++i) u_dot += (double) u_host[i] * dir[i];

            auto dot_at = [&](float eps_val) {
                for (size_t i = 0; i < pbuf.size(); ++i) pbuf[i] = bin[i] + eps_val * dir[i];
                ggml_backend_tensor_set(blk.h_in, pbuf.data(), 0, pbuf.size() * sizeof(float));
                if (ggml_backend_graph_compute(backend, gb2) != GGML_STATUS_SUCCESS) die("block compute failed");
                ggml_backend_tensor_get(blk.h_out, h_host.data(), 0, h_host.size() * sizeof(float));
                double dot = 0;
                for (size_t i = 0; i < v_host.size(); ++i) dot += (double) v_host[i] * h_host[i];
                return dot;
            };
            printf("  dir %d: <U,u>=%+.6e\n", k, u_dot);
            const float es[4] = {60.0f, 30.0f, 15.0f, 7.5f};
            double fds[4];
            for (int j = 0; j < 4; ++j) {
                fds[j] = (dot_at(es[j]) - dot_at(-es[j])) / (2.0 * es[j]);
                printf("      eps=%7.2f  fd=%+.6e  rel=%.3e\n", es[j], fds[j],
                       fabs(fds[j] - u_dot) / (fabs(u_dot) + 1e-9));
            }
            // Richardson: central-difference error is O(eps^2), so (4*fd(e/2)-fd(e))/3
            // cancels the leading truncation term; fp32 noise remains (~1/eps)
            bool ok = false;
            for (int j = 0; j < 3; ++j) {
                const double rich = (4.0 * fds[j + 1] - fds[j]) / 3.0;
                const double rel = fabs(rich - u_dot) / (fabs(u_dot) + 1e-9);
                printf("      rich(%5.1f,%5.1f) = %+.6e  rel=%.3e %s\n", es[j], es[j + 1], rich, rel,
                       rel < 3e-2 ? "OK" : "");
                if (rel < 3e-2) ok = true;
            }
            if (ok) n_ok++;
        }
        printf("fd-block %d: %d/%d within 3%%\n", fd_block, n_ok, fd_k);
        return n_ok == fd_k ? 0 : 1;
    }


    // finite-difference validation of the backward pass (same backend, same graph):
    //   fd = (V.h_L(a + eps*e) - V.h_L(a - eps*e)) / (2*eps)  vs  U_L = d(V.h_L)/d(a_L)
    if (fd_layer >= 0) {
        for (auto & x : v_host) x = gauss(rng);
        ggml_backend_tensor_set(vjp_seed, v_host.data(), 0, v_host.size() * sizeof(float));
        std::vector<float> zero(u_host.size(), 0.0f);
        ggml_backend_tensor_set(fwd.perturb, zero.data(), 0, zero.size() * sizeof(float));

        if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
        ggml_backend_tensor_get(u_t[fd_layer], u_host.data(), 0, u_host.size() * sizeof(float));

        std::vector<float> h_host(u_host.size());
        std::vector<float> pbuf(u_host.size());
        std::mt19937 frng(7);
        std::uniform_int_distribution<int64_t> pick(0, (int64_t) u_host.size() - 1);
        printf("fd-check layer %d, eps=%g, %d entries (VJP vs central difference)\n", fd_layer, (double) fd_eps, fd_k);
        for (int k = 0; k < fd_k; ++k) {
            const int64_t idx = pick(frng);
            // eps sweep: noise floor (same-perturb repeat) + convergence as eps -> 0
            auto dot_at = [&](float eps_val) {
                std::fill(pbuf.begin(), pbuf.end(), 0.0f);
                pbuf[idx] = eps_val;
                ggml_backend_tensor_set(fwd.perturb, pbuf.data(), 0, pbuf.size() * sizeof(float));
                if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
                ggml_backend_tensor_get(fwd.l_out.back(), h_host.data(), 0, h_host.size() * sizeof(float));
                double dot = 0;
                for (size_t i = 0; i < v_host.size(); ++i) dot += (double) v_host[i] * h_host[i];
                return dot;
            };
            const double d0a = dot_at(0.0f), d0b = dot_at(0.0f);
            printf("  dim=%5ld pos=%ld  VJP=%+.6e  determinism |d0a-d0b|=%.3e\n",
                   (long)(idx % n_embd), (long)(idx / n_embd), u_host[idx], fabs(d0a - d0b));
            for (float e : {2.0f, 0.5f, 0.125f, 0.03125f}) {
                const double fd = (dot_at(e) - dot_at(-e)) / (2.0 * e);
                printf("      eps=%8.4f  fd=%+.6e  rel=%.3e\n", e, fd,
                       fabs(fd - u_host[idx]) / (fabs(u_host[idx]) + 1e-9));
            }
        }
        return 0;
    }


    if (tangent_check) {
        // u . D_l(v) (forward mode, one direction) against v . VJP_l(u) at the embeddings (the backward graph seeded at
        // block l = target_layer with u), for random u, v over the fit's valid positions [skip_first, n_tokens - 1)
        // (the sink and other early positions carry outsized components that would dominate |D(v)|)
        ggml_tensor * g_e = ggml_graph_get_grad(gb, fwd.inp_embd);
        if (!g_e) die("no grad at the input embeddings");
        tangent_setup ts;
        tangent_init(model, buft, n_tokens, 1, lrp, ts, { mid ? 1 : 0 });
        const auto & dlt = mid ? ts.tf.dl_mid : ts.tf.dl_out; // the checked site's tangents
        ggml_backend_tensor_set(ts.tf.tokens, ids.data(), 0, n_tokens * sizeof(int32_t));
        if (lrp) harvest();
        std::vector<float> u((size_t) n_embd * n_tokens), v(u.size()), d(u.size()), ge(u.size());
        printf("transpose check at block %d%s (%s): u . D(v) vs v . VJP(u)\n", target_layer, mid ? " MLP input" : "",
               lrp ? "S-lens vs R-lens backward" : "K-lens vs J-lens backward");
        // per pair: the tangent D(v) first, then the backward twice. u random: u . D(v) - v . VJP(u) has the size of
        // |E^T u| ~ |E v| for an operator mismatch E, so |a - b| / |D(v)| estimates the relative operator error
        // |E| / |F| (rms over the pairs); u = D(v) / |D(v)|: a large signal, sensitive to scale and sign errors
        auto vjp_dot = [&](const std::vector<float> & seed) {
            ggml_backend_tensor_set(vjp_seed, seed.data(), 0, seed.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
            ggml_backend_tensor_get(g_e, ge.data(), 0, ge.size() * sizeof(float));
            double b = 0;
            for (size_t i = 0; i < v.size(); ++i) b += (double) v[i] * ge[i];
            return b;
        };
        double worst_aligned = 0, sum_r2 = 0;
        const int n_pairs = 12;
        auto valid_gauss = [&](std::vector<float> & x) {
            std::fill(x.begin(), x.end(), 0.0f);
            for (size_t i = (size_t) skip_first * n_embd; i < (size_t) (n_tokens - 1) * n_embd; ++i) x[i] = gauss(rng);
        };
        for (int rep = 0; rep < n_pairs; ++rep) {
            valid_gauss(v);
            std::vector<float> vs(v);
            for (auto & x : vs) x *= TANGENT_SCALE;
            ggml_backend_tensor_set(ts.tf.dembd, vs.data(), 0, vs.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, ts.tf.gf) != GGML_STATUS_SUCCESS) die("tangent compute failed");
            ggml_backend_tensor_get(dlt[target_layer], d.data(), 0, d.size() * sizeof(float));
            double nd = 0;
            for (auto & x : d) { x /= TANGENT_SCALE; nd += (double) x * x; }
            nd = sqrt(nd);
            valid_gauss(u);
            double a = 0;
            for (size_t i = 0; i < u.size(); ++i) a += (double) u[i] * d[i];
            const double b = vjp_dot(u);
            const double err_r = fabs(a - b) / nd;
            sum_r2 += err_r * err_r;
            std::vector<float> ua(d.size());
            for (size_t i = 0; i < d.size(); ++i) ua[i] = (float) (d[i] / nd);
            const double b2 = vjp_dot(ua);
            const double err_a = fabs(nd - b2) / nd;
            worst_aligned = std::max(worst_aligned, err_a);
            printf("  pair %d: random u: u.D(v) = %+.4e  v.VJP(u) = %+.4e  |a-b|/|D(v)| %.3e | aligned u: rel err %.3e\n",
                   rep, a, b, err_r, err_a);
        }
        printf("relative operator error (rms over %d random pairs) %.3e; worst aligned rel err %.3e\n", n_pairs,
               sqrt(sum_r2 / n_pairs), worst_aligned);
        // the batched path the fit uses: v in direction 0 and the last of dim_batch directions (others random) must
        // give the single-direction result
        if (dim_batch > 1) {
            tangent_setup tb;
            tangent_init(model, buft, n_tokens, dim_batch, lrp, tb, { mid ? 1 : 0 });
            ggml_backend_tensor_set(tb.tf.tokens, ids.data(), 0, n_tokens * sizeof(int32_t));
            const size_t col = (size_t) n_embd * n_tokens;
            std::vector<float> vb(col * dim_batch), db(col * dim_batch), v2(col), d1(col), d2(col);
            for (auto & x : vb) x = TANGENT_SCALE * gauss(rng);
            for (auto & x : v2) x = TANGENT_SCALE * gauss(rng);
            std::vector<float> v1(vb.begin(), vb.begin() + col);
            std::copy(v2.begin(), v2.end(), vb.begin() + col * (dim_batch - 1));
            auto single = [&](const std::vector<float> & vv, std::vector<float> & out) {
                ggml_backend_tensor_set(ts.tf.dembd, vv.data(), 0, vv.size() * sizeof(float));
                if (ggml_backend_graph_compute(backend, ts.tf.gf) != GGML_STATUS_SUCCESS) die("tangent compute failed");
                ggml_backend_tensor_get(dlt[target_layer], out.data(), 0, out.size() * sizeof(float));
            };
            single(v1, d1);
            single(v2, d2);
            ggml_backend_tensor_set(tb.tf.dembd, vb.data(), 0, vb.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend, tb.tf.gf) != GGML_STATUS_SUCCESS) die("batched tangent compute failed");
            ggml_backend_tensor_get((mid ? tb.tf.dl_mid : tb.tf.dl_out)[target_layer], db.data(), 0, db.size() * sizeof(float));
            auto rel = [&](const float * x, const std::vector<float> & ref) {
                double e = 0, r = 0;
                for (size_t i = 0; i < col; ++i) { e += ((double) x[i] - ref[i]) * ((double) x[i] - ref[i]); r += (double) ref[i] * ref[i]; }
                return sqrt(e / r);
            };
            printf("batched path (%d directions): direction 0 vs single %.3e, direction %d vs single %.3e\n", dim_batch,
                   rel(db.data(), d1), dim_batch - 1, rel(db.data() + col * (dim_batch - 1), d2));
        }
        // the forward's own numerical noise: exact arithmetic gives D(fv) = f D(v) (f not a power of 2: those leave the 8-bit
        // activation blocks of the quantized matmuls unchanged)
        for (float f2 : {1.37f, 0.73f}) {
            std::vector<float> d1(d.size()), d2(d.size());
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<float> vs(v);
                for (auto & x : vs) x *= TANGENT_SCALE * (pass ? f2 : 1.0f);
                ggml_backend_tensor_set(ts.tf.dembd, vs.data(), 0, vs.size() * sizeof(float));
                if (ggml_backend_graph_compute(backend, ts.tf.gf) != GGML_STATUS_SUCCESS) die("tangent compute failed");
                ggml_backend_tensor_get(dlt[target_layer], (pass ? d2 : d1).data(), 0, d.size() * sizeof(float));
            }
            double num = 0, den = 0;
            for (size_t i = 0; i < d1.size(); ++i) { const double e = d2[i] / f2 - d1[i]; num += e * e; den += (double) d1[i] * d1[i]; }
            printf("forward linearity at block %d: |D(%gv)/%g - D(v)| / |D(v)| = %.3e\n", target_layer, f2, f2, sqrt(num / den));
        }
        return 0;
    }

    // accumulators (only when fitting), one set per site
    acc_sites A;
    std::vector<float> p_host; // staging for one [n_embd, n_embd] product download
    const bool fitting = !out_path.empty();
    acc_config acfg;
    acfg.skip_first   = skip_first;
    acfg.xpos         = xpos ? 1 : 0;
    acfg.target_layer = target_layer;
    acfg.n_tokens     = n_tokens;
    acfg.next_chunk   = (uint64_t) start_chunk;
    acfg.kind         = lrp ? 1 : 0;
    acfg.shard        = shard;
    acfg.n_shards     = n_shards;
    acfg.rules        = model.hparams.qk_norm_true ? 1 : 0;
    if (fitting) {
        p_host.resize((size_t) n_embd * n_embd);
        A.init(mid, n_embd, n_layer);
        if (!in_path.empty()) {
            const acc_config prev = acc_load_sites(in_path, A, n_embd, n_layer);
            fprintf(stderr, "jlens-fit: continuing from %s (%llu probes, %llu positions)\n",
                    in_path.c_str(), (unsigned long long) A.probes, (unsigned long long) A.positions);
            if (!prev.has_trailer) die("--in predates config trailers (fit before 2026-10); refit from scratch");
            {
                // refuse to mix incompatible estimators / windows
                if (prev.skip_first   != skip_first)     die("--in was fit with a different --skip-first");
                if (prev.xpos         != (xpos ? 1 : 0)) die("--in was fit with a different --xpos setting");
                if (prev.target_layer != target_layer)   die("--in was fit with a different --target-layer");
                if (prev.n_tokens     != n_tokens)       die("--in was fit with a different --chunk-len");
                // files without a kind predate it: J- or R-lens, and an R-lens from before the 2026-11-11 backward
                // fix (attention linearized at a drifted forward); adding new probes to one would mix estimators
                if (prev.kind < 0) die("--in records no lens kind (fit before 2026-11-11); refit from scratch");
                if (prev.kind != acfg.kind) die("--in is a fit of a different lens kind");
                if (prev.rules != acfg.rules) die("--in was fit with different rules (--qk-norm-true)");
                if (prev.shard != shard || prev.n_shards != n_shards) die("--in holds a different --shard");
                // auto-resume: with no explicit --start-chunk, continue where the
                // checkpoint left off; an explicit value must match exactly
                if (extend) {
                    // --extend: intentionally add samples from a DIFFERENT region of
                    // the stream (e.g. a multilingual tail) to an existing
                    // accumulator. Not a double-count — the chunks differ — but the
                    // continuity invariant does not hold, so require an explicit
                    // range and skip the check.
                    if (start_chunk == 0) {
                        die("--extend requires an explicit --start-chunk (region to add)");
                    }
                    fprintf(stderr, "jlens-fit: --extend: adding chunks %d..%d to the loaded accumulators\n",
                            start_chunk, n_chunks - 1);
                } else if (prev.next_chunk >= ACC_NOT_RESUMABLE) {
                    die("--in merges shards at uneven progress and cannot be resumed");
                } else if (start_chunk == 0 && prev.next_chunk > 0) {
                    start_chunk = (int) prev.next_chunk;
                    fprintf(stderr, "jlens-fit: auto-resuming at chunk %d from checkpoint\n", start_chunk);
                } else if ((uint64_t) start_chunk != prev.next_chunk) {
                    die("--start-chunk does not match checkpoint progress (would double-count or skip chunks)");
                }
                acfg.next_chunk = (uint64_t) start_chunk;
            }
        }
        fprintf(stderr, "jlens-fit: accumulators %.2f GiB host RAM\n",
                (double) A.sites.size() * n_layer * n_embd * n_embd * 4 / (1024.0 * 1024.0 * 1024.0));
    }

    // dump-grads reference loading happens after probe 0 compute
    bool dt_checked = false; // lrp: one-time in-graph detach-transform self-check
    bool basis_checked = false; // --basis: one-time check of the in-graph position sums
    // LRP fits: the graph is affine in its live tensors and every coefficient its backward reads is a dt leaf, so the
    // backward needs none of the forward's values: compute only gb's backward nodes (~1/3 less work). Checked once:
    // with the whole compute buffer filled with NaN, the backward alone must reproduce the full graph's VJPs.
    // JLENS_FULL_GRAPH=1 keeps the full graph.
    const int n_bwd_nodes = ggml_graph_n_nodes(gb) - ggml_graph_n_nodes(fwd.gf); // gb: the forward's nodes, then the backward's
    ggml_init_params gbp = { ggml_graph_overhead_custom(n_bwd_nodes, false), nullptr, true };
    ggml_cgraph * gb_bwd = ggml_new_graph_custom(ggml_init(gbp), n_bwd_nodes, false);
    for (int i = ggml_graph_n_nodes(fwd.gf); i < ggml_graph_n_nodes(gb); ++i) ggml_graph_add_node(gb_bwd, ggml_graph_node(gb, i));
    bool bwd_only = lrp && (fitting || wn) && !getenv("JLENS_FULL_GRAPH");
    bool bwd_checked = false;

    if (n_shards > 1) fprintf(stderr, "jlens-fit: shard %d/%d (chunks c %% %d == %d)\n", shard, n_shards, n_shards, shard);
    for (int chunk = start_chunk; chunk < n_chunks; ++chunk) {
        if (chunk % n_shards != shard) continue;
        if (!tokens_file.empty()) {
            ggml_backend_tensor_set(fwd.tokens, ids.data() + (size_t) chunk * stride, 0,
                                    n_tokens * sizeof(int32_t));
        }
        std::vector<double> wn_ss(target_layer + 1, 0.0); // --window-norms: per block, the sum of ||VJP position sum||^2
        if (fitting || wn) {
            // per-chunk probe seeding (as the S/K fit): a resumed run does not reuse the first chunks' probes
            std::seed_seq sq{ (uint32_t) seed, (uint32_t) chunk };
            rng.seed(sq);
            gauss.reset();
        }
        if (lrp) {
            const int64_t th0 = ggml_time_us();
            harvest();
            fprintf(stderr, "chunk %d/%d: harvest %.1f ms\n",
                    chunk + 1, n_chunks, (ggml_time_us() - th0) / 1000.0);
            if (!dt_checked) {
                // one-time self-check of the in-graph detach transform:
                // rmsinv(layer 1, site 0) must equal 1/rms(l_out[0]) computed on CPU
                dt_checked = true;
                ggml_tensor * l0 = ggml_graph_get_tensor(dt.gf, "jlens_l_out_0");
                std::vector<float> h_l0((size_t) n_embd * n_tokens), h_ri(n_tokens);
                ggml_backend_tensor_get(l0, h_l0.data(), 0, h_l0.size() * sizeof(float));
                ggml_backend_tensor_get(dt_rmsinv[4], h_ri.data(), 0, n_tokens * sizeof(float));
                const float eps = model.hparams.norm_eps;
                double max_rel = 0;
                for (int j = 0; j < n_tokens; ++j) {
                    const float * x = h_l0.data() + (size_t) j * n_embd;
                    double ss = 0;
                    for (int64_t i = 0; i < n_embd; ++i) ss += (double) x[i] * x[i];
                    const float cpu = (float) (1.0 / sqrt(ss / n_embd + eps));
                    max_rel = std::max(max_rel, (double) fabsf(h_ri[j] - cpu) / cpu);
                }
                fprintf(stderr, "jlens-fit: dt rmsinv self-check, max rel err %.3e\n", max_rel);
                if (max_rel > 1e-3) die("in-graph dt rmsinv mismatch");
            }
        }
    // probes per chunk (--basis: every basis direction; JLENS_BASIS_DIRS caps it for tests)
    const int n_dirs = basis ? (getenv("JLENS_BASIS_DIRS") ? atoi(getenv("JLENS_BASIS_DIRS")) : (int) n_embd) : n_probes;
    for (int probe = 0; probe < n_dirs; ++probe) {
        // fill the seed at valid TARGET positions only ([skip_first, n_tokens-1)),
        // zero elsewhere, matching the reference estimator's cotangent mask
        memset(v_host.data(), 0, v_host.size() * sizeof(float));
        if (basis) {
            // exact probing: basis vector e_probe at every valid position (--xpos)
            for (int t = skip_first; t < n_tokens - 1; ++t) v_host[(size_t) t * n_embd + probe] = 1.0f;
        } else if (xpos) {
            // cross-position mode: the SAME probe vector at every valid position,
            // so E[M] = sum_{t,t'} A_{t',t} includes the attention-mediated
            // cross-position Jacobian blocks (with iid-per-position probes they
            // cancel in expectation and only the diagonal t'=t blocks survive)
            std::vector<float> probe(n_embd);
            for (auto & x : probe) x = gauss(rng);
            for (int t = skip_first; t < n_tokens - 1; ++t)
                memcpy(v_host.data() + (size_t) t * n_embd, probe.data(), n_embd * sizeof(float));
        } else {
            for (int t = skip_first; t < n_tokens - 1; ++t)
                for (int64_t d = 0; d < n_embd; ++d)
                    v_host[(size_t) t * n_embd + d] = gauss(rng);
        }
        ggml_backend_tensor_set(vjp_seed, v_host.data(), 0, v_host.size() * sizeof(float));

        const int64_t t0 = ggml_time_us();
        if (bwd_only && !bwd_checked) {
            if (ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
            std::vector<ggml_tensor *> chk = { u_t[0], u_t[target_layer / 2] };
            if (mid) chk.push_back(u_m[0]);
            std::vector<std::vector<float>> ref;
            for (ggml_tensor * t : chk) {
                ref.emplace_back(ggml_nelements(t));
                ggml_backend_tensor_get(t, ref.back().data(), 0, ggml_nbytes(t));
            }
            ggml_backend_buffer_clear(u_t[0]->buffer, 0xFF); // NaN wherever the forward left values
            if (ggml_backend_graph_compute(backend, gb_bwd) != GGML_STATUS_SUCCESS) die("compute failed");
            double worst = 0;
            for (size_t c = 0; c < chk.size(); ++c) {
                std::vector<float> got(ref[c].size());
                ggml_backend_tensor_get(chk[c], got.data(), 0, ggml_nbytes(chk[c]));
                double e = 0, n = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = (double) got[i] - ref[c][i];
                    e += std::isfinite(d) ? d * d : INFINITY;
                    n += (double) ref[c][i] * ref[c][i];
                }
                worst = std::max(worst, sqrt(e / n));
            }
            bwd_only = worst <= 1e-6;
            bwd_checked = true;
            fprintf(stderr, "jlens-fit: backward-only check (forward buffers NaN): rel diff %.2e -> %s\n", worst,
                    bwd_only ? "computing the backward only" : "keeping the full graph");
            if (!bwd_only && ggml_backend_graph_compute(backend, gb) != GGML_STATUS_SUCCESS) die("compute failed");
        } else if (ggml_backend_graph_compute(backend, bwd_only ? gb_bwd : gb) != GGML_STATUS_SUCCESS) {
            die("compute failed");
        }
        const int64_t t1 = ggml_time_us();

        if (probe == 0 && (!dump_path.empty() || !compare_path.empty())) {
            FILE * f = nullptr;
            std::vector<float> ref;
            if (!dump_path.empty()) {
                f = fopen(dump_path.c_str(), "wb");
                if (!f) die("cannot open dump path");
                const uint32_t hdr[3] = { (uint32_t) n_layer, (uint32_t) n_embd, (uint32_t) n_tokens };
                fwrite(hdr, 4, 3, f);
            } else {
                f = fopen(compare_path.c_str(), "rb");
                if (!f) die("cannot open compare path");
                uint32_t hdr[3];
                if (fread(hdr, 4, 3, f) != 3) die("bad compare file");
                if (hdr[0] != (uint32_t) n_layer || hdr[1] != (uint32_t) n_embd || hdr[2] != (uint32_t) n_tokens)
                    die("compare file shape mismatch");
                ref.resize((size_t) n_embd * n_tokens);
            }
            double worst_rel = 0.0;
            for (int il = 0; il <= target_layer; ++il) { // u_t is only filled up to the target
                ggml_backend_tensor_get(u_t[il], u_host.data(), 0, u_host.size() * sizeof(float));
                if (!dump_path.empty()) {
                    fwrite(u_host.data(), sizeof(float), u_host.size(), f);
                } else {
                    if (fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) die("short compare file");
                    double max_abs = 0.0, max_ref = 0.0;
                    size_t argmax = 0;
                    int n_bad = 0;
                    for (size_t k = 0; k < ref.size(); ++k) {
                        const double d = fabs(u_host[k] - ref[k]);
                        const double r = fabs(ref[k]);
                        if (d > max_abs) { max_abs = d; argmax = k; }
                        max_ref = std::max(max_ref, r);
                        if (d > 0.01 * (r + 1e-3)) n_bad++;
                    }
                    const double rel = max_abs / (max_ref + 1e-12);
                    worst_rel = std::max(worst_rel, rel);
                    if (il % 10 == 0 || il == n_layer - 1 || (il < 3 && max_abs > 0))
                        printf("layer %2d: max|dU|=%.3e max|U|=%.3e rel=%.3e n_bad=%d/%zu argmax dim=%ld pos=%ld (U=%.4f ref=%.4f)\n",
                               il, max_abs, max_ref, rel, n_bad, ref.size(),
                               (long)(argmax % n_embd), (long)(argmax / n_embd),
                               u_host[argmax], ref[argmax]);
                }
            }
            fclose(f);
            if (!dump_path.empty()) printf("dumped %d layer VJPs to %s\n", (int) n_layer, dump_path.c_str());
            else printf("worst relative difference: %.3e %s\n", worst_rel,
                        worst_rel < 1e-3 ? "(OK)" : "(TOO LARGE - investigate)");
            return 0;
        }

        if (wn) {
            if (ggml_backend_graph_compute(backend, bgf) != GGML_STATUS_SUCCESS) die("position-sum compute failed");
            for (int il = 0; il <= target_layer; ++il) {
                ggml_backend_tensor_get(bred[0][il], u_host.data(), 0, n_embd * sizeof(float));
                for (int64_t j = 0; j < n_embd; ++j) wn_ss[il] += (double) u_host[j] * u_host[j];
            }
        } else if (fitting && basis) {
            // row `probe` of each block's M is the VJP's sum over the valid source positions (bgf, in-graph)
            if (ggml_backend_graph_compute(backend, bgf) != GGML_STATUS_SUCCESS) die("basis reduction failed");
            for (int k = 0; k < n_sites; ++k)
                for (int il = 0; il <= target_layer; ++il) {
                    ggml_backend_tensor_get(bred[k][il], u_host.data(), 0, n_embd * sizeof(float));
                    float * Mk = A.M[k][il].data();
                    for (int64_t j = 0; j < n_embd; ++j) {
                        if (!std::isfinite(u_host[j])) die("non-finite VJP sum (overflow?)");
                        Mk[probe + (size_t) j * n_embd] += u_host[j];
                    }
                    if (!basis_checked && (il == 0 || il == target_layer)) {
                        // one-time check of the in-graph reduction against the VJP summed on the host
                        std::vector<float> u((size_t) n_embd * n_tokens);
                        ggml_backend_tensor_get((k ? u_m : u_t)[il], u.data(), 0, u.size() * sizeof(float));
                        double e = 0, nrm = 0;
                        for (int64_t j = 0; j < n_embd; ++j) {
                            double acc = 0;
                            for (int t = skip_first; t < n_tokens - 1; ++t) acc += u[j + (size_t) t * n_embd];
                            e += (acc - u_host[j]) * (acc - u_host[j]);
                            nrm += acc * acc;
                        }
                        fprintf(stderr, "jlens-fit: basis reduction check, site %d block %d: rel err %.2e\n", A.sites[k], il,
                                sqrt(e / nrm));
                        if (!(sqrt(e / nrm) < 1e-2)) die("in-graph position sum does not match the VJP");
                    }
                }
            basis_checked = true;
            A.probes += 1;
        } else if (fitting && acc_on_gpu) {
            // stage this probe's seed and VJPs in slot j; every kb probes (and at the chunk's last probe, with the
            // unused slots' seeds zeroed) accumulate M_l += V (mask*U_l)^T over all staged probes per fitted layer
            const int j = probe % kb;
            const size_t col = (size_t) n_embd * n_tokens * sizeof(float);
            ggml_backend_tensor_set(av, v_host.data(), j * col, col);
            for (int k = 0; k < n_sites; ++k)
                for (int il = 0; il <= target_layer; ++il) ggml_backend_tensor_copy((k ? u_m : u_t)[il], uslot[k][il][j]);
            if (j == kb - 1 || probe == n_dirs - 1) {
                if (j < kb - 1) {
                    std::vector<float> zero((size_t) n_embd * n_tokens * (kb - 1 - j), 0.0f);
                    ggml_backend_tensor_set(av, zero.data(), (j + 1) * col, zero.size() * sizeof(float));
                }
                for (int k = 0; k < n_sites; ++k)
                    for (int il = 0; il <= target_layer; ++il) {
                        au->data   = ustage[k][il]->data;
                        au->buffer = ustage[k][il]->buffer;
                        if (ggml_backend_graph_compute(acc_backend, acc_gf) != GGML_STATUS_SUCCESS) die("acc compute failed");
                        ggml_backend_tensor_get(aP, p_host.data(), 0, p_host.size() * sizeof(float));
                        acc_add(A.M[k][il], p_host.data(), n_embd, n_threads);
                    }
            }
            A.probes    += 1;
            A.positions += n_valid;
        } else if (fitting) {
            // fetch VJPs and accumulate M_l += V (mask*U_l)^T per fitted layer
            memcpy(av->data, v_host.data(), v_host.size() * sizeof(float));
            for (int k = 0; k < n_sites; ++k)
                for (int il = 0; il <= target_layer; ++il) {
                    ggml_backend_tensor_get((k ? u_m : u_t)[il], u_host.data(), 0, u_host.size() * sizeof(float));
                    memcpy(au->data, u_host.data(), u_host.size() * sizeof(float));
                    if (ggml_backend_graph_compute(acc_backend, acc_gf) != GGML_STATUS_SUCCESS) die("acc compute failed");
                    acc_add(A.M[k][il], (const float *) aP->data, n_embd, n_threads);
                }
            A.probes    += 1;
            A.positions += n_valid;
        }
        const int64_t t2 = ggml_time_us();
        if (!basis || probe % 256 == 255 || probe == n_dirs - 1)
            fprintf(stderr, "chunk %d/%d probe %d/%d: compute %.1f ms, accumulate %.1f ms\n",
                    chunk + 1, n_chunks, probe + 1, n_dirs, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    }
        // basis: the chunk's n_embd directions together give its summed Jacobian once, so it counts its valid positions once
        if (fitting && basis) A.positions += n_valid;
        if (wn) {
            // E ||J_w^T v||^2 = ||J_w||_F^2 for v ~ N(0, I): the window's position-summed Jacobian, per position
            FILE * f = fopen(window_norms.c_str(), "a");
            if (!f) die("cannot open --window-norms file");
            fprintf(f, "%d", chunk);
            for (int il = 0; il <= target_layer; ++il) fprintf(f, "\t%.5g", sqrt(wn_ss[il] / n_dirs) / n_valid);
            fprintf(f, "\n");
            fclose(f);
            if (chunk % 100 < n_shards) fprintf(stderr, "window-norms: chunk %d/%d\n", chunk + 1, n_chunks);
        }
        acfg.next_chunk = (uint64_t) (chunk + 1);
        if (fitting && save_every > 0 && (chunk / n_shards + 1) % save_every == 0) {
            acc_checkpoint(out_path, A, n_embd, acfg, chunk + 1, false);
        }
    }

    if (fitting) {
        acc_checkpoint(out_path, A, n_embd, acfg, n_chunks, true);
        printf("saved accumulators (%llu probes, %llu positions) to %s%s\n",
               (unsigned long long) A.probes, (unsigned long long) A.positions, out_path.c_str(), mid ? " (+ .mid)" : "");
    }
    return 0;
}
