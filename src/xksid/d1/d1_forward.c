/* d1_forward.c: Persistent-pool multi-threaded 24-layer LFM3 non-causal decision forward pass.
 *
 * Implements the exact llama.cpp src/models/lfm3.cpp + lfm-base.cpp decision graph:
 *   - 13 shortconv layers (in_proj -> b,c,x -> causal depthwise conv -> c*conv -> out_proj)
 *   -  5 SWA causal attention layers (window 256, RoPE base 1e4, no attn_scope)
 *   -  6 full bidirectional attention layers (RoPE base 1e6 * rope_freqs, attn_scope mask)
 *   - Sandwich RMSNorm (pre+post attn, pre+post ffn) + SwiGLU FFN
 *   - Sparse tied-embedding label readout (computes only requested label logits, never full 128k).
 *
 * Uses a single persistent C11-atomic thread pool per forward pass (zero per-GEMM pthread_create
 * overhead) and parallelizes GEMMs, ShortConv, GQA Attention, Q/K norm+RoPE, RMSNorm, and SwiGLU. */
#define _POSIX_C_SOURCE 200809L
#include "d1_runner.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define D1_SPIN_PAUSE() _mm_pause()
#else
#define D1_SPIN_PAUSE() ((void)0)
#endif

typedef void (*d1_task_fn)(int tid, int nth, void *ctx);

typedef struct d1_pool {
    int nth;
    pthread_t th[16];
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic uint64_t gen;
    _Atomic int done;
    _Atomic int sleeping;
    _Atomic int stop;
    d1_task_fn fn;
    void *ctx;
} d1_pool;

typedef struct d1_pool_arg {
    d1_pool *p;
    int tid;
} d1_pool_arg;

static void *d1_pool_worker(void *arg)
{
    d1_pool_arg *a = (d1_pool_arg *)arg;
    d1_pool *p = a->p;
    int tid = a->tid;
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
        if (g == seen) {
            int spun = 0;
            while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen && spun < 65536) {
                D1_SPIN_PAUSE();
                ++spun;
            }
            if (g == seen) {
                pthread_mutex_lock(&p->mu);
                atomic_fetch_add_explicit(&p->sleeping, 1, memory_order_acq_rel);
                while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen &&
                       !atomic_load_explicit(&p->stop, memory_order_acquire)) {
                    pthread_cond_wait(&p->cv, &p->mu);
                }
                atomic_fetch_sub_explicit(&p->sleeping, 1, memory_order_acq_rel);
                pthread_mutex_unlock(&p->mu);
            }
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire))
            break;
        seen = g;
        p->fn(tid, p->nth, p->ctx);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
    return NULL;
}

static void d1_pool_init(d1_pool *p, d1_pool_arg args[16], int nth)
{
    memset(p, 0, sizeof *p);
    if (nth < 1)
        nth = 1;
    if (nth > 16)
        nth = 16;
    p->nth = nth;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);
    atomic_init(&p->gen, 0ull);
    atomic_init(&p->done, 0);
    atomic_init(&p->sleeping, 0);
    atomic_init(&p->stop, 0);
    for (int i = 1; i < nth; ++i) {
        args[i] = (d1_pool_arg){p, i};
        pthread_create(&p->th[i], NULL, d1_pool_worker, &args[i]);
    }
}

static void d1_pool_run(d1_pool *p, d1_task_fn fn, void *ctx)
{
    if (p->nth <= 1) {
        fn(0, 1, ctx);
        return;
    }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1ull, memory_order_acq_rel);
    if (atomic_load_explicit(&p->sleeping, memory_order_acquire) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
    }

    fn(0, p->nth, ctx);
    int need = p->nth - 1;
    while (atomic_load_explicit(&p->done, memory_order_acquire) < need)
        D1_SPIN_PAUSE();
}

static void d1_pool_destroy(d1_pool *p)
{
    if (p->nth > 1) {
        pthread_mutex_lock(&p->mu);
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&p->gen, 1ull, memory_order_release);
        pthread_cond_broadcast(&p->cv);
        pthread_mutex_unlock(&p->mu);
        for (int i = 1; i < p->nth; ++i)
            pthread_join(p->th[i], NULL);
    }
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
}

typedef struct pack_ctx {
    const float *X;
    float *X_pack;
    size_t cols, n_tok, n_tg;
} pack_ctx;

static void task_pack_x(int tid, int nth, void *arg)
{
    pack_ctx *c = (pack_ctx *)arg;
    size_t tg0 = ((size_t)tid * c->n_tg) / (size_t)nth;
    size_t tg1 = ((size_t)(tid + 1) * c->n_tg) / (size_t)nth;
    d1_pack_x_slice(c->X, c->X_pack, c->cols, c->n_tok, tg0, tg1);
}

static void pool_pack_x(d1_pool *p, const float *X, float *X_pack, size_t cols, size_t n_tok)
{
    size_t n_tg = (n_tok + D1_GEMM_MR - 1u) / D1_GEMM_MR;
    pack_ctx pc = {X, X_pack, cols, n_tok, n_tg};
    d1_pool_run(p, task_pack_x, &pc);
}

typedef struct gemm_ctx {
    const uint16_t *W;
    const float *X;
    const float *X_pack;
    float *Y;
    size_t rows, cols, n_tok;
    d1_simd_tier tier;
} gemm_ctx;

static void task_gemm(int tid, int nth, void *arg)
{
    gemm_ctx *g = (gemm_ctx *)arg;
    size_t chunk = (g->rows + (size_t)nth - 1u) / (size_t)nth;
    chunk = (chunk + 15u) & ~(size_t)15u;
    size_t r0 = (size_t)tid * chunk;
    if (r0 >= g->rows)
        return;
    size_t r1 = r0 + chunk;
    if (r1 > g->rows)
        r1 = g->rows;
    size_t sub_rows = r1 - r0;
    if (g->tier == D1_SIMD_AVX2_FMA3) {
        if (g->X_pack) {
            d1_bf16_gemm_avx2_packed(g->W + r0 * g->cols, g->X_pack, g->Y + r0,
                                     sub_rows, g->cols, g->n_tok, g->rows);
        } else {
            d1_bf16_gemm_avx2_strided(g->W + r0 * g->cols, g->X, g->Y + r0,
                                      sub_rows, g->cols, g->n_tok, g->rows);
        }
        return;
    }
    for (size_t t = 0; t < g->n_tok; ++t)
        d1_bf16_gemm_f32(g->W + r0 * g->cols, g->X + t * g->cols,
                         g->Y + t * g->rows + r0, sub_rows, g->cols, 1u);
}

static void pool_gemm_packed(d1_pool *p, const uint16_t *W, const float *X, const float *X_pack,
                             float *Y, size_t rows, size_t cols, size_t n_tok)
{
    d1_simd_tier tier = d1_simd_detect();
    if (p->nth <= 1 || rows < 64u) {
        if (tier == D1_SIMD_AVX2_FMA3 && X_pack) {
            d1_bf16_gemm_avx2_packed(W, X_pack, Y, rows, cols, n_tok, rows);
            return;
        }
        d1_bf16_gemm_f32(W, X, Y, rows, cols, n_tok);
        return;
    }
    gemm_ctx gc = {W, X, X_pack, Y, rows, cols, n_tok, tier};
    d1_pool_run(p, task_gemm, &gc);
}

static void pool_gemm(d1_pool *p, const uint16_t *W, const float *X, float *Y,
                      size_t rows, size_t cols, size_t n_tok)
{
    pool_gemm_packed(p, W, X, NULL, Y, rows, cols, n_tok);
}

void d1_bf16_gemm_mt(const uint16_t *W, const float *X, float *Y,
                     size_t rows, size_t cols, size_t n_tok, int n_threads)
{
    if (n_threads <= 1 || rows < 64u) {
        d1_bf16_gemm_f32(W, X, Y, rows, cols, n_tok);
        return;
    }
    d1_pool pool;
    d1_pool_arg args[16];
    d1_pool_init(&pool, args, n_threads);
    pool_gemm(&pool, W, X, Y, rows, cols, n_tok);
    d1_pool_destroy(&pool);
}

static inline float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static void precompute_rope(float *cos_t, float *sin_t, size_t n_tok, size_t head_dim,
                            float base, const float *rope_freqs)
{
    size_t half = head_dim / 2u;
    float inv_f[128];
    for (size_t j = 0; j < half; ++j) {
        float inv = 1.0f / powf(base, (2.0f * (float)j) / (float)head_dim);
        if (rope_freqs)
            inv /= rope_freqs[j];
        inv_f[j] = inv;
    }
    for (size_t t = 0; t < n_tok; ++t) {
        float *ct = cos_t + t * half;
        float *st = sin_t + t * half;
        for (size_t j = 0; j < half; ++j) {
            float ang = (float)t * inv_f[j];
            ct[j] = cosf(ang);
            st[j] = sinf(ang);
        }
    }
}

static void apply_rope_tab(float *vec, size_t n_heads, size_t head_dim,
                           const float *ct, const float *st)
{
    size_t half = head_dim / 2u;
    for (size_t h = 0; h < n_heads; ++h) {
        float *v = vec + h * head_dim;
        for (size_t j = 0; j < half; ++j) {
            float x0 = v[j], x1 = v[j + half];
            v[j]        = x0 * ct[j] - x1 * st[j];
            v[j + half] = x0 * st[j] + x1 * ct[j];
        }
    }
}

typedef struct rms_ctx {
    const float *in;
    const float *w;
    float *out;
    float *resid;
    size_t n_tok, D;
    float eps;
} rms_ctx;

static void task_rmsnorm(int tid, int nth, void *arg)
{
    rms_ctx *c = (rms_ctx *)arg;
    size_t t0 = ((size_t)tid * c->n_tok) / (size_t)nth;
    size_t t1 = ((size_t)(tid + 1) * c->n_tok) / (size_t)nth;
    for (size_t t = t0; t < t1; ++t) {
        d1_rmsnorm_f32(c->in + t * c->D, c->w, c->out + t * c->D, c->D, c->eps);
        if (c->resid) {
            float *xt = c->resid + t * c->D;
            const float *ot = c->out + t * c->D;
            for (size_t d = 0; d < c->D; ++d)
                xt[d] += ot[d];
        }
    }
}

typedef struct swiglu_ctx {
    float *g;
    const float *u;
    size_t n_tok, FF;
} swiglu_ctx;

static void task_swiglu(int tid, int nth, void *arg)
{
    swiglu_ctx *c = (swiglu_ctx *)arg;
    size_t t0 = ((size_t)tid * c->n_tok) / (size_t)nth;
    size_t t1 = ((size_t)(tid + 1) * c->n_tok) / (size_t)nth;
    for (size_t t = t0; t < t1; ++t)
        d1_swiglu_f32(c->g + t * c->FF, c->u + t * c->FF, c->g + t * c->FF, c->FF);
}

typedef struct sc_ctx {
    const float *bcx;
    float *bx;
    float *y_sc;
    const float *sc_conv;
    size_t n_tok, D, LC;
} sc_ctx;

static void task_shortconv_bx(int tid, int nth, void *arg)
{
    sc_ctx *c = (sc_ctx *)arg;
    size_t t0 = ((size_t)tid * c->n_tok) / (size_t)nth;
    size_t t1 = ((size_t)(tid + 1) * c->n_tok) / (size_t)nth;
    for (size_t t = t0; t < t1; ++t) {
        const float *b = c->bcx + t * 3u * c->D;
        const float *xv = b + 2u * c->D;
        float *dst = c->bx + t * c->D;
        for (size_t d = 0; d < c->D; ++d)
            dst[d] = b[d] * xv[d];
    }
}

static void task_shortconv_conv(int tid, int nth, void *arg)
{
    sc_ctx *c = (sc_ctx *)arg;
    size_t t0 = ((size_t)tid * c->n_tok) / (size_t)nth;
    size_t t1 = ((size_t)(tid + 1) * c->n_tok) / (size_t)nth;
    for (size_t t = t0; t < t1; ++t) {
        const float *c_ptr = c->bcx + t * 3u * c->D + c->D;
        float *dst = c->y_sc + t * c->D;
        for (size_t d = 0; d < c->D; ++d) {
            const float *cw = c->sc_conv + d * c->LC;
            float sum = 0.0f;
            for (size_t j = 0; j < c->LC; ++j) {
                size_t lag = (c->LC - 1u) - j;
                if (t >= lag)
                    sum += cw[j] * c->bx[(t - lag) * c->D + d];
            }
            dst[d] = c_ptr[d] * sum;
        }
    }
}

typedef struct attn_ctx {
    const d1_model *m;
    const d1_layer *L;
    const int32_t *attn_scope;
    float *q, *k, *v, *gate_h, *h;
    const float *rcos, *rsin;
    float *scores_all; /* [nth * n_tok] */
    size_t n_tok, H, HKV, HD, half;
    float scale;
} attn_ctx;

static void task_qk_rope(int tid, int nth, void *arg)
{
    attn_ctx *c = (attn_ctx *)arg;
    size_t t0 = ((size_t)tid * c->n_tok) / (size_t)nth;
    size_t t1 = ((size_t)(tid + 1) * c->n_tok) / (size_t)nth;
    for (size_t t = t0; t < t1; ++t) {
        for (size_t hi = 0; hi < c->H; ++hi)
            d1_rmsnorm_f32(c->q + (t * c->H + hi) * c->HD, c->L->q_norm,
                           c->q + (t * c->H + hi) * c->HD, c->HD, c->m->rms_eps);
        for (size_t hi = 0; hi < c->HKV; ++hi)
            d1_rmsnorm_f32(c->k + (t * c->HKV + hi) * c->HD, c->L->k_norm,
                           c->k + (t * c->HKV + hi) * c->HD, c->HD, c->m->rms_eps);
        apply_rope_tab(c->q + t * c->H * c->HD, c->H, c->HD,
                       c->rcos + t * c->half, c->rsin + t * c->half);
        apply_rope_tab(c->k + t * c->HKV * c->HD, c->HKV, c->HD,
                       c->rcos + t * c->half, c->rsin + t * c->half);
    }
}

static void task_attn(int tid, int nth, void *arg)
{
    attn_ctx *c = (attn_ctx *)arg;
    size_t gqa = c->H / c->HKV;
    size_t total = c->n_tok * c->H;
    size_t idx0 = ((size_t)tid * total) / (size_t)nth;
    size_t idx1 = ((size_t)(tid + 1) * total) / (size_t)nth;
    float *scores = c->scores_all + (size_t)tid * c->n_tok;
    for (size_t idx = idx0; idx < idx1; ++idx) {
        size_t t = idx / c->H;
        size_t hi = idx % c->H;
        int32_t g0 = c->attn_scope ? c->attn_scope[t] : 0;
        const float *qh = c->q + idx * c->HD;
        size_t kvh = hi / gqa;
        size_t s_lo = 0u, s_hi = c->n_tok;
        if (c->L->is_swa) {
            s_hi = t + 1u;
            if (t >= c->m->swa_window)
                s_lo = t - c->m->swa_window + 1u;
        }
        float smax = -FLT_MAX;
        for (size_t s = s_lo; s < s_hi; ++s) {
            if (!c->L->is_swa && g0 != 0) {
                int32_t g1 = c->attn_scope ? c->attn_scope[s] : 0;
                if (g1 != 0 && g0 != g1) {
                    scores[s] = -FLT_MAX;
                    continue;
                }
            }
            const float *kh = c->k + (s * c->HKV + kvh) * c->HD;
            float sc = d1_dot_f32(qh, kh, c->HD) * c->scale;
            scores[s] = sc;
            if (sc > smax)
                smax = sc;
        }
        float gsig = 1.0f / (1.0f + expf(-c->gate_h[idx]));
        d1_softmax_masked_f32(scores + s_lo, s_hi - s_lo, smax, gsig);
        float *dst = c->h + idx * c->HD;
        memset(dst, 0, c->HD * sizeof *dst);
        for (size_t s = s_lo; s < s_hi; ++s) {
            float w = scores[s];
            if (w == 0.0f)
                continue;
            const float *vh = c->v + (s * c->HKV + kvh) * c->HD;
            d1_axpy_f32(dst, vh, w, c->HD);
        }
    }
}

int d1_forward_labels(const d1_model *m, const uint32_t *token_ids, const int32_t *attn_scope,
                      size_t n_tok, size_t out_pos, const uint32_t *label_ids, size_t n_labels,
                      float *logits_out, int n_threads)
{
    if (!m || !token_ids || n_tok == 0 || out_pos >= n_tok || !label_ids || !logits_out)
        return -1;
    const size_t D = m->n_embd;
    const size_t FF = m->n_ff;
    const size_t H = m->n_head;
    const size_t HD = m->head_dim;
    const size_t LC = m->shortconv_l_cache;
    int nth = n_threads < 1 ? 1 : (n_threads > 16 ? 16 : n_threads);

    float *x = malloc(n_tok * D * sizeof *x);
    float *h = malloc(n_tok * D * sizeof *h);
    float *op_out = malloc(n_tok * D * sizeof *op_out);
    float *bcx = malloc(n_tok * 3u * D * sizeof *bcx);
    float *bx = malloc(n_tok * D * sizeof *bx);
    float *q = malloc(n_tok * H * HD * sizeof *q);
    float *k = malloc(n_tok * H * HD * sizeof *k);
    float *v = malloc(n_tok * H * HD * sizeof *v);
    float *gate_h = malloc(n_tok * H * sizeof *gate_h);
    float *ff_g = malloc(n_tok * FF * sizeof *ff_g);
    float *ff_u = malloc(n_tok * FF * sizeof *ff_u);
    size_t max_k = D > FF ? D : FF;
    if (H * HD > max_k)
        max_k = H * HD;
    size_t n_tg = (n_tok + D1_GEMM_MR - 1u) / D1_GEMM_MR;
    float *x_pack = malloc(n_tg * D1_GEMM_MR * max_k * sizeof *x_pack);
    float *scores_all = malloc((size_t)nth * n_tok * sizeof *scores_all);
    size_t half = HD / 2u;
    float *rcos_full = malloc(n_tok * half * sizeof *rcos_full);
    float *rsin_full = malloc(n_tok * half * sizeof *rsin_full);
    float *rcos_swa  = malloc(n_tok * half * sizeof *rcos_swa);
    float *rsin_swa  = malloc(n_tok * half * sizeof *rsin_swa);
    if (!x || !h || !op_out || !bcx || !bx || !q || !k || !v || !gate_h || !ff_g || !ff_u ||
        !x_pack || !scores_all || !rcos_full || !rsin_full || !rcos_swa || !rsin_swa) {
        free(x); free(h); free(op_out); free(bcx); free(bx);
        free(q); free(k); free(v); free(gate_h); free(ff_g); free(ff_u); free(x_pack); free(scores_all);
        free(rcos_full); free(rsin_full); free(rcos_swa); free(rsin_swa);
        return -1;
    }
    precompute_rope(rcos_full, rsin_full, n_tok, HD, m->rope_base, m->rope_freqs);
    precompute_rope(rcos_swa, rsin_swa, n_tok, HD, m->rope_base_swa, NULL);

    /* 1. Token embedding lookup (BF16 -> FP32) */
    for (size_t t = 0; t < n_tok; ++t) {
        uint32_t tid = token_ids[t] < m->n_vocab ? token_ids[t] : 0u;
        const uint16_t *row = m->tok_embd + (size_t)tid * D;
        float *dst = x + t * D;
        for (size_t d = 0; d < D; ++d)
            dst[d] = bf16_to_f32(row[d]);
    }

    const float scale = 1.0f / sqrtf((float)HD);
    d1_pool pool;
    d1_pool_arg args[16];
    d1_pool_init(&pool, args, nth);

    int use_packed = (d1_simd_detect() == D1_SIMD_AVX2_FMA3);

    /* 2. 24-layer LFM3 backbone (zero per-GEMM thread spawns, BLIS-packed 6x16 BF16 GEMM) */
    for (uint32_t il = 0; il < m->n_layer; ++il) {
        const d1_layer *L = &m->layers[il];

        rms_ctx rc_pre = {x, L->attn_norm, h, NULL, n_tok, D, m->rms_eps};
        d1_pool_run(&pool, task_rmsnorm, &rc_pre);
        if (use_packed)
            pool_pack_x(&pool, h, x_pack, D, n_tok);

        if (L->is_recr) {
            pool_gemm_packed(&pool, L->sc_in_proj, h, use_packed ? x_pack : NULL, bcx, 3u * D, D, n_tok);
            sc_ctx sc = {bcx, bx, h, L->sc_conv, n_tok, D, LC};
            d1_pool_run(&pool, task_shortconv_bx, &sc);
            d1_pool_run(&pool, task_shortconv_conv, &sc);
            if (use_packed)
                pool_pack_x(&pool, h, x_pack, D, n_tok);
            pool_gemm_packed(&pool, L->sc_out_proj, h, use_packed ? x_pack : NULL, op_out, D, D, n_tok);
        } else {
            const size_t HKV = L->n_head_kv;
            const float *xp = use_packed ? x_pack : NULL;
            pool_gemm_packed(&pool, L->wq, h, xp, q, H * HD, D, n_tok);
            pool_gemm_packed(&pool, L->wk, h, xp, k, HKV * HD, D, n_tok);
            pool_gemm_packed(&pool, L->wv, h, xp, v, HKV * HD, D, n_tok);
            pool_gemm_packed(&pool, L->wqkv_gate, h, xp, gate_h, H, D, n_tok);

            attn_ctx ac = {
                m, L, attn_scope, q, k, v, gate_h, h,
                L->is_swa ? rcos_swa : rcos_full,
                L->is_swa ? rsin_swa : rsin_full,
                scores_all, n_tok, H, HKV, HD, half, scale
            };
            d1_pool_run(&pool, task_qk_rope, &ac);
            d1_pool_run(&pool, task_attn, &ac);
            if (use_packed)
                pool_pack_x(&pool, h, x_pack, H * HD, n_tok);
            pool_gemm_packed(&pool, L->wo, h, use_packed ? x_pack : NULL, op_out, D, H * HD, n_tok);
        }

        rms_ctx rc_post = {op_out, L->post_attn_norm, op_out, x, n_tok, D, m->rms_eps};
        d1_pool_run(&pool, task_rmsnorm, &rc_post);

        rms_ctx rc_ffpre = {x, L->ffn_norm, h, NULL, n_tok, D, m->rms_eps};
        d1_pool_run(&pool, task_rmsnorm, &rc_ffpre);
        if (use_packed)
            pool_pack_x(&pool, h, x_pack, D, n_tok);

        pool_gemm_packed(&pool, L->ffn_gate, h, use_packed ? x_pack : NULL, ff_g, FF, D, n_tok);
        pool_gemm_packed(&pool, L->ffn_up, h, use_packed ? x_pack : NULL, ff_u, FF, D, n_tok);

        swiglu_ctx swc = {ff_g, ff_u, n_tok, FF};
        d1_pool_run(&pool, task_swiglu, &swc);

        if (use_packed)
            pool_pack_x(&pool, ff_g, x_pack, FF, n_tok);
        pool_gemm_packed(&pool, L->ffn_down, ff_g, use_packed ? x_pack : NULL, op_out, D, FF, n_tok);

        rms_ctx rc_ffpost = {op_out, L->post_ffn_norm, op_out, x, n_tok, D, m->rms_eps};
        d1_pool_run(&pool, task_rmsnorm, &rc_ffpost);
    }

    d1_pool_destroy(&pool);

    /* 3. Final output_norm at out_pos + sparse tied-embedding label logits */
    d1_rmsnorm_f32(x + out_pos * D, m->output_norm, h, D, m->rms_eps);
    for (size_t li = 0; li < n_labels; ++li) {
        uint32_t lid = label_ids[li] < m->n_vocab ? label_ids[li] : 0u;
        const uint16_t *row = m->tok_embd + (size_t)lid * D;
        float dot = 0.0f;
        for (size_t d = 0; d < D; ++d)
            dot += bf16_to_f32(row[d]) * h[d];
        logits_out[li] = dot;
    }

    free(x); free(h); free(op_out); free(bcx); free(bx);
    free(q); free(k); free(v); free(gate_h); free(ff_g); free(ff_u); free(x_pack); free(scores_all);
    free(rcos_full); free(rsin_full); free(rcos_swa); free(rsin_swa);
    return 0;
}
