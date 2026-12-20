/* d1_runner.h: Integrated on-CPU BF16 GGUF runner for LiquidAI d1-Omni-2B (LFM3).
 *
 * Pure C17, zero F16C dependency: BF16 weights are mmap'd zero-copy and widened on the fly
 * to FP32 registers via 16-bit left shift (AVX2 vpmovzxwd+vpslld+vfmadd231ps, SSE3
 * punpcklwd fallback, or portable scalar). */
#ifndef XKSM_D1_RUNNER_H
#define XKSM_D1_RUNNER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define D1_MAX_LAYERS 64u

typedef enum d1_simd_tier {
    D1_SIMD_SCALAR = 0,
    D1_SIMD_SSE3 = 1,
    D1_SIMD_AVX2_FMA3 = 2
} d1_simd_tier;

typedef struct d1_layer {
    int is_recr; /* 1 = shortconv, 0 = attention */
    int is_swa;  /* 1 = sliding window causal attention, 0 = full bidirectional */
    uint32_t n_head_kv;

    const float *attn_norm;      /* [n_embd] F32 */
    const float *post_attn_norm; /* [n_embd] F32 */
    const float *ffn_norm;       /* [n_embd] F32 */
    const float *post_ffn_norm;  /* [n_embd] F32 */

    const uint16_t *ffn_gate; /* [n_ff, n_embd] BF16 */
    const uint16_t *ffn_up;   /* [n_ff, n_embd] BF16 */
    const uint16_t *ffn_down; /* [n_embd, n_ff] BF16 */

    /* shortconv weights (when is_recr == 1) */
    const float *sc_conv;        /* [n_embd, l_cache] F32 */
    const uint16_t *sc_in_proj;  /* [3*n_embd, n_embd] BF16 */
    const uint16_t *sc_out_proj; /* [n_embd, n_embd] BF16 */

    /* attention weights (when is_recr == 0) */
    const uint16_t *wq;       /* [n_head*head_dim, n_embd] BF16 */
    const uint16_t *wk;       /* [n_head_kv*head_dim, n_embd] BF16 */
    const uint16_t *wv;       /* [n_head_kv*head_dim, n_embd] BF16 */
    const uint16_t *wo;       /* [n_embd, n_head*head_dim] BF16 */
    const uint16_t *wqkv_gate;/* [n_head, n_embd] BF16 */
    const float *q_norm;      /* [head_dim] F32 */
    const float *k_norm;      /* [head_dim] F32 */
} d1_layer;

typedef struct d1_model {
    int fd;
    const uint8_t *map;
    size_t map_len;
    size_t data_off;

    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t head_dim;
    uint32_t n_vocab;
    uint32_t swa_window;
    uint32_t shortconv_l_cache;
    int causal;

    float rms_eps;
    float rope_base;
    float rope_base_swa;
    float temp_noul;
    float temp_choice;
    float temp_score;

    const uint16_t *tok_embd;   /* [n_vocab, n_embd] BF16 (also tied output head) */
    const float *output_norm;   /* [n_embd] F32 */
    const float *rope_freqs;    /* [head_dim/2] F32 */

    d1_layer layers[D1_MAX_LAYERS];
} d1_model;

/* Runtime SIMD detection (zero F16C required). */
d1_simd_tier d1_simd_detect(void);
const char *d1_simd_name(void);

/* Zero-copy mmap open/close of a BF16 LFM3 d1 GGUF file. Returns 0 on success. */
int d1_open(const char *gguf_path, d1_model **out);
void d1_close(d1_model *m);

/* BF16->FP32 GEMM: Y[t, r] = sum_c W[r, c] * X[t, c]
 * W is [rows, cols] row-major BF16; X is [n_tok, cols] F32; Y is [n_tok, rows] F32. */
void d1_bf16_gemm_f32(const uint16_t *W, const float *X, float *Y,
                      size_t rows, size_t cols, size_t n_tok);

/* Explicit tier entry points for testing / oracle parity. */
void d1_bf16_gemm_scalar(const uint16_t *W, const float *X, float *Y,
                         size_t rows, size_t cols, size_t n_tok);
void d1_bf16_gemm_sse3(const uint16_t *W, const float *X, float *Y,
                       size_t rows, size_t cols, size_t n_tok);
void d1_bf16_gemm_avx2(const uint16_t *W, const float *X, float *Y,
                       size_t rows, size_t cols, size_t n_tok);
void d1_bf16_gemm_avx2_strided(const uint16_t *W, const float *X, float *Y,
                               size_t rows, size_t cols, size_t n_tok, size_t y_stride);

/* BLIS-style 6x16 outer-product packed AVX2+FMA3 BF16 GEMM (ZERO F16C):
 * X_pack layout: for each k0 = kb * 128 (klen = min(128, cols - k0)),
 *   n_tg = (n_tok + 5) / 6 contiguous [klen x 6] blocks at offset k0 * n_tg * 6.
 * Eliminates 4 KiB L1d set aliasing and reduces DRAM W traffic to 1.0x. */
#define D1_GEMM_KC 256u
#define D1_GEMM_MR 6u
void d1_pack_x_slice(const float *X, float *X_pack, size_t cols, size_t n_tok,
                     size_t tg_begin, size_t tg_end);
void d1_bf16_gemm_avx2_packed(const uint16_t *W, const float *X_pack, float *Y,
                              size_t rows, size_t cols, size_t n_tok, size_t y_stride);

/* Branchless AVX2+FMA3 masked softmax (replaces -FLT_MAX with 0, multiplies by extra_scale). */
void d1_softmax_masked_f32(float *scores, size_t n, float smax, float extra_scale);

/* RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i] */
void d1_rmsnorm_f32(const float *x, const float *w, float *out, size_t n, float eps);

/* SwiGLU elementwise: out[i] = silu(gate[i]) * up[i] */
void d1_swiglu_f32(const float *gate, const float *up, float *out, size_t n);
float d1_dot_f32(const float *a, const float *b, size_t n);
void d1_axpy_f32(float *dst, const float *src, float alpha, size_t n);

/* Multi-threaded BF16->FP32 GEMM (splits output rows across n_threads). */
void d1_bf16_gemm_mt(const uint16_t *W, const float *X, float *Y,
                     size_t rows, size_t cols, size_t n_tok, int n_threads);

/* Run full 24-layer LFM3 non-causal forward on token_ids[0..n_tok) with optional
 * attn_scope[0..n_tok) (NULL = all 0). Computes tied output logits ONLY for the
 * requested label_ids[0..n_labels) at position out_pos (typically n_tok - 1).
 * Returns 0 on success. */
int d1_forward_labels(const d1_model *m, const uint32_t *token_ids, const int32_t *attn_scope,
                      size_t n_tok, size_t out_pos, const uint32_t *label_ids, size_t n_labels,
                      float *logits_out, int n_threads);

typedef struct d1_tok d1_tok;

/* Load GPT-2 byte-level BPE tokenizer directly from an open d1_model's GGUF mmap. */
int d1_tok_open(const d1_model *m, d1_tok **out);
void d1_tok_close(d1_tok *t);

/* Look up an exact token string (already in GPT-2 byte-encoded form or special token).
 * Returns token id or UINT32_MAX if absent. */
uint32_t d1_tok_id(const d1_tok *t, const char *s, size_t len);

/* Encode UTF-8 text (with special-token recognition when parse_special != 0) into out_ids.
 * Returns number of tokens written (<= cap), or -1 on error. */
int d1_tok_encode(const d1_tok *t, const char *text, size_t len, int parse_special,
                  uint32_t *out_ids, size_t cap);

/* High-level d1 decision API (matches llama.cpp /v1/systemone prompt & temperature 3.38298):
 *   - d1_decide_noul: returns P(yes) in [0, 1] via temp_noul softmax over {yes/Yes/YES} vs {no/No/NO}.
 *   - d1_decide_choice: returns calibrated probabilities over n_opts choices (A..Z). */
int d1_decide_noul(const d1_model *m, const d1_tok *t, const char *state, const char *instructions,
                   float *p_yes_out, int n_threads);
int d1_decide_choice(const d1_model *m, const d1_tok *t, const char *state, const char *instructions,
                     const char *const *keys, const char *const *descs, size_t n_opts,
                     float *probs_out, int n_threads);

#ifdef __cplusplus
}
#endif

#endif /* XKSM_D1_RUNNER_H */
