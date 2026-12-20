/* d1_gguf.c: Zero-copy mmap BF16 GGUF v3 loader for LiquidAI d1-Omni-2B (LFM3). */
#define _POSIX_C_SOURCE 200809L
#include "d1_runner.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *p, *e;
    int bad;
} rd;

static uint64_t rd_u(rd *r, int n)
{
    uint64_t v = 0;
    if (r->p + n > r->e) {
        r->bad = 1;
        return 0;
    }
    for (int i = 0; i < n; ++i)
        v |= (uint64_t)r->p[i] << (8 * i);
    r->p += n;
    return v;
}

static float rd_f32(rd *r)
{
    uint32_t w = (uint32_t)rd_u(r, 4);
    float f;
    memcpy(&f, &w, 4);
    return f;
}

static const int k_vsz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static void skip_val(rd *r, uint32_t ty)
{
    if (ty == 8u) {
        uint64_t l = rd_u(r, 8);
        if (l > (uint64_t)(r->e - r->p))
            r->bad = 1;
        else
            r->p += l;
        return;
    }
    if (ty == 9u) {
        uint32_t at = (uint32_t)rd_u(r, 4);
        uint64_t n = rd_u(r, 8);
        for (uint64_t i = 0; i < n && !r->bad; ++i)
            skip_val(r, at);
        return;
    }
    if (ty > 12u) {
        r->bad = 1;
        return;
    }
    (void)rd_u(r, k_vsz[ty]);
}

static int key_eq(const char *k, size_t kl, const char *lit)
{
    size_t n = strlen(lit);
    return kl == n && memcmp(k, lit, n) == 0;
}

static int bind_tensor(d1_model *m, const char *name, size_t nl, uint32_t ty, const uint8_t *ptr)
{
    char buf[96];
    if (nl >= sizeof buf)
        return 0;
    memcpy(buf, name, nl);
    buf[nl] = '\0';

    if (!strcmp(buf, "token_embd.weight") && ty == 30u) {
        m->tok_embd = (const uint16_t *)ptr;
        return 1;
    }
    if (!strcmp(buf, "output_norm.weight") && ty == 0u) {
        m->output_norm = (const float *)ptr;
        return 1;
    }
    if (!strcmp(buf, "rope_freqs.weight") && ty == 0u) {
        m->rope_freqs = (const float *)ptr;
        return 1;
    }
    if (strncmp(buf, "blk.", 4) != 0)
        return 0;

    char *end = NULL;
    unsigned long il = strtoul(buf + 4, &end, 10);
    if (!end || *end != '.' || il >= m->n_layer)
        return 0;
    const char *suf = end + 1;
    d1_layer *L = &m->layers[il];

    if (!strcmp(suf, "attn_norm.weight") && ty == 0u) L->attn_norm = (const float *)ptr;
    else if (!strcmp(suf, "post_attention_norm.weight") && ty == 0u) L->post_attn_norm = (const float *)ptr;
    else if (!strcmp(suf, "ffn_norm.weight") && ty == 0u) L->ffn_norm = (const float *)ptr;
    else if (!strcmp(suf, "post_ffw_norm.weight") && ty == 0u) L->post_ffn_norm = (const float *)ptr;
    else if (!strcmp(suf, "ffn_gate.weight") && ty == 30u) L->ffn_gate = (const uint16_t *)ptr;
    else if (!strcmp(suf, "ffn_up.weight") && ty == 30u) L->ffn_up = (const uint16_t *)ptr;
    else if (!strcmp(suf, "ffn_down.weight") && ty == 30u) L->ffn_down = (const uint16_t *)ptr;
    else if (!strcmp(suf, "shortconv.conv.weight") && ty == 0u) L->sc_conv = (const float *)ptr;
    else if (!strcmp(suf, "shortconv.in_proj.weight") && ty == 30u) L->sc_in_proj = (const uint16_t *)ptr;
    else if (!strcmp(suf, "shortconv.out_proj.weight") && ty == 30u) L->sc_out_proj = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_q.weight") && ty == 30u) L->wq = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_k.weight") && ty == 30u) L->wk = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_v.weight") && ty == 30u) L->wv = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_output.weight") && ty == 30u) L->wo = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_gate.weight") && ty == 30u) L->wqkv_gate = (const uint16_t *)ptr;
    else if (!strcmp(suf, "attn_q_norm.weight") && ty == 0u) L->q_norm = (const float *)ptr;
    else if (!strcmp(suf, "attn_k_norm.weight") && ty == 0u) L->k_norm = (const float *)ptr;
    else return 0;
    return 1;
}

int d1_open(const char *gguf_path, d1_model **out)
{
    if (!gguf_path || !out)
        return -1;
    *out = NULL;
    int fd = open(gguf_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
        close(fd);
        return -1;
    }
    const uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -1;
    }
    d1_model *m = calloc(1, sizeof *m);
    if (!m) {
        munmap((void *)map, (size_t)st.st_size);
        close(fd);
        return -1;
    }
    m->fd = fd;
    m->map = map;
    m->map_len = (size_t)st.st_size;
    m->rms_eps = 1e-5f;
    m->rope_base = 1000000.0f;
    m->rope_base_swa = 10000.0f;
    m->temp_noul = 1.0f;
    m->temp_choice = 1.0f;
    m->temp_score = 1.0f;
    m->causal = 1;

    rd r = {map, map + m->map_len, 0};
    if (memcmp(map, "GGUF", 4) != 0)
        goto fail;
    r.p += 4;
    uint32_t ver = (uint32_t)rd_u(&r, 4);
    if (ver < 2u || ver > 3u)
        goto fail;
    uint64_t n_tensors = rd_u(&r, 8);
    uint64_t n_kv = rd_u(&r, 8);
    uint64_t align = 32ull;

    for (uint64_t i = 0; i < n_kv && !r.bad; ++i) {
        uint64_t kl = rd_u(&r, 8);
        if (kl > (uint64_t)(r.e - r.p)) { r.bad = 1; break; }
        const char *k = (const char *)r.p;
        r.p += kl;
        uint32_t ty = (uint32_t)rd_u(&r, 4);

        if (key_eq(k, kl, "general.alignment") && ty == 4u) align = rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.block_count") && ty == 4u) m->n_layer = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.embedding_length") && ty == 4u) m->n_embd = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.feed_forward_length") && ty == 4u) m->n_ff = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.attention.head_count") && ty == 4u) m->n_head = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.attention.key_length") && ty == 4u) m->head_dim = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.attention.sliding_window") && ty == 4u) m->swa_window = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.shortconv.l_cache") && ty == 4u) m->shortconv_l_cache = (uint32_t)rd_u(&r, 4);
        else if (key_eq(k, kl, "lfm3.attention.causal") && ty == 7u) m->causal = (int)rd_u(&r, 1);
        else if (key_eq(k, kl, "lfm3.attention.layer_norm_rms_epsilon") && ty == 6u) m->rms_eps = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.rope.freq_base") && ty == 6u) m->rope_base = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.rope.freq_base_swa") && ty == 6u) m->rope_base_swa = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.decision.temperature.noul") && ty == 6u) m->temp_noul = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.decision.temperature.choice") && ty == 6u) m->temp_choice = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.decision.temperature.score") && ty == 6u) m->temp_score = rd_f32(&r);
        else if (key_eq(k, kl, "lfm3.attention.head_count_kv") && ty == 9u) {
            uint32_t at = (uint32_t)rd_u(&r, 4);
            uint64_t n = rd_u(&r, 8);
            for (uint64_t j = 0; j < n && !r.bad; ++j) {
                uint32_t v = (uint32_t)rd_u(&r, k_vsz[at]);
                if (j < D1_MAX_LAYERS) {
                    m->layers[j].n_head_kv = v;
                    m->layers[j].is_recr = (v == 0u);
                }
            }
        } else if (key_eq(k, kl, "lfm3.attention.sliding_window_pattern") && ty == 9u) {
            uint32_t at = (uint32_t)rd_u(&r, 4);
            uint64_t n = rd_u(&r, 8);
            for (uint64_t j = 0; j < n && !r.bad; ++j) {
                uint32_t v = (uint32_t)rd_u(&r, k_vsz[at]);
                if (j < D1_MAX_LAYERS)
                    m->layers[j].is_swa = (v != 0u);
            }
        } else {
            skip_val(&r, ty);
        }
    }
    if (r.bad || m->n_layer == 0 || m->n_layer > D1_MAX_LAYERS)
        goto fail;

    /* Pass 1 over tensor descriptors to find data_off, then bind pointers. */
    const uint8_t *td_start = r.p;
    for (uint64_t i = 0; i < n_tensors && !r.bad; ++i) {
        uint64_t nl = rd_u(&r, 8);
        if (nl > (uint64_t)(r.e - r.p)) { r.bad = 1; break; }
        r.p += nl;
        uint32_t nd = (uint32_t)rd_u(&r, 4);
        if (nd > 4u) { r.bad = 1; break; }
        for (uint32_t d = 0; d < nd; ++d)
            (void)rd_u(&r, 8);
        (void)rd_u(&r, 4);
        (void)rd_u(&r, 8);
    }
    if (r.bad)
        goto fail;
    m->data_off = ((size_t)(r.p - map) + (size_t)align - 1u) / (size_t)align * (size_t)align;

    rd r2 = {td_start, r.e, 0};
    for (uint64_t i = 0; i < n_tensors && !r2.bad; ++i) {
        uint64_t nl = rd_u(&r2, 8);
        const char *name = (const char *)r2.p;
        r2.p += nl;
        uint32_t nd = (uint32_t)rd_u(&r2, 4);
        uint64_t dims[4] = {0};
        for (uint32_t d = 0; d < nd; ++d)
            dims[d] = rd_u(&r2, 8);
        uint32_t ty = (uint32_t)rd_u(&r2, 4);
        uint64_t off = rd_u(&r2, 8);
        if (m->data_off + off >= m->map_len)
            goto fail;
        if (nl == 17u && memcmp(name, "token_embd.weight", 17) == 0 && nd == 2u)
            m->n_vocab = (uint32_t)dims[1];
        (void)bind_tensor(m, name, (size_t)nl, ty, map + m->data_off + off);
    }

    if (!m->tok_embd || !m->output_norm)
        goto fail;
    for (uint32_t il = 0; il < m->n_layer; ++il) {
        const d1_layer *L = &m->layers[il];
        if (!L->attn_norm || !L->post_attn_norm || !L->ffn_norm || !L->post_ffn_norm ||
            !L->ffn_gate || !L->ffn_up || !L->ffn_down)
            goto fail;
        if (L->is_recr) {
            if (!L->sc_conv || !L->sc_in_proj || !L->sc_out_proj)
                goto fail;
        } else {
            if (!L->wq || !L->wk || !L->wv || !L->wo || !L->wqkv_gate || !L->q_norm || !L->k_norm)
                goto fail;
        }
    }

    *out = m;
    return 0;

fail:
    d1_close(m);
    return -1;
}

void d1_close(d1_model *m)
{
    if (!m)
        return;
    if (m->map && m->map != MAP_FAILED)
        munmap((void *)m->map, m->map_len);
    if (m->fd >= 0)
        close(m->fd);
    free(m);
}
