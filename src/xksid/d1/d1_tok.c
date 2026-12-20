/* d1_tok.c: Zero-dependency GPT-2 byte-level BPE tokenizer + d1 decision prompt/readout
 * loaded directly from the mmap'd GGUF (tokenizer.ggml.tokens + merges + token_type). */
#define _POSIX_C_SOURCE 200809L
#include "d1_runner.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *p;
    uint32_t len;
} str_view;

typedef struct {
    uint64_t h;
    uint32_t id; /* 0 = empty, else id + 1 */
} vslot;

typedef struct {
    uint64_t h;
    uint32_t rank; /* 0 = empty, else rank + 1 */
    const char *p;
    uint32_t len;
} mslot;

typedef struct {
    const char *p;
    uint32_t len;
    uint32_t id;
} special_tok;

struct d1_tok {
    str_view *vocab;
    uint32_t n_vocab;
    vslot *vtab;
    uint32_t vmask;
    mslot *mtab;
    uint32_t mmask;
    special_tok *specials;
    uint32_t n_specials;
    uint64_t spec_first[4]; /* 256-bit branchless first-byte bitmap for special tokens */
    char b2u[256][4];
    uint8_t b2u_len[256];
};

static inline uint64_t fnv64(const char *s, size_t n)
{
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i)
        h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
    return h ? h : 1ull;
}

static void encode_utf8(uint32_t cp, char out[4], uint8_t *len)
{
    if (cp < 0x80u) {
        out[0] = (char)cp;
        *len = 1;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        *len = 2;
    } else {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        *len = 3;
    }
}

/* Standard GPT-2 byte-to-unicode table (bytes_to_unicode in OpenAI / HF tokenizers). */
static void init_b2u(struct d1_tok *t)
{
    int direct[256] = {0};
    for (int b = '!'; b <= '~'; ++b) direct[b] = 1;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = 1;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = 1;
    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : (256u + n++);
        encode_utf8(cp, t->b2u[b], &t->b2u_len[b]);
    }
}

static int cmp_spec_desc(const void *a, const void *b)
{
    const special_tok *x = a, *y = b;
    return x->len > y->len ? -1 : (x->len < y->len ? 1 : 0);
}

typedef struct {
    const uint8_t *p, *e;
    int bad;
} grd;

static uint64_t gu(grd *r, int n)
{
    uint64_t v = 0;
    if (r->p + n > r->e) { r->bad = 1; return 0; }
    for (int i = 0; i < n; ++i)
        v |= (uint64_t)r->p[i] << (8 * i);
    r->p += n;
    return v;
}

static const int k_gsz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static void gskip(grd *r, uint32_t ty)
{
    if (ty == 8u) {
        uint64_t l = gu(r, 8);
        if (l > (uint64_t)(r->e - r->p)) r->bad = 1; else r->p += l;
        return;
    }
    if (ty == 9u) {
        uint32_t at = (uint32_t)gu(r, 4);
        uint64_t n = gu(r, 8);
        for (uint64_t i = 0; i < n && !r->bad; ++i)
            gskip(r, at);
        return;
    }
    if (ty > 12u) { r->bad = 1; return; }
    (void)gu(r, k_gsz[ty]);
}

static int keq(const char *k, size_t kl, const char *lit)
{
    size_t n = strlen(lit);
    return kl == n && memcmp(k, lit, n) == 0;
}

uint32_t d1_tok_id(const d1_tok *t, const char *s, size_t len)
{
    if (!t || !s || !t->vtab)
        return UINT32_MAX;
    uint64_t h = fnv64(s, len);
    uint32_t idx = (uint32_t)h & t->vmask;
    while (t->vtab[idx].id != 0u) {
        uint32_t id = t->vtab[idx].id - 1u;
        if (t->vtab[idx].h == h && t->vocab[id].len == len &&
            memcmp(t->vocab[id].p, s, len) == 0)
            return id;
        idx = (idx + 1u) & t->vmask;
    }
    return UINT32_MAX;
}

static uint32_t merge_rank(const d1_tok *t, const char *a, size_t al, const char *b, size_t bl)
{
    if (!t->mtab || al + 1u + bl > 512u)
        return UINT32_MAX;
    char buf[520];
    memcpy(buf, a, al);
    buf[al] = ' ';
    memcpy(buf + al + 1u, b, bl);
    size_t tot = al + 1u + bl;
    uint64_t h = fnv64(buf, tot);
    uint32_t idx = (uint32_t)h & t->mmask;
    while (t->mtab[idx].rank != 0u) {
        if (t->mtab[idx].h == h && t->mtab[idx].len == tot &&
            memcmp(t->mtab[idx].p, buf, tot) == 0)
            return t->mtab[idx].rank - 1u;
        idx = (idx + 1u) & t->mmask;
    }
    return UINT32_MAX;
}

int d1_tok_open(const d1_model *m, d1_tok **out)
{
    if (!m || !m->map || !out)
        return -1;
    *out = NULL;
    d1_tok *t = calloc(1, sizeof *t);
    if (!t)
        return -1;
    init_b2u(t);

    grd r = {m->map + 8, m->map + m->map_len, 0};
    (void)gu(&r, 8); /* n_tensors */
    uint64_t n_kv = gu(&r, 8);

    const uint8_t *ttype_ptr = NULL;
    uint64_t ttype_n = 0;

    for (uint64_t i = 0; i < n_kv && !r.bad; ++i) {
        uint64_t kl = gu(&r, 8);
        if (kl > (uint64_t)(r.e - r.p)) { r.bad = 1; break; }
        const char *k = (const char *)r.p;
        r.p += kl;
        uint32_t ty = (uint32_t)gu(&r, 4);

        if (keq(k, kl, "tokenizer.ggml.tokens") && ty == 9u) {
            uint32_t at = (uint32_t)gu(&r, 4);
            uint64_t n = gu(&r, 8);
            if (at != 8u || n == 0 || n > 2000000ull) { r.bad = 1; break; }
            t->n_vocab = (uint32_t)n;
            t->vocab = calloc(n, sizeof *t->vocab);
            uint32_t cap = 1u;
            while (cap < (uint32_t)(n * 2u)) cap <<= 1;
            t->vmask = cap - 1u;
            t->vtab = calloc(cap, sizeof *t->vtab);
            if (!t->vocab || !t->vtab) { r.bad = 1; break; }
            for (uint64_t j = 0; j < n && !r.bad; ++j) {
                uint64_t sl = gu(&r, 8);
                if (sl > (uint64_t)(r.e - r.p)) { r.bad = 1; break; }
                t->vocab[j].p = (const char *)r.p;
                t->vocab[j].len = (uint32_t)sl;
                r.p += sl;
                uint64_t h = fnv64(t->vocab[j].p, (size_t)sl);
                uint32_t idx = (uint32_t)h & t->vmask;
                while (t->vtab[idx].id != 0u)
                    idx = (idx + 1u) & t->vmask;
                t->vtab[idx].h = h;
                t->vtab[idx].id = (uint32_t)j + 1u;
            }
        } else if (keq(k, kl, "tokenizer.ggml.merges") && ty == 9u) {
            uint32_t at = (uint32_t)gu(&r, 4);
            uint64_t n = gu(&r, 8);
            if (at != 8u || n > 4000000ull) { r.bad = 1; break; }
            uint32_t cap = 1u;
            while (cap < (uint32_t)(n * 2u)) cap <<= 1;
            t->mmask = cap - 1u;
            t->mtab = calloc(cap, sizeof *t->mtab);
            if (!t->mtab) { r.bad = 1; break; }
            for (uint64_t j = 0; j < n && !r.bad; ++j) {
                uint64_t sl = gu(&r, 8);
                if (sl > (uint64_t)(r.e - r.p)) { r.bad = 1; break; }
                const char *sp = (const char *)r.p;
                r.p += sl;
                uint64_t h = fnv64(sp, (size_t)sl);
                uint32_t idx = (uint32_t)h & t->mmask;
                while (t->mtab[idx].rank != 0u)
                    idx = (idx + 1u) & t->mmask;
                t->mtab[idx] = (mslot){h, (uint32_t)j + 1u, sp, (uint32_t)sl};
            }
        } else if (keq(k, kl, "tokenizer.ggml.token_type") && ty == 9u) {
            uint32_t at = (uint32_t)gu(&r, 4);
            uint64_t n = gu(&r, 8);
            if (at == 5u && n * 4ull <= (uint64_t)(r.e - r.p)) {
                ttype_ptr = r.p;
                ttype_n = n;
                r.p += n * 4ull;
            } else {
                for (uint64_t j = 0; j < n && !r.bad; ++j)
                    gskip(&r, at);
            }
        } else {
            gskip(&r, ty);
        }
    }
    if (r.bad || !t->vocab) {
        d1_tok_close(t);
        return -1;
    }

    /* Collect special/control (type == 3) and user-defined (type == 4, e.g. <think>)
     * tokens sorted longest-first, indexed by a 256-bit first-byte bitmap. */
    if (ttype_ptr && ttype_n == t->n_vocab) {
        uint32_t ns = 0;
        for (uint32_t j = 0; j < t->n_vocab; ++j) {
            int32_t tp;
            memcpy(&tp, ttype_ptr + (size_t)j * 4u, 4);
            if ((tp == 3 || tp == 4) && t->vocab[j].len >= 2u)
                ++ns;
        }
        if (ns > 0) {
            t->specials = malloc(ns * sizeof *t->specials);
            if (t->specials) {
                uint32_t w = 0;
                for (uint32_t j = 0; j < t->n_vocab; ++j) {
                    int32_t tp;
                    memcpy(&tp, ttype_ptr + (size_t)j * 4u, 4);
                    if ((tp == 3 || tp == 4) && t->vocab[j].len >= 2u) {
                        uint8_t fb = (uint8_t)t->vocab[j].p[0];
                        t->spec_first[fb >> 6] |= 1ull << (fb & 63u);
                        t->specials[w++] = (special_tok){t->vocab[j].p, t->vocab[j].len, j};
                    }
                }
                t->n_specials = w;
                qsort(t->specials, w, sizeof *t->specials, cmp_spec_desc);
            }
        }
    }

    *out = t;
    return 0;
}

void d1_tok_close(d1_tok *t)
{
    if (!t)
        return;
    free(t->vocab);
    free(t->vtab);
    free(t->mtab);
    free(t->specials);
    free(t);
}

/* BPE-encode one pre-tokenized piece (already converted to GPT-2 byte-unicode UTF-8). */
static size_t bpe_piece(const d1_tok *t, const char *piece, size_t plen,
                        uint32_t *out, size_t cap)
{
    if (!plen || !cap)
        return 0;
    /* Fast path: lfm2 ignore_merges=true -> exact vocab match for the whole piece */
    uint32_t whole = d1_tok_id(t, piece, plen);
    if (whole != UINT32_MAX) {
        out[0] = whole;
        return 1u;
    }
    /* Split into UTF-8 codepoints (each GPT-2 byte-encoded symbol is 1 codepoint) */
    size_t max_s = plen;
    uint32_t *off = malloc((max_s + 1u) * sizeof *off);
    uint32_t *len = malloc(max_s * sizeof *len);
    if (!off || !len) { free(off); free(len); return 0; }
    size_t n = 0;
    for (size_t i = 0; i < plen; ) {
        unsigned char c = (unsigned char)piece[i];
        size_t cl = (c < 0x80u) ? 1u : ((c & 0xE0u) == 0xC0u) ? 2u : 3u;
        if (i + cl > plen) cl = plen - i;
        off[n] = (uint32_t)i;
        len[n] = (uint32_t)cl;
        ++n;
        i += cl;
    }
    while (n > 1u) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = SIZE_MAX;
        for (size_t i = 0; i + 1u < n; ++i) {
            uint32_t rk = merge_rank(t, piece + off[i], len[i], piece + off[i + 1u], len[i + 1u]);
            if (rk < best_rank) {
                best_rank = rk;
                best_i = i;
            }
        }
        if (best_i == SIZE_MAX)
            break;
        len[best_i] += len[best_i + 1u];
        for (size_t i = best_i + 1u; i + 1u < n; ++i) {
            off[i] = off[i + 1u];
            len[i] = len[i + 1u];
        }
        --n;
    }
    size_t w = 0;
    for (size_t i = 0; i < n && w < cap; ++i) {
        uint32_t id = d1_tok_id(t, piece + off[i], len[i]);
        if (id != UINT32_MAX)
            out[w++] = id;
    }
    free(off);
    free(len);
    return w;
}

enum {
    C_LET = 1u,
    C_DIG = 2u,
    C_NL  = 4u,
    C_WS  = 8u,
    C_OTH = 16u
};

/* Branchless ASCII byte class LUT + UTF-8 codepoint classifier for Llama3/LFM2 pre-tokenizer. */
static inline uint8_t cp_class(const char *s, size_t n, size_t i, size_t *step_out)
{
    static const uint8_t k_ascii[128] = {
        16,16,16,16,16,16,16,16, 16, 8, 4, 8, 8, 4,16,16,
        16,16,16,16,16,16,16,16, 16,16,16,16,16,16,16,16,
         8,16,16,16,16,16,16,16, 16,16,16,16,16,16,16,16,
         2, 2, 2, 2, 2, 2, 2, 2,  2, 2,16,16,16,16,16,16,
        16, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1,16,16,16,16,16,
        16, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1,  1, 1, 1,16,16,16,16,16,
    };
    unsigned char b = (unsigned char)s[i];
    if (b < 0x80u) {
        *step_out = 1u;
        return k_ascii[b];
    }
    size_t sl = ((b & 0xE0u) == 0xC0u) ? 2u :
                ((b & 0xF0u) == 0xE0u) ? 3u :
                ((b & 0xF8u) == 0xF0u) ? 4u : 1u;
    if (i + sl > n) sl = n - i;
    *step_out = sl;
    uint32_t cp = b;
    if (sl == 2u) cp = ((uint32_t)(b & 0x1Fu) << 6) | ((uint8_t)s[i + 1u] & 0x3Fu);
    else if (sl == 3u) cp = ((uint32_t)(b & 0x0Fu) << 12) | ((uint32_t)((uint8_t)s[i + 1u] & 0x3Fu) << 6) | ((uint8_t)s[i + 2u] & 0x3Fu);
    else if (sl == 4u) cp = ((uint32_t)(b & 0x07u) << 18) | ((uint32_t)((uint8_t)s[i + 1u] & 0x3Fu) << 12) | ((uint32_t)((uint8_t)s[i + 2u] & 0x3Fu) << 6) | ((uint8_t)s[i + 3u] & 0x3Fu);
    if (cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u)
        return C_WS;
    if ((cp >= 0x200Bu && cp <= 0x27BFu) || (cp >= 0x3001u && cp <= 0x303Fu) || cp < 0x00C0u)
        return C_OTH;
    return C_LET;
}

/* Exact LLAMA_VOCAB_PRE_TYPE_LLAMA3 / LFM2 pre-tokenizer regex:
 * (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
 * | [^\r\n\p{L}\p{N}]?\p{L}+
 * | \p{N}{1,3}
 * |  ?[^\s\p{L}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+ */
static size_t encode_plain(const d1_tok *t, const char *s, size_t n, uint32_t *out, size_t cap)
{
    size_t w = 0, i = 0;
    char ubuf[2048];
    while (i < n && w < cap) {
        size_t start = i, st0 = 1u;
        uint8_t c0 = cp_class(s, n, i, &st0);
        int matched = 0;

        /* 1. English contractions: 's 't 're 've 'm 'll 'd */
        if (s[i] == '\'' && i + 1u < n) {
            unsigned char a = (unsigned char)s[i + 1u] | 0x20u;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                i += 2u;
                matched = 1;
            } else if (i + 2u < n) {
                unsigned char b = (unsigned char)s[i + 2u] | 0x20u;
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    i += 3u;
                    matched = 1;
                }
            }
        }

        /* 2. [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (!matched) {
            if (c0 == C_LET) {
                i += st0;
                while (i < n) {
                    size_t st = 1u;
                    if (cp_class(s, n, i, &st) != C_LET) break;
                    i += st;
                }
                matched = 1;
            } else if ((c0 & (C_NL | C_LET | C_DIG)) == 0u && i + st0 < n) {
                size_t st1 = 1u;
                if (cp_class(s, n, i + st0, &st1) == C_LET) {
                    i += st0 + st1;
                    while (i < n) {
                        size_t st = 1u;
                        if (cp_class(s, n, i, &st) != C_LET) break;
                        i += st;
                    }
                    matched = 1;
                }
            }
        }

        /* 3. \p{N}{1,3} */
        if (!matched && c0 == C_DIG) {
            size_t d = 0;
            while (i < n && d < 3u) {
                size_t st = 1u;
                if (cp_class(s, n, i, &st) != C_DIG) break;
                i += st;
                ++d;
            }
            matched = 1;
        }

        /* 4.  ?[^\s\p{L}\p{N}]+[\r\n]* */
        if (!matched) {
            size_t p = i;
            if (s[p] == ' ' && p + 1u < n) {
                size_t st1 = 1u;
                if (cp_class(s, n, p + 1u, &st1) == C_OTH)
                    p += 1u;
            }
            size_t stp = 1u;
            if (p < n && cp_class(s, n, p, &stp) == C_OTH) {
                i = p + stp;
                while (i < n) {
                    size_t st = 1u;
                    if (cp_class(s, n, i, &st) != C_OTH) break;
                    i += st;
                }
                while (i < n && (s[i] == '\r' || s[i] == '\n'))
                    ++i;
                matched = 1;
            }
        }

        /* 5/6/7. \s*[\r\n]+ | \s+(?!\S) | \s+ */
        if (!matched) {
            size_t p = i, last_nl = i, prev_ws = i;
            while (p < n) {
                size_t st = 1u;
                uint8_t cp = cp_class(s, n, p, &st);
                if (cp == C_NL) {
                    p += st;
                    last_nl = p;
                } else if (cp == C_WS) {
                    prev_ws = p;
                    p += st;
                } else {
                    break;
                }
            }
            if (last_nl > i) {
                i = last_nl;
            } else if (p > i) {
                /* \s+(?!\S): keep final whitespace char for next token if non-ws follows */
                i = (p < n && prev_ws > i) ? prev_ws : p;
            } else {
                i += st0;
            }
        }

        size_t clen = i - start;
        if (clen > 512u) clen = 512u;
        size_t ulen = 0;
        for (size_t k = 0; k < clen && ulen + 4u < sizeof ubuf; ++k) {
            uint8_t b = (uint8_t)s[start + k];
            memcpy(ubuf + ulen, t->b2u[b], t->b2u_len[b]);
            ulen += t->b2u_len[b];
        }
        w += bpe_piece(t, ubuf, ulen, out + w, cap - w);
    }
    return w;
}

int d1_tok_encode(const d1_tok *t, const char *text, size_t len, int parse_special,
                  uint32_t *out_ids, size_t cap)
{
    if (!t || !text || !out_ids || !cap)
        return -1;
    size_t w = 0, pos = 0;
    while (pos < len && w < cap) {
        if (parse_special && t->n_specials > 0) {
            /* Scan forward using 256-bit branchless first-byte bitmap */
            size_t best_pos = len;
            uint32_t best_idx = UINT32_MAX;
            for (size_t i = pos; i < len && best_idx == UINT32_MAX; ++i) {
                uint8_t fb = (uint8_t)text[i];
                if (((t->spec_first[fb >> 6] >> (fb & 63u)) & 1ull) == 0ull)
                    continue;
                for (uint32_t s = 0; s < t->n_specials; ++s) {
                    if (i + t->specials[s].len <= len &&
                        memcmp(text + i, t->specials[s].p, t->specials[s].len) == 0) {
                        best_pos = i;
                        best_idx = s;
                        break;
                    }
                }
            }
            if (best_pos > pos)
                w += encode_plain(t, text + pos, best_pos - pos, out_ids + w, cap - w);
            if (best_idx != UINT32_MAX && w < cap) {
                out_ids[w++] = t->specials[best_idx].id;
                pos = best_pos + t->specials[best_idx].len;
            } else {
                pos = best_pos;
            }
        } else {
            w += encode_plain(t, text + pos, len - pos, out_ids + w, cap - w);
            pos = len;
        }
    }
    return (int)w;
}

int d1_decide_noul(const d1_model *m, const d1_tok *t, const char *state, const char *instructions,
                   float *p_yes_out, int n_threads)
{
    if (!m || !t || !state || !instructions || !p_yes_out)
        return -1;
    /* Exact d1 systemone prompt layout matching llama.cpp server-decision.cpp */
    size_t bufsz = strlen(state) + strlen(instructions) + 512u;
    char *prompt = malloc(bufsz);
    if (!prompt)
        return -1;
    int pn = snprintf(prompt, bufsz,
                      "<|startoftext|><|im_start|>user\n%s\n\n\nQUESTION:\n%s"
                      "\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                      state, instructions);
    if (pn <= 0 || (size_t)pn >= bufsz) { free(prompt); return -1; }

    uint32_t *toks = malloc(8192u * sizeof *toks);
    if (!toks) { free(prompt); return -1; }
    int nt = d1_tok_encode(t, prompt, (size_t)pn, 1, toks, 8192u);
    free(prompt);
    if (nt <= 0) { free(toks); return -1; }

    /* Label groups: yes/Yes/YES vs no/No/NO */
    const char *y_forms[3] = {"yes", "Yes", "YES"};
    const char *n_forms[3] = {"no", "No", "NO"};
    uint32_t lids[6];
    size_t ny = 0, nn = 0;
    for (int i = 0; i < 3; ++i) {
        uint32_t id = d1_tok_id(t, y_forms[i], strlen(y_forms[i]));
        if (id != UINT32_MAX) lids[ny++] = id;
    }
    for (int i = 0; i < 3; ++i) {
        uint32_t id = d1_tok_id(t, n_forms[i], strlen(n_forms[i]));
        if (id != UINT32_MAX) lids[ny + nn++] = id;
    }
    if (ny == 0 || nn == 0) { free(toks); return -1; }

    float logits[6] = {0};
    int rc = d1_forward_labels(m, toks, NULL, (size_t)nt, (size_t)nt - 1u, lids, ny + nn, logits, n_threads);
    free(toks);
    if (rc != 0)
        return -1;

    float ly = logits[0], ln = logits[ny];
    for (size_t i = 1; i < ny; ++i) if (logits[i] > ly) ly = logits[i];
    for (size_t i = 1; i < nn; ++i) if (logits[ny + i] > ln) ln = logits[ny + i];
    float temp = m->temp_noul > 0.0f ? m->temp_noul : 1.0f;
    float diff = (ly - ln) / temp;
    *p_yes_out = 1.0f / (1.0f + expf(-diff));
    return 0;
}

int d1_decide_choice(const d1_model *m, const d1_tok *t, const char *state, const char *instructions,
                     const char *const *keys, const char *const *descs, size_t n_opts,
                     float *probs_out, int n_threads)
{
    if (!m || !t || !state || !instructions || !keys || !probs_out || n_opts < 2u || n_opts > 26u)
        return -1;
    size_t bufsz = strlen(state) + strlen(instructions) + n_opts * 256u + 512u;
    char *prompt = malloc(bufsz);
    if (!prompt)
        return -1;
    size_t off = (size_t)snprintf(prompt, bufsz,
                                  "<|startoftext|><|im_start|>user\n%s\n\n\nQUESTION:\n%s\n\nOptions:\n",
                                  state, instructions);
    uint32_t lids[26];
    for (size_t i = 0; i < n_opts; ++i) {
        char letter[2] = {(char)('A' + i), '\0'};
        lids[i] = d1_tok_id(t, letter, 1u);
        if (lids[i] == UINT32_MAX) { free(prompt); return -1; }
        off += (size_t)snprintf(prompt + off, bufsz - off, "%s %s%s",
                                letter, (descs && descs[i]) ? descs[i] : keys[i],
                                (i + 1u < n_opts) ? "\n" : "");
    }
    off += (size_t)snprintf(prompt + off, bufsz - off,
                            "\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n<think></think>");

    uint32_t *toks = malloc(8192u * sizeof *toks);
    if (!toks) { free(prompt); return -1; }
    int nt = d1_tok_encode(t, prompt, off, 1, toks, 8192u);
    free(prompt);
    if (nt <= 0) { free(toks); return -1; }

    float logits[26] = {0};
    int rc = d1_forward_labels(m, toks, NULL, (size_t)nt, (size_t)nt - 1u, lids, n_opts, logits, n_threads);
    free(toks);
    if (rc != 0)
        return -1;

    float temp = m->temp_choice > 0.0f ? m->temp_choice : 1.0f;
    float mx = logits[0];
    for (size_t i = 1; i < n_opts; ++i) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    for (size_t i = 0; i < n_opts; ++i) {
        probs_out[i] = expf((logits[i] - mx) / temp);
        sum += probs_out[i];
    }
    for (size_t i = 0; i < n_opts; ++i)
        probs_out[i] /= sum;
    return 0;
}
