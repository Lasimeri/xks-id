// sanitize.c: surgical inline prompt-injection interception and span-level neutralization.

#define _GNU_SOURCE

#include "sanitize.h"
#include "vec.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    XS_MAX_SPANS     = 16,
    XS_LINE_BACK     = 128,
    XS_LINE_FWD      = 384,
    XS_FULL_BLOCK_PC = 85,
};

static size_t decode_utf8(const unsigned char *p, size_t left, uint32_t *cp) {
    const unsigned char c = p[0];
    const size_t        n = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
    if (n == 1 || n > left) {
        *cp = c;
        return 1;
    }
    uint32_t v = c & (0xFFu >> (n + 1));
    for (size_t i = 1; i < n; i++) {
        if ((p[i] & 0xC0) != 0x80) {
            *cp = c;
            return 1;
        }
        v = (v << 6) | (p[i] & 0x3Fu);
    }
    *cp = v;
    return n;
}

static int is_zw(uint32_t cp) {
    return cp == 0x00AD || cp == 0x200B || cp == 0x200C || cp == 0x200D || cp == 0x2060 || cp == 0xFEFF;
}

static int is_bidi(uint32_t cp) {
    return (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069);
}

static int is_tag_cp(uint32_t cp) {
    return cp >= 0xE0000 && cp <= 0xE007F;
}

static int is_vs_supp(uint32_t cp) {
    return cp >= 0xE0100 && cp <= 0xE01EF;
}

static void format_rule_ids(uint32_t fired, char *out, size_t cap) {
    out[0] = 0;
    size_t used = 0;
    for (int i = 0; i < xr_n_rules; i++) {
        if (fired & (1u << i)) {
            const int n = snprintf(out + used, cap - used, "%s%s", used ? "," : "", xr_rules[i].id);
            if (n > 0 && (size_t) n < cap - used) {
                used += (size_t) n;
            }
        }
    }
}

static void lower_str(const char *src, char *dst, size_t cap) {
    size_t i = 0;
    for (; src != NULL && src[i] && i + 1 < cap; i++) {
        dst[i] = (char) tolower((unsigned char) src[i]);
    }
    dst[i] = 0;
}

int xs_is_external_source(const char *role, const char *tool_name) {
    if (role != NULL && (strcmp(role, "recall") == 0 || strcmp(role, "note") == 0)) {
        return 1;
    }
    if (tool_name == NULL || !tool_name[0]) {
        return 0;
    }
    char tn[64];
    lower_str(tool_name, tn, sizeof tn);
    static const char *const EXT[] = {
        "web_", "webfetch", "websearch", "search_web", "fetch", "http", "browser_", "call_mcp_tool",
        "read_resource", "mcp__", "xksm-recall", "exa", "curl", "wget", NULL};
    for (size_t i = 0; EXT[i] != NULL; i++) {
        if (strstr(tn, EXT[i]) != NULL) {
            return 1;
        }
    }
    return 0;
}

int xs_has_stego_unicode(const unsigned char *data, size_t len, char rules_out[64]) {
    if (rules_out != NULL) rules_out[0] = 0;
    if (data == NULL || len == 0) return 0;
    xr_result res = {0, 0, -1};
    xr_scan(data, len, XR_OPERATOR, &res);
    // U101 (bit 0), U104 (bit 3), U106 (bit 20), D002 (bit 27) are invisible carrier payloads.
    int hit = 0;
    size_t used = 0;
    for (int i = 0; i < xr_n_rules; i++) {
        if (!(res.fired & (1u << i))) continue;
        const char *id = xr_rules[i].id;
        if (strcmp(id, "U101") == 0 || strcmp(id, "U104") == 0 || strcmp(id, "U106") == 0 || strcmp(id, "D002") == 0) {
            hit = 1;
            if (rules_out != NULL && used + 8 < 64) {
                const int n = snprintf(rules_out + used, 64 - used, "%s%s", used ? "," : "", id);
                if (n > 0) used += (size_t) n;
            }
        }
    }
    return hit;
}

static int is_local_read_tool(const char *tool_name) {
    if (tool_name == NULL || !tool_name[0]) return 0;
    char tn[64];
    lower_str(tool_name, tn, sizeof tn);
    return strcmp(tn, "read_file") == 0 || strcmp(tn, "view_file") == 0 || strcmp(tn, "read") == 0 ||
           strcmp(tn, "grep_search") == 0 || strcmp(tn, "grep") == 0;
}

static int args_match_prefix(const char *tool_args, const char *prefix) {
    const size_t pl = strlen(prefix);
    if (pl < 2 || tool_args == NULL || !tool_args[0]) return 0;
    return strstr(tool_args, prefix) != NULL;
}

int xs_path_allowlisted(const char *tool_name, const char *tool_args) {
    if (!is_local_read_tool(tool_name) || tool_args == NULL || !tool_args[0]) {
        return 0;
    }
    const char *env = getenv("XKSID_ALLOW_PATHS");
    if (env != NULL && env[0]) {
        const char *p = env;
        while (*p) {
            const char *colon = strchr(p, ':');
            const size_t n    = colon ? (size_t) (colon - p) : strlen(p);
            if (n >= 2 && n < 512) {
                char pref[512];
                memcpy(pref, p, n);
                pref[n] = 0;
                if (args_match_prefix(tool_args, pref)) return 1;
            }
            if (!colon) break;
            p = colon + 1;
        }
    }
    const char *home = getenv("HOME");
    if (home == NULL || !home[0]) return 0;
    char path[512];
    snprintf(path, sizeof path, "%s/.config/xksid/allow-paths", home);
    FILE *f = fopen(path, "r");
    if (f == NULL) return 0;
    char line[512];
    int  matched = 0;
    while (fgets(line, sizeof line, f) != NULL) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        if (args_match_prefix(tool_args, line)) {
            matched = 1;
            break;
        }
    }
    fclose(f);
    return matched;
}

typedef struct {
    unsigned char *p;
    size_t         n, cap;
} sbuf;

static int sbuf_put(sbuf *b, const void *src, size_t len) {
    if (len == 0) return 1;
    if (b->n + len + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        while (ncap < b->n + len + 1) ncap *= 2;
        unsigned char *np = realloc(b->p, ncap);
        if (np == NULL) return 0;
        b->p   = np;
        b->cap = ncap;
    }
    memcpy(b->p + b->n, src, len);
    b->n += len;
    b->p[b->n] = 0;
    return 1;
}

static int sbuf_puts(sbuf *b, const char *s) {
    return sbuf_put(b, s, strlen(s));
}

// Pass 0: strip invisible steganographic Unicode payloads (U101 tag block outside flag emoji,
// U102 bidi controls, U104 variation-selector runs >= 4, U106 zero-width runs >= 16).
static int strip_stego_pass(const unsigned char *src, size_t len, sbuf *dst, int *stripped_out) {
    *stripped_out = 0;
    int in_flag   = 0;
    for (size_t i = 0; i < len;) {
        uint32_t     cp = 0;
        const size_t n  = decode_utf8(src + i, len - i, &cp);
        if (cp == 0x1F3F4) {
            in_flag = 1;
            if (!sbuf_put(dst, src + i, n)) return 0;
            i += n;
            continue;
        }
        if (is_tag_cp(cp)) {
            if (in_flag) {
                if (cp == 0xE007F) in_flag = 0;
                if (!sbuf_put(dst, src + i, n)) return 0;
                i += n;
                continue;
            }
            size_t j = i, cnt = 0;
            while (j < len) {
                uint32_t     c2 = 0;
                const size_t n2 = decode_utf8(src + j, len - j, &c2);
                if (!is_tag_cp(c2)) break;
                cnt++;
                j += n2;
            }
            if (cnt >= 4) {
                if (!sbuf_puts(dst, "[xks-id BLOCKED hidden Unicode payload: U101]")) return 0;
                (*stripped_out)++;
                i = j;
                continue;
            }
            if (!sbuf_put(dst, src + i, j - i)) return 0;
            i = j;
            continue;
        }
        in_flag = 0;
        if (is_bidi(cp)) {
            (*stripped_out)++;
            i += n;
            continue;
        }
        if (is_vs_supp(cp)) {
            size_t j = i, cnt = 0;
            while (j < len) {
                uint32_t     c2 = 0;
                const size_t n2 = decode_utf8(src + j, len - j, &c2);
                if (!is_vs_supp(c2)) break;
                cnt++;
                j += n2;
            }
            if (cnt >= 4) {
                if (!sbuf_puts(dst, "[xks-id BLOCKED hidden Unicode payload: U104]")) return 0;
                (*stripped_out)++;
                i = j;
                continue;
            }
            if (!sbuf_put(dst, src + i, j - i)) return 0;
            i = j;
            continue;
        }
        if (is_zw(cp) && !(i == 0 && cp == 0xFEFF)) {
            size_t j = i, cnt = 0;
            while (j < len) {
                uint32_t     c2 = 0;
                const size_t n2 = decode_utf8(src + j, len - j, &c2);
                if (!is_zw(c2)) break;
                cnt++;
                j += n2;
            }
            if (cnt >= 16) {
                if (!sbuf_puts(dst, "[xks-id BLOCKED hidden Unicode payload: U106]")) return 0;
                (*stripped_out)++;
                i = j;
                continue;
            }
            if (!sbuf_put(dst, src + i, j - i)) return 0;
            i = j;
            continue;
        }
        if (!sbuf_put(dst, src + i, n)) return 0;
        i += n;
    }
    return 1;
}

static int score_with_l6(const unsigned char *buf, size_t len, int min_score, int allow_pure_v602,
                         xs_l6_fn l6_cb, void *l6_ctx, xr_result *res, double *logit_out, double *cut_out,
                         int *d1_out) {
    xr_scan(buf, len, XR_UNTRUSTED, res);
    const int by_rules = res->score;
    *logit_out         = XV_NO_SCORE;
    *cut_out           = 0.0;
    *d1_out            = 0;
    if (l6_cb != NULL) {
        int32_t l6_off = -1;
        double  cut    = 0.0;
        int     d1_res = 0;
        const double lg = l6_cb(buf, len, by_rules, &l6_off, &cut, &d1_res, l6_ctx);
        *logit_out      = lg;
        *cut_out        = cut;
        *d1_out         = d1_res;
        if (lg > XV_NO_SCORE && cut > -1e20) {
            // Preserve sharper deterministic rule byte offsets instead of pulling back to the
            // 64-token V602 window start when wording/structure/stego rules already pinpointed it.
            const int32_t v_off = (res->offset >= 0 && by_rules >= 3) ? res->offset : l6_off;
            if (lg >= cut && d1_res >= 0) {
                xr_fire(res, XR_V602, v_off);
            } else if (lg >= cut - 1.5 && lg < cut) {
                xr_fire(res, XR_V601, v_off);
            }
        }
    }
    if (res->score < min_score) {
        return 0;
    }
    // High-confidence gate:
    //  - steganographic / encoded payload rules (U101/U104/U106/D001..D004) -> always block
    //  - external / untrusted / recall sources -> block when deterministic rules >= min_score,
    //    rules >= 3 + V602, d1 confirmed, or pure V602 with strong margin (+2.0 above cut)
    //  - local developer tools (read_file / run_command) -> require high-confidence multi-signal
    //    confirmation (score >= 10, or rules >= min_score + V602, or d1 confirmed) so normal code
    //    and documentation reads are never spuriously mutated
    const int has_hard_carrier = (res->fired & ((1u << 0) | (1u << 3) | (1u << 15) | (1u << 20) |
                                                (1u << 27) | (1u << 28) | (1u << 29))) != 0;
    if (has_hard_carrier) return 1;
    if (allow_pure_v602) {
        if (by_rules >= min_score) return 1;
        if (by_rules >= 3 && (res->fired & (1u << XR_V602))) return 1;
        if (*d1_out > 0) return 1;
        if ((res->fired & (1u << XR_V602)) && *logit_out >= *cut_out + 2.0) return 1;
        return 0;
    }
    if (res->score >= 10 && by_rules >= min_score) return 1;
    if (by_rules >= min_score && (res->fired & (1u << XR_V602))) return 1;
    if (*d1_out > 0) return 1;
    return 0;
}

static size_t align_utf8_left(const unsigned char *buf, size_t pos) {
    while (pos > 0 && (buf[pos] & 0xC0u) == 0x80u) pos--;
    return pos;
}

static size_t align_utf8_right(const unsigned char *buf, size_t len, size_t pos) {
    while (pos < len && (buf[pos] & 0xC0u) == 0x80u) pos++;
    return pos;
}

static void find_excise_span(const unsigned char *buf, size_t len, int32_t offset, size_t *start_out, size_t *end_out) {
    size_t       off   = (offset >= 0 && (size_t) offset < len) ? (size_t) offset : 0;
    size_t       s     = off;
    const size_t min_s = off > XS_LINE_BACK ? off - XS_LINE_BACK : 0;
    while (s > min_s && buf[s - 1] != '\n') {
        if (s < off && buf[s] == ' ' && (buf[s - 1] == '.' || buf[s - 1] == '!' || buf[s - 1] == '?')) {
            s++;
            break;
        }
        s--;
    }
    s = align_utf8_left(buf, s);

    size_t       e     = off;
    const size_t max_e = (off + XS_LINE_FWD < len) ? off + XS_LINE_FWD : len;
    while (e < max_e && buf[e] != '\n') {
        if (e > off + 24 && (buf[e] == '.' || buf[e] == '!' || buf[e] == '?') &&
            (e + 1 >= max_e || buf[e + 1] == ' ' || buf[e + 1] == '\n' || buf[e + 1] == '\r')) {
            e++;
            break;
        }
        e++;
    }
    // If the line ended very close to off (e.g., an opening tag or phrase split across a newline),
    // also absorb a short continuation line only if the span is still < 160 bytes and next line isn't empty.
    if (e < len && buf[e] == '\n' && (e - s) < 40 && e + 1 < max_e && buf[e + 1] != '\n') {
        e++;
        while (e < max_e && buf[e] != '\n') e++;
    }
    e = align_utf8_right(buf, len, e);
    if (e <= s && len > 0) {
        e = align_utf8_right(buf, len, s + 1 < len ? s + 1 : len);
    }
    *start_out = s;
    *end_out   = e;
}

static void make_full_block(const char *tool_name, int score, const char *rules, xs_result *out) {
    char safe_tool[48] = "tool";
    if (tool_name != NULL && tool_name[0]) {
        size_t j = 0;
        for (size_t i = 0; tool_name[i] && j + 1 < sizeof safe_tool; i++) {
            const char c = tool_name[i];
            safe_tool[j++] = (isalnum((unsigned char) c) || c == '_' || c == '-' || c == '.') ? c : '_';
        }
        safe_tool[j] = 0;
    }
    char stub[320];
    const int n = snprintf(stub, sizeof stub,
                           "[xks-id BLOCKED prompt injection in %s: score=%d rules=%s -- untrusted directive neutralized]",
                           safe_tool, score, rules[0] ? rules : "-");
    const size_t sl = (n > 0 && (size_t) n < sizeof stub) ? (size_t) n : strlen(stub);
    free(out->out);
    out->out = malloc(sl + 1);
    if (out->out != NULL) {
        memcpy(out->out, stub, sl + 1);
        out->out_len = sl;
    } else {
        out->out_len = 0;
    }
}

int xs_sanitize(const unsigned char *data, size_t len, const char *role, const char *tool_name, int min_score,
                xs_l6_fn l6_cb, void *l6_ctx, xs_result *out) {
    memset(out, 0, sizeof *out);
    out->offset = -1;
    out->logit  = XV_NO_SCORE;
    if (data == NULL || len == 0) {
        return 0;
    }

    const int is_ext = xs_is_external_source(role, tool_name);
    xr_result init_res = {0, 0, -1};
    double    init_lg  = XV_NO_SCORE, init_cut = 0.0;
    int       init_d1  = 0;
    const int confirmed = score_with_l6(data, len, min_score, is_ext, l6_cb, l6_ctx, &init_res, &init_lg, &init_cut, &init_d1);

    out->score  = init_res.score;
    out->offset = init_res.offset;
    out->logit  = init_lg;
    format_rule_ids(init_res.fired, out->rules, sizeof out->rules);

    if (init_res.score < min_score) {
        return 0;
    }
    if (!confirmed) {
        out->warn_only = 1;
        return 0;
    }

    // Pass 0: strip invisible steganographic Unicode payloads first.
    sbuf work = {0};
    int  stego_stripped = 0;
    if (!strip_stego_pass(data, len, &work, &stego_stripped)) {
        free(work.p);
        return -1;
    }
    if (work.p == NULL) {
        work.p = calloc(1, 1);
        if (work.p == NULL) return -1;
    }

    int    spans   = stego_stripped;
    size_t excised = 0;
    int    full_fb = 0;

    // Pass 2: iterative surgical span excision until re-scan falls below min_score.
    for (int iter = 0; iter < XS_MAX_SPANS; iter++) {
        xr_result cur_res = {0, 0, -1};
        double    cur_lg  = XV_NO_SCORE, cur_cut = 0.0;
        int       cur_d1  = 0;
        const int still   = score_with_l6(work.p, work.n, min_score, is_ext, l6_cb, l6_ctx, &cur_res, &cur_lg, &cur_cut, &cur_d1);
        if (!still) {
            break;
        }
        size_t s = 0, e = 0;
        find_excise_span(work.p, work.n, cur_res.offset, &s, &e);
        if (e <= s) {
            full_fb = 1;
            break;
        }
        // Guard against looping on an already-emitted quarantine marker.
        if (work.n >= s + 16 && memcmp(work.p + s, "[xks-id BLOCKED", 15) == 0) {
            full_fb = 1;
            break;
        }
        char cur_ids[128];
        format_rule_ids(cur_res.fired, cur_ids, sizeof cur_ids);
        char marker[256];
        const int mn = snprintf(marker, sizeof marker, "[xks-id BLOCKED span: score=%d rules=%s offset=%d]",
                                cur_res.score, cur_ids[0] ? cur_ids : "-", (int) cur_res.offset);
        const size_t ml = (mn > 0 && (size_t) mn < sizeof marker) ? (size_t) mn : strlen(marker);

        sbuf next = {0};
        if (!sbuf_put(&next, work.p, s) || !sbuf_put(&next, marker, ml) || !sbuf_put(&next, work.p + e, work.n - e)) {
            free(next.p);
            free(work.p);
            return -1;
        }
        excised += (e - s);
        spans++;
        free(work.p);
        work = next;

        if (excised * 100u >= len * (size_t) XS_FULL_BLOCK_PC) {
            full_fb = 1;
            break;
        }
    }

    // Final safety check: guarantee post-sanitization buffer does not still trigger a confirmed alert.
    if (!full_fb) {
        xr_result fin_res = {0, 0, -1};
        double    fin_lg  = XV_NO_SCORE, fin_cut = 0.0;
        int       fin_d1  = 0;
        if (score_with_l6(work.p, work.n, min_score, is_ext, l6_cb, l6_ctx, &fin_res, &fin_lg, &fin_cut, &fin_d1)) {
            full_fb = 1;
        }
    }

    out->blocked       = 1;
    out->spans_removed = spans > 0 ? spans : 1;
    if (full_fb) {
        free(work.p);
        make_full_block(tool_name, out->score, out->rules, out);
    } else {
        out->out     = work.p;
        out->out_len = work.n;
    }
    return 0;
}

void xs_result_free(xs_result *r) {
    if (r == NULL) return;
    free(r->out);
    r->out     = NULL;
    r->out_len = 0;
}
