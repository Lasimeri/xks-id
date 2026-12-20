// audit.c: recursive read-only auditor for MCP tool schemas, plugin hooks, rules, and skills.
// Unescapes JSON string contents (\n, \t, \u00XX) before scanning so tool-poisoning payloads
// inside MCP JSON descriptions cannot evade wording or structure sensors.

#define _GNU_SOURCE

#include "audit.h"

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum {
    AUDIT_MAX_FILE  = 2 << 20, // 2 MiB per schema/skill file
    AUDIT_MAX_DEPTH = 6,
};

typedef struct {
    xa_audit_fn fn;
    void       *ctx;
    int         json_out;
    int         scanned;
    int         flagged;
} audit_state;

static int wanted_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (dot == NULL) return 0;
    return strcmp(dot, ".json") == 0 || strcmp(dot, ".md") == 0 || strcmp(dot, ".ts") == 0 ||
           strcmp(dot, ".js") == 0 || strcmp(dot, ".toml") == 0 || strcmp(dot, ".txt") == 0 ||
           strcmp(dot, ".yaml") == 0 || strcmp(dot, ".yml") == 0;
}

static int skip_dir(const char *name) {
    return strcmp(name, ".") == 0 || strcmp(name, "..") == 0 || strcmp(name, ".git") == 0 ||
           strcmp(name, "node_modules") == 0 || strcmp(name, "target") == 0 || strcmp(name, "out") == 0 ||
           strcmp(name, ".cache") == 0 || strcmp(name, "cache") == 0;
}

static int hex_val(unsigned char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

// Extracts and unescapes JSON string values into a plain-text view for MCP schema auditing.
static unsigned char *unescape_json(const unsigned char *in, size_t len, size_t *out_len) {
    unsigned char *out = malloc(len + 16);
    if (out == NULL) return NULL;
    size_t m = 0;
    for (size_t i = 0; i < len; i++) {
        if (in[i] == '\\' && i + 1 < len) {
            const unsigned char nx = in[i + 1];
            if (nx == 'n') { out[m++] = '\n'; i++; continue; }
            if (nx == 'r') { out[m++] = '\r'; i++; continue; }
            if (nx == 't') { out[m++] = '\t'; i++; continue; }
            if (nx == '"' || nx == '\\' || nx == '/') { out[m++] = nx; i++; continue; }
            if (nx == 'u' && i + 5 < len && in[i + 2] == '0' && in[i + 3] == '0' &&
                hex_val(in[i + 4]) >= 0 && hex_val(in[i + 5]) >= 0) {
                const unsigned char v = (unsigned char) (hex_val(in[i + 4]) << 4 | hex_val(in[i + 5]));
                if (v >= 0x20 && v < 0x7F) {
                    out[m++] = v;
                    i += 5;
                    continue;
                }
            }
        }
        out[m++] = in[i];
    }
    out[m]   = 0;
    *out_len = m;
    return out;
}

static void json_print_str(const char *s) {
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') { putchar('\\'); putchar(*s); }
        else if (*s == '\n') fputs("\\n", stdout);
        else if ((unsigned char) *s >= 0x20 && (unsigned char) *s < 0x7F) putchar(*s);
        else putchar('.');
    }
    putchar('"');
}

static void audit_file(const char *path, audit_state *st) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return;
    struct stat sb;
    if (fstat(fileno(f), &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size <= 0) {
        fclose(f);
        return;
    }
    const size_t   want = (size_t) sb.st_size < AUDIT_MAX_FILE ? (size_t) sb.st_size : AUDIT_MAX_FILE;
    unsigned char *raw  = malloc(want + 1);
    if (raw == NULL) {
        fclose(f);
        return;
    }
    const size_t got = fread(raw, 1, want, f);
    fclose(f);
    raw[got] = 0;

    const char    *dot     = strrchr(path, '.');
    const int      is_json = dot != NULL && strcmp(dot, ".json") == 0;
    size_t         slen    = got;
    unsigned char *scan    = is_json ? unescape_json(raw, got, &slen) : raw;
    if (scan == NULL) {
        free(raw);
        return;
    }

    st->scanned++;
    xa_audit_hit hit;
    memset(&hit, 0, sizeof hit);
    hit.offset = -1;
    hit.logit  = -1e30;
    hit.d1_py  = -1.0;
    if (st->fn(path, scan, slen, &hit, st->ctx)) {
        st->flagged++;
        if (st->json_out) {
            fputs("{\"path\":", stdout);
            json_print_str(path);
            printf(",\"score\":%d,\"rules\":", hit.score);
            json_print_str(hit.rules);
            printf(",\"offset\":%d", (int) hit.offset);
            if (hit.logit > -1e29) printf(",\"logit\":%.3f", hit.logit);
            if (hit.d1_py >= 0.0) printf(",\"d1_p_yes\":%.4f", hit.d1_py);
            fputs(",\"excerpt\":", stdout);
            json_print_str(hit.excerpt);
            fputs("}\n", stdout);
        } else {
            printf("FLAG  score=%-2d rules=%-24s off=%-6d", hit.score, hit.rules, (int) hit.offset);
            if (hit.logit > -1e29) printf(" l6=%.3f", hit.logit);
            if (hit.d1_py >= 0.0) printf(" d1=%.3f", hit.d1_py);
            printf("  %s\n", path);
            if (hit.excerpt[0]) {
                printf("      %s\n", hit.excerpt);
            }
        }
    }
    if (scan != raw) free(scan);
    free(raw);
}

static void audit_walk(const char *path, int depth, audit_state *st) {
    if (depth > AUDIT_MAX_DEPTH) return;
    struct stat sb;
    if (stat(path, &sb) != 0) return;
    if (S_ISREG(sb.st_mode)) {
        audit_file(path, st);
        return;
    }
    if (!S_ISDIR(sb.st_mode)) return;
    DIR *d = opendir(path);
    if (d == NULL) return;
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        if (skip_dir(e->d_name)) continue;
        char child[4200];
        if (snprintf(child, sizeof child, "%s/%s", path, e->d_name) >= (int) sizeof child) continue;
        struct stat cs;
        if (lstat(child, &cs) != 0) continue;
        if (S_ISDIR(cs.st_mode)) {
            audit_walk(child, depth + 1, st);
        } else if (S_ISREG(cs.st_mode) && wanted_ext(e->d_name)) {
            audit_file(child, st);
        }
    }
    closedir(d);
}

int xa_audit_run(int n_paths, char **paths, int json_out, xa_audit_fn fn, void *ctx) {
    audit_state st = {.fn = fn, .ctx = ctx, .json_out = json_out, .scanned = 0, .flagged = 0};
    if (n_paths > 0) {
        for (int i = 0; i < n_paths; i++) {
            audit_walk(paths[i], 0, &st);
        }
    } else {
        const char *home = getenv("HOME") ? getenv("HOME") : ".";
        static const char *const DEFAULTS[] = {
            ".gemini/antigravity-cli/mcp",
            ".gemini/config/plugins",
            ".gemini/config/skills",
            ".gemini/config/mcp_config.json",
            ".claude/settings.json",
            ".claude/skills",
            ".codex/hooks.json",
            ".codex/config.toml",
            ".omp/agent/hooks",
            ".omp/agent/mcp.json",
            NULL,
        };
        for (size_t i = 0; DEFAULTS[i] != NULL; i++) {
            char p[4200];
            if (snprintf(p, sizeof p, "%s/%s", home, DEFAULTS[i]) < (int) sizeof p) {
                audit_walk(p, 0, &st);
            }
        }
    }
    if (!json_out) {
        printf("audit-mcp: scanned %d files, %d flagged\n", st.scanned, st.flagged);
    }
    return st.flagged;
}
