// sanitize: surgical inline prompt-injection interception and span-level neutralization.
// Strips steganographic Unicode payloads and excises only offending injection spans while
// keeping clean surrounding tool output and recalled memories intact.

#ifndef XKSID_SANITIZE_H
#define XKSID_SANITIZE_H

#include "rules.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int            blocked;       // 1 if payload was intercepted and modified
    int            warn_only;     // 1 if alert triggered but local-file confidence gate kept raw text
    int            score;         // initial pre-sanitization score
    int32_t        offset;        // earliest byte offset of hit in original input
    double         logit;         // highest L6 decision-vector logit (or XV_NO_SCORE)
    int            spans_removed; // number of spans/stego runs neutralized
    char           rules[128];    // comma-separated rule IDs from initial detection
    unsigned char *out;           // heap-allocated sanitized output when blocked == 1 (caller frees)
    size_t         out_len;       // byte length of out
} xs_result;

// Optional L6 + Tier-2 d1 scorer callback injected by xksid.c (may be NULL when L6 is off).
// Must return logit (or XV_NO_SCORE), set *hit_off_out, *cut_out, *d1_confirmed_out (1=yes, -1=vetoed, 0=not run).
typedef double (*xs_l6_fn)(const unsigned char *buf, size_t len, int by_rules, int32_t *hit_off_out, double *cut_out,
                           int *d1_confirmed_out, void *ctx);

// Returns 1 if tool_name / role denotes an external untrusted or recall surface (strict inline blocking).
int xs_is_external_source(const char *role, const char *tool_name);

// Returns 1 if the raw buffer contains raw steganographic Unicode carrier payloads (U101/U104/U106).
int xs_has_stego_unicode(const unsigned char *data, size_t len, char rules_out[64]);

// Returns 1 if tool_name is a local read tool and tool_args matches an explicit path prefix in
// $XKSID_ALLOW_PATHS or ~/.config/xksid/allow-paths (never bypasses steganographic Unicode or external tools).
int xs_path_allowlisted(const char *tool_name, const char *tool_args);

// Runs full inline detection and surgical span neutralization. Returns 0 on success.
int xs_sanitize(const unsigned char *data, size_t len, const char *role, const char *tool_name, int min_score,
                xs_l6_fn l6_cb, void *l6_ctx, xs_result *out);

void xs_result_free(xs_result *r);

#endif
