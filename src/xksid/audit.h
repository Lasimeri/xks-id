// audit: MCP tool schema, plugin hook, rule, and skill file prompt-injection auditor
// (closes the METHODS.md tool-poisoning blind spot).

#ifndef XKSID_AUDIT_H
#define XKSID_AUDIT_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int     score;
    int32_t offset;
    double  logit;
    double  d1_py; // >= 0 when Tier-2 d1 verified, else -1
    char    rules[128];
    char    excerpt[256];
} xa_audit_hit;

typedef int (*xa_audit_fn)(const char *path, const unsigned char *buf, size_t len, xa_audit_hit *hit_out, void *ctx);

// Audits explicit paths[0..n_paths), or default AGY/Claude/Codex/omp MCP & skill directories
// when n_paths == 0. Returns count of flagged files (>= 0), or -1 on error.
int xa_audit_run(int n_paths, char **paths, int json_out, xa_audit_fn fn, void *ctx);

#endif
