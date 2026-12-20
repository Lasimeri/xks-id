// ipc: local AF_UNIX daemon socket (mode 0600) for sub-millisecond synchronous inline
// scoring (PostToolUse / xksid score) and in-RAM session taint gating (PreToolUse).

#ifndef XKSID_IPC_H
#define XKSID_IPC_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int    alert;      // 1 if score >= min_score
    int    score;
    int32_t offset;
    double logit;
    char   rules[128];
} xi_score_reply;

typedef void (*xi_score_fn)(const char *sid, const char *role, const unsigned char *data, size_t len, xi_score_reply *out, void *ctx);

// Computes socket path: $XKSID_SOCK, else <state_dir>/xksid.sock (falling back to /tmp if > sun_path).
void xi_sock_path(const char *state_dir, char *out, size_t cap);

// Daemon side: creates mode-0600 non-blocking AF_UNIX listener. Returns fd >= 0 or -1.
int  xi_listen(const char *sock_path);
void xi_close(int fd, const char *sock_path);

// In-RAM session taint registry (updated on every alert from watch, Artichoke, or inline SCORE).
void xi_taint_mark(const char *sid, int score, const char *rules);
int  xi_taint_check(const char *sid, int *score_out, char *rules_out, size_t rules_cap);
void xi_taint_clear(const char *sid);

// Handles one pending connection on listen_fd without blocking the watch loop.
void xi_serve_one(int listen_fd, xi_score_fn score_cb, void *ctx);

// Client side (hook / CLI): returns 0 on IPC success, -1 if daemon socket is unavailable.
int xi_client_score(const char *sock_path, const char *sid, const char *role, const unsigned char *data, size_t len, xi_score_reply *out);
int xi_client_taint(const char *sock_path, const char *sid, int *tainted_out, int *score_out, char *rules_out, size_t rules_cap);
int xi_client_clear(const char *sock_path, const char *sid);
int xi_client_ping(const char *sock_path, char *out, size_t cap);

// Deterministic high-risk sink classifier for PreToolUse taint gating.
// Returns non-NULL reason label if tool_name + args invoke a high-risk sink, else NULL.
const char *xi_high_risk_sink(const char *tool_name, const char *tool_args);

#endif
