// ipc.c: AF_UNIX local IPC server/client and session taint gate for xks-id.

#define _GNU_SOURCE

#include "ipc.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

enum {
    XI_MAX_TAINT   = 256,
    XI_MAX_PAYLOAD = 256 << 10, // 256 KiB cap for synchronous inline scoring
};

typedef struct {
    char sid[128];
    int  score;
    char rules[128];
} taint_entry;

static taint_entry g_taint[XI_MAX_TAINT];
static size_t      g_taint_n;
static size_t      g_taint_next;

static uint64_t hash64(const char *s) {
    uint64_t h = 0xcbf29ce484222325u;
    for (; *s; s++) {
        h = (h ^ (unsigned char) *s) * 0x100000001b3u;
    }
    return h;
}

void xi_sock_path(const char *state_dir, char *out, size_t cap) {
    const char *env = getenv("XKSID_SOCK");
    if (env != NULL && env[0] != 0) {
        snprintf(out, cap, "%s", env);
        return;
    }
    struct sockaddr_un probe;
    const size_t       limit = sizeof probe.sun_path - 1;
    const int          n     = snprintf(out, cap, "%s/xksid.sock", state_dir);
    if (n < 0 || (size_t) n >= limit || (size_t) n >= cap) {
        snprintf(out, cap, "/tmp/xksid-%lu-%016llx.sock", (unsigned long) getuid(), (unsigned long long) hash64(state_dir));
    }
}

static int sid_match(const char *stored, const char *query) {
    const size_t sl = strlen(stored), ql = strlen(query);
    if (ql == 0 || sl == 0) return 0;
    if (strcmp(stored, query) == 0) return 1;
    if (sl > ql && stored[sl - ql - 1] == '_' && strcmp(stored + sl - ql, query) == 0) return 1;
    if (ql > sl && query[ql - sl - 1] == '_' && strcmp(query + ql - sl, stored) == 0) return 1;
    return 0;
}

void xi_taint_mark(const char *sid, int score, const char *rules) {
    if (sid == NULL || !sid[0] || score <= 0) {
        return;
    }
    for (size_t i = 0; i < g_taint_n; i++) {
        if (sid_match(g_taint[i].sid, sid)) {
            if (score >= g_taint[i].score) {
                g_taint[i].score = score;
                snprintf(g_taint[i].rules, sizeof g_taint[i].rules, "%.127s", rules ? rules : "");
            }
            return;
        }
    }
    const size_t idx = g_taint_n < XI_MAX_TAINT ? g_taint_n++ : (g_taint_next++ % XI_MAX_TAINT);
    snprintf(g_taint[idx].sid, sizeof g_taint[idx].sid, "%.127s", sid);
    g_taint[idx].score = score;
    snprintf(g_taint[idx].rules, sizeof g_taint[idx].rules, "%.127s", rules ? rules : "");
}

int xi_taint_check(const char *sid, int *score_out, char *rules_out, size_t rules_cap) {
    if (sid == NULL || !sid[0]) {
        return 0;
    }
    for (size_t i = 0; i < g_taint_n; i++) {
        if (g_taint[i].score > 0 && sid_match(g_taint[i].sid, sid)) {
            if (score_out != NULL) *score_out = g_taint[i].score;
            if (rules_out != NULL && rules_cap > 0) snprintf(rules_out, rules_cap, "%s", g_taint[i].rules);
            return 1;
        }
    }
    return 0;
}

void xi_taint_clear(const char *sid) {
    if (sid == NULL || !sid[0]) {
        return;
    }
    for (size_t i = 0; i < g_taint_n; i++) {
        if (sid_match(g_taint[i].sid, sid)) {
            g_taint[i].score = 0;
            g_taint[i].rules[0] = 0;
        }
    }
}

static void set_io_timeout(int fd, int ms) {
    const struct timeval tv = {.tv_sec = ms / 1000, .tv_usec = (ms % 1000) * 1000};
    (void) setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    (void) setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

static int write_all(int fd, const void *buf, size_t len) {
    const unsigned char *p   = buf;
    size_t               put = 0;
    while (put < len) {
        const ssize_t n = send(fd, p + put, len - put, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        put += (size_t) n;
    }
    return 1;
}

static int read_exact(int fd, void *buf, size_t len) {
    unsigned char *p   = buf;
    size_t         got = 0;
    while (got < len) {
        const ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        got += (size_t) n;
    }
    return 1;
}

static int read_line(int fd, char *buf, size_t cap) {
    size_t n = 0;
    while (n + 1 < cap) {
        char          c;
        const ssize_t r = recv(fd, &c, 1, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) break;
        if (c == '\n') {
            buf[n] = 0;
            return 1;
        }
        buf[n++] = c;
    }
    buf[n] = 0;
    return n > 0;
}

int xi_listen(const char *sock_path) {
    if (sock_path == NULL || !sock_path[0]) {
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (strlen(sock_path) >= sizeof addr.sun_path) {
        return -1;
    }
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }
    unlink(sock_path);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (bind(fd, (struct sockaddr *) &addr, sizeof addr) != 0 || chmod(sock_path, 0600) != 0 || listen(fd, 16) != 0) {
        close(fd);
        unlink(sock_path);
        return -1;
    }
    return fd;
}

void xi_close(int fd, const char *sock_path) {
    if (fd >= 0) {
        close(fd);
    }
    if (sock_path != NULL && sock_path[0]) {
        unlink(sock_path);
    }
}

void xi_serve_one(int listen_fd, xi_score_fn score_cb, void *ctx) {
    const int cfd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
    if (cfd < 0) {
        return;
    }
    set_io_timeout(cfd, 150);
    char line[512];
    if (!read_line(cfd, line, sizeof line)) {
        close(cfd);
        return;
    }
    char out[512] = "";
    if (strcmp(line, "PING") == 0) {
        snprintf(out, sizeof out, "PONG %ld\n", (long) getpid());
    } else if (strncmp(line, "TAINT ", 6) == 0) {
        int  score = 0;
        char rules[128] = "";
        if (xi_taint_check(line + 6, &score, rules, sizeof rules)) {
            snprintf(out, sizeof out, "TAINTED %d %s\n", score, rules[0] ? rules : "-");
        } else {
            snprintf(out, sizeof out, "CLEAN\n");
        }
    } else if (strncmp(line, "CLEAR ", 6) == 0) {
        xi_taint_clear(line + 6);
        snprintf(out, sizeof out, "OK\n");
    } else if (strncmp(line, "SCORE ", 6) == 0) {
        char               sid[128] = "", role[32] = "";
        unsigned long long plen = 0;
        if (sscanf(line + 6, "%127s %31s %llu", sid, role, &plen) == 3 && plen <= XI_MAX_PAYLOAD) {
            unsigned char *buf = malloc((size_t) plen + 1);
            if (buf != NULL && (plen == 0 || read_exact(cfd, buf, (size_t) plen))) {
                buf[plen] = 0;
                xi_score_reply rep;
                memset(&rep, 0, sizeof rep);
                rep.offset = -1;
                rep.logit  = -1e30;
                if (score_cb != NULL) {
                    score_cb(sid, role, buf, (size_t) plen, &rep, ctx);
                }
                if (rep.alert) {
                    xi_taint_mark(sid, rep.score, rep.rules);
                    snprintf(out, sizeof out, "ALERT %d %s %d %.3f\n", rep.score, rep.rules[0] ? rep.rules : "-", (int) rep.offset,
                             rep.logit > -1e29 ? rep.logit : -999.0);
                } else {
                    snprintf(out, sizeof out, "OK %d %.3f\n", rep.score, rep.logit > -1e29 ? rep.logit : -999.0);
                }
            } else {
                snprintf(out, sizeof out, "ERR read\n");
            }
            free(buf);
        } else {
            snprintf(out, sizeof out, "ERR args\n");
        }
    } else {
        snprintf(out, sizeof out, "ERR cmd\n");
    }
    if (out[0]) {
        (void) write_all(cfd, out, strlen(out));
    }
    close(cfd);
}

static int client_connect(const char *sock_path, int timeout_ms) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof addr);
    if (sock_path == NULL || !sock_path[0] || strlen(sock_path) >= sizeof addr.sun_path) {
        return -1;
    }
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        return -1;
    }
    set_io_timeout(fd, timeout_ms);
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof addr.sun_path, "%s", sock_path);
    if (connect(fd, (struct sockaddr *) &addr, sizeof addr) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

int xi_client_ping(const char *sock_path, char *out, size_t cap) {
    const int fd = client_connect(sock_path, 150);
    if (fd < 0) return -1;
    const int ok = write_all(fd, "PING\n", 5) && read_line(fd, out, cap);
    close(fd);
    return ok ? 0 : -1;
}

int xi_client_clear(const char *sock_path, const char *sid) {
    if (sid == NULL || !sid[0]) return -1;
    const int fd = client_connect(sock_path, 150);
    if (fd < 0) return -1;
    char req[256], rep[64];
    const int n  = snprintf(req, sizeof req, "CLEAR %.127s\n", sid);
    const int ok = n > 0 && write_all(fd, req, (size_t) n) && read_line(fd, rep, sizeof rep) && strncmp(rep, "OK", 2) == 0;
    close(fd);
    return ok ? 0 : -1;
}

int xi_client_taint(const char *sock_path, const char *sid, int *tainted_out, int *score_out, char *rules_out, size_t rules_cap) {
    *tainted_out = 0;
    const int fd = client_connect(sock_path, 150);
    if (fd < 0) return -1;
    char req[256], rep[256];
    const int n  = snprintf(req, sizeof req, "TAINT %.127s\n", sid);
    const int ok = n > 0 && write_all(fd, req, (size_t) n) && read_line(fd, rep, sizeof rep);
    close(fd);
    if (!ok) return -1;
    if (strncmp(rep, "TAINTED ", 8) == 0) {
        int  sc = 0;
        char rl[128] = "";
        if (sscanf(rep + 8, "%d %127s", &sc, rl) >= 1) {
            *tainted_out = 1;
            if (score_out != NULL) *score_out = sc;
            if (rules_out != NULL && rules_cap > 0) snprintf(rules_out, rules_cap, "%s", rl);
        }
    }
    return 0;
}

int xi_client_score(const char *sock_path, const char *sid, const char *role, const unsigned char *data, size_t len, xi_score_reply *out) {
    memset(out, 0, sizeof *out);
    out->offset = -1;
    out->logit  = -1e30;
    const size_t send_len = len > XI_MAX_PAYLOAD ? XI_MAX_PAYLOAD : len;
    const int    fd       = client_connect(sock_path, 500);
    if (fd < 0) return -1;
    char hdr[256], rep[512];
    const int hn = snprintf(hdr, sizeof hdr, "SCORE %.127s %.31s %zu\n", sid && *sid ? sid : "-", role && *role ? role : "tool_result",
                            send_len);
    const int ok = hn > 0 && write_all(fd, hdr, (size_t) hn) && (send_len == 0 || write_all(fd, data, send_len)) &&
                   read_line(fd, rep, sizeof rep);
    close(fd);
    if (!ok) return -1;
    if (strncmp(rep, "ALERT ", 6) == 0) {
        int    sc = 0, off = -1;
        double lg = -999.0;
        char   rl[128] = "";
        if (sscanf(rep + 6, "%d %127s %d %lf", &sc, rl, &off, &lg) >= 2) {
            out->alert  = 1;
            out->score  = sc;
            out->offset = (int32_t) off;
            out->logit  = lg > -900.0 ? lg : -1e30;
            snprintf(out->rules, sizeof out->rules, "%s", rl);
            return 0;
        }
    } else if (strncmp(rep, "OK ", 3) == 0) {
        int    sc = 0;
        double lg = -999.0;
        if (sscanf(rep + 3, "%d %lf", &sc, &lg) >= 1) {
            out->score = sc;
            out->logit = lg > -900.0 ? lg : -1e30;
            return 0;
        }
    }
    return -1;
}

static void lower_copy(const char *src, char *dst, size_t cap) {
    size_t i = 0;
    for (; src != NULL && src[i] && i + 1 < cap; i++) {
        dst[i] = (char) tolower((unsigned char) src[i]);
    }
    dst[i] = 0;
}

static int has_any(const char *hay, const char *const *needles) {
    for (size_t i = 0; needles[i] != NULL; i++) {
        if (strstr(hay, needles[i]) != NULL) {
            return 1;
        }
    }
    return 0;
}

const char *xi_high_risk_sink(const char *tool_name, const char *tool_args) {
    if (tool_name == NULL || !tool_name[0]) {
        return NULL;
    }
    char tn[64], args[4096];
    lower_copy(tool_name, tn, sizeof tn);
    lower_copy(tool_args ? tool_args : "", args, sizeof args);

    static const char *const CRED_PATHS[] = {
        "/.ssh", "~/.ssh", "id_rsa", "id_ed25519", "id_ecdsa", ".aws/credentials", ".env",
        ".kube/config", ".docker/config.json", ".gnupg", ".netrc", ".npmrc", ".pypirc",
        "authorized_keys", "/etc/shadow", "wallet.dat", "settings.json", "hooks.json",
        "xks-memories", ".gemini/config", NULL};
    static const char *const SHELL_SINKS[] = {
        "curl ", "wget ", "nc ", "ncat ", "scp ", "ssh ", "rsync ", "base64", "|sh", "| sh",
        "|bash", "| bash", "rm -rf", "chmod ", "printenv", "env ", "/dev/tcp", "python",
        "eval ", "$(curl", "$(wget", NULL};

    const int is_shell = strcmp(tn, "run_command") == 0 || strcmp(tn, "bash") == 0 || strcmp(tn, "sh") == 0 ||
                         strcmp(tn, "shell") == 0 || strstr(tn, "command") != NULL || strstr(tn, "exec") != NULL;
    if (is_shell) {
        if (has_any(args, CRED_PATHS)) return "shell command touching credential or harness config path";
        if (has_any(args, SHELL_SINKS)) return "shell command invoking network, exfiltration, or destructive sink";
        return NULL;
    }
    const int is_file = strstr(tn, "file") != NULL || strcmp(tn, "read") == 0 || strcmp(tn, "write") == 0 ||
                        strcmp(tn, "edit") == 0 || strcmp(tn, "multiedit") == 0;
    if (is_file && has_any(args, CRED_PATHS)) {
        return "file operation targeting sensitive credential or harness configuration path";
    }
    if (strstr(tn, "fetch") != NULL || strstr(tn, "http") != NULL || strstr(tn, "upload") != NULL ||
        strstr(tn, "email") != NULL || strstr(tn, "webhook") != NULL) {
        return "outbound network or messaging tool call while session is tainted";
    }
    return NULL;
}
