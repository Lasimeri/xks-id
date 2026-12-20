// art.c: strictly read-only Artichoke MVCC event cursor for xks-id.
// Follows the exact on-disk binary layouts of XKS-Memory v1.0.0 (src/artichoke/artichoke.h
// and artichoke_internal.h) without modifying or locking XKS-Memory.

#define _GNU_SOURCE

#include "art.h"
#include "sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
    XA_SUPER_BYTES = 4096,
    XA_MAX_BODY    = 8 << 20,
    XA_MAX_NS      = 256,
};

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t schema;
    uint64_t generation;
    uint64_t next_mem_id;
    uint64_t mem_slot_count;
    uint64_t active_mem_count;
    uint64_t next_src_id;
    uint64_t src_slot_count;
    uint64_t text_slab_len;
    uint64_t src_body_slab_len;
    uint64_t src_meta_slab_len;
    uint64_t vec_epoch;
    uint64_t event_count;
    uint64_t lex_indexed_slots;
    uint64_t lex_doc_count;
    uint64_t lex_total_tokens;
    uint32_t ns_count;
    uint32_t model_count;
    uint32_t session_count;
    uint32_t kv_count;
    uint8_t  reserved[XA_SUPER_BYTES - 8 - 4 * 6 - 8 * 14 - 64];
    uint8_t  sha3_512[64];
} xa_superblock;

typedef struct {
    int64_t  id;
    uint32_t ns_id;
    uint8_t  category;
    uint8_t  state;
    uint8_t  pinned;
    uint8_t  has_vec;
    uint64_t text_off;
    uint32_t text_len;
    float    importance;
    int64_t  created_us;
    int64_t  modified_us;
    int64_t  event_us;
    int64_t  source_id;
} xa_meta_hot;

typedef struct {
    int64_t  id;
    uint64_t body_off;
    uint64_t body_len;
    int64_t  imported_us;
    uint32_t uri_off;
    uint32_t uri_len;
    uint32_t kind_off;
    uint32_t kind_len;
    uint8_t  sha256[32];
    uint8_t  sha3_512[64];
    uint32_t flags;
    uint32_t pad;
} xa_source_rec;

_Static_assert(sizeof(xa_superblock) == 4096, "art_superblock layout must be 4096 bytes");
_Static_assert(sizeof(xa_meta_hot) == 64, "art_meta_hot layout must be 64 bytes");
_Static_assert(sizeof(xa_source_rec) == 152, "art_source_rec layout must be 152 bytes");

struct xa_store {
    char          dir[4096];
    int           fd_super[2];
    int           fd_events;
    int           fd_meta_hot;
    int           fd_sources;
    int           fd_src_body;
    int           fd_src_meta;
    int           fd_text;
    xa_superblock sb;
    int           active_super;
    char         *ns_names[XA_MAX_NS];
    uint32_t      n_ns;
    // small rolling ring of recently emitted source_ids to collapse multi-chunk adds cleanly
    uint64_t      recent_src[256];
    size_t        recent_pos;
};

static int pread_exact(int fd, void *buf, size_t len, uint64_t off) {
    unsigned char *p = buf;
    size_t         got = 0;
    while (got < len) {
        const ssize_t n = pread(fd, p + got, len - got, (off_t) (off + got));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return 0;
        }
        if (n == 0) {
            return 0;
        }
        got += (size_t) n;
    }
    return 1;
}

static int open_ro(const char *dir, const char *name) {
    char path[4200];
    if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int) sizeof path) {
        return -1;
    }
    return open(path, O_RDONLY | O_CLOEXEC);
}

static void free_ns(xa_store *s) {
    for (uint32_t i = 0; i < s->n_ns; i++) {
        free(s->ns_names[i]);
        s->ns_names[i] = NULL;
    }
    s->n_ns = 0;
}

static void load_ns(xa_store *s) {
    char path[4200];
    if (snprintf(path, sizeof path, "%s/ns.tbl", s->dir) >= (int) sizeof path) {
        return;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return;
    }
    uint32_t n = 0;
    if (fread(&n, 4, 1, f) != 1) {
        fclose(f);
        return;
    }
    free_ns(s);
    for (uint32_t i = 0; i < n && i < XA_MAX_NS; i++) {
        uint32_t len = 0;
        if (fread(&len, 4, 1, f) != 1 || len > 4096u) {
            break;
        }
        char *str = malloc((size_t) len + 1);
        if (str == NULL) {
            break;
        }
        if (len > 0 && fread(str, 1, len, f) != len) {
            free(str);
            break;
        }
        str[len] = 0;
        s->ns_names[s->n_ns++] = str;
    }
    fclose(f);
}

void xa_close(xa_store *s) {
    if (s == NULL) {
        return;
    }
    if (s->fd_super[0] >= 0) close(s->fd_super[0]);
    if (s->fd_super[1] >= 0) close(s->fd_super[1]);
    if (s->fd_events >= 0) close(s->fd_events);
    if (s->fd_meta_hot >= 0) close(s->fd_meta_hot);
    if (s->fd_sources >= 0) close(s->fd_sources);
    if (s->fd_src_body >= 0) close(s->fd_src_body);
    if (s->fd_src_meta >= 0) close(s->fd_src_meta);
    if (s->fd_text >= 0) close(s->fd_text);
    free_ns(s);
    free(s);
}

int xa_refresh(xa_store *s, xa_info *info_out) {
    if (s == NULL) {
        return -1;
    }
    xa_superblock sb[2];
    int           ok[2] = {0, 0};
    for (int i = 0; i < 2; i++) {
        if (s->fd_super[i] >= 0 && pread_exact(s->fd_super[i], &sb[i], sizeof sb[i], 0) &&
            memcmp(sb[i].magic, "ARTICHO1", 8) == 0 && sb[i].version == 1u) {
            ok[i] = 1;
        }
    }
    if (!ok[0] && !ok[1]) {
        return -1;
    }
    const int best = (ok[1] && (!ok[0] || sb[1].generation > sb[0].generation)) ? 1 : 0;
    const uint32_t prev_ns = s->n_ns;
    s->sb                  = sb[best];
    s->active_super        = best;
    if (s->n_ns == 0 || s->sb.ns_count != prev_ns) {
        load_ns(s);
    }
    if (info_out != NULL) {
        struct stat st;
        info_out->generation   = s->sb.generation;
        info_out->mem_slots    = s->sb.mem_slot_count;
        info_out->active_mems  = s->sb.active_mem_count;
        info_out->src_slots    = s->sb.src_slot_count;
        info_out->text_slab_len = s->sb.text_slab_len;
        info_out->src_body_len = s->sb.src_body_slab_len;
        info_out->event_count  = s->sb.event_count;
        info_out->events_bytes = (fstat(s->fd_events, &st) == 0 && st.st_size > 0) ? (uint64_t) st.st_size : 0u;
        info_out->ns_count     = s->sb.ns_count;
        info_out->active_super = best;
    }
    return 0;
}

xa_store *xa_open(const char *root_dir) {
    if (root_dir == NULL || !root_dir[0]) {
        return NULL;
    }
    xa_store *s = calloc(1, sizeof *s);
    if (s == NULL) {
        return NULL;
    }
    s->fd_super[0] = s->fd_super[1] = s->fd_events = s->fd_meta_hot = -1;
    s->fd_sources = s->fd_src_body = s->fd_src_meta = s->fd_text = -1;
    if (snprintf(s->dir, sizeof s->dir, "%s/.index/agents.art", root_dir) >= (int) sizeof s->dir) {
        xa_close(s);
        return NULL;
    }
    s->fd_super[0] = open_ro(s->dir, "super.0");
    s->fd_super[1] = open_ro(s->dir, "super.1");
    s->fd_events   = open_ro(s->dir, "events.log");
    s->fd_meta_hot = open_ro(s->dir, "meta_hot.idx");
    s->fd_sources  = open_ro(s->dir, "sources.idx");
    s->fd_src_body = open_ro(s->dir, "sources.slab");
    s->fd_src_meta = open_ro(s->dir, "source_meta.slab");
    s->fd_text     = open_ro(s->dir, "text.slab");
    if ((s->fd_super[0] < 0 && s->fd_super[1] < 0) || s->fd_events < 0 || s->fd_meta_hot < 0 ||
        s->fd_sources < 0 || s->fd_src_body < 0 || s->fd_src_meta < 0 || s->fd_text < 0) {
        xa_close(s);
        return NULL;
    }
    if (xa_refresh(s, NULL) != 0) {
        xa_close(s);
        return NULL;
    }
    return s;
}

const char *xa_dir(const xa_store *s) {
    return s != NULL ? s->dir : NULL;
}

int xa_cursor_load(const char *path, xa_cursor *c) {
    memset(c, 0, sizeof *c);
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return 0;
    }
    char     magic[8];
    uint64_t v[4];
    const int ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "XKSART01", 8) == 0 && fread(v, sizeof v[0], 4, f) == 4;
    fclose(f);
    if (!ok) {
        return -1;
    }
    c->events_off  = v[0];
    c->last_src_id = v[1];
    c->last_mem_id = v[2];
    c->last_gen    = v[3];
    return 1;
}

int xa_cursor_save(const char *path, const xa_cursor *c) {
    char tmp[4200];
    if (snprintf(tmp, sizeof tmp, "%s.tmp", path) >= (int) sizeof tmp) {
        return -1;
    }
    FILE *f = fopen(tmp, "wb");
    if (f == NULL) {
        return -1;
    }
    const uint64_t v[4] = {c->events_off, c->last_src_id, c->last_mem_id, c->last_gen};
    const int      ok   = fwrite("XKSART01", 1, 8, f) == 8 && fwrite(v, sizeof v[0], 4, f) == 4 &&
                   fflush(f) == 0 && fsync(fileno(f)) == 0 && fclose(f) == 0 && rename(tmp, path) == 0;
    if (!ok) {
        unlink(tmp);
        return -1;
    }
    return 0;
}

int xa_seek_tail(xa_store *s, xa_cursor *c) {
    xa_info info;
    if (xa_refresh(s, &info) != 0) {
        return -1;
    }
    c->events_off  = info.events_bytes;
    c->last_src_id = info.src_slots;
    c->last_mem_id = info.mem_slots;
    c->last_gen    = info.generation;
    return 0;
}

static void fmt_turn_name(int64_t ts_us, const char *role, const uint8_t sha[32], char out[128]) {
    const time_t sec = (time_t) (ts_us / 1000000);
    const int    ms  = (int) ((ts_us % 1000000 + 1000000) % 1000000) / 1000;
    struct tm    tm;
    localtime_r(&sec, &tm);
    char ts[32];
    strftime(ts, sizeof ts, "%Y-%m-%d_%H-%M-%S", &tm);
    snprintf(out, 128, "%s.%03d_%.31s_%02x%02x%02x%02x.md", ts, ms, role, sha[0], sha[1], sha[2], sha[3]);
}

// Parses "xksm-turn://<harness>/<session>/<role>/<ts_us>"
static int parse_turn_uri(const char *uri, char harness[49], char sess[96], char role[32], int64_t *ts_out) {
    static const char PFX[] = "xksm-turn://";
    if (strncmp(uri, PFX, sizeof PFX - 1) != 0) {
        return 0;
    }
    const char *p  = uri + sizeof PFX - 1;
    const char *s1 = strchr(p, '/');
    if (s1 == NULL || s1 == p) return 0;
    const char *s2 = strchr(s1 + 1, '/');
    if (s2 == NULL || s2 == s1 + 1) return 0;
    const char *s3 = strchr(s2 + 1, '/');
    if (s3 == NULL || s3 == s2 + 1) return 0;
    const size_t hl = (size_t) (s1 - p), sl = (size_t) (s2 - (s1 + 1)), rl = (size_t) (s3 - (s2 + 1));
    snprintf(harness, 49, "%.*s", (int) (hl < 48 ? hl : 48), p);
    snprintf(sess, 96, "%.*s", (int) (sl < 95 ? sl : 95), s1 + 1);
    snprintf(role, 32, "%.*s", (int) (rl < 31 ? rl : 31), s2 + 1);
    *ts_out = strtoll(s3 + 1, NULL, 10);
    return 1;
}

static void strip_trace_suffix(const char *ns, char out[49]) {
    const size_t n = strlen(ns);
    if (n > 6 && strcmp(ns + n - 6, "-trace") == 0) {
        snprintf(out, 49, "%.*s", (int) (n - 6 < 48 ? n - 6 : 48), ns);
    } else {
        snprintf(out, 49, "%.48s", ns);
    }
}

static int recent_has_or_add(xa_store *s, uint64_t src_id) {
    for (size_t i = 0; i < 256; i++) {
        if (s->recent_src[i] == src_id) {
            return 1;
        }
    }
    s->recent_src[s->recent_pos] = src_id;
    s->recent_pos                = (s->recent_pos + 1) & 255u;
    return 0;
}

long long xa_poll(xa_store *s, xa_cursor *c, xa_turn_fn fn, void *ctx) {
    xa_info info;
    if (xa_refresh(s, &info) != 0) {
        return -1;
    }
    if (c->events_off > info.events_bytes) {
        // Store was rebuilt/compacted: reset cursor safely
        c->events_off  = 0;
        c->last_src_id = 0;
        c->last_mem_id = 0;
    }
    uint64_t  off       = c->events_off;
    long long delivered = 0;

    while (off + 24 <= info.events_bytes) {
        unsigned char hdr[24];
        if (!pread_exact(s->fd_events, hdr, sizeof hdr, off)) {
            break;
        }
        int64_t  mem_id = 0, at_us = 0;
        uint32_t al = 0, dl = 0;
        memcpy(&mem_id, hdr, 8);
        memcpy(&at_us, hdr + 8, 8);
        memcpy(&al, hdr + 16, 4);
        memcpy(&dl, hdr + 20, 4);
        if (al > 1024u || dl > 65536u || off + 24u + al + dl > info.events_bytes) {
            break; // partial record still being written: retry next cycle
        }
        char action[32] = "";
        if (al > 0) {
            const size_t take = al < sizeof action - 1 ? al : sizeof action - 1;
            if (!pread_exact(s->fd_events, action, take, off + 24u)) {
                break;
            }
            action[take] = 0;
        }
        off += 24u + al + dl;

        if (strcmp(action, "add") != 0 || mem_id <= 0 || (uint64_t) mem_id > info.mem_slots) {
            continue;
        }
        if ((uint64_t) mem_id > c->last_mem_id) {
            c->last_mem_id = (uint64_t) mem_id;
        }

        xa_meta_hot mh;
        if (!pread_exact(s->fd_meta_hot, &mh, sizeof mh, (uint64_t) (mem_id - 1) * sizeof mh)) {
            continue;
        }
        if (mh.id != mem_id || mh.state == 0) {
            continue; // deleted or uncommitted slot
        }

        if (mh.source_id > 0 && (uint64_t) mh.source_id <= info.src_slots) {
            const uint64_t sid = (uint64_t) mh.source_id;
            if (sid <= c->last_src_id || recent_has_or_add(s, sid)) {
                continue; // another chunk of an already-processed source turn
            }
            xa_source_rec sr;
            if (!pread_exact(s->fd_sources, &sr, sizeof sr, (sid - 1u) * sizeof sr)) {
                continue;
            }
            if (sr.id != mh.source_id || !(sr.flags & 1u) || sr.body_off == UINT64_MAX || sr.body_len == 0 ||
                sr.body_off + sr.body_len > info.src_body_len || sr.uri_off + sr.uri_len > s->sb.src_meta_slab_len) {
                continue;
            }
            char uri[512];
            const size_t ulen = sr.uri_len < sizeof uri - 1 ? sr.uri_len : sizeof uri - 1;
            if (!pread_exact(s->fd_src_meta, uri, ulen, sr.uri_off)) {
                continue;
            }
            uri[ulen] = 0;

            char    harness[49], sess[96], role[32], file[128];
            int64_t turn_ts = mh.created_us;
            int     has_hdr = 0;
            if (parse_turn_uri(uri, harness, sess, role, &turn_ts)) {
                has_hdr = 1;
            } else {
                const char *ns = mh.ns_id < s->n_ns ? s->ns_names[mh.ns_id] : "default";
                strip_trace_suffix(ns, harness);
                snprintf(sess, sizeof sess, "source-%llu", (unsigned long long) sid);
                snprintf(role, sizeof role, "note");
            }
            const size_t   blen = sr.body_len < XA_MAX_BODY ? (size_t) sr.body_len : XA_MAX_BODY;
            unsigned char *buf  = malloc(blen + 1);
            if (buf == NULL) {
                continue;
            }
            if (!pread_exact(s->fd_src_body, buf, blen, sr.body_off)) {
                free(buf);
                continue;
            }
            buf[blen] = 0;
            unsigned char dig[32];
            xk_sha256(buf, blen, dig);
            const int sha_bad = sr.body_len < XA_MAX_BODY && memcmp(dig, sr.sha256, 32) != 0;
            fmt_turn_name(turn_ts ? turn_ts : at_us, role, sr.sha256, file);

            const xa_turn turn = {
                .harness    = harness,
                .session    = sess,
                .file       = file,
                .role       = role,
                .buf        = buf,
                .len        = blen,
                .has_header = has_hdr,
                .sha_bad    = sha_bad,
                .source_id  = sid,
                .mem_id     = (uint64_t) mem_id,
            };
            fn(&turn, ctx);
            free(buf);
            if (sid > c->last_src_id) {
                c->last_src_id = sid;
            }
            delivered++;
        } else if (mh.text_len > 0 && mh.text_off + mh.text_len <= info.text_slab_len) {
            const char *ns = mh.ns_id < s->n_ns ? s->ns_names[mh.ns_id] : "default";
            char        harness[49], file[128];
            strip_trace_suffix(ns, harness);
            const size_t   tlen = mh.text_len < XA_MAX_BODY ? (size_t) mh.text_len : XA_MAX_BODY;
            unsigned char *buf  = malloc(tlen + 1);
            if (buf == NULL) {
                continue;
            }
            if (!pread_exact(s->fd_text, buf, tlen, mh.text_off)) {
                free(buf);
                continue;
            }
            buf[tlen] = 0;
            unsigned char dig[32];
            xk_sha256(buf, tlen, dig);
            fmt_turn_name(mh.created_us ? mh.created_us : at_us, "note", dig, file);
            const xa_turn turn = {
                .harness    = harness,
                .session    = "notes",
                .file       = file,
                .role       = "note",
                .buf        = buf,
                .len        = tlen,
                .has_header = 0,
                .sha_bad    = 0,
                .source_id  = 0,
                .mem_id     = (uint64_t) mem_id,
            };
            fn(&turn, ctx);
            free(buf);
            delivered++;
        }
    }
    c->events_off = off;
    c->last_gen   = info.generation;
    return delivered;
}
