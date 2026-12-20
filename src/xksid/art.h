// art: strictly read-only MVCC cursor over XKS-Memory's Artichoke store (agents.art/).
// Opens every file O_RDONLY, acquires zero write locks, writes nothing under XKSM_HOME,
// and validates every offset against the active double-buffered superblock (super.0 / super.1).

#ifndef XKSID_ART_H
#define XKSID_ART_H

#include <stddef.h>
#include <stdint.h>

typedef struct xa_cursor {
    uint64_t events_off;   // next byte offset to read in events.log
    uint64_t last_src_id;  // highest processed source_id (dedups multi-chunk turns)
    uint64_t last_mem_id;  // highest processed memory_id
    uint64_t last_gen;     // active superblock generation at last poll
} xa_cursor;

typedef struct xa_info {
    uint64_t generation;
    uint64_t mem_slots;
    uint64_t active_mems;
    uint64_t src_slots;
    uint64_t text_slab_len;
    uint64_t src_body_len;
    uint64_t event_count;
    uint64_t events_bytes;
    uint32_t ns_count;
    int      active_super;
} xa_info;

typedef struct xa_turn {
    const char          *harness;
    const char          *session;
    const char          *file;      // canonical YYYY-MM-DD_HH-MM-SS.mmm_ROLE_SHA8.md
    const char          *role;
    const unsigned char *buf;       // full turn body (with header if source, else raw text)
    size_t               len;
    int                  has_header; // 1 when buf starts with XKS-Memory's header line
    int                  sha_bad;    // 1 when computed SHA-256 differs from Artichoke's stored digest
    uint64_t             source_id;  // >0 for sources.slab turn, 0 for direct text.slab note
    uint64_t             mem_id;
} xa_turn;

typedef void (*xa_turn_fn)(const xa_turn *turn, void *ctx);

typedef struct xa_store xa_store;

// Opens ROOT/.index/agents.art strictly read-only. Returns NULL if absent or invalid.
xa_store *xa_open(const char *root_dir);
void      xa_close(xa_store *s);

// Refreshes the active MVCC superblock snapshot and ns.tbl. Returns 0 on success.
int xa_refresh(xa_store *s, xa_info *info_out);

// Loads or saves cursor state inside xksid's own state dir (never inside XKSM_HOME).
int xa_cursor_load(const char *path, xa_cursor *c); // returns 1 if loaded, 0 if missing, -1 on error
int xa_cursor_save(const char *path, const xa_cursor *c);

// Advances cursor to the current tail of events.log without scanning historical events.
int xa_seek_tail(xa_store *s, xa_cursor *c);

// Reads all new "add" events from events.log starting at c->events_off, resolves full turn
// bodies from sources.slab (or text.slab for notes), verifies SHA-256, and invokes fn.
// Returns number of turns delivered (>= 0), or -1 on error.
long long xa_poll(xa_store *s, xa_cursor *c, xa_turn_fn fn, void *ctx);

// Path to the Artichoke directory (for attaching a single inotify watch).
const char *xa_dir(const xa_store *s);

#endif
