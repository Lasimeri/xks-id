TITLE@one host, no GPU at run time: Artichoke cursor, AF_UNIX taint gate, BF16 vectors, Tier-2 d1
┌─ agent harnesses ────┐@ every turn       @┌─ XKS-Memory v1.0, unmodified ┐@@
│ Claude,AGY,Codex,omp │@─────────────────▶@│ .index/agents.art (MVCC RO)  │@@
└──────────────────────┘@@└──────────────────────────────┘@@
┌─ decision model ─────┐@ offline / Tier-2 @┌─ local vectors + Tier-2 CPU ─┐@@
│ LiquidAI d1-2B BF16  │@─────────────────▶@│ dvec.vec.bf16 (524M AVX2) +  │@@
│ GGUF optional verify │@@│ pure-C d1-2B BF16 verifier   │@@
└──────────────────────┘@@└──────────────┬───────────────┘@@
RAW@{57}▼@
┌─ Artichoke / turns ──┐@ inotify + 5 us   @┌─ xksid watch (--artichoke) ──┐@@┌─ state ────────┐
│ agents.art events.log│@─────────────────▶@│ 30 rules + exact V602 offsets│@───▶@│ alerts.tsv     │
│ or ROOT/H/S/*.md     │@@│ BF16 L6 + optional --d1 veto │@@│ art.cursor     │
│ MCP/skills audit-mcp │@@│ AF_UNIX socket (33-75 us RPC)│@@│ dvec.vec.bf16  │
└──────────────────────┘@@└──────────────┬───────────────┘@@│ xksid.sock     │
RAW@{57}▼@│ l6.cut, benign │
┌─ the observed model ─┐@ notice / gate    @┌─ xksid hook ─────────────────┐@@│ delivered.txt  │
│ PreToolUse taint ask │@◀─────────────────@│ inline PostToolUse (0-delay) │@◀───@│ stats, sessions│
│ PreInvocation + Stop │@@│ PreToolUse sink gate + notice│@@│                │
└──────────────────────┘@@└──────────────────────────────┘@@│                │
┌─ operator ───────────┐@ terminal         @┌─ xksid-tui (Rust, std only) ─┐@@│                │
│ desktop notification │@◀─────────────────@│ alerts, sessions, statistics │@◀───@│                │
│ acknowledge, feedback│@@│ feedback -> xksid feedback   │@@│                │
└──────────────────────┘@@└──────────────────────────────┘@@└────────────────┘
