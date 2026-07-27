# OptMem — how it works

Notes on [VictorTaelin/OptMem](https://github.com/VictorTaelin/OptMem), cloned
into `OptMem/` (git-ignored; re-clone with
`git clone https://github.com/VictorTaelin/OptMem.git OptMem`).

## The pitch

Permanent memory for an AI agent, made of two things: a ~426-token prompt block
you paste into `CLAUDE.md`/`AGENTS.md`, and one dependency-free Python file
(`memo`, 829 lines). No server, no database, no embeddings, no vector search,
no background process. Everything is plain files under `~/.optmem/memory`.

## The core idea

Two data structures, one rule.

1. **`LOG.txt`** — every memory ever recorded, one line each, append-only,
   never edited. This is the ground truth.
2. **`TREE/`** — a binary merge tree over the log. Memories `#0-1` merge into
   one summary line, `#2-3` into another, those two merge into `#0-3`, and so
   on. Pure cache: delete it and it rebuilds.

The rule: **detail decays with age.** A session's memory context has a fixed
line budget (`WAKE_LINES`, default 208 ≈ 16k tokens). Recent memories are
printed verbatim; older ones are printed as progressively coarser tree nodes.
The memory grows without bound, the context you pay for does not.

Real output, with the budget dialed down to 6 lines and 40 memories recorded:

```
#0-15  summary of block 0-15
#16-31 summary of block 16-31
#32-35 summary of block 32-35
#36-37 summary of block 36-37
#38 2026-07-27 memory number 39 happened
#39 2026-07-27 memory number 40 happened
You are awake.
```

Notice the shape: half the log collapsed into one line, the last two memories
verbatim, a geometric ramp between them.

## The compressor is the agent

This is the part that makes it work at all. `memo` never summarizes anything —
it has no model and makes no network calls. It only *schedules* compressions
and hands them back as prompts:

```
Compress memories #0-1 into one line of at most 280 characters.
Keep what has lasting effect, drop what does not. Invent nothing.

  #0 2026-07-27 memory number 1 happened
  #1 2026-07-27 memory number 2 happened

9 compressions remain after this one.
Run: ~/.optmem/memo nap 0-1 "<your line>"
```

The agent reads that, writes the line, calls `memo nap 0-1 "..."`, and the
summary lands in the tree. The intelligence is borrowed from the session that
happens to be running — which is why nothing runs in the background, and why
there is no API key anywhere in the project.

Blocks of ≤ 16 memories (`RAW_MAX`) are compressed from the raw log lines;
bigger blocks are compressed from their two child summaries, so the model never
sees more than 16 lines at a time regardless of how big the block is.

Merges are metered out one at a time, appended to the output of `note`. Over
`T` memories the tree needs about `T` internal nodes total, so it's roughly one
compression per note, amortized — the cost never spikes.

## The commands

| | |
|---|---|
| `memo wake` | print the decayed memory context; first call of every session |
| `memo note "..."` | append one memory (≤ 280 bytes, one line) |
| `memo nap [id "..."]` | answer the pending compression |
| `memo recall <regex>` | grep every memory ever recorded |
| `memo zoom <lo>-<hi>` | expand one tree node into its two halves |
| `memo forget <lo>-<hi>` | drop a bad summary; the next nap rebuilds it |
| `memo config [K=V]` | show/change the sizes |
| `memo init` / `import` | create the store / bulk-load dated history |

`wake` and `zoom` are the read path, and they compose: `wake` gives a
zoomed-out view of a lifetime, and when the agent notices a node that looks
relevant (`#0-15 ...`), `zoom 0-15` opens it into `#0-7` and `#8-15`, down to
raw memories. Navigation is the agent's job; the tool only reads.

## Implementation details worth stealing

**Fixed-width records, so position is identity.** `LOG.txt` uses 320-byte
records, `TREE/<size>` uses 288-byte records, both space-padded. Memory `i`
lives at byte `i*320`; block `[lo,hi)` of size `s` lives in file `TREE/s` at
byte `(lo/s)*288`. Every lookup is one `seek`. There is no index file to keep
in sync, and nothing to corrupt. Padding costs ~2x on disk and buys O(1)
everywhere — at a million memories (608 MB) `wake` is ~0.03s.

**Level length *is* the progress marker.** Each `TREE/<size>` file holds a
dense prefix, so `pending()` finds outstanding work with one `stat` per level
(`log2(T)` stats), never a scan.

**The block selection** (`cover` in `memo:102`) tiles `[0,T)` with aligned
power-of-two blocks, keeping a block whole iff `size ≤ alpha * (T - lo)` — that
`T - lo` is the block's age, so old blocks may be coarse and recent ones may
not. `alpha` is binary-searched (60 iterations) for the largest one that fits
the budget, then leftover budget is spent splitting the *most recent* coarse
block, because detail is worth most in the present.

**Crash and concurrency safety.** All writes take an `flock` on `.lock`; ids
are assigned *inside* the lock so two parallel sessions never collide; writes
`fsync`. A partial trailing record left by a crash is truncated by `repair()`
before the next append — without that, one torn write would misalign every
record after it. `tree_put` refuses to write a block out of order, so a losing
racer gets "was settled or forgotten meanwhile" instead of a corrupt tree.

**Output paging is a transport concern, not a memory concern.** Harnesses
truncate long command output differently (the comments cite Claude Code cutting
the middle at 30k chars, pi cutting the head at 50 KB, Codex budgeting 10k
tokens). So `wake` splits into parts under `PART_CHARS`/`PART_LINES` and each
part is rendered *as of a snapshot `T`* — `wake 2 296` — so a note landing
between two parts cannot shift a boundary and silently drop a line. The
"run the next part" footer is printed last, because that's the one position
that survives every harness's truncation.

**Failure modes point at their own fix.** No traceback ever reaches the agent:
`OSError` is caught in `main` and reformatted, a corrupt summary prints
`Run: memo forget 4-7`, and every command the tool prints is one that actually
runs (`ME = pretty(__file__)`, because after `curl | sh` nothing is on `PATH`).
`wake` refuses only when the document it must print genuinely needs a missing
summary; work the document doesn't need is handed over *after* the read, so it
costs no round trip.

**Only `init` may create the store.** Any other command against a missing
directory errors out — otherwise a typo in `$MEMORY_DIR` would silently open an
empty store and the agent would wake with no past and start a second identity.

**`forget` is truncation, not deletion.** It cuts each level file back to the
bad block and lets `nap` recompute; the log is never touched, so nothing is
actually lost.

**`recall` streams.** One pass over the log holding only a bounded `deque` of
the newest matches — a vague regex must not pull 300 MB into memory.

## Sizes

```
WAKE_LINES   208   the memory context: how many lines wake prints
ENTRY_CHARS  280   the longest one memory may be, in bytes
PART_CHARS   20000 output paging: largest part, in bytes
PART_LINES   500   output paging: largest part, in lines
```

`WAKE_LINES` is a *reading* budget, not a storage budget — change it in either
direction at any time and nothing is recomputed. `$MEMORY_DIR` relocates the
store (a synced folder, a git repo).

## Test suite

`python3 test.py` checks the invariants against a synthetic life of thousands
of memories, with a fake compressor (join + truncate) so runs are deterministic
and free. Here: **193940 passed, 1 failed** — the single failure is
environmental, not a bug. That test `chmod 0`s a tree level and expects
`Permission denied`; this container runs as uid 0, and root bypasses the mode
bits, so the test's premise never holds.

## The catch

Compression is lossy and irreversible in the tree: once `#0-15` is one line,
that's what future sessions see unless they `zoom` or `recall`. The raw log is
never edited, so nothing is truly lost — but the agent has to *think to go
look*, and quality depends entirely on the judgment of whichever session
happened to answer that `nap`. A lazy summary written on day 3 is what day 300
inherits. `forget` exists for exactly this.
