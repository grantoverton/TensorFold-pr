# Native environment validation

Malformed numeric settings are refused at startup with the variable, supplied value and accepted forms.
The same parser is used by direct CUDA entry points. An unset variable keeps its existing default.
A valid value keeps its existing meaning, including documented caps and clamping.
Diagnostics quote and escape the supplied text so it cannot create another terminal line.
[Environment variable names](environment-names.md) lists every name the source reads, tagged by what it can write, log or load.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_CACHE_EVICT` | `main` (default) or `decayed_resume`. The opt-in gives recently resumed RAM snapshots bounded recency credit, within the same cache budget. It changes victim choice, not stored state or token arithmetic. Paged stores keep their own policy. Blank keeps `main`; other values are refused at server startup. |
| `TENSORFOLD_VIDEO_TOKENS` | Nonnegative whole video-token budget; default 16384; stored as an unsigned 64-bit count |
| `TENSORFOLD_MAX_PDF_PAGES` | Whole count 1 through 4294967295, capped by `--vision-max-images`; default min(16, image limit) |
| `TENSORFOLD_REQUEST_LOG_REPLIES` | Exactly `0` or `1`; default 0. With `1` each request line becomes `{"type":"request","id":…,"body":…}`, so it pairs with its reply. `1` also appends one reply record (text, reasoning, finish reason, usage, timings, or a refusal's message) after each finished reply, beside its request in the `TENSORFOLD_REQUEST_LOG` file, under the same owner-only rules; records are bounded (8 MiB a record, 4 KiB a refusal's message), a request record past 8 MiB is refused, and its reply is still recorded, writers serialize on a `.lock` file beside the log, the log rotates to a `.1` file at 64 MiB, an archive larger than the limit is cut to the limit, so the two files never hold more than `2 × limit`, and it is POSIX-only because Windows would inherit the file's access (`TENSORFOLD_REQUEST_LOG` alone writes no file there either); background requests write neither, and off keeps the file request lines only |
| `TENSORFOLD_PARALLEL` | Whole count 1 through 4096, or `auto` (`auto` = 8); default: what `--parallel` says. Read only when `--parallel` is not on the command line, so the flag wins; blank keeps the default; other values are refused at server startup |
| `TENSORFOLD_PRESSURE_CACHE_PERCENT` | Whole percentage 0 through 100; default 50 |
| `TENSORFOLD_PREFIX_WAIT_MS` | Whole milliseconds 0 through 4294967295; zero disables waiting; default 60000 |
| `TENSORFOLD_PRIORITY_AGE_MS` | Whole milliseconds 0 through 4294967295; default 0. Above 0, a background request queued for at least this long may be admitted before foreground requests. Eligibility, memory and lane limits still apply; 0 keeps foreground-first FIFO |
| `TENSORFOLD_PULL_CONNECT_SECONDS` | Whole seconds 1 through 4294967295; how long `pull` waits for a connection to the hub, the storage host or the proxy; default 30 |
| `TENSORFOLD_PULL_STALL_SECONDS` | Whole seconds 1 through 4294967295; how long `pull` waits for the next byte before it resumes the file with a range request (at most 3 times); default 60 |
| `TENSORFOLD_RESTORE_PREFETCH` | Whole unsigned 64-bit count, capped at 65536; zero disables reading ahead; default 2 |
| `TENSORFOLD_RESTORE_PREFETCH_GIB` | Whole unsigned 64-bit GiB count, capped at 16777216; default 16 |
| `TENSORFOLD_RESTORE_PREFETCH_MS` | Whole unsigned 64-bit milliseconds, capped at 1099511627776; default 30000 |
| `TENSORFOLD_TOOL_ID_KEY_FILE` | The path of the file that holds the key for tool-call ids and cache salts ([API](api.md#messages-and-tools)). The file must be a regular file, not a link, that only its owner can read or write (`chmod 600`), with 32 to 4096 bytes in it, and the path must not contain control characters. When this is unset, each server process makes its own random key. If the file is wrong, the server does not start; the message names this setting but never shows the path or what the file holds |
| `TF_RANK_SECRET_FILE` | The path of the file that holds the key the ranks of a multi-GPU group prove to each other ([SECURITY.md](../SECURITY.md#ranks-on-more-than-one-host)). The file must be a regular file (a symbolic link to one is followed) that only its owner can read or write (`chmod 600`), with 32 to 4096 bytes in it, and the path must not contain control characters. When this is unset or blank, ranks meet only on one host. `serve --rank-secret FILE` sets it |
| `TF_CACHE_WHY` | Exactly `0` or `1`; default off. `1` adds `prompt_cache` to each reply's `tensorfold` block: why its prompt resumed no further ([API](api.md#prompt-cache-reasons)). Only for a single-user server: the reason reads other clients' kept prompts |
| `TF_STARTUP_RECEIPT` | Exactly `0` or `1`; default off. `1` writes the startup and first completion receipts |
| `TENSORFOLD_DEVICE_CHECK` | Exactly `0` or `1`; default 1. `0` skips serve's pre-load check against the saved [device profile](device.md) |
| `TF_SHARED_PRICE_LOG` | Exactly `0` or `1`; default off. `1` logs, at an engine's first priced shared round, the load-time shared forward costs and head steps, then one `shared price: round` line a priced shared round: its trial flag, rows, time, each stream's drafts and next depth, the plain and row prices and each stream's acceptance estimates |
| `TF_CUDA_DEVICE` | Whole ordinal 0 through 4294967295, or empty; default 0 |
| `TF_CUDA_SCHED` | `auto`, `spin`, `yield` or `blocking`: how a CUDA server's host thread waits for its GPU, set on the primary context before it starts. Unset or blank keeps the driver's `auto`, which spins when the machine has more cores than active contexts. `blocking` sleeps until the GPU signals; it changes host scheduling only, not launches or tokens. Other values are refused at server startup. |
| `TF_CUDA_SEGMENTS` | Whole count 1 through 4, or empty; default 1 |
| `TENSORFOLD_CUDA_KERNELS` | A path without control characters, used as given: a captured kernel set's folder, or `native` for the engine's own kernels. Unset uses the binary's bundled set for the GPU when it has one, else the engine's own kernels. A family that runs only on the engine's own kernels (Qwen3 among them) refuses any other value; Qwen3 reads a blank value as unset |
| `TF_CUDA_CARVEOUT` | Exactly `0` or `1`; default off |
| `TF_CUDA_CARVEOUT_MIB` | Positive whole MiB count whose byte size fits the platform, or empty for 1792 MiB |
| `TENSORFOLD_KOLIBRI_GRAPHS` | Kolibri-1 on CUDA: exactly `0` or `1`; unset or blank is `1`. `1` replays one-row decode steps and multi-row decode rounds from CUDA graphs captured once a shape; `0` runs both eager. Tokens are the same either way |
| `TF_CUDA_POOL_AFTER_WARMUP` | Dense Qwen 3.5/3.8 on CUDA: exactly `0` or `1`; default `0` (blank is refused). `1` sizes the still-empty KV page pool again after warm-up from the free memory then measured, under the same reserve and cap; it applies only to a one-rank paged serve with `--prompt-cache-gib 0` and without `--slide` or vision, and other modes keep their startup pool. A pool that cannot keep its pages and the reserve is refused by name; `/memory` reports the decision |
| `TF_Q27_COPY_ROWS` | Whole u32 count; zero disables copied rows; default 48 |
| `TF_Q27_DRAFT_SLOTS` | Whole u32 count, clamped to 1 through the lane stream limit; default 8. DFlash2 can draft for at most the smaller of this count and the admitted streams, and none without a drafter. Under `--mtp-drafts` the MTP head drafts every stream and this does nothing. |
| `TF_Q27_DFLASH_ADAPTIVE_BLOCK` | Qwen3.8-27B on Metal: exactly `0` or `1`; default 0. `1` lets a lone stream's DFlash2 block narrow from 16 to 8 rows after 8 consecutive rounds landing at most 4 tree drafts, and return to 16 after a round landing 6 or more. Only the drafter's proposal changes. |
| `TF_Q27_DFLASH_ABSORB_BATCH` | Qwen3.8-27B on Metal: exactly `0` or `1`; default `0`. `1` absorbs a shared round's new DFlash2 taps for up to 128 rows across streams in one pass, each stream's results in its own caches. |
| `TF_Q27_KV_GROW` | Qwen3.8-27B on Metal: `0` (the default: every slot holds the whole context) or a row count that is a multiple of 16, at most 4294967280; blank and other text are refused. A slot starts at that many rows, grows to a need rounded up to the step or a quarter more, at most the context, and gives the rows back when its stream ends; drafter tap rings grow the same way. Read when the K/V is not paged; checked at every Metal start |
| `TF_MTP_DRAFTS` | Whole u32 count, clamped to 1 through the drafter's window less one (`0` is clamped to `1` on SenseNova-Loop MTP); existing depth when unset (`3` on SenseNova-Loop MTP) |
| `TF_CUDA_PREFILL_TRACE` | Exactly `0` or `1`; default off. One Qwen CUDA prompt stage ledger on stderr; event polling only, no additional waits. Physical RSS peak is process lifetime including instrumentation. |
| `TF_TIMING` | Exactly `0` or `1`; default off (each call's wall time on stderr while set) |
| `TF_NO_TREES` | Exactly `0` or `1`; default off. `1` keeps the CUDA drafter's chains only, and retains precedence over `TF_DRAFT_NODES` |
| `TF_DFLASH_QL_SPAN` | Exactly `0` or `1`; default off. `1` drafts a ModelOpt NVFP4 or FP8 head over the DFlash2 vocabulary spans; other head formats stay whole |
| `TF_DFLASH_GRAPH` | Exactly `0` or `1`; default off. `1` replays DFlash2 holds and live absorbs from CUDA graphs, with the same kernels and arguments in the same order |
| `TF_QWEN_DRAFT_FULL_HEAD` | Exactly `0` or `1`; default on. Read once when a CUDA DFlash2 drafter starts. Every hold with a wide stream goes through one full head, one top-k and one word readback; `0` restores the split path, and all-narrow holds are unchanged |
| `TF_QWEN_GRAPH_STATS` | Exactly `0` or `1`; default off. Read once when a CUDA DFlash2 drafter starts. `1` prints per-stream-count, width-mode and width-mask hold counters at shutdown: captures, replays, eager frames, key misses, evictions and width-not-graphable frames. It changes no launches or tokens |
| `TF_MTP_TREES` | Exactly `0` or `1`; default off (1 turns the MTP drafter's trees on) |
| `TF_MTP_BATCH` | Exactly `0` or `1`; default on. `0` keeps one stream at a time |
| `TF_QWEN_KEEP_LATE` | Exactly `0` or `1`; default off |
| `TF_Q35_GROUP_PROJ` | Exactly `0` or `1`, read when a ModelOpt checkpoint loads on CUDA (sm_90 or newer); default off. `1` runs Qwen 3.5 same-input decode projections (MLP gate and up, GDN `in_proj_qkv` and `in_proj_z`, `in_proj_a` and `in_proj_b`, attention q, k and v) as one launch per group, each projection with its own tile and K slices, so outputs keep their bits |
| `TF_QWEN_KV_PAGE_TEST` | Whole page size from 1 to 2147483647; unset off. Each cache's own buffer reads through a table of n-position pages in reverse order (checks) |
| `TF_INKLING2_EXL3_DIR` | Optional directory path without control characters, selecting real Inkling 2 Small EXL3 pack headers for the opt-in host test; unset or blank skips that test. It changes no served behavior |
| `TF_QWEN_KV_SNAPSHOT_GPU` | Qwen on CUDA: exactly `0` or `1`; unset, blank or `0` keeps shared-prefix snapshots in pinned host memory. `1` keeps up to `n` of them on the device under `TF_QWEN_KV_SHARE=n`, a failed device allocation falling back to the host. Other text, which older builds read as off, is refused at a CUDA start |
| `TF_QWEN_POOL_LOG` | Exactly `0` or `1`; default off (the pool's census after a prompt pass) |
| `TF_COST_KEY_TRACE` | Exactly `0` or `1`; default off (each cost key's parts on stderr) |
| `TF_Q27_POCKET_OFF` | `all`, or a list of `layer:neuron` pairs; default off (pocket diagnostics) |
| `TF_Q27_TAIL` | Exactly `off`; default off — each nudged sequence's tail rows are the backward's rows |
| `TF_Q27_GEMM` | Exactly `narrow`; default the 128x128 tiles |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | A finite GiB amount; the HIP admission's floor (0.5, or 2 on shared memory) and the memory's size still bound it |
| `TENSORFOLD_HIP_MEMORY_LIMIT_GB` | A positive finite GiB amount whose byte count fits a 64-bit size |
| `TF_DSPINE_WINDOW` | Qwen3.8-27B on CUDA with a DSpine `--drafter`: whole row count 16 through 8192 that narrows the drafter's sliding window; it must be at least the block (16) and at most the checkpoint's own `sliding_window`, else the drafter is refused when it opens; unset or blank keeps the checkpoint's (8192 for tencent/Qwen3.8-27B-DSpine-b16) |
| `TF_DRAFT_NODES` | Whole native-size nonnegative count, capped by the drafter's window; zero disables trees |
| `TF_QMMF_HALF_BELOW` | Whole native-size nonnegative block count; zero disables half tiles; default 96, or two blocks per SM with `TF_QMMF_HALF_BN=1` |
| `TF_QMMF_HALF_BN` | Exactly `0` or `1`, read when a CUDA lane loads; default off. `1` also gives FP4, FP8 and FP8G decode calls of 16 rows or fewer the 32-column half tile, below `TF_QMMF_HALF_BELOW` blocks (default two per SM, so 340 on 170 SMs and 96 on 48). Columns split, never K, so every output keeps its bits |
| `TF_HY4_MEM_FLOOR_GIB` | Whole GiB of MemAvailable below which `tf-hy4-cuda-generate`'s loader stops; default 10 |
| `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS` | Exactly `0` or `1`, checked when the CUDA backend starts; default off ([profiles](profiles.md)) |
| `TF_PROMPT_INTERMEDIATE` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` keeps Flash Next's ladder of intermediate prompt-cache checkpoints under a long prompt's history |
| `TF_Q35_DFLASH_ABSORB_BATCH` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` runs a shared round's live DFlash2 absorbs (two or more streams) as one pass over every stream's kept rows, each row's arithmetic unchanged |
| `TENSORFOLD_LFM2_KV_PAGES` | Exactly `0` or `1`, checked when the CUDA backend starts; unset leases pool pages ([profiles](profiles.md)) |
| `TENSORFOLD_LFM3_KV_PAGES` | Exactly `0` or `1`, checked when the CUDA backend starts; unset leases pool pages ([profiles](profiles.md)) |
| `TENSORFOLD_UNIFIED_HOST_COUNTS` | Exactly `0` or `1`, checked when the CUDA backend starts. An integrated GPU on Linux admits against `/proc/meminfo` with `1` and against the CUDA pool with `0`; unset, it reads the pool under WSL2 (`WSL_DISTRO_NAME` set) and `/proc/meminfo` otherwise ([Windows](WINDOWS.md)) |
| `TF_HEAD_GEOMETRY` | Whole native-size nonnegative geometry count in the head benchmark |
| `TF_ROCE_GID_INDEX` | Whole index 0 through 2147483647; unset searches for a RoCE v2 IPv4 GID |
| `TF_QWEN35_ATTN_ALL_ROWS` | Qwen3.8 on CUDA: exactly `0` or `1`; unset, empty or `0` keeps the current BF16 decode attention launches. `1` uses the existing rows kernel at every context length and skips the separate partial launch for decode windows wider than one row. The kernel contract compares output bytes against the original dual-launch path |
| `TF_QWEN_PDL` | Qwen3.8 on CUDA: exactly `0` or `1`, read once. Unset, the ModelOpt qmmf lanes and the glue kernels launch as programmatic dependent launches on sm_12x GPUs (GB10, RTX 50 series) and plainly on every other GPU; `1` makes them dependent on any sm_90 or newer GPU, `0` makes them plain everywhere. A dependent launch lets a kernel begin (the qmmf lanes load their weights) while the one before it finishes, and it waits for that kernel's output before reading it, so tokens keep their bits |
| `TF_QWEN_PROMPT_SPLITK` | Qwen3.8-27B on CUDA with `--kv-cache fp8`: exactly `0` or `1`, read once; unset is `0`. `1` runs a prompt chunk of 1 to 64 rows through split passes that spread the cached keys over every SM (tile maxima, a running-maximum scan, the weights, then the fold a head) instead of one block of the tile kernel a head pair, which leaves most SMs idle when a turn adds a few rows to a long conversation. Every output bit equals the tile kernel's, so tokens are unchanged; chunks of more rows, bf16 caches and other head layouts keep the tile kernel. The passes borrow the decode partials and logits scratch, so no memory is added. |
| `TF_QWEN_PROMPT_SPLITK_VERIFY` | With `TF_QWEN_PROMPT_SPLITK=1`: exactly `0` or `1`, read once; unset is `0`. `1` also runs the tile kernel on every split chunk and stops the process when any output bit differs. A check for new GPUs and checkpoints, slower than either path alone. |
| `TF_QWEN35_CHUNK_SOLO` | Qwen 3.5/3.6/3.8 on CUDA: 4096 or 8192 rows a foreground prompt pass while no other stream decodes (a background warm pass keeps 4096); unset, empty or 4096 is off, with main's scratch. Checked when the model loads, with the family's own message |
| `TF_GEMMA4_CHUNK_SOLO` | Gemma 4 on CUDA: a multiple of 512 from 512 through 4096; unset, empty or 512 is off. Checked when the model loads, with the family's own message |
| `TF_GEMMA4_ARGMAX_GRAPH` | Gemma 4 on CUDA: exactly `0` or `1`; default off. `1` captures a greedy verify round's argmax (the same `tf_round_bf16_argmax` over the same logits) in the target forward's graph, skips the drawn-token download no greedy entry reads, and stages each forward's ids, positions and slots in pinned memory; target tokens keep their bits |
| `TF_DRAMA_PREFILL_ROWS` | Drama 3 on CUDA: whole prompt rows a chunk, 1 through 1024; default 1. Checked when the checkpoint opens, with its own message |
| `TF_DRAMA_REFERENCE_CACHE` | Drama 3 on CUDA: kept reference states, 0 (off) through 16; default 0. Checked when the checkpoint opens, with its own message |
| `TF_GLM_HOST_CACHE` | Exactly `0` or `1`; default off (kept GLM states on the device) |
| `TF_GLM_VISION_HOST` | Exactly `0` or `1`; default off (GLM vision weights on the device) |
| `TF_GLM_VISION_FUSED` | Exactly `0` or `1`; default off (the GLM vision tower's attention as cuBLASLt products around a softmax kernel) |
| `TF_GLM_PAIR_EXPERTS` | Exactly `0` or `1`; default off. On, GLM paired CUDA prompt chunks share 128-pair routed NVFP4 expert items, with separate per-chunk outputs and unchanged slot combines |
| `TF_GLM_PROF` | Exactly `0` or `1`; default off (no GLM section timing). On, all four prompt traces are created before readiness; startup, gate, final-draw, cache-admission and memory-counter records go to the log. A prompt step is one chunk, with no pair or solo steps, so its prompt timings are of that shape |
| `TF_GLM_LINK_WAIT` | Exactly `0` or `1`; default off (short GLM steps go to the other ranks unwaited) |
| `TF_GLM_PDL` | Exactly `0` or `1`; default on (GLM's kernels and its qmmf linears use dependent launches) |
| `TF_GLM_INDEX_SPLIT` | A whole prompt position from `0` to `4294967295`; default `2048` (from that position on, rank 0 splits a prompt chunk's indexer rows at TP=2 or more; `0` never splits) |
| `TF_GLM_PROMPT_STEPS` | Exactly `0` or `1`; default on (GLM prompt passes in chunks); read on rank 0 |
| `TF_GLM_SHARED` | Exactly `0` or `1`; default on (GLM windows share a forward); read on rank 0 |
| `TF_GLM_DSEL` | Exactly `0` or `1`; default on (a GLM decode window's DSA select runs on many CTAs; 0 keeps one CTA a row) |
| `TF_GLM_DSCORES` | Exactly `0` or `1`; default on (a GLM decode window's DSA index scores run on glm_index_scores; 0 keeps tf_glm_scores) |
| `TF_GLM_MOE_DIRECT` | Exactly `0` or `1`; default off. On, a GLM decode window's EXL3 experts read the top-k kernel's flat picks and leave their slot rows in place, summed with the shared expert's row by one kernel: no row copies and no slot write, the same bytes (#3570) |
| `TF_GLM_DFLASH2_LOG` | Whole unsigned 64-bit count of DFlash2 rounds whose drafts are logged; default 0 |
| `TF_GLM_DRAFT_CONFIDENCE` | Finite number 0 through 1 where a DFlash2 chain's chance product stops it; default 0.7 on CUDA, 0.5 on Metal |
| `TF_GLM_CONTEXT_CEILING` | GLM-5.3-Flash on CUDA: whole token count 1 through 2147483616, the window `--context` may ask for and `--context 0` serves, in place of config.json's 1048576; read at GLM's open. Past that length the model's quality is the operator's to check. Unset keeps config.json's window |
| `TF_GLM_EXPERT_FORM` | `classic` or `factored`: the expert form GLM's CUDA decode windows use at every width (the same bits either way), also at a load that times nothing; unset or blank races the two at each timed width when a build first loads with drafts and scratch context and keeps each width's winner, else classic; read on rank 0, which chooses every rank's forms |
| `TF_GLM_WIDE_EXPERT_TILE` | GLM on CUDA: exactly `0` or `1`; default off. `1` runs a factored decode window's NVFP4 routed down projection (f32 out) wider than the decode tile on the factored 64-pair tile instead of the original waves. Read once before the expert modules load |
| `TF_GLM_INDEX_CUDA` | GLM on CUDA: exactly `1` (both DSA indexer kernels), `0` (neither) or `scores` (scores only); unset or blank is `both` |
| `TF_GLM_KV_HOST_GIB` | GLM on CUDA: a finite GiB amount of at least 0 for the DSA layers' pinned host pages; unset or blank uses one full window and 16 rows a page |
| `TF_GLM_RANK` | GLM-5.3-Flash on CUDA: a whole rank index from 0 through 4294967295, set with `TF_GLM_WORLD`; unset with it gives one rank |
| `TF_GLM_WORLD` | GLM-5.3-Flash on CUDA: a whole rank count from 1 through 4294967295, set with `TF_GLM_RANK`; unset with it gives one rank |
| `TF_NEMOTRON_RANK` | Nemotron 3.5 Super on CUDA: a whole rank index from 0 through 4294967295, set with `TF_NEMOTRON_WORLD`; unset with it gives one rank |
| `TF_NEMOTRON_WORLD` | Nemotron 3.5 Super on CUDA: a whole rank count from 1 through 4294967295, set with `TF_NEMOTRON_RANK`; unset with it gives one rank |
| `TF_NEMOTRON_WIDE_ROUNDS` | Exactly `0` or `1`, checked when the CUDA backend starts; default off. `1` lets Nemotron's shared rounds hold 16 streams and 32 rows on GB10 (one rank, non-latent, not Bolt, no `--precision checkpoint`, no bf16 experts, no Sliding Weights or saved lessons; refused with a log line naming why), each row's bits as in two 16-row rounds; a lone stream's window is unchanged |
| `TF_MINIMAX_RANK` | MiniMax-M3.1-Flash on CUDA: a whole rank index, 0 or 1 at two ranks, set with `TF_MINIMAX_WORLD`; unset with it gives one rank |
| `TF_MINIMAX_WORLD` | MiniMax-M3.1-Flash on CUDA: a whole rank count, 2 at CUDA, set with `TF_MINIMAX_RANK`; unset with it gives one rank |
| `TF_MINIMAX_GRAPHS` | MiniMax-M3.1-Flash on CUDA: exactly `0` or `1`, the same on every rank; default off. `1` records each one-stream decode verify window's launches as a CUDA graph and updates the held graph with that round's arguments before launching it (one graph per row count, sparse or dense attention, and taps); the same kernels with the same arguments in the same order, so tokens keep their bits. A refused capture or refresh on any rank sends every rank back to eager launches |
| `TF_GLM_KEEP_SEQS` | Exactly `0` or `1`; default off (a released stream's sequence stays allocated for the next request on its slot, as slot 0's always does, so a request starts with no allocation, fill or free) |
| `TF_PROMPT_ROWS` | Native serving: a multiple of 16 from 128 through 2048; unset keeps the chip/family default |
| `TF_Q27_METAL4` | Qwen3.8-27B on Metal: exactly `0` or `1`; default `1` on a tensor-unit GPU and `0` elsewhere. `1` opens a separate Metal 4 queue for eligible decode and verify passes of at most 64 rows while the primary queue is Metal 3. If `TF_METAL4` selects a Metal 4 primary, every pass uses that queue and no separate verify queue opens; `0` disables only that separate queue |
| `TF_ANE_COLUMNS` | Whole u32 count; zero disables the experimental share; default zero |
| `TF_LFM3_METAL_WARM_TURNS` | Exactly `0` or `1`; default off. Uses one-row LFM3 Metal prefill even with caching disabled. A prompt cache enables background warm turns. |
| `TF_METAL4` | Metal: exactly `0` or `1`; `1` sends a family's GPU work through Metal 4 (macOS 26 and later) where the family supports it: the same kernels in the same order, with Metal 4's command queue, allocators, argument tables and barriers, and bit-identical outputs; `0` keeps Metal 3. DeepSeek-V4.1 defaults to `1` where the Mac has Metal 4 (its device test rigs to `0`); the single-device Qwen3.8-27B server defaults to `0` and keeps Metal 3 when the Neural Engine prompt share is requested on a tensor-unit GPU. Macs without Metal 4 stay on Metal 3 |
| `TF_DSV41_ROUND_PROF` | DeepSeek-V4.1 on Metal: exactly `0` or `1`, default 0. At 1 the row-count profiler logs every 1,024 rounds. The launch-shape profiler logs host phases, available GPU spans and drafter passes every 4,096 rounds and at close. Each launch-shape summary covers rounds since the previous summary. Malformed values fail at Metal startup. |
| `TF_METAL4_TIMELINE` | Metal 4: a whole round count, default 0; `n` puts a GPU timestamp at every stage (between barriers) of `n` rounds of each kind a family names, after 8 warm ones, and logs their time by kernel and the longest stages. DeepSeek-V4.1 names its decode rounds by rows. Stamps cost GPU time, so stamped rounds read a little long |
| `TF_FLASHNEXT_SCALE_INDEX` | Flash Next on Metal: exactly `0` or `1`; default 1, where the 4-bit expert kernels (decode, grouped and prompt gathers) read each group's scale and bias through a 16-bit index into its tensor's table of pairs, the same values from fewer weight bytes, and the routed experts' stored scales and biases are not kept in memory; `0` keeps and reads the stored arrays; ignored with `--ssd-experts` |
| `TF_FLASHNEXT_GROUPED_ROWS` | Flash Next on Metal without tensor units: `0`, or the rows (`1` through `32`) from which a decode window runs its 4-bit experts grouped by expert, with the same output bits; default 5; ignored with `--ssd-experts` and in speed-up mode |
| `TF_FN_GX_GATEUP_MB2` | Flash Next on Metal, grouped experts only: exactly `0` or `1`; `1` has gate/up decode an expert's 4-bit weights once for two rows, with each row's arithmetic and order unchanged; default 0 |
| `TF_FN_GX_SHARED` | Flash Next on Metal without tensor units: exactly `0` or `1`; `1` uses the existing grouped kernels for eligible shared-round 4-bit/group-32 experts with the per-row kernels' output bits; default 0 keeps per-pair launches; the existing row threshold applies |
| `TF_QWEN27_SHARED_PREFIX` | Qwen3.8-27B on Metal before M5: exactly `0` or `1`; `0` keeps cached keys on the tail attention kernel; unset or blank is `1` |
| `TF_QWEN27_MESSAGE_STARTS` | Qwen3.8-27B on Metal (SenseNova-Loop keeps main's plan): exactly `0` or `1`; `1` keeps prompt states at up to 4 of a chat request's latest message starts (#3679) and moves the rewind state to the last user message's start, role header included; the starts take only room the cache can already promise, while for a prompt among the last 16 with a rewind state a full store evicts for the rewind state beside the endpoint (never for another conversation's rewind state), so a later request that edits or replaces one of those messages resumes from its start (same replies); unset or blank is `0` |
| `TF_QWEN27_SLOT_RESUME` | Qwen3.8-27B on Metal: exactly `0` or `1`; `0` stops slot 0 resuming a later prompt; unset or blank keeps it on |
| `TF_QWEN27_METAL_KV_PAGES` | Qwen3.8-27B on Metal: exactly `0` or `1`; `1` puts keys and values in core-pool pages (refused on Macs with tensor units); unset or blank is `0` |
| `TF_Q27_MTP_GPU_PICK` | Qwen3.8-27B with `--mtp-drafts` on Metal: exactly `0` or `1`; `1` runs each MTP absorb on one command buffer and picks drafts on the GPU; unset or blank is `0` |
| `TF_Q27_IDLE_RELEASE` | Qwen3.8-27B on Metal: whole seconds from 0 through 86400; default 0. After that quiet interval, target weights prepared by TensorFold are serialized once under `$HOME/.cache/tensorfold/qwen27/idle-*`, removed from wired residency and marked OS-purgeable; a request verifies and restores their exact bytes before admission. Checkpoint shards, KV, task state and MTP/ANE tensors stay resident; snapshot writes need disk space equal to the prepared extents |
| `TF_QWEN27_JOIN` | Qwen3.8-27B on Metal before M5: exactly `0` or `1`; `1` runs a window's rows in pairs over the keys below it in the decode tail attention (same replies); unset or blank is `1` |
| `TF_QWEN27_TIED_HEAD` | Dense Qwen on Metal: exactly `0` or `1`; `1` lets a checkpoint with a tied head load on the 27B engine, its head read from the embedding (one Mac, no draft head, qualified shapes only); unset or blank is `0` |
| `TF_MTP_PLAIN_GUARD` | SenseNova-Loop MTP on Metal: exactly `0` or `1`; `1` runs a plain-round fallback alongside MTP when verification rejects the drafted chain; unset or blank is `1` |
| `TF_MTP_BITS` | SenseNova-Loop MTP on Metal: exactly `4` or `16`; quantizes loaded `mtp.safetensors` projections (and a draft-only copy of `lm_head` when the target head is BF16) to AWQ 4-bit `g128` at boot (`4`) or keeps BF16 (`16`) for drafting while target verification always runs in checkpoint weights; unset or blank defaults to `4` |
| `TF_QWEN35_METAL_KV_PAGES` | Qwen 3.5 on Metal: exactly `0` or `1`; `1` puts the streams' keys and values in core-pool pages; unset or blank is `0` |
| `TF_QWEN35_CHUNK` | Qwen 3.5 on Metal: whole prompt rows a prefill pass, 1 through the served context window; default 128. Checked before the checkpoint loads, naming the setting |
| `GLM_EHPROJ_NAX` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `0` serves the MTP head's prompt eh_proj on the scalar kernel; default 1, the tile kernel where it builds |
| `GLM_ROUND_PROF` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `1` has the server log a summary of its verify windows when streams end (window GPU time, idle gap, drafts span and host phases by rows, streams and drafted or plain; partial accepts); default off |
| `GLM_POOL_TOKENS` | GLM-5.3-Flash on Metal, one Mac: a whole number of tokens from 1024 through 4294967231 for the shared latent pool; `--context` stays the most one stream may use, so `--parallel 3 --context 1048576 GLM_POOL_TOKENS=2000000` shares a 2M-token pool and a stream is cut to the pool when it is smaller; refused with the pair or `GLM_POOL=0`, and when the pool does not fit the load limit; unset or blank: the pool is the window, as before |
| `GLM_DRAFT_HEAD_Q4` | GLM-5.3-Flash on Metal: exactly `0` or `1`; `1` quantizes an 8-bit/64 `lm_head` into an in-memory 4-bit/64 MTP draft head at load when `--drafter` is not set and memory fits; unset or blank is `0` |
| `TF_DSV41_SMALL` | DeepSeek-V4.1 on Metal: exactly `0` or `1`; `1` reads the checkpoint's config at its own small shapes (the served smoke test's tiny model); default 0 |
| `TF_DSV41_ASSETS` | DeepSeek-V4.1 on Metal: a directory path without control characters that holds the Engram token map; unset or blank reads it beside the checkpoint |
| `TF_DSV41_ENGRAM_DIR` | DeepSeek-V4.1 on Metal: a directory path without control characters that holds the packed Engram tables; unset or blank takes the checkpoint's `engram_table_dir` |
| `TF_DSV41_ENGRAM_VERIFY` | DeepSeek-V4.1 on Metal: exactly `sample` or `full`; `full` also checks every byte of the Engram tables against their manifest at boot; default `sample` |
| `TF_DSV41_POOL_TOKENS` | DeepSeek-V4.1 on Metal: a whole number of positions from 256 through `--parallel` x `--context` that every slot shares, so `--parallel 4 --context 1048576 TF_DSV41_POOL_TOKENS=1048576` holds one 1M request or four 256K reservations (each reservation includes reply and draft reserves; four literal 256K prompts need a larger pool once reply and draft reserves are added); `--context` stays the most one request uses and is cut to the pool when larger; a request takes its prompt, its reply limit and one window of drafts at once (the reply limit the server enforces: `max_tokens`, or `--max-tokens` when a client omits it, plus `--thinking-reserve` when thinking, cut to the window) and waits while too few positions are free; refused by name when it is out of range or does not fit the GPU working set; unset or blank: each slot holds `--context` positions, as before. On CUDA it sizes the paged pool |
| `TF_DSV41_ENGRAM_CACHE` | DeepSeek-V4.1 on Metal: whole u32 count of Engram records a layer kept cached; default 4194304 (about 1.2 GiB a layer) |
| `TF_DSV41_MARKOV_GPU` | DeepSeek-V4.1 on Metal: `1` draws DSpark drafts (greedy, and keyed ones whose sampling races the whole row) on the GPU right behind the drafter's head from the Markov-biased logits over the whole vocabulary, the release's rule; `0` draws them on the host from each row's 64 best logits; drafts only, replies are unchanged; default 1 |
| `TF_DSV41_DSPARK_BLOCK` | DeepSeek-V4.1 on Metal: drafts a DSpark pass makes, 1 to 15, after a window that verified the checkpoint's whole block of 5 (a pass after any other window makes 5); a block under 5 applies to every pass, and the depth may verify up to all of them; drafts only, replies are unchanged; `0` keeps the checkpoint's block; default 7 |
| `TF_INKLING2_DRAFT_HEAD_Q4` | Inkling 2 Mini on Metal: exactly `0` or `1`; default `0` (off). `1` quantizes the drafter's copy of the unembedding head to 4-bit affine groups of 64 at load when memory allows (~247 MiB), leaving target verification on unmodified BF16 weights so replies stay identical; unset or blank keeps BF16 |
| `TF_DSV41_PREFILL_PIECES` | DeepSeek-V4.1: exactly `0` or `1`, default 0. On CUDA, `1` lets the round planner run prompt pieces and decode rows in one pass; on Metal, `1` runs a prompt a chunk at a time between the other streams' rounds (as `--decode-share` above 0, `TENSORFOLD_PREFILL_ORDER=srpt` or a `TENSORFOLD_PREFILL_POLICY`, `_SHARE` or `_BUDGET` also do), replies taking `--decode-share`, else `TENSORFOLD_PREFILL_SHARE`, else 0.25 of wall time beside it; malformed text stops the start naming it |
| `TF_DSV41_CALIB` | DeepSeek-V4.1 draft pricing, any case: `cached`, `default`, `real`, `measure` or `zig`; unset or blank is `cached` on CUDA, and on Metal reads `TF_DSV41_CALIB_FILE` when set or `default` otherwise. `default` prices rounds from the built-in table with nothing timed; `measure` times a table at start, reports it and prices the rounds from it; `zig` reads this engine's stored table for the same shape, and times and stores one when there is none; `cached` and `real` read a stored table. On Metal a stored table also matches the device and checkpoint that stored it. Checked at startup on Metal; on CUDA a malformed value is refused when the engine opens. [Metal measurements](dsv41-metal-draft-pricing.md) |
| `TF_DSV41_CALIB_DIR` | DeepSeek-V4.1 draft pricing: a directory path without control characters where stored tables are read and written; unset or blank is `~/.cache/tensorfold/dsv41-calib`. Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_FILE` | DeepSeek-V4.1 draft pricing: a path without control characters to one cost table file (JSON: `verify`, `draft`, optional `slot`) read directly instead of searching the directory, including on Metal when `TF_DSV41_CALIB` is unset or blank; unset or blank searches (or keeps `default` on Metal when `TF_DSV41_CALIB` is unset or blank). Checked at startup on Metal; unchecked on CUDA |
| `TF_DSV41_CALIB_SHAPE` | DeepSeek-V4.1 draft pricing, any case: `raw` or `fit`; naming it times every row from 1 to 16 as CUDA does (slow on Metal); unset times a sparse set on Metal and `raw` on CUDA |
| `TF_DSV41_CALIB_STAT` | DeepSeek-V4.1 draft pricing, any case: `median` or `min`, the statistic over a window's timed runs; unset is `min` on Metal and `median` on CUDA |
| `TF_DSV41_CALIB_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs per entry; unset is 3 passes on Metal (cut by the budget) and 5 on CUDA |
| `TF_DSV41_CALIB_WARM` | DeepSeek-V4.1 draft pricing: whole number 0 through 20 of untimed runs before an entry; unset is 3 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_RECHECK` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 retimed after the sweep; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_CYCLE` | DeepSeek-V4.1 draft pricing: whole row count 0 through 8 timed in interleaved cycles; unset is 4 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_DEEP_REPS` | DeepSeek-V4.1 draft pricing: whole number 1 through 50 of timed runs for rows past 8; unset is 5 on CUDA; ignored by Metal's default method |
| `TF_DSV41_CALIB_BUDGET_MS` | DeepSeek-V4.1 draft pricing on Metal: whole milliseconds 0 through 600000 after which later passes of the start-up measurement are dropped, each entry keeping its first timed run (0: no limit); unset is 1000. Read and checked on CUDA but not used there |
| `XPU_A8_BITS` | Exactly `4` or `8`, for the XPU quantization study; unset keeps the study's existing setting |
| `LFM3_FUSE` | Whole u32 fusion mask; default 7 |
| `TF_SLIDE_POCKET_KEY` | Exactly `auto`, `reply`, `subject` or `both`; default `auto` |
| `TF_SLIDE_FIT_GIB` | Whole native-size nonnegative GiB count; default 4 |
| `TF_SLIDE_TAKE_OUT_CHECK` | Exactly `0` or `1`, read once when the server starts with `--slide`; `1` takes every kept lesson out again to check that the facts before it come back as they were; default off |
| `TF_SLIDE_TAP_CHECK` | Exactly `0` or `1`; `1` checks a pass's tapped rows against a fresh run's; default off |
| `TF_SLIDE_TRACE` | `0`, `1`, `true` or `false`; `1` logs folded-memory routes, taught text and cues (raw text in logs); default off |
| `TF_SLIDE_LEGACY` | `0`, `1`, `true` or `false`; `1` serves `--slide` on Nemotron and Llama with the pocket learner instead of folded memory; default off |
| `TF_SLIDE_FAST_CUES` | `0`, `1`, `true` or `false`; `1` skips the model-written concept cues of a folded-memory lesson; default off |
| `TF_SLIDE_AUTO_ALL` | `0`, `1`, `true` or `false`; `1` lets automatic learning take every key's chat turns; by default only admin-scoped keys' (or every turn on a server without keys) |
| `TF_SLIDE_AUTO` | `0`, `1`, `true` or `false`; `0` turns off learning from chat turns under `--slide`; default on |
| `TF_SLIDE_POCKET_DUMP` | A directory path without control characters, used as given; each lesson's read rows are written there for offline study. Unset or blank writes none |
| `TF_SLIDE_FORGET_FAIL` | Whole u32 fact index, zero off; only checked in a slide-test-hooks build |
| `TF_DSV41_COPY_DRAFTER` | DeepSeek-V4.1 on CUDA: exactly `0` or `1`; enables the lookup planner (regardless of `TF_DSV41_LOOKUP_PLAN`) with continuation-ranked band matching, adaptive doubling (`8 -> 15`), and expected-yield gating; refused when `TF_DSV41_LOOKUP` is blank or off; default off |

The video-token reader has no fixed model-independent token ceiling. Its unsigned storage width is not a useful token budget.
The request geometry and model context decide whether a parsed budget fits; zero remains accepted as before.

u32 means 0 through 4294967295. Native-size counts use the platform's unsigned integer size.
Existing numeric spellings accepted by each reader, such as leading zeroes, remain valid.
Pressure, prefix-wait and restore-prefetch values retain trimming of spaces and tabs.
Prefix-wait and restore-prefetch still require the first remaining character to be a digit.
CUDA device/segments and the slide test hook retain their space trimming.
Other numeric readers do not gain whitespace aliases. Empty or whitespace-only text means unset for every variable, as it did before.
`TF_GEMMA4_CHUNK_SOLO` is the exception to "as before": its old reader refused blank text, and now reads it as off.
The table checks only that it is a whole number; the lane core's `solo_chunk.parse` judges it against the family's grid.
`TENSORFOLD_CUDA_KERNELS` is an exception to the blank rule: the main CUDA open takes a blank value as a folder name and refuses it (it holds no `aot.json`), and the Qwen4 and Drama 3 opens refuse a value of only whitespace; Qwen3 reads a blank value as unset.
The two `TF_DRAMA_*` settings are another: their old reader refused text of only tabs or line breaks, and now reads it as unset.

An explicit `--device` or `--segments` wins over its environment value, even if the ignored value is malformed.
`--carveout` likewise enables the carveout regardless of its enable variable.
The carveout size is checked only when the carveout is enabled, and still rounds to framebuffer rows.
`TF_NO_TREES` retains precedence over `TF_DRAFT_NODES`.
Backend-specific settings are checked when that backend starts; slide settings require learning to be enabled.
The `TF_GLM_*` rows are checked when GLM's CUDA family opens, on every rank, so they never stop another family; on Metal `TF_GLM_DRAFT_CONFIDENCE` is read and validated when GLM loads `--drafter`.
Common server settings are checked before checkpoint resolution, including when no request would use them yet.
Direct family readers also refuse malformed values when called without the server.

## Pull behind a proxy

`tensorfold pull` reads the proxy variables the Hugging Face CLI reads: `HTTPS_PROXY` for https requests,
`HTTP_PROXY` for http ones and `ALL_PROXY` for either. The lower-case spelling wins when both are set, as in curl.
Every request goes through the proxy, including the storage host a hub redirect names; each hop takes the proxy for its own scheme.
`NO_PROXY` sends a host direct: `*`, an exact host, a domain suffix (`.example.org`, `*.example.org` or `example.org`)
or any of those with `:port`. Address ranges (CIDR) are not matched.
Only `http://` proxies are supported; pull opens a CONNECT tunnel through them, so the proxy must allow CONNECT to the hub's port.
Credentials in the proxy URL (`http://user:password@host:port`) are sent to the proxy only; messages show `http://host:port`.
Pull waits `TENSORFOLD_PULL_CONNECT_SECONDS` for each connection and `TENSORFOLD_PULL_STALL_SECONDS` for each next byte.
A stalled file resumes from its `.incomplete` bytes with a range request at most 3 times, then pull stops and names the proxy in use.
Windows uses the same proxy routes and timeout settings through native asynchronous sockets.

## Flash Next

Flash Next checks these 43 settings when its engine loads, before any device or checkpoint work: a malformed value
stops the start with the variable, the supplied text and the accepted forms.

| Variable | Accepted explicit value |
| --- | --- |
| `TF_FLASHNEXT_PROMPT_BF16` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_WINDOW_GRAPH_PARITY` | Exactly `0` or `1`; default off. For one stream, `1` keeps CUDA graphs for both sequence-state/draft-spare pointer orientations, avoiding recapture after whole-window accepts |
| `TF_FLASHNEXT_LANE_PARTS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_KEEP_INPASS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_FIRST_EARLY` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GPU_TOPK` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_GDN_WIDE` | Exactly `0` or `1`; default off. Metal batch segments of 8 or 16 rows use non-replay GDN when enabled |
| `TF_FLASHNEXT_GDN_FUSED` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_GDN_CHAIN_TPR` | Exactly `0` or `1`; default off: opt into the two-thread reduction for ordinary recurrence rows below 64 |
| `TF_FLASHNEXT_GDN_LANES` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_BATCH_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SAMPLED_HEADS` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_SHARED_SIDE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_HC_FUSE` | Exactly `0` or `1`; default on |
| `TF_FLASHNEXT_READOUT_FUSED` | Exactly `0` or `1`; default on. `0` restores the five-launch read-out; Metal, HIP and an MLX affine read-out refuse an explicit `1` |
| `TF_FLASHNEXT_KEEP_LATE` | Exactly `0` or `1`; unset or blank leaves the choice to the loader |
| `TF_FLASHNEXT_DECODE_GRAPH` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GRAPH_TAIL` | Exactly `0` or `1`; default off. `1` queues a lone drafted window's rollback copies (the n-gram tail before the pass, its rows after) and, for an unmasked greedy draw or one whose sampling is unusable, the row best over its scores, inside that window's CUDA graph when one exists, using the same arguments in the same order; an ineligible window runs them eagerly in that order, so tokens keep their bits |
| `TF_FLASHNEXT_SPLIT_DENSE` | Exactly `0` or `1`; default on: two ranks split the BF16 dense projections |
| `TF_FLASHNEXT_SHARD_HEAD` | Exactly `0` or `1`; default off: each rank keeps its half of the output head |
| `TF_FLASHNEXT_FUSED_SPLIT` | Exactly `0` or `1`; default off. `1` runs CUDA split-K lane calls of 2,048 columns or more on the fused form, with the same bits; Metal and HIP refuse `1` |
| `TF_FLASHNEXT_ATTN_LANES` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_WARM_AHEAD` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_TABLE_WARM` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_GATHER_EARLY` | Exactly `0` or `1`; default off. `1` gathers a shared pass's n-gram rows for every stream in one pool call, so the pass shares one distinct-row read and one set of parked readers; the rows, their order and every reply are the per-stream call's |
| `TF_FLASHNEXT_PROFILE` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_VERIFY_HOST_LOGITS` | Exactly `0` or `1`; default off |
| `TF_FLASHNEXT_PREFILL_MTP_LEAN` | Exactly `0` or `1`; default off. For eligible lane-free prompt-only MTP rounds, `1` keeps only the KV/indexer caches, skips unread proposal work and graph capture, and bounds each prompt piece by 3,072 rows and one quarter of the admitted scratch capacity; capacity permitting, pieces remain wider than the default 256 rows |
| `TF_FLASHNEXT_DRAFTS` | Whole draft count; default 6, then clamped to 1 through 15 |
| `TF_FLASHNEXT_DRAFTS_GREEDY` | Whole draft count; default 8, then clamped to 1 through 15 |
| `TF_FLASHNEXT_GREEDY_WIDE` | Whole round width; default 4 |
| `TF_FLASHNEXT_WINDOW_ROWS` | Whole row count; default the shared round's rows, capped by them |
| `TF_FLASHNEXT_WINDOW_CHECK` | Exactly `0` or `1`; default off. `1` measures, before the model serves, the widest verify window whose every row scores byte-equal to its one-token step, and widens a lone stream's copy window up to it, past the 32 rows served without it and at most the 48 rows a window's pending-row log holds; a check that cannot run, fails, or proves nothing past 32 rows leaves 32 |
| `TF_FLASHNEXT_READOUT_ROWS` | Whole row count; default 64; `0` never takes the tiles |
| `TF_FLASHNEXT_CHUNK` | Whole prompt rows a pass, 1 through 16384; default 3072 |
| `TF_FLASHNEXT_CHUNK_SOLO` | Whole prompt rows a pass with no stream decoding, from the chunk `TF_FLASHNEXT_CHUNK` resolves to through 16384; unset or blank is the larger of that chunk and 8192 on a server of one stream, and that chunk elsewhere |
| `TF_FLASHNEXT_FACT_ROWS` | Whole row count; default 64; `0` never takes the tiles |
| `TF_FLASHNEXT_KV_PAGE_TEST` | Whole page size the kernels take: whole blocks of the indexer's ratio up to the window; unset or blank leaves the plain caches |
| `TF_FLASHNEXT_CONFIDENCE` | Finite number, negative values included; default -0.4, the chain's own stop |
| `TF_FLASHNEXT_PROMPT` | Exactly `rows` for the rows path; unset or blank keeps the plain path |
| `TF_FLASHNEXT_DRAFT_HEAD` | Exactly `bf16` or `affine4`; unset or blank is `affine4`, a bf16 language head's draft rows held as 4-bit affine groups of 32. `bf16` keeps the rows as stored. Drafts only, so replies are unchanged |

An on-by-default switch keeps the same kernels and bits as off; only the launch count changes.
The two row counts and the two draft counts keep their existing clamps after parsing.
The two chunk settings keep their cross-setting rule in the family, which the table cannot state on its own: the family
checks a solo chunk reaches at least the chunk `TF_FLASHNEXT_CHUNK` resolves to, and its refusal names that setting and
the rows it must reach. An unset or blank solo chunk is the larger of that chunk and 8192 on a server of one stream
(`--parallel 1` on one rank), and that chunk elsewhere, where solo passes are off. An empty or whitespace-only value of
either setting takes the unset default above, like every other setting here.
| `TF_INK_2DSD_DF2` | Exactly `0` or `1`; default off. `1` runs a lone greedy Inkling 2 stream's rows as 2DSD ticks of DFlash2 blocks (a variable-loop checkpoint at two or more passes, with a DFlash2 `--drafter`); output is the full-depth stream's, token for token |
| `TF_INK_2DSD_DF2_K` | Whole count 1 through 8; default 8. Rows a `TF_INK_2DSD_DF2` block opens with at most: the anchor and its drafts |
| `TF_INK_GPU_SAMPLE` | Exactly `0` or `1`; default `0`. `1` runs Inkling 2 Mini Metal `temperature`/`top_k`/`top_p`/`min_p` sampling on the GPU with exact 512-bin histogram cutoffs and keyed SplitMix64 draws, avoiding the full-vocabulary FP32 shared-memory logit copy; grammar masks, logprobs, penalties and logit bias keep host logits |
| `TF_INK_FUSE_MLP_POST` | Exactly `0` or `1`; default `0`. `1` fuses Inkling 2 Mini post-attention static convolution + `attention_partial` and post-MLP static convolution + `mlp_partial` into single kernels per visit, eliminating intermediate `attn_conv`/`mlp_conv` DRAM round-trips and 96–144 launches and barriers per pass. Output is bit-identical |
| `TF_INK_FUSE_AR_NORM` | Exactly `0` or `1`; default `0`. `1` fuses ungated Inkling 2 Mini attention-residual mixes with RMSNorm (attention prep, MLP residual and final norm) for passes of 64 rows or fewer (compatible with `TF_INK_WIDE_AR=1`), eliminating intermediate FP32 residual buffers and 56 launches and 48 barriers per pass. Output is bit-identical |
| `TF_INK_FUSE_GATE_NORM` | Exactly `0` or `1`; default `0`. `1` fuses Inkling 2 Mini cross-pass message gate blends with RMSNorm across core passes 2–5 (both 3-role attention and MLP) for passes of 64 rows or fewer, eliminating gated FP32 DRAM round-trips and 96–192 launches and 48–96 barriers per pass. Output is bit-identical |
| `TF_INK_FUSE_ROUTER` | Exactly `0` or `1`; default `0`. `1` replaces `router`/`routerWide` + EXL3 `group` + `compact` for passes of 64 rows or fewer with a single-pass 32-simdgroup wide router (taking precedence over `TF_INK_ROUTER_WIDE`) plus fused `group+compact` (or single-launch `router+group+compact` at 1 row), eliminating intermediate `route_scores` traffic and 48–144 launches and barriers per pass. Output is bit-identical |
| `TF_INK_DECODE_CHUNK_MAX` | `0` or a whole number from `64` through `16384`; default `0`. Caps the Inkling 2 Mini Metal global decode/verify split-KV chunk size at `pos >= 4096` (expanding decode scratch `attn_stride` up to `1024` as needed and trimming dispatched chunks to active slots) keeping ascending chunk-index merge order in `tf_ink2_merge` |
| `TF_INK_PREFILL_ATTN_M5U` | Exactly `0` or `1`; default `0`. `1` runs Inkling 2 Mini Metal prompt prefill attention on the M5 tensor units with zero-threadgroup-memory, barrier-free 64-pair/128-thread kernels (`tf_ink2_attn_prompt_sliding_m5u`, `tf_ink2_attn_prompt_m5u_single`, `tf_ink2_attn_prompt_m5u`), skipping `rel_tab` loads past `EXTENT` and trimming empty global `grid.z` chunks. Output is bit-identical |
| `TF_INK_UNITS_CONST_CB` | `0` or `1`; default `0`. `1` compiles the Inkling 2 Mini EXL3 units kernels with the codebook's value arithmetic in registers instead of the LUT gather when every expert in the pack uses one codebook; with mixed codebooks the LUT stays. Output is bit-identical |
| `TF_INK_EXL3_PREFILL_ONCE` | `0` or `1`; default `0`. `1` compiles decode-once Inkling 2 Mini EXL3 units kernels for prefill launches over 256 rows (keeping chunks of 256 rows or fewer on the existing path), decoding each 16-block trellis chunk once into threadgroup memory across 128-pair passes with slice-ordered float32 folds (compatible with `TF_INK_UNITS_CONST_CB=1` and general codebooks). Output is bit-identical |
| `TF_INK_EXL3_PREFILL_V2` | Exactly `0` or `1`; default `0`. `1` compiles the software-pipelined 64-column double-buffered EXL3 prefill kernel (`tf_exl3_prefill_v2`, 4M x 2N simdgroups, 128-pair passes, pure 32-bit closed-form trellis decode, live MMA accumulators, 16 KB threadgroup staging, exact 8-slice FP32 fold) for launches over 256 rows (taking precedence over `TF_INK_EXL3_PREFILL_ONCE`). Output is bit-identical |
| `TF_INK_EXL3_PREFILL_W3` | Exactly `0` or `1`; default `0`. `1` compiles the Wave 3 split-M 32-column EXL3 prefill kernel (`tf_exl3_units_compact_w3` + `tf_exl3_prefill_w3`, 128-pair parallel work-tile queue, 8 KB threadgroup staging, 32-accumulator direct NAX, pure 32-bit closed-form trellis decode, hybrid 8-SG K-split tail for 32 or fewer pairs) for launches over 256 rows (taking precedence over `TF_INK_EXL3_PREFILL_V2` and `TF_INK_EXL3_PREFILL_ONCE`). Output is bit-identical |
| `TF_INK_EXL3_PREFILL_GROUP_PAR` | Exactly `0` or `1`; default `0`. `1` runs 32-TG parallel expert grouping (`tf_ink2_group_hist_multi`, `tf_ink2_group_scatter_multi`, `<= 4.6 KB` TG) with a 128-thread natural ascending-expert-order fused compact pass (`tf_ink2_group_prefix_compact_par`, `16 B` TG) for W3 (`M=128`) prefill launches past 256 rows without LPT weight-locality scrambling. Output is bit-identical |
| `TF_INK_DECODE_CB_BATCH` | Exactly `0` or `1`; default `0`. `1` enables unretained decode command buffers, once-per-encoder EXL3 weight residency declarations, O(1) `simd_match` 4 KB-TG fused `group+compact` (`pairs <= 512`), and paired K+V dynamic convolutions at `rows <= 64` (`0-ULP`) |
| `TF_INK_LOOP_DECODE_W8` | Exactly `0` or `1`; default `0`. `1` enables Wave 8 high-grid 8-row-reuse tiled loop controllers (`gates_w8`, `zeta_w8`, 144-TG `blend_tile_w8` `5.44 KB` TG, `norm_roles_w8`) at `rows <= 64` while preserving fused `decode_gnr` norm+router+rot on gated MLP visits (`0-ULP`) |
| `TF_INK_EXL3_AUX_W9` | Exactly `0` or `1`; default `0`. `1` enables Wave 9 high-grid parallel-source ungated AR+norm+router+rot (`5.12 KB` TG), 8-SG/4-SG EXL3 combine (`4 KB`/`2 KB` TG), single-read AR mix, and 32-thread `mlp_post` at `rows <= 64` (`0-ULP`) |
| `TF_INK_TREE_CONV_FUSE_W10` | Exactly `0` or `1`; default `0`. `1` enables Wave 10 32-thread `1.2 KB` TG tree `mlp_post`/`attn_post` at `rows <= 64` (`0-ULP`) |
| `TF_INK_GNR_GATED_W10` | Exactly `0` or `1`; default `0`. `1` enables Wave 10 high-grid gated `norm` + 8-row-reuse 128-TG router + hoisted `rot_gu` (`<= 4.6 KB` TG) across all gated visits at `rows <= 64` (`0-ULP`) |
| `TF_INK_PREP_W10` | Exactly `0` or `1`; default `0`. `1` enables Wave 10 high-grid `n_queries=1,3` `arMix`, parallel ungated `arBf16Norm`, layer-0 `norm_bf16`, and fused concurrent gated prep at `rows <= 64` (`0-ULP`) |
| `TF_INK_FAST_PROFILE` | Metal | `0` or `1` (default `1`): enables the proven Inkling 2 Mini Metal fast-path defaults for any unset flag; set `0` for bare defaults.
| `TF_INK_EXL3_ROT_ROW` | Exactly `0` or `1`; default `0`. `1` computes one hoisted rotated input row per token instead of per route pair on layers with shared gate/up input scales (8x less rotate-in compute and DRAM writes, 9.4 MiB L2-hot rotated X plane indexed via `pair / topk`). Output is bit-identical |
| `TF_INK_PREFILL_CHUNK_1024` | `0` or `1`; default `0`. `1` raises Inkling 2 Mini prompt prefill chunks from 512 to 1,024 rows (sizing prompt scratch, sliding-window KV rings to 2,048 slots, loop gate scratch, expert group buffers to 8,192 pairs / 1,024 cap while keeping short chunks of 256 rows or fewer on the existing path) |
| `TF_INK_PREFILL_CHUNK_2048` | `0` or `1`; default `0`. `1` raises Inkling 2 Mini prompt prefill chunks from 512 to 2,048 rows (sizing prompt scratch, sliding-window KV rings to 3,072 slots, loop gate scratch, expert group buffers to 16,384 pairs / 2,048 cap, overriding `TF_INK_PREFILL_CHUNK_1024`). Output is bit-identical |
| `TF_INK_PREFILL_CHUNK_4096` | Exactly `0` or `1`; default `0`. `1` raises Inkling 2 Mini prompt prefill chunks from 512 to 4,096 rows (sliding-window KV rings to 5,120 slots, expert group buffers to 32,768 pairs / 4,096 cap, overriding `TF_INK_PREFILL_CHUNK_2048`). Output is bit-identical |
| `TF_INK_PREFILL_ATTN_W4` | Exactly `0` or `1`; default `0`. `1` runs 1,024-key sub-chunk parallel M5U global attention with hoisted far-key fast path strictly on global layers at 4,096 or more keys (keeping sliding layers and short global layers on `TF_INK_PREFILL_ATTN_M5U`). Output is bit-identical |
| `TF_INK_PREFILL_CONV_FAST` | Exactly `0` or `1`; default `0`. `1` replaces serial wide-chunk `stageConv` launches with direct 2D zero-copy static conv+partial (`mlp_out` and `attn_out`), fused 2D static KV conv+prep on sliding layers, and 2D parallel `stage_conv` on global dynamic-conv layers. Output is bit-identical |
| `TF_INK_PREFILL_REL_FAST` | Exactly `0` or `1`; default `0`. `1` runs a coalesced 8-row `bfloat4` `rel_table_from_raw` kernel (512 B TG, all 8 simdgroups active) on wide prefill chunks when `TF_INK_FUSE_REL_PREP=1`. Output is bit-identical |
| `TF_INK_PREFILL_LOOP_GEMM` | Exactly `0` or `1`; default `0`. `1` runs coalesced wide loop controller kernels (`zeta_wide`, 0 B TG, 8 ranks/SG x 2 rows; `blend_wide`, 6 KB TG, 16x16 coalesced `bfloat4` staging) on prefill passes over 16 rows. Output is bit-identical |
| `TF_INK_EXL3_PREFILL_EPI_FAST` | Exactly `0` or `1`; default `0`. `1` runs zero-TG, zero-barrier, 4-simdgroup EXL3 epilogues (`tf_exl3_units_swiglu_rot_fast` and `tf_exl3_units_combine_fast`) on prefill passes over 16 rows. Output is bit-identical |
| `TF_INK_PREFILL_SKIP_SWA_KV` | Exactly `0` or `1`; default `0`. `1` routes non-persistent sliding-window prefill KV rows (`pos < p0 + rows - 1024`) through a single shared SLC-hot scratch buffer while writing the final 1,024 rows directly to `cache.kv`, preserving prompt cache snapshots and subsequent decode bit-exactness |
| `TF_INK_PREFILL_REL_ONFLY` | `0` or `1` | `0` | On M5 tensor units, computes Inkling 2 Mini prompt relative attention bias on the fly from `rel_prep` and `rel_projection` with a bias-free far-key loop past `R=1024`, skipping `rel_table` DRAM materialization across all 48 visits; bit-identical. |
| `TF_INK_EXL3_PREFILL_W6` | `0` or `1` | `0` | Runs the Wave 6 trellis-prefetched, unrolled, 8 KB-TG split-M EXL3 prefill NAX kernel with hoisted slice and live checks past 256 rows; bit-identical. |
| `TF_INK_PREFILL_ONE_TG` | `0` or `1` | `0` | Uses 1-TG register-cached AR, 3-way FP32 RMSNorm, register-buffered loop_gates, and a 16-row-per-TG router scorer for wide Inkling 2 Mini prefill; bit-identical. |
| `TF_INK_STAGE_MS_PREFILL` | `0` or `1` | `0` | Extends `TF_INK_STAGE_MS` per-stage GPU timing to Inkling 2 Mini prefill chunks past 16 rows. |
| `TF_INK_PREFILL_CONV_RES_FUSE` | `0` or `1` | `0` | Fuses wide-prompt direct static attn conv + partial + AR (+ ungated `mlp_norm`) in 200 B TG and overlaps conv history commits; bit-identical. |
| `TF_INK_EXL3_PREFILL_LOAD_SORT` | `0` or `1` | `0` | Runs 32-TG parallel expert grouping and fused LPT heavy-first load-sorted W3 compact on wide EXL3 prefill chunks; bit-identical. |
| `TF_INK_PREFILL_LOOP_W7` | `0` or `1` | `0` | Runs 16-row 0-TG `loop_zeta` and bank-conflict-free 6.4 KB-TG `loop_blend` on wide prefill passes past 16 rows; bit-identical. |
| `TF_INK_PREFILL_ATTN_W7` | `0` or `1` | `0` | Runs 1-lane-SFU 1 KB-TG attention merge, `tab4` sliding attention, and `keep != 1` rescale skip in prompt attention; bit-identical. |
| `TF_INK_PREFILL_NO_CUTS` | `0` or `1`; default `0`. `1` omits intra-pass command-buffer cuts on wide Inkling 2 Mini prefill chunks so each chunk encodes in one command buffer. Output is bit-identical |
| `TF_INK_UNITS_V2` | Exactly `0` or `1`; default `0`. `1` compiles the lean 16-row-band Inkling 2 Mini EXL3 units kernel (`tf_exl3_units_v2`) for decode and verify passes up to 64 rows, skipping unused map loops and trailing barriers, hoisting trellis base pointers, keeping the tensor-unit accumulator live across K, and halving threadgroup reduction memory to 8 KB. Output is bit-identical |
| `TF_INK_EXL3_SHIFT32` | Exactly `0` or `1`; default `0`. `1` replaces the 64-bit variable trellis window shifts in the Inkling 2 Mini EXL3 K2/K4/K6 fast decodes with pure 32-bit funnel extraction. States and output are bit-identical |
| `TF_INK_UNITS_V3` | Exactly `0` or `1`; default `0`. `1` enables the 8-SG 8 KB TG EXL3 decode/verify units V3 kernel (`tf_exl3_units_v3_8kb`, `count <= 8` half-M fast path, native FP16 `half2` codebook 0/1 add, constant-funnel 32-bit unpack under `TF_INK_EXL3_SHIFT32=1`) for launches up to 64 rows (0-ULP bit-exact to V2) |
| `TF_INK_UNITS_V3_GU` | Exactly `0` or `1`; default `0`. With `TF_INK_UNITS_V3` enabled, dispatches hoisted/pre-rotated homogeneous gate and up projections in one `tg.z=2` grid (`tf_exl3_units_v3_gu_8kb`) with zero extra registers |
| `TF_INK_EXL3_FUSE_SWIGLU_ROT` | Exactly `0` or `1`; default `0`. `1` fuses `down_proj` input rotation (`su` + 128-point Hadamard into `half`) directly into the Inkling 2 Mini EXL3 `tf_exl3_units_swiglu` epilogue (`tf_exl3_units_swiglu_rot`), skipping the intermediate BF16 activation write/read, the `down` `rotate_in` dispatch, and its barrier. Output is bit-identical |
| `TF_INK_EXL3_EPI_FAST` | Exactly `0` or `1`; default `0`. `1` enables 4-SG zero-TG zero-barrier `tf_exl3_units_swiglu_rot_fast`, 4-SG 100%-active `tf_exl3_units_combine_fast`, single-launch `tf_exl3_group_compact_fast` overlapped with indexed gate/up input rotations, and concurrent gate/up EXL3 matmuls for passes up to 64 rows (`<= 512` pairs). Output is bit-identical |
| `TF_INK_SPLIT_CB` | Whole count 0 through 72; default 0, one command buffer. `N` commits the first `N` visits of an Inkling 2 Mini decode or verify pass of 64 rows or fewer as their own command buffer so the GPU starts while the CPU encodes the rest. Output is unchanged; passes timed per stage keep one buffer |
| `TF_INK_DF2_ONE_CB` | Exactly `0` or `1`; default 0. `1` queues the Inkling 2 Mini DFlash2 hold's command buffer before waiting on the absorb ahead of it, so the CPU encodes the hold while the GPU absorbs. Drafts and output are unchanged |
| `TF_INK_DF2_BATCH_ATTEND` | Exactly `0` or `1`; default `0`. `1` batches Inkling 2 Mini DFlash2 attention across active streams in one set of Metal dispatches per layer. Drafts and output are bit-identical |
| `TF_INK_DF2_FAST_TOPK` | Exactly `0` or `1`; default `0`. `1` replaces the 3-pass 2048-element bitonic `df_topk` with a sharded exact two-pass top-32 kernel. Drafts and output are bit-identical |
| `TF_INK_DF2_Q8` | Exactly `0` or `1`; default `0`. `1` quantizes Inkling 2 Mini DFlash2 linear weights (`fc`, `ctx_kv`, `hproj`, and per-layer `qkv`, `o`, `gu`, `down`) to MLX affine 8-bit (group 64) at load. Drafts only; target verification keeps output exact |
| `TF_INK_DF2_Q8_HEAD` | Exactly `0` or `1`; default `0`. `1` quantizes the Inkling 2 Mini DFlash2 draft head (`TF_INK_DF2_VOCAB` shortlist, or the unembedding) to MLX affine 8-bit (group 64) at load. Drafts only; target verification keeps output exact |
| `TF_INK_DF2_FUSE_CB` | Exactly `0` or `1`; default `0`. `1` pipelines the Inkling 2 Mini DFlash2 hold directly into target verify via GPU-side draft-id blits without an intermediate host sync, and defers partial conv-history commits into the start of the next verify command buffer. Drafts and output are bit-identical |
| `TF_INK_DF2_ADAPTIVE_DEPTH` | `0` | `1` lifts Inkling 2 Mini DFlash2 shared-round draft depth to full block for `<= 4` live streams (`<= 32` verify rows) while keeping `shared_drafts = 3` for `>= 5` streams |
| `TF_INK_COPY_DRAFT` | `0` | `1` enables Inkling 2 Mini pure-CPU ring-hash n-gram copy drafts (`min_match >= 4`, match-length-scaled depth `4..15`, adaptive miss cooldown) skipping DFlash2 holds on matched lanes with exact greedy parity |
| `TF_INK_COST_CONTROLLER` | `0` | `1` enables the Inkling 2 Mini load-timed (`1..64` rows) + online-EMA cost-model round controller with online confidence bin calibration, selecting per-lane plain/copy/draft modes and row counts maximizing aggregate `tok/ms` with exact greedy parity |
| `TF_INK_PREFILL_WARM_DRAFTER` | `0` | `1` skips tap capture on prefill chunks outside DFlash2's active tail window and warms DFlash2 KV through the final prompt row during prefill so the first draft hold runs without a second absorb pass |
| `TF_INK_AUTO_DRAFTER` | Exactly `0` or `1`; default `1`. `1` auto-loads a bundled Inkling 2 Mini `<pack>/drafter/` or `<pack>/dflash2/` DFlash2 sidecar when `--drafter` is omitted and `--no-drafts` is not set; `0` disables sidecar auto-loading |
| `TF_INK_DF2_Q4` | Exactly `0` or `1`; default `0` (`1` by default when loading a ModelOpt NVFP4 DFlash2 checkpoint unless `TF_INK_DF2_Q4=0` or `TF_INK_DF2_Q8=1`). `1` quantizes Inkling 2 Mini DFlash2 linear weights (`fc`, `ctx_kv`, `hproj`, and per-layer `qkv`, `o`, `gu`, `down`) to MLX affine 4-bit (group 64) at load (takes precedence over `TF_INK_DF2_Q8`). Drafts only; target verification keeps output exact |
| `TF_INK_FUSE_REL_PREP` | Exactly `0` or `1`; default `0`. `1` fuses Inkling 2 Mini relative-bias preparation into `tf_ink2_rel_table_from_raw` and overlaps it with KV short-conv and Q prep, removing 48 barriers and 48 `rel_prep` DRAM round-trips per pass. Output is bit-identical |
| `TF_INK_FUSE_KV_CONV_PREP` | Exactly `0` or `1`; default `0`. `1` fuses Inkling 2 Mini static K/V short-conv staging with KV cache and Q prep (`tf_ink2_static_kv_conv_prep`) across the 40 static local visits in decode and verify passes, removing 40 launches, 40 barriers and 40 `k_conv`/`v_conv` DRAM round-trips per pass. Output is bit-identical |
| `TF_INK_ATTN_GQA3_DIRECT` | Exactly `0` or `1`; default `0`. `1` runs Inkling 2 Mini GQA 3:1 decode/verify attention in a single pass writing directly to `out` (`0 B` TG `direct1` for 1 chunk, `6.1 KB` TG 4-SG wave-folded `direct` for 2..33 chunks), eliminating `part_o`/`part_ml` DRAM round-trips, mid-attention barrier, and `tf_ink2_merge`; requires `TF_INK_ATTN_GQA3=1`. Output is bit-identical to scalar decode |
| `TF_INK_DF2_Q4_8KB` | Exactly `0` or `1`; default `0`. `1` replaces 16 KB TG `SK=8` Q4 linears in `dflash2_q4_wide.metal` with strict 8 KB TG 2-half `SK=8` kernels (`r16`, `r32`, `r64`) for M5 Ultra occupancy and single-weight-read 64-row batches; requires `TF_INK_DF2_FUSE_OPS=1`. Drafts and output are bit-identical |
| `TF_INK_EXL3_EPI_ZERO` | Exactly `0` or `1`; default `0`. `1` uses 0 B TG, 0-barrier 1-SG (32-thread) EXL3 decode/verify epilogues (`tf_exl3_units_swiglu_rot_zero`, `tf_exl3_units_combine_zero`) across `rows <= 16` (or all rows without `TF_INK_EXL3_PREFILL_EPI_FAST=1`) while keeping multi-TG `group` + `compact` intact. Output is bit-identical |
| `TF_INK_ATTN_GQA3` | Exactly `0` or `1`; default `0`. `1` enables 0-TG 3:1 GQA decode KV reuse (`tf_ink2_attn_scalar_gqa`, `tf_ink2_attn_scalar_gqa_batched`) and multi-stream batched prep (`tf_ink2_prep_batched`) across up to 64 segments on attention calls and dynamic-KV multi-stream prep, pairing cleanly with `TF_INK_FUSE_REL_PREP`. Output is bit-identical to scalar decode |
| `TF_INK_FUSE_UNGATED_NORM` | Exactly `0` or `1`; default `0`. `1` replaces layer-0 `widen` + `sp_norm` with `tf_inkling2_norm_bf16` and fuses ungated attention-residual + RMSNorm (attention prep, MLP residual and final norm) across all row counts 1..2048 using single-pass register-cached kernels (`tf_inkling2_ar_norm_reg`, `tf_inkling2_ar_bf16_norm_reg`, `tf_inkling2_attn_partial_ar_norm`, `tf_inkling2_mlp_partial_ar_norm`), composing with `TF_INK_FUSE_MLP_POST`. Output is bit-identical |
| `TF_INK_LOOP_VEC4` | Exactly `0` or `1`; default `0`. `1` uses register-buffered `tf_inkling2_loop_gates_vec4` (1 DRAM read of `h`/`m`) and vectorized `bfloat4` `tf_inkling2_loop_blend_vec4` with 256 B threadgroup `zeta` staging in strict ascending rank order across all row counts. Output is bit-identical |
| `TF_INK_KV_CONV_PAIR` | Exactly `0` or `1`; default `0`. `1` pairs Inkling 2 Mini K and V dynamic short convolutions (`tf_inkling2_kv_conv_dynamic_segs`, `tf_inkling2_kv_conv_dynamic`) and unsegmented prefill static K/V convolutions (`tf_inkling2_kv_conv_static`) in one 0-TG Metal dispatch. Output is bit-identical |
| `TF_INK_DF2_Q4_HEAD` | Exactly `0` or `1`; default `0`. `1` quantizes the Inkling 2 Mini DFlash2 shortlist draft head (`TF_INK_DF2_VOCAB`) to MLX affine 4-bit (group 64) at load (takes precedence over `TF_INK_DF2_Q8_HEAD`). Drafts only; target verification keeps output exact |
| `TF_INK_DF2_FUSE_OPS` | Exactly `0` or `1`; default `0`. `1` enables multi-row Q4 reg-order DFlash2 linears and 4-SG zero-TG head (`dflash2_q4_wide.metal`), producer-fused left-to-right group sums (`conv0`, `merge_vec`, `silu`, `conv1_norm`, `norm16`, `gather_taps`), fused `embed+norm` / `conv1+norm` / `walk_batch`, and batched multi-stream absorb (`df_prep_ctx_batch`). Drafts and output are bit-identical |
| `TF_INK_DF2_TREE` | Exactly `0` or `1`; default `0`. `1` enables fixed-budget calibrated best-first DFlash2 speculative tree verification on Inkling 2 Mini with ancestor-pointer causal short convolutions and 0-TG GQA 3:1 tree attention. Greedy output stays bit-identical to linear verification |
| `TF_INK_DF2_TREE_BUDGET` | Integer `2..16`; default `8`. Total verify row budget `W` (1 root + `W - 1` draft nodes) for lone-stream Inkling 2 Mini DFlash2 trees when `TF_INK_DF2_TREE=1` |
| `TF_INK_DF2_TREE_SLOPE` | Positive real `<= 4`; default `0.85`. Initial logistic calibration slope `sigmoid(slope * logit(q) + intercept[pos])` for Inkling 2 Mini DFlash2 tree scoring |
| `TF_INK_DF2_TREE_SHARED` | Integer `0..16`; default `0`. Multi-stream tree verify policy when `TF_INK_DF2_TREE=1`: `0` uses lone-only trees and keeps linear chains for `n >= 2`; `1` enables shared trees with default 6 rows; `2..16` sets the shared tree row budget per stream |

## Existing lenient switches

These settings retain their existing boolean policies rather than gaining new aliases or refusals:

- `TF_GRAPH_CACHE`: exact `0` or case-insensitive `off` disables graphs; every other value leaves the family's settings unchanged.
- Kolibri pages: exact `TENSORFOLD_KOLIBRI_KV_PAGES=0` disables requested pages; other text keeps the option unchanged.
- Dory pages: unset or exact `TENSORFOLD_DORY_KV_PAGES=0` uses windows; every other present value selects pages.
- `TF_SLIDE_EDIT`, `TF_SLIDE_PROBE` and `TF_SLIDE_ROUTED` select modes by presence, even empty or `0`; probe wins over edit.
- `TF_COOP_SPLIT` retains its first-character `0` disabling rule, `TF_NEMOTRON_TRACE` its first-character `1` trace rule,
  and `TF_SLIDE_FIT_REDUCE` its exact `tree` reduction selection. These developer switches keep their existing semantics.
- GLM: `GLM_EHPROJ_NAX` retains its first-character `0` disabling rule, `TF_GLM_DFLASH2_PROF` enables by presence,
  even empty or `0`, and `TF_KV_POISON` (also read by Nemotron) is on only for exact `1`.
- The existing tool-grammar, rows-sync, log-time, memory-pressure and XPU-MTP boolean policies are unchanged.
- Flash Next keeps its lenient readers where they are: `TF_FLASHNEXT_TP` and `TF_FLASHNEXT_LOGITS` take a path,
  `TF_FLASHNEXT_OWNED` a list, `TF_FLASHNEXT_DEPTH_LOG` and `TF_TP_TRACE`/`TF_TP_LOCAL`/`TF_TP_STATS` select by presence,
  and the tool-only sampling settings of the MTP check and the `FZ_` developer switches keep their semantics.
The fabric/tp config helper keeps its runtime-name lookup instead of gaining a startup row: it carries the lenient switches above and transport names read only by tools, which no server would set.

The profile registry reports selected arithmetic/experimental overrides; it does not change their parsing or defaults.
See [profiles](profiles.md) for classes, scopes and grouped slide-learning names.
`capabilities --json` no longer advertises `TENSORFOLD_NO_UPDATE_CHECK` or `HF_HUB_OFFLINE`: the native binary reads neither.
The command-line `--no-update-check` remains an accepted no-op.


### Qwen mapped-host KV capacity mode

`TF_QWEN_KV_HOST=1` opts the dense and MoE CUDA hybrids into mapped pinned-host KV pages (#2637).
It requires `TF_QWEN_KV_PAGES` and `TF_QWEN_KV_PAGES_ALL=1`, `--parallel 1`, and a discrete GPU.
State and verify runs remain on the device. Spill, disk snapshots and `TF_QWEN_KV_SHARE` are refused by name.
The default path, with the switch unset, retains its existing plan, allocations and execution.

| Setting | Accepted value | Default | Effect |
|---|---|---|---|
| `TF_QWEN_KV_HOST_GIB` | Positive whole GiB, at most 17179869183 | Unset or blank | Optional upper limit; below a whole KV window including lookahead is refused. Runs are not charged to this cap. |

This is a capacity tradeoff, not a speed claim: attention reads mapped host KV over the device interconnect.
Set `--prompt-cache-gib` explicitly to bound the separate host prompt cache.
Host-on inference equality and performance on a discrete GPU remain device checks, not host-test results.

The CUDA prefill trace selects the first Qwen CUDA request after setup until stream release, including its target prompt and trailing
DFlash2/MTP final-row prompt absorb after first-token sampling. Only prompt callbacks are traced. Use one request per process for cold comparisons. It records nested intervals,
not additive phase totals. Prompt chunks run eager on this path; capture/replay counters report actual driver calls.
The records use `sequence` and `parent` because completion can arrive out of order. A pending event is polled at
existing waits and callbacks. Teardown emits unresolved times as null and marks the record incomplete; it adds no wait.
A captured tap gather has no separate event time; its executed graph is timed by the enclosing absorb interval.
`layers_run` includes a partially executed final layer; `unread_last_layer` and its skipped output rows name that cut.
Restored-token/KV/recurrent flags report a successful restore path, not a byte hash of the resulting state.
Linux RSS and VmHWM are physical process observations, including trace overhead; VmHWM is a lifetime high-water mark.
CUDA and pinned peaks are owned-buffer counters since their existing last reset, not a sum with RSS or driver-private memory.
The trace does not reset these counters. Null physical fields and incomplete/event-unavailable rows cannot qualify a run.
