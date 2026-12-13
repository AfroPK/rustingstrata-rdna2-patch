# Technical Deep Dive — RustingStrata RDNA2 Patch

Every change in [`patches/rustingstrata-rdna2.patch`](../patches/rustingstrata-rdna2.patch) + [`shaders/topk_rows.comp`](../shaders/topk_rows.comp) was built from seed-locked (`seed=42`) profiling on an **AMD Radeon RX 6750 XT 12 GB (`gfx1031`, RDNA2)** running **Qwen4-35B-A3B (`ISTA GSQ-RCO IQ3_XXS`)** at **128K (`131,072`) context** on Windows 11.

For the complete Qwen4-35B-A3B 128K setup, `llama-swap` config, and 5-harness wiring (Pi, opencode, Hermes, omp, Claude Code), see the companion repo: **[AfroPK/rdna2-qwen4](https://github.com/AfroPK/rdna2-qwen4)**.

---

## 1. Vulkan 1.3 GPU `topk_rows.spv` (`src/vulkan/shaders/topk_rows.comp`, `src/vulkan/mod.rs`, `src/ops.rs`, `src/gpu_model.rs`)

### The Bottleneck
Upstream `RustingStrata` implemented GPU `topk_rows` on CUDA (`src/cuda/mod.rs`), but Vulkan only had `argmax_rows` (greedy `temp == 0`). Whenever a request sampled with `temp > 0` (the normal mode for every coding harness and Qwen4's official `temp=0.6` card), `GpuModel::verify()` copied all `(k_eff + 1) × n_vocab × 4` bytes over PCIe on every single decode step:
- On Qwen4 (`n_vocab = 248,320`, `--mtp 3` → 4 verify rows): **3.97 MB copied D2H every step**
- Plus a 4 MB CPU `chunks(nvoc).map(|c| c.to_vec())` heap copy
- Plus up to 4 full 248,320-float CPU scans in `Sampler::cands`
- Measured cost on RX 6750 XT + Ryzen 7 5700X: **4.6–10.0 ms/step** (~15–29% of total decode time).

### The Fix
[`shaders/topk_rows.comp`](../shaders/topk_rows.comp) is a 2-pass Vulkan 1.3 compute shader (`local_size_x = 256`, `PARTS = 32`, `LMAX = 8`, `k <= 32`):
1. **Pass 1 (`FINAL = false`, grid `[32, rows, 1]`):** Each workgroup scans its strided slice of the 248K vocab row (~30 floats/thread), keeping each thread's local top-8 in scalar VGPRs (zero register spill), with an exact refill loop if any single thread ever owns >8 of the top-32 elements. Reduces `k` times via subgroup shuffle + 64-byte shared memory into `PARTS × k <= 1,024` partial candidates.
2. **Pass 2 (`FINAL = true`, grid `[rows, 1, 1]`):** Loads the ≤1,024 partial pairs into 8 KB LDS and reduces to the exact global descending top-`k` (breaking ties by smaller token ID, skipping NaN/non-finite logits).
3. **Zero extra VRAM:** Reuses the existing 4 MiB `XQ` scratch buffer (`out` at byte offset `0`, `part` at offset `65536` — max `327 KB` used out of `4,096 KB`).
4. **1 KB D2H:** For 4 verify rows × `k = 32`, `dtoh` transfers **1,024 bytes** instead of **3,973,120 bytes** (**3,880× smaller**).

### Bit-Exactness Proof (`Sampler::cands_from_topk`)
The GPU top-32 fast path activates when:
- `temp > 0.0`, `limit.is_none()` (no grammar / logit bias)
- `top_k > 0 && top_k < 32` (Qwen4 uses `top_k = 20`)
- `repeat == 1.0 && presence == 0.0 && frequency == 0.0` (uses DRY anti-loop instead of per-token presence penalty)
- Dynamic check per row: `top_k + hits_in_topk <= 32` (counting only DRY-penalized tokens actually present in `topk[0..32]`, so even 20+ DRY hits on 15K–32K outputs stay on GPU).

Because DRY only **subtracts** from logits and every token outside the unpenalized top-32 has logit `<= rank_32`, even if all `hits_in_topk` penalized tokens inside the top-32 drop below rank 32, there remain at least `32 - hits_in_topk >= top_k` unpenalized tokens inside the top-32 that are strictly `>=` every token at rank 33..248,320. Therefore, computing `top_k`, `top_p`, `min_p`, and DRY over the GPU top-32 yields the **exact same distribution** as scanning all 248,320 floats. If `hits_in_topk > 32 - top_k` or any non-finite value occurs, `verify_spec` transparently falls back to reading that single row from `t.logits`.

Hardware unit test `vulkan::tests::vulkan_topk_rows_matches_cpu` verifies 4 × 248,320 floats on live Vulkan hardware, including deliberate ties and an adversarial row where 14 top values all map to thread 0 (`i = 256 * 32 * m`).

---

## 2. Windows WDDM VRAM Headroom (`STRATA_WDDM_SLACK_MB`, `src/gpu_model.rs`)

### The Problem
On Windows WDDM with AMD Vulkan, `dwm.exe` holds 0.4–2.0 GiB of reclaimable VRAM:
- Passing `--vram-margin` triggers strict `VK_EXT_memory_budget` floor checks that fail with `out of memory` even when VRAM is available.
- Omitting `--vram-margin` caused upstream `ExpertCache::new` to skip subtracting `lazy_scratch`, filling VRAM to 0 MiB free so the first runtime scratch allocation (`96 KB–2 MiB`) failed with `VK_ERROR_OUT_OF_DEVICE_MEMORY`.

### The Fix
Always reserve `lazy_scratch(c, chunk) + slack` from `ExpertCache` even when `--vram-margin` is omitted, where `slack` defaults to `64 MiB` on Windows (`0 MiB` on Linux/macOS) and is tunable via **`STRATA_WDDM_SLACK_MB`**. On Windows desktops with active compositor/browser/Parsec/Sunshine VRAM usage, **`512` MiB** prevents WDDM from silently evicting ~300 MiB of device-local weights into Non-Local PCIe RAM — measuring **+16–29% faster sampled decode** (`83.2 -> 107.5 tok/s` code, `66.8 -> 75.4 tok/s` 12K `<think>`) even though it fits ~400 fewer GPU experts than `32` MiB!

---

## 3. Graded Partial-MoE MTP Adaptation (`STRATA_MTP_ADAPT_THRESH`, `src/gpu_model.rs`)

### The Problem
Upstream `adaptive_draft_len` for partially-resident MoEs (`!fully_resident()`) used a binary cliff: `if hits12 < 11 { 1 } else { k }` (requiring ≥91.7% step-1 hits). On sampled prose and deep thinking (65–85% hits), it slammed `--mtp 3` straight down to `k_eff = 1` on ~80% of steps, capping throughput below `2.0 tok/step`. Meanwhile disabling adaptation (`STRATA_MTP_ADAPT=0`) hurt speed (`71 -> 45 tok/s`) because verifying 6 rows on hard tokens multiplies CPU expert misses.

### The Fix
`STRATA_MTP_ADAPT_THRESH=hi,mid` (recommended **`7,5`** when paired with `topk_rows.spv`) adds a graded middle step:
- `hits12 >= hi` → `k` (e.g. `3`)
- `hits12 >= mid` → `k.min(2)` (`2`)
- `hits12 < mid` → `1`

Default remains upstream `(11, 11)` unless `STRATA_MTP_ADAPT_THRESH` is set.

---

## 4. Zero-Clone Fallback Sampling, Zero-Alloc DRY, and DRY/Cycle-Guarded Greedy (`src/ops.rs`, `src/gpu_model.rs`)

- **`verify_flat` + `pick_mut` / `accept_mut`:** Eliminates the 4 MB/step `chunks().to_vec()` copy and 1 MB/step `logits.to_vec()` penalty clone on any fallback step (e.g., when `presence > 0` or `top_k == 0`).
- **Zero-alloc `dry_penalties`:** Filters `len >= min_len` before inserting into `HashMap`, preventing a heap allocation on the ~95% of tokens that have no `>= dry_allowed` repeat.
- **DRY + 8-token cycle guard on `temp <= 0`:** Updates `smp.hist` even during `verify_greedy`, and breaks both inline DRY repeats and breaker-crossing 8-token multi-line loops if a user explicitly uses `--think-temp 0`. (For everyday agent use, we still recommend pure sampled `--temp 0.6 --answer-temp 0.25 --dry-multiplier 0.8 --dry-allowed-length 3` with GPU `topk_rows.spv` — fast, crisp tool calls, and zero greedy overthinking.)

---

## 5. Multi-Token `moe_combine.spv` Wave-Sync Fix (`src/vulkan/shaders/moe_combine.comp`, `moe_route.comp`)

### The Problem
On Windows AMD Adrenalin Vulkan (`26.11.2`, RX 6750 XT RDNA2 wave32), **any multi-token (`nt > 1`) decode step** (`--mtp > 0` or `--spec-type`) when CPU experts missed VRAM produced non-deterministic garbled/doubled tokens (`"3-b bullet"`, `"Let's me"`, `"<tool_call><tool_call>"`, malformed XML parameter tags), while single-token `--mtp 0` (`nt == 1`) was 100% clean.

Root cause isolated via 6-way bisect (forcing `--mtp 0` through `moe_combine.comp` reproduced the corruption immediately):
- For `t == 1`, `moe_down_combine.comp` uses `rpw = (2048 / cols).clamp(1, 8)` (`rpw = 4` on Qwen4), so only threads `0..3` — all inside **Wave 0**, the exact wave that ran `mb_wait()` — ever read the CPU mailbox result `p.mb.v`.
- For `t > 1`, `moe_combine.comp` reads `p.mb.v` across **all 8 waves (`gl_LocalInvocationID.x = 0..255`)**. Upstream `moe_combine.comp:25` both omitted `gl_StorageSemanticsShared` on its `controlBarrier` (leaving `shared bool miss, ok` unsynchronized under `#pragma use_vulkan_memory_model`) **and** relied on a cross-wave `controlBarrier` without `gl_SemanticsMakeVisible` for Waves 1–7 to see the CPU's BAR writes after Wave 0's `mb_wait()`. On AMD's proprietary shader compiler (`26.11.2`), Waves 1–7 still read stale BAR mailbox words past Wave 0 whenever `CpuWorker` was racing the GPU.

### The Fix
1. **`moe_combine.comp`:** Remove `shared bool miss, ok` and have each physical subgroup's lane 0 (`gl_SubgroupInvocationID == 0`) execute `mb_wait()` directly, broadcast `ok`/`miss` to the wave via `subgroupShuffle`, and issue `controlBarrier(gl_ScopeSubgroup, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease | gl_SemanticsMakeVisible)`. Zero shared memory, zero cross-wave stall, and zero cost when all experts hit VRAM (`!any` short-circuits `mb_wait`).
2. **`moe_route.comp`:** Add `| gl_SemanticsMakeAvailable` to the pre-release `controlBarrier` so Waves 1–7's mailbox writes are formally made available to `gl_ScopeDevice` before Wave 0 raises `REQ`.

### Measured Result (`--fixed-experts --temp 0.0`, RX 6750 XT)
- `MTP0_FORCE_COMBINE == MTP0_REF`: **100% bit-exact match**
- `MTP3_A == MTP3_B == MTP0_REF`: **100% deterministic bit-exact match**
- Cold MTP draft acceptance jumped **48.0% → 68.4%** (+20.4 pts)
- Live 128K streaming tool calls: **3/3 cold reloads + all warm calls valid JSON**, **105.8 tok/s** warm code decode, **0.0 MiB** WDDM PCIe spill (`NonLocal = 856.5 MiB`).

---

## 6. XML Tool-Call Parser & Streaming Hardening (`src/chat.rs`)

- **`xml_param_open` / `xml_param_close`:** Accepts both standard `<parameter=key>...</parameter>` and bare schema-declared `<key>...</key>` (or `</parameter>`), trimming stray whitespace around parameter names.
- **`xml_partial`:** Holds back the opening `{` streaming SSE delta until at least one valid parameter or `</function>` arrives, preventing a malformed call from leaking a dangling `Raw JSON: {` tool-call argument to clients like `omp`.
- Verified with unit test `chat::think_tests::xml_call_recovers_bare_schema_param_tag_and_avoids_dangling_brace` (45/45 `chat` tests pass).

---

## 7. Deep-Context (25K–128K) Optimizations: Wave32 `G=4` GQA, 8-Banked `qsa_select.spv`, Rolling Shortlist OOB, & All-VRAM 128K `q4` KV

Profiling live 25K–55K coding sessions exposed 4 deep-context bottlenecks on AMD RDNA2 (`RX 6750 XT`):

1. **Vega `gqa1` workaround + `G=8` VGPR spill (`src/vulkan/mod.rs`):**
   - Upstream forced `gqa1 = true` (`G=1`, 8× redundant KV reads) on ALL non-RADV AMD drivers due to an old Vega wave64 NaN bug. Narrowing `gqa1` to `rcp_d && wave64 && drv.driver_id != MESA_RADV` unlocks grouped decode attention (`attn_decode_gqa`) on RDNA2/3/4 wave32.
   - Live microbenchmarks (`vulkan_attn_decode_bench`) showed `G=8` at `hd=256` (`acc[64] + s_part[32]`) spills VGPRs on RDNA2 and runs **`1.63–1.77×` slower than `G=4`**. Capping AMD `g_max = 1024` selects **`G=4`** for `hd=256` while preserving `G=8` for `hd<=128`.
   - Combined with moving 128K `q4` KV (`720 MiB`) into VRAM (`STRATA_KV_HOST` unset), live RX 6750 XT `q4` attention drops **`4.2–5.1×`**:
     - `blk.40` (dense MTP head) @ 25K (`nt=1`): `1,115.9 µs` (Host `G=1`) → `441.7 µs` (VRAM `G=8`) → **`262.1 µs` (VRAM `G=4`)**
     - `blk.40` @ 50K (`nt=1`): `2,260.6 µs` (Host `G=1`) → `841.0 µs` (VRAM `G=8`) → **`474.6 µs` (VRAM `G=4`)**
     - 10 QSA sparse layers (`nt=4`, 2,048 scattered cells): `533.0 µs` (Host `G=1`) → `169.8 µs` (VRAM `G=8`) → **`104.2 µs` (VRAM `G=4`)**
   - Verified with `vulkan_attn_decode_gqa_matches_g1` (max diff `< 1e-4` vs `G=1`, 0 NaNs).
2. **8-banked parallel-scan `qsa_select.spv` (`src/vulkan/shaders/qsa_select.comp`):**
   - Replaced `shared uint hist[256]` (single-bank `atomicAdd` contention + serial thread-0 256-bin walk) with an **8-banked LDS histogram** (`hist[8 * 256]`, indexed by `WARP & 7`) and parallel 256-bin `block_scan` threshold selection.
   - Cuts `qsa_select` **`2.9–6.3×`** (`62.1 → 7.0–9.8 µs` @ 2K, `59.5 → 12.5 µs` @ 25K, `57.2 → 19.9 µs` @ 50K tie-heavy; 100% bit-exact via `vulkan_qsa_select_bit_exact`).
3. **Rolling-window & 5% prompt-ratio shortlist OOB check (`src/gpu_model.rs`):**
   - Upstream's cumulative `short_oob > 4` permanently shut off the MTP vocab shortlist whenever a 25K–128K code prompt contained ≥5 Unicode arrows/checkmarks/box-drawing characters, forcing `MTP lm_head` to scan all `248,320` rows (`1,719 µs` vs `953 µs`, `-44.5%`).
   - `update_short_oob` requires `oob > 4 && oob > 5%` for long prompts (`len > 64`) and tracks a 64-token sliding bitmask (`Cell<u64>`) during decode (still disables immediately on CJK/non-Latin, verified via `shortlist_oob_sliding_window_and_prompt_ratio`).
4. **WDDM-safe `kv_resize` & half-open `STRATA_KV_HOST=A..B` (`src/gpu_model.rs`, `src/host_attn.rs`):**
   - Proactively shrinks `ExpertCache` before growing VRAM KV under `STRATA_KV_GROW_MOE=1` on Windows WDDM so `new_total + slack` fits with `0 MiB` spill, and adds half-open range syntax (`STRATA_KV_HOST=0..40`) for 8 GB cards that want to keep `blk.40` in VRAM while offloading main KV layers.
5. **Multi-turn Qwen4 KV prefix-cache fix (`src/chat.rs`, `src/gpu_model.rs`, `src/main.rs`):**
   - **Template-aware `--thinking-budget` close:** Qwen4 renders `<think>{r.trim()}</think>{c.trim()}` with zero newlines around `</think>`, whereas upstream `decode()` always injected `\n</think>\n\n`, breaking Turn 2's prefix match and forcing 100–120s re-prefills. Now injects bare `</think>` on Qwen4 (and waits off trailing whitespace right at the budget boundary).
   - **Hybrid MTP + n-gram rollback past EOS / `max_tokens`:** `reply_keep_len()` truncates `fed` at `eos + 1` (or `out.len()` minus trailing whitespace) and enables `keep_reply` / `mark_reply` rollback for `hybrid_spec_step` (`mtp.is_some()` + `ngram.is_some()`), lifting Turn 2 KV cache hit rate from **0% → 100%** across multi-tool turns, `finish=length`, and `--thinking-budget` closes (`407/426`, `649/662`, `810/822` verified live).

---

## Environment Variable Reference

| Variable | Value on RX 6750 XT | Added by This Patch? | Effect |
|---|---|---|---|
| `STRATA_NO_GPU_TOPK` | *(unset = ON; `1` = OFF)* | **Yes** | A/B toggle for Vulkan GPU `topk_rows.spv` (on by default when `can_use_topk(32)` holds) |
| `STRATA_WDDM_SLACK_MB` | `512` *(default `64` Win / `0` Linux)* | **Yes** | MiB reserved above `lazy_scratch` when `--vram-margin` is omitted (`512` keeps `NonLocal=64.5 MiB` = 0 MiB spill; `256` spilled `263 MiB`!) |
| `STRATA_MTP_ADAPT_THRESH` | `7,5` *(default `11,11`)* | **Yes** | Graded partial-MoE MTP depth (`>=7 -> k`, `>=5 -> 2`, `<5 -> 1`) |
| `STRATA_MTP_SHORT_MAX` | `96000` *(Qwen4 248K)* | **Yes** | Lossless English/code MTP shortlist cap (`-36.8%` `MTP lm_head`, rolling-window OOB fallback) |
| `STRATA_VK_MOE_RPW_NUM` | `8192` *(default)* | **Yes** | Multi-token `moe_gemv_q` rows-per-workgroup numerator (`rpw = num / cols`) |
| `STRATA_VK_DP4` | `0` | Upstream | **+28% decode** on RDNA2 (float GEMM beats int8 DP4a on `gfx1031`) |
| `STRATA_KV_HOST` | *(unset for 12 GB deep-ctx; `all` or `0..40` on 8 GB / <16K)* | Upstream (+`A..B` range) | All-VRAM 128K `q4` KV + wave32 `G=4` beats `STRATA_KV_HOST=all` by **-18 to -25% ms/step** at 25K–55K+ and **+45.6% 114K prefill** (`148 → 215.7 pp/s`)! |
| `STRATA_VK_NO_COOP` | `1` | Upstream | Disables slower cooperative-matrix fallback on RDNA2 |
| `STRATA_VK_NO_TQ` | `1` | Upstream | Avoids Windows AMD transfer-queue sync stalls |
| `STRATA_VK_NO_COND` | `1` | Upstream | Skips 40×/step conditional rendering overhead on NVMe/resident experts |
| `STRATA_VK_PRIORITY` | `high` | Upstream | High Vulkan compute queue priority |
| `STRATA_NO_PAGEOUT` | `1` | Upstream | Stops Windows working-set trimming of host expert pages |
| `STRATA_MOE_PREFETCH` | `1` | Upstream | Prefetches next layer's experts into RDNA2's 96 MB Infinity Cache |
