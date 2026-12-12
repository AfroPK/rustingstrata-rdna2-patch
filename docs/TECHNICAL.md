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
- Dynamic check per row: `top_k + dry.len() <= 32`

Because DRY only **subtracts** from logits and every token outside the unpenalized top-32 has logit `<= rank_32`, even if all `dry.len()` penalized tokens were inside the top-32 and dropped below rank 32, there remain at least `32 - dry.len() >= top_k` unpenalized tokens inside the top-32 that are strictly `>=` every token at rank 33..248,320. Therefore, computing `top_k`, `top_p`, `min_p`, and DRY over the GPU top-32 yields the **exact same distribution** as scanning all 248,320 floats. If `dry.len() > 32 - top_k` or any non-finite value occurs, `verify_spec` transparently falls back to reading that single row from `t.logits`.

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
- **DRY + 8-token cycle guard on `temp <= 0`:** Updates `smp.hist` even during `verify_greedy`, and breaks both inline DRY repeats and breaker-crossing 8-token multi-line loops if a user explicitly uses `--think-temp 0`. (For everyday agent use, we still recommend pure sampled `--temp 0.6 --dry-multiplier 0.8 --dry-allowed-length 3` with GPU `topk_rows.spv` — fast *and* zero greedy overthinking.)

---

## Environment Variable Reference

| Variable | Value on RX 6750 XT | Added by This Patch? | Effect |
|---|---|---|---|
| `STRATA_NO_GPU_TOPK` | *(unset = ON; `1` = OFF)* | **Yes** | A/B toggle for Vulkan GPU `topk_rows.spv` (on by default when `can_use_topk(32)` holds) |
| `STRATA_WDDM_SLACK_MB` | `512` *(default `64` Win / `0` Linux)* | **Yes** | MiB reserved above `lazy_scratch` when `--vram-margin` is omitted (`512` prevents silent WDDM PCIe VRAM spill on Windows) |
| `STRATA_MTP_ADAPT_THRESH` | `7,5` *(default `11,11`)* | **Yes** | Graded partial-MoE MTP depth (`>=7 -> k`, `>=5 -> 2`, `<5 -> 1`) |
| `STRATA_VK_DP4` | `0` | Upstream | **+28% decode** on RDNA2 (float GEMM beats int8 DP4a on `gfx1031`) |
| `STRATA_KV_HOST` | `all` | Upstream | Moves sparse/hybrid KV cache to host GTT RAM (+650 GPU experts; **sparse/hybrid models only**) |
| `STRATA_VK_NO_COOP` | `1` | Upstream | Disables slower cooperative-matrix fallback on RDNA2 |
| `STRATA_VK_NO_TQ` | `1` | Upstream | Avoids Windows AMD transfer-queue sync stalls |
| `STRATA_VK_NO_COND` | `1` | Upstream | Skips 40×/step conditional rendering overhead on NVMe/resident experts |
| `STRATA_VK_PRIORITY` | `high` | Upstream | High Vulkan compute queue priority |
| `STRATA_NO_PAGEOUT` | `1` | Upstream | Stops Windows working-set trimming of host expert pages |
| `STRATA_MOE_PREFETCH` | `1` | Upstream | Prefetches next layer's experts into RDNA2's 96 MB Infinity Cache |
| `STRATA_HA_NO_STAGE` | `1` | Upstream | Frees 144 MiB KV prefill staging (+66 GPU experts; slightly slower 114K cold prefill) |
