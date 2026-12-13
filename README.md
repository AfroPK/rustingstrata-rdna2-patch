<p align="center">
  <img src=".github/assets/header.png" alt="RUSTINGSTRATA RDNA2: vulkan top-k · wddm fix · rdna2" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/%7B%20local%20ai%20%7D-D6246E?style=for-the-badge&labelColor=0B0608" alt="{ local ai }">
  <img src="https://img.shields.io/badge/AMD%20RDNA2%20%C2%B7%20Vulkan%201.3-0B0608?style=for-the-badge&labelColor=0B0608" alt="AMD RDNA2 · Vulkan 1.3">
  <img src="https://img.shields.io/badge/Rust%20%C2%B7%20SPIR--V-0B0608?style=for-the-badge&labelColor=0B0608" alt="Rust · SPIR-V">
  <img src="https://img.shields.io/badge/status-verified-D6246E?style=for-the-badge&labelColor=0B0608" alt="status: verified">
</p>

<p><img src=".github/assets/section-about.png" alt="01 About" width="100%"></p>

**`{ rustingstrata-rdna2-patch }`**: Vulkan 1.3 GPU `topk_rows` shader, wave32 AMD `G=4` GQA decode + 8-banked parallel-scan `qsa_select.spv`, Hyper-Connection kernel fusions (`hc_write_norm`, `gemvq2_silu`, `hc_mix_q`), `moe_gemv_q` RDNA2 occupancy & `subgroupBallot` + VGPR preload optimizations, rolling-window shortlist OOB fix, Windows WDDM VRAM headroom fix, and partial-MoE sampling optimizations for [RustingStrata](https://github.com/RustingStudio/RustingStrata) (`v1.8.4` / `1430b05`) on AMD RDNA2 (`gfx103x`) GPUs.

I built this patch while tuning **Qwen4-35B-A3B** at **128K context** on my **RX 6750 XT (12 GB)** — cutting GPU barriers by **30.4%**, speeding up `moe_gemv_q` down projections by **2.23×**, speeding up deep-context attention by **4.2–5.1×** (and `qsa_select` by **2.9–6.3×**), dropping 28K `high`-reasoning step latency from **43.3 → 32.3 ms/step (-25.4%)**, and pushing 1K code decode up to **123.9–133.7 tok/s** with **28K–55K** deep-context coding at **93.3–103.1 tok/s** code / **60.0–72.6 tok/s** `high` `<think>` and a **215.7 pp/s** (+45.6%) **114K NIAH pass**. The Vulkan kernel wins, GPU top-k sampling, and WDDM headroom fix are model-agnostic and benefit any model you run on `RustingStrata`.

> [!NOTE]
> - **Upstream PRs (`RustingStudio/RustingStrata`):** **MERGED:** **[#404](https://github.com/RustingStudio/RustingStrata/pull/404)** (`moe_combine` wave-sync), **[#397](https://github.com/RustingStudio/RustingStrata/pull/397)** (`topk_rows.spv`), **[#405](https://github.com/RustingStudio/RustingStrata/pull/405)** (XML tool-call hardening), **[#423](https://github.com/RustingStudio/RustingStrata/pull/423)** (WDDM headroom), **[#424](https://github.com/RustingStudio/RustingStrata/pull/424)** (`STRATA_MTP_ADAPT_THRESH`). **OPEN:** **[#426](https://github.com/RustingStudio/RustingStrata/pull/426)** (Vulkan HC fusions + DeltaNet `l2_norm` batching), **[#427](https://github.com/RustingStudio/RustingStrata/pull/427)** (`moe_gemv_q` ballot + `nsb=2` preload + `rpw` scaling), **[#429](https://github.com/RustingStudio/RustingStrata/pull/429)** (wave32 AMD `G=4` GQA + 8-banked `qsa_select.spv`), **[#430](https://github.com/RustingStudio/RustingStrata/pull/430)** (rolling-window shortlist OOB), and **[#432](https://github.com/RustingStudio/RustingStrata/pull/432)** (multi-turn Qwen4 KV cache fix for `--thinking-budget` & `hybrid_spec_step` EOS/limit rollback).
> - **Full Qwen4 128K guide:** Looking for the complete **Qwen4-35B-A3B 128K** setup, `llama-swap` config, and ready-to-paste configs for Pi, opencode, Hermes, omp, and Claude Code? See the companion repo: **[AfroPK/rdna2-qwen4](https://github.com/AfroPK/rdna2-qwen4)**.

<p><img src=".github/assets/section-features.png" alt="02 Features" width="100%"></p>

| | Feature | What it does |
|---|---|---|
| 🌊 | **Wave32 AMD `G=4` GQA decode + 8-banked `qsa_select.spv`** | Narrows AMD's Vega `gqa1` NaN workaround to `wave64` off-RADV and caps AMD `g_max = 1024` (`G=4` for `hd=256`, avoiding RDNA2 `G=8` VGPR spilling that ran `1.63–1.77×` slower). Paired with all-VRAM `q4` KV, cuts 25K–50K attention **`4.2–5.1×`** (`blk.40` 50K: `2,260.6 → 474.6 µs`; QSA `nt=4`: `533.0 → 104.2 µs`). 8-banked `hist[8 * 256]` + parallel `block_scan` speeds up `qsa_select` **`2.9–6.3×`** (`62.1 → 7.0–19.9 µs`, bit-exact). |
| 🚀 | **Vulkan `moe_gemv_q` ballot dedup + `nsb=2` VGPR preload + `rpw` scaling** | Replaces 2-barrier `atomicAdd` dedup with 1-barrier `subgroupBallot` (`nslots <= 32`), preloads `nsb=2` quantized `xq` into VGPRs (eliminating RDNA2 16 KB L0 cache thrash on `2048x512` down projections), and scales multi-token `rpw = 8192 / cols` (`STRATA_VK_MOE_RPW_NUM`, default `8192`) instead of hardcoding `1` — cutting `moe_gemv_q` down from **113.9 → 51.1 µs/call (2.23× faster!)** and gate/up **127.0 → 103.3 µs/call** (0-ULP bit-exact). |
| 🔥 | **Vulkan Hyper-Connection kernel fusions + DeltaNet `l2_norm` batching** | Fuses `hc_write + rms_norm_streams + quant_xq` (`hc_write_norm.spv`, >2.3× faster), `gemvq2 + hc_silu` (`gemv_q.spv` trailing `hsc`, 0 ms overhead), and `hc_mix + quant_xq` (`hc_mix_q.spv`, -22%), and moves multi-token DeltaNet `l2_norm` into `g.batch` — cutting total GPU barriers by **30.4%** (`77,894 → 54,193`, 0-ULP bit-exact). |
| ⚡ | **Vulkan 1.3 GPU `topk_rows.spv`** | Extracts top-32 `(token_id, logit)` on GPU using existing scratch (0 extra VRAM), cutting sampled D2H copies from **4–6 MB → 1 KB/step** (`+29.2%` sampled code, `+15–22%` 14K thinking, 100% bit-exact). |
| ✂️ | **Opt-in lossless MTP shortlist cap (`STRATA_MTP_SHORT_MAX`) + rolling OOB window** | Optional BPE frequency cap on MTP draft `lm_head` rows (`STRATA_MTP_SHORT_MAX=96000` trims `143,038 → 94,498` rows, **-36.8% `MTP lm_head` GPU time**) plus `> 5%` prompt ratio + 64-token sliding OOB bitmask so Unicode symbols in 25K–128K code prompts never prematurely disable the shortlist. |
| 🛠️ | **Hardened XML tool-call parser (`src/chat.rs`)** | Recovers bare schema parameter tags (`<op>...</parameter>`) and stray parameter-name whitespace, and holds back the opening `{` SSE delta until a valid parameter or `</function>` arrives so malformed calls never leak a dangling `Raw JSON: {`. |
| 🛡️ | **WDDM VRAM headroom (`STRATA_WDDM_SLACK_MB`)** | Reserves `lazy_scratch + slack` (defaults to `64 MiB` on Windows WDDM, `0 MiB` on Linux/macOS; **`512` MiB** recommended on Windows desktop/remote streaming for **0 MiB silent WDDM PCIe spill**, `+16–29%` over tight `32` MiB packing!) even when `--vram-margin` is omitted. |
| 🎯 | **Graded partial-MoE MTP (`STRATA_MTP_ADAPT_THRESH`)** | Replaces the binary `11/12` cliff with a smooth `k -> 2 -> 1` curve (**`7,5`** recommended with `topk_rows.spv`) so partial-offload MoEs keep drafting during `<think>` prose instead of collapsing to `k=1`. |
| 🧹 | **Zero-clone fallback, zero-alloc DRY & 100% multi-turn Qwen4 KV cache** | In-place `verify_flat` / `pick_mut` / `accept_mut` + zero-alloc `dry_penalties`, plus template-aware bare `</think>` for Qwen4 `--thinking-budget` and `hybrid_spec_step` `keep_reply` rollback past EOS/`max_tokens` (PR #432 — fixes 100% Turn 2 cache misses across multi-tool turns, `finish=length`, and `--thinking-budget` closes). |

<p><img src=".github/assets/section-setup.png" alt="03 Setup" width="100%"></p>

**Needs:** Windows 11 or Linux (Mesa RADV) · AMD RDNA2 GPU (`gfx1030`/`gfx1031`/`gfx1032`) with Vulkan 1.3 · Git · Rust (`rustup` + MSVC Build Tools on Windows). **No `glslc` or Vulkan SDK needed** — [`shaders/topk_rows.spv`](shaders/topk_rows.spv) is precompiled and included.

### Windows (PowerShell)

```powershell
git clone https://github.com/AfroPK/rustingstrata-rdna2-patch.git
cd rustingstrata-rdna2-patch

# Clones RustingStrata (verified v1.8.4 commit 1430b05), copies precompiled .spv shaders,
# applies patches/rustingstrata-rdna2.patch, runs all live GPU bit-exactness unit tests,
# and builds a native CPU release binary at C:\Tools\rustingstrata-main\target\release\rustingstrata.exe
.\scripts\apply-and-build.ps1
```

### Linux (Mesa RADV)

```bash
git clone https://github.com/AfroPK/rustingstrata-rdna2-patch.git
cd rustingstrata-rdna2-patch
./scripts/apply-and-build.sh ~/rustingstrata-main
```

### Apply manually to an existing `RustingStrata` checkout

1. Copy the 8 precompiled SPIR-V binaries from [`shaders/`](shaders/) (`topk_rows.spv`, `hc_write_norm.spv`, `hc_write_norm_nofp64.spv`, `hc_mix_q.spv`, `hc_mix_q_nofp64.spv`, `gemv_q.spv`, `moe_gemv_q.spv`, `qsa_select.spv`) → `src/vulkan/spv/`.
2. Apply the patch on `v1.8.4` (`1430b05`): `git apply /path/to/patches/rustingstrata-rdna2.patch`.
3. Verify parser, SPIR-V, and GPU bit-exactness on your own card: `cargo test --lib chat && cargo test --lib vulkan -- --nocapture`.
4. Build natively: `RUSTFLAGS="-C target-cpu=native" cargo build --release`.

### Recommended RDNA2 environment variables

```powershell
$env:STRATA_VK_NO_COOP       = "1"     # Avoid slower cooperative-matrix fallback on RDNA2
$env:STRATA_VK_DP4           = "0"     # +28% decode: float GEMM beats int8 DP4a on gfx1031
$env:STRATA_VK_NO_TQ         = "1"     # Avoid Windows AMD transfer-queue sync stalls
$env:STRATA_VK_NO_COND       = "1"     # Skip 40x/layer conditional rendering stalls
$env:STRATA_VK_PRIORITY      = "high"  # High Vulkan compute queue priority
$env:STRATA_NO_PAGEOUT       = "1"     # Keep host expert pages from OS working-set trim
$env:STRATA_MOE_PREFETCH     = "1"     # MoE only: prefetch into RDNA2 96 MB Infinity Cache
$env:STRATA_WDDM_SLACK_MB    = "512"   # Patch: zero WDDM PCIe VRAM spill (NonLocal=64.5 MiB; 256 spilled 263 MiB!)
$env:STRATA_MTP_ADAPT_THRESH = "7,5"   # Patch: graded partial-MoE MTP depth (>=7 -> 3, >=5 -> 2, <5 -> 1)
$env:STRATA_MTP_SHORT_MAX    = "96000" # Patch (Qwen4 248K English/code): 94.5K lossless MTP shortlist (-36.8% lm_head)
# Leave STRATA_KV_HOST unset on 12 GB+ cards! All-VRAM 128K q4 KV + wave32 G=4 GQA beats host-KV by -18-25% ms/step at 25K-55K+
# and +45.6% on 114K prefill (215.7 vs 148.1 pp/s). Only set STRATA_KV_HOST=all (or 0..40) on 8 GB cards or <16K-only runs.
```

Use `--temp 0.6 --answer-temp 0.25 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3` with `--top-k 20` (or any `top_k <= 24`) so GPU `topk_rows.spv` stays active on every sampled step with crisp JSON/XML tool calls and zero loops.

<p><img src=".github/assets/section-how-it-works.png" alt="04 How it works" width="100%"></p>

1. **Before this patch:** On Vulkan, `temp > 0` downloaded the entire `(k_eff + 1) × vocab × 4 B` logit matrix over PCIe (4–6 MB/step on a 248K vocab), cloned it into per-row `Vec<f32>`s, and scanned all 248K floats on CPU up to 4× per step.
2. **After this patch:** `topk_rows.spv` runs a 2-pass compute reduction inside the existing `XQ` scratch buffer (32 workgroups → 1 final workgroup, 8 KB LDS, exact refill for adversarial single-thread collisions) and transfers only `rows × 32 × 8 B` (**1 KB** for 4 verify rows).
3. **Exact math guarantee:** Whenever `top_k + hits_in_topk <= 32` (`repeat == 1`, `presence == 0`, `frequency == 0`, no grammar — counting **only** DRY-penalized tokens that actually appear inside the top-32, so even 20+ DRY hits on long 15K–32K outputs stay on GPU!), applying DRY, `top_k`, `top_p`, and `min_p` over the GPU top-32 produces the **exact same distribution** as scanning all 248,320 logits. If a step ever exceeds the `32 - top_k` headroom, it transparently falls back to reading that single row from GPU memory.

Full architecture notes, math proof, and every env var are documented in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

<p><img src=".github/assets/section-benchmarks.png" alt="05 Benchmarks" width="100%"></p>

Measured on **RX 6750 XT 12 GB (`gfx1031`) · Ryzen 7 5700X · 32 GB DDR4-3200 · Windows 11 · Adrenalin `26.11.2`** running Qwen4-35B-A3B (`ISTA IQ3_XXS`) at **128K (`--ctx 131072`)** with `6,888 / 10,496` GPU experts:

### Controlled `seed=42`, profile-locked 1024-token progression (`ca1ec6f` → `v1.8.4` + Vulkan RDNA2 patch)

| Build (`--ctx 131072`, `temp=0.6`, `answer-temp=0.25`, DRY `0.8/3`) | Breakout Code | Space Invaders Code | Raft `high` `<think>` | 3-Prompt Mean | vs `ca1ec6f` |
|---|---:|---:|---:|---:|---:|
| Baseline (`ca1ec6f` + `topk_rows`, LTO) | 71.6 tok/s | 87.2 tok/s | 45.5 tok/s | **68.1 tok/s** | — |
| Upstream `v1.8.4` (`1430b05`, multi-token AVX2 CPU MoE + our 4 PRs) | 98.8 tok/s | 107.3 tok/s | 76.2 tok/s | **94.1 tok/s** | +38.2% |
| + `moe_gemv_q` `rpw` scaling (`4096/cols`) alone | 112.0 tok/s | 116.0 tok/s | 79.8 tok/s | **102.6 tok/s** | +50.7% |
| + Vulkan HC fusions (`hc_write_norm`, `gemvq2_silu`, `hc_mix_q`) + DeltaNet `l2_norm` batch | 117.2 tok/s | 118.8 tok/s | 83.3 tok/s | **106.4 tok/s** | +56.2% |
| **Final native LTO (`ballot` + `nsb=2` preload + `rpw=8192/cols`, default 143K shortlist)** | **117.9 tok/s** | **131.9 tok/s** | **75.6–82.4 tok/s** | **108.5–110.3 tok/s** | **+59–62%** |
| **Final native LTO + `STRATA_MTP_SHORT_MAX=96000` (lossless 94.5K shortlist)** | **119.3 tok/s** | **133.6 tok/s** | **82.4–83.6 tok/s** | **111.8–112.4 tok/s** | **+64.2–65.1%** |

### Hardware GPU kernel profile (`STRATA_VK_PROF=1`, 120 greedy tokens on RX 6750 XT)

| Kernel / Metric | Upstream `v1.8.4` (`rpw=1`, no HC fuse) | **Patched `v1.8.4` LTO + `SH96K`** | Speedup |
|---|---:|---:|---:|
| Total active GPU kernel sum | `1,435.25 ms` | **`1,191.47 ms`** | **-17.0%** |
| Total GPU barriers (`_barrier_gap`) | `77,894` | **`54,193`** | **-30.4%** |
| `moe_gemv_q` down (`2048x512`) | `147.63 ms` (`113.9 µs`, `g8192`) | **`71.75 ms` (`51.1 µs`, `g512`)** | **2.23× faster** |
| `moe_gemv_q` gate/up (`512x2048`) | `169.12 ms` (`127.0 µs`, `g4096`) | **`137.64 ms` (`103.3 µs`, `g1024`)** | **-18.6%** |
| `MTP lm_head` (`gemv_q:Q6_K`) | `128.82 ms` (`143,038` rows) | **`81.38 ms` (`94,498` rows)** | **-36.8%** |
| `blk.40` dense attn @ 25K / 50K (`nt=1`) | `1,115.9 / 2,260.6 µs` *(Host `G=1`)* | **`262.1 / 474.6 µs` *(VRAM `G=4`)*** | **4.26–4.76× faster** |
| QSA sparse attn (`nt=4`, 2,048 cells) | `533.0 µs` *(Host `G=1`)* | **`104.2 µs` *(VRAM `G=4`)*** | **5.12× faster** |
| `qsa_select` (`rows=4`, 2K / 25K / 50K) | `62.1 / 59.5 / 57.2 µs` | **`7.0–9.8 / 12.5 / 19.9 µs`** | **2.9–6.3× faster** |

### Deep-context (28K–55K–114K) A/B on RX 6750 XT (`seed=42`, 128K ctx, `temp=0.6`, DRY `0.8/3`)

| Config (Native LTO, `SLACK=512`) | GPU Experts | WDDM VRAM (`Local / NonLocal`) | 28K Code (`ms/step`) | 28K `high` (`ms/step`) | 55K `high` (`ms/step`) | 28K / 114K Prefill |
|---|---:|---|---:|---:|---:|---:|
| Old Live (`STRATA_KV_HOST=all`, `G=1`) | 6,888 | `10,535 / 856.5 MiB` | 90.4 (`36.6 ms`) | 49.8 (`43.3 ms`) | *(Pi live: `45–48 ms`)* | 294.5 / 148.1 pp/s |
| **All-VRAM 128K `q4` KV (`G=4`, `8-bank qsa_select`, rolling OOB)** | **6,195** | **`10,537 / 64.5 MiB` (0 spill)** | **93.3–96.9** *(103.1 pk, `33.0 ms`)* | **60.0** *(`32.3 ms`, **-25.4%!**)* | **61.6** *(**72.6 pk**, `38.3 ms`)* | **328.7 / 215.7 pp/s** *(+45.6%!)* |

### Seed-locked (`seed=42`) A/B: GPU `topk_rows.spv` OFF vs ON (earlier `ca1ec6f` isolation, `temp=0.6` + DRY `0.8/3`)

| Config | 14K Sampled `high` (`1,024` tok) | Short Sampled Code (`temp=0.6`) | Short Greedy Code (`temp=0`) |
|---|---:|---:|---:|
| `STRATA_NO_GPU_TOPK=1`, `mtp 3`, `thresh=11,11` | 51.5 tok/s (`34.1 ms/step`) | 77.5 tok/s (`40.1 ms/step`) | 95.3 tok/s |
| **GPU `topk_rows.spv` ON**, `mtp 3`, `thresh=11,11` | **57.0 tok/s** (`29.5 ms/step`, **-4.6 ms/step**) | **100.1 tok/s** (`30.1 ms/step`, **+29.2%**) | 98.7 tok/s |
| **GPU `topk_rows.spv` ON, `mtp 3`, `thresh=10,8`** | **62.6 tok/s** (**+21.6%**) | **92.8–100.1 tok/s** | **118.8 tok/s** |
| GPU `topk_rows.spv` ON, `mtp 4`, `thresh=10,8` | 54.6 tok/s | **100.3 tok/s** | **124.7 tok/s** |

### Live 5-harness verification (`reasoning_effort: high`, pure sampled `temp=0.6` + DRY `0.8/3`, 0 loops)

| Harness | Real Prompt + Tools | Decode Speed | Draft Accept / Expert Hit | Exit |
|---|---:|---:|---:|---|
| **Claude Code** (`/v1/messages`) | **20,412 tok** · 23 tools | **111.1 tok/s** | 86.7% / 98.5% | `finish=stop` · 0 loops |
| **opencode** (`agent qwen4`) | **15,200 tok** · 12 tools | **100.4 tok/s** | 81.5% / 97.7% | `finish=stop` · 0 loops |
| **omp** (`defaultThinkingLevel: high`) | **10,671 tok** · 11 tools | **90.3 tok/s** *(was ~40!)* | 72.7% / 98.4% | `finish=stop` · 0 loops |
| **Hermes** (`model qwen4`) | **24,198 tok** · 32 tools | **83.9 tok/s** *(1,213 out)* | 71.5% / 98.5% | `finish=stop` · 0 loops |
| **Pi** (`pi-qwen4.cmd`) | **14,908 tok** · 28 tools | **81.7 tok/s** *(cold turn 1)* | 78.5% / 91.1% | `finish=stop` · 0 loops |

<p><img src=".github/assets/section-notes.png" alt="06 Notes" width="100%"></p>

- **Companion repo (full Qwen4 128K guide, `llama-swap`, and 5 harness configs):** **[AfroPK/rdna2-qwen4](https://github.com/AfroPK/rdna2-qwen4)**.
- **Recompiling the shader:** Only needed if you edit [`shaders/topk_rows.comp`](shaders/topk_rows.comp) — run `.\scripts\compile-shader.ps1` with `glslc` or `glslang` (`scoop install glslang`).
- **A/B verification on your own card:** Set `STRATA_NO_GPU_TOPK=1` to disable GPU `topk_rows` at runtime without rebuilding and measure the exact delta on your GPU.
- **Other RDNA2 GPUs:** Works on any RX 6000 card (8 GB / 12 GB / 16 GB). On 16 GB cards (RX 6800 / 6900 / 6950 XT), `ExpertCache` auto-scales to ~9,800–10,496 GPU experts.
- **Upstream & license:** Built on [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) (`v1.8.4` / `1430b05`): **MERGED** ([PR #404](https://github.com/RustingStudio/RustingStrata/pull/404), [PR #397](https://github.com/RustingStudio/RustingStrata/pull/397), [PR #405](https://github.com/RustingStudio/RustingStrata/pull/405), [PR #423](https://github.com/RustingStudio/RustingStrata/pull/423), [PR #424](https://github.com/RustingStudio/RustingStrata/pull/424)); **OPEN** ([PR #426](https://github.com/RustingStudio/RustingStrata/pull/426), [PR #427](https://github.com/RustingStudio/RustingStrata/pull/427), [PR #429](https://github.com/RustingStudio/RustingStrata/pull/429), [PR #430](https://github.com/RustingStudio/RustingStrata/pull/430), [PR #432](https://github.com/RustingStudio/RustingStrata/pull/432)), plus opt-in `STRATA_MTP_SHORT_MAX` and `STRATA_KV_HOST=A..B`. Patch, shaders, and scripts released under the [MIT License](LICENSE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
