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

**`{ rustingstrata-rdna2-patch }`**: Vulkan 1.3 GPU `topk_rows` shader, Windows WDDM VRAM headroom fix, and partial-MoE sampling optimizations for [RustingStrata](https://github.com/RustingStudio/RustingStrata) on AMD RDNA2 (`gfx103x`) GPUs.

I built this patch while tuning **Qwen4-35B-A3B** at **128K context** on my **RX 6750 XT (12 GB)** after profiling why real sampled coding agents (`temp=0.6`, `reasoning_effort: high`) were losing 15–30% speed compared to greedy benchmarks and why cold requests hit WDDM OOMs. The patch is model-agnostic — it speeds up sampled Vulkan decode and fixes WDDM VRAM allocation for **any** model you run on `RustingStrata`.

> [!NOTE]
> - **Upstream PRs (`RustingStudio/RustingStrata`):** **[#404](https://github.com/RustingStudio/RustingStrata/pull/404)** (`moe_combine` AMD multi-token wave-sync fix — **MERGED** into `main`), **[#397](https://github.com/RustingStudio/RustingStrata/pull/397)** (`topk_rows.spv` + exact top-k verify), **[#405](https://github.com/RustingStudio/RustingStrata/pull/405)** (`chat.rs` XML tool-call hardening), **[#423](https://github.com/RustingStudio/RustingStrata/pull/423)** (Windows WDDM headroom), and **[#424](https://github.com/RustingStudio/RustingStrata/pull/424)** (`STRATA_MTP_ADAPT_THRESH`). All `.spv` shaders are compiled with `glslc --target-env=vulkan1.3 -O` matching upstream `tools/gen_spirv.sh`.
> - **Full Qwen4 128K guide:** Looking for the complete **Qwen4-35B-A3B 128K** setup, `llama-swap` config, and ready-to-paste configs for Pi, opencode, Hermes, omp, and Claude Code? See the companion repo: **[AfroPK/rdna2-qwen4](https://github.com/AfroPK/rdna2-qwen4)**.

<p><img src=".github/assets/section-features.png" alt="02 Features" width="100%"></p>

| | Feature | What it does |
|---|---|---|
| ⚡ | **Vulkan 1.3 GPU `topk_rows.spv`** | Extracts top-32 `(token_id, logit)` on GPU using existing scratch (0 extra VRAM), cutting sampled D2H copies from **4–6 MB → 1 KB/step** (`+29.2%` sampled code, `+15–22%` 14K thinking, 100% bit-exact). |
| 🧩 | **Multi-token `moe_combine.spv` wave-sync fix** | Fixes a critical AMD Adrenalin Vulkan race where Waves 1–7 in `moe_combine.comp` (`nt > 1`, i.e., `--mtp > 0` or `--spec-type`) read stale CPU mailbox BAR words after a workgroup barrier — restoring **100% bit-exact `--mtp 3 == --mtp 0` deterministic parity**, eliminating cold garbled/doubled tokens, and lifting cold MTP acceptance **48.0% → 68.4%** (+20.4 pts). |
| 🛠️ | **Hardened XML tool-call parser (`src/chat.rs`)** | Recovers bare schema parameter tags (`<op>...</parameter>`) and stray parameter-name whitespace, and holds back the opening `{` SSE delta until a valid parameter or `</function>` arrives so malformed calls never leak a dangling `Raw JSON: {`. |
| 🛡️ | **WDDM VRAM headroom (`STRATA_WDDM_SLACK_MB`)** | Reserves `lazy_scratch + slack` (defaults to `64 MiB` on Windows WDDM, `0 MiB` on Linux/macOS; **`512` MiB** recommended on Windows desktop/remote streaming for **0 MiB silent WDDM PCIe spill**, `+16–29%` over tight `32` MiB packing!) even when `--vram-margin` is omitted. |
| 🎯 | **Graded partial-MoE MTP (`STRATA_MTP_ADAPT_THRESH`)** | Replaces the binary `11/12` cliff with a smooth `k -> 2 -> 1` curve (**`7,5`** recommended with `topk_rows.spv`) so partial-offload MoEs keep drafting during `<think>` prose (`75+ tok/s` even at ~52% accept) instead of collapsing to `k=1`. |
| 🧹 | **Zero-clone fallback & zero-alloc DRY** | In-place `verify_flat` / `pick_mut` / `accept_mut` + zero-alloc `dry_penalties` eliminate 4 MB/step row copies, 1 MB penalty clones, and per-step `HashMap` allocations — plus a DRY + 8-token cycle guard for `--think-temp 0`. |

<p><img src=".github/assets/section-setup.png" alt="03 Setup" width="100%"></p>

**Needs:** Windows 11 or Linux (Mesa RADV) · AMD RDNA2 GPU (`gfx1030`/`gfx1031`/`gfx1032`) with Vulkan 1.3 · Git · Rust (`rustup` + MSVC Build Tools on Windows). **No `glslc` or Vulkan SDK needed** — [`shaders/topk_rows.spv`](shaders/topk_rows.spv) is precompiled and included.

### Windows (PowerShell)

```powershell
git clone https://github.com/AfroPK/rustingstrata-rdna2-patch.git
cd rustingstrata-rdna2-patch

# Clones RustingStrata (verified commit ca1ec6f), copies topk_rows.{comp,spv},
# applies patches/rustingstrata-rdna2.patch, runs the live GPU unit test,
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

1. Copy [`shaders/topk_rows.comp`](shaders/topk_rows.comp) → `src/vulkan/shaders/topk_rows.comp`, plus the precompiled SPIR-V binaries [`shaders/topk_rows.spv`](shaders/topk_rows.spv), [`shaders/moe_combine.spv`](shaders/moe_combine.spv), and [`shaders/moe_route.spv`](shaders/moe_route.spv) → `src/vulkan/spv/`.
2. Apply the patch: `git apply /path/to/patches/rustingstrata-rdna2.patch`.
3. Verify parser, SPIR-V, and GPU bit-exactness on your own card: `cargo test --lib chat && cargo test --lib spv_smem && cargo test --lib vulkan_topk_rows_matches_cpu -- --nocapture`.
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
$env:STRATA_WDDM_SLACK_MB    = "512"   # Patch: zero WDDM PCIe VRAM spill under desktop/Parsec/Sunshine (+16-29% vs 32)
$env:STRATA_MTP_ADAPT_THRESH = "7,5"   # Patch: graded partial-MoE MTP depth (>=7 -> 3, >=5 -> 2, <5 -> 1)
# Sparse / hybrid-recurrent models ONLY (e.g. Qwen4 — omit on dense full-attention models!):
$env:STRATA_KV_HOST          = "all"
$env:STRATA_HA_NO_STAGE      = "1"     # Optional: +66 GPU experts, slightly slower 114K prefill
```

Use `--temp 0.6 --answer-temp 0.25 --presence-penalty 0.0 --dry-multiplier 0.8 --dry-allowed-length 3` with `--top-k 20` (or any `top_k <= 24`) so GPU `topk_rows.spv` stays active on every sampled step with crisp JSON/XML tool calls and zero loops.

<p><img src=".github/assets/section-how-it-works.png" alt="04 How it works" width="100%"></p>

1. **Before this patch:** On Vulkan, `temp > 0` downloaded the entire `(k_eff + 1) × vocab × 4 B` logit matrix over PCIe (4–6 MB/step on a 248K vocab), cloned it into per-row `Vec<f32>`s, and scanned all 248K floats on CPU up to 4× per step.
2. **After this patch:** `topk_rows.spv` runs a 2-pass compute reduction inside the existing `XQ` scratch buffer (32 workgroups → 1 final workgroup, 8 KB LDS, exact refill for adversarial single-thread collisions) and transfers only `rows × 32 × 8 B` (**1 KB** for 4 verify rows).
3. **Exact math guarantee:** Whenever `top_k + hits_in_topk <= 32` (`repeat == 1`, `presence == 0`, `frequency == 0`, no grammar — counting **only** DRY-penalized tokens that actually appear inside the top-32, so even 20+ DRY hits on long 15K–32K outputs stay on GPU!), applying DRY, `top_k`, `top_p`, and `min_p` over the GPU top-32 produces the **exact same distribution** as scanning all 248,320 logits. If a step ever exceeds the `32 - top_k` headroom, it transparently falls back to reading that single row from GPU memory.

Full architecture notes, math proof, and every env var are documented in [`docs/TECHNICAL.md`](docs/TECHNICAL.md).

<p><img src=".github/assets/section-benchmarks.png" alt="05 Benchmarks" width="100%"></p>

Measured on **RX 6750 XT 12 GB (`gfx1031`) · Ryzen 7 5700X · 32 GB DDR4-3200 · Windows 11 · Adrenalin `26.11.2`** running Qwen4-35B-A3B (`ISTA IQ3_XXS`) at **128K (`--ctx 131072`)** with `7,308 / 10,496` GPU experts:

### Seed-locked (`seed=42`) A/B: GPU `topk_rows.spv` OFF vs ON (same binary, `temp=0.6` + DRY `0.8/3`)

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
- **Upstream & license:** Built on [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) (`ca1ec6f`): [PR #404](https://github.com/RustingStudio/RustingStrata/pull/404) (**merged**), [PR #397](https://github.com/RustingStudio/RustingStrata/pull/397), [PR #405](https://github.com/RustingStudio/RustingStrata/pull/405), [PR #423](https://github.com/RustingStudio/RustingStrata/pull/423), and [PR #424](https://github.com/RustingStudio/RustingStrata/pull/424). Patch, shaders, and scripts released under the [MIT License](LICENSE).

<p align="center">
  <img src=".github/assets/footer.png" alt="play games · make games" width="100%">
</p>
