#!/usr/bin/env bash
# Clone/update RustingStrata, install the Vulkan 1.3 GPU topk_rows shader + RDNA2 patch,
# run the GPU bit-exactness test, and build a native release binary on Linux (Mesa RADV).
set -euo pipefail

INSTALL_DIR="${1:-$HOME/rustingstrata-main}"
COMMIT="${COMMIT:-1430b0515f5403d40064b119c18d6034b43e5dc7}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PATCH_FILE="$REPO_ROOT/patches/rustingstrata-rdna2.patch"
SPV_FILES=(topk_rows.spv hc_write_norm.spv hc_write_norm_nofp64.spv hc_mix_q.spv hc_mix_q_nofp64.spv gemv_q.spv moe_gemv_q.spv qsa_select.spv)

for tool in git cargo rustc; do
  command -v "$tool" >/dev/null 2>&1 || { echo "Missing required tool: $tool" >&2; exit 1; }
done

if [ ! -d "$INSTALL_DIR/.git" ]; then
  echo "[1/5] Cloning RustingStudio/RustingStrata into $INSTALL_DIR..."
  git clone https://github.com/RustingStudio/RustingStrata.git "$INSTALL_DIR"
else
  echo "[1/5] Fetching updates in $INSTALL_DIR..."
  git -C "$INSTALL_DIR" fetch origin
fi

cd "$INSTALL_DIR"
echo "[2/5] Checking out verified commit $COMMIT..."
git checkout --detach "$COMMIT"

echo "[3/5] Installing precompiled SPIR-V shaders and applying patches/rustingstrata-rdna2.patch..."
for spv in "${SPV_FILES[@]}"; do
  cp -f "$REPO_ROOT/shaders/$spv" "$INSTALL_DIR/src/vulkan/spv/$spv"
done

if git apply --check "$PATCH_FILE" 2>/dev/null; then
  git apply "$PATCH_FILE"
  echo "  Applied rustingstrata-rdna2.patch"
elif git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
  echo "  Patch already applied; continuing."
else
  echo "Patch did not apply cleanly on $COMMIT." >&2
  exit 1
fi

export RUSTFLAGS="-C target-cpu=native"

if [ "${SKIP_TEST:-0}" != "1" ]; then
  echo "[4/5] Running unit & live Vulkan GPU tests (chat, spv_smem, topk_rows, hc_fusions, moe_gemv_q, attn_decode_gqa, qsa_select)..."
  cargo test --lib chat
  cargo test --bin rustingstrata reply_keep_len_drops_speculative_past_eos_and_limit
  cargo test --lib shortlist_oob_sliding_window_and_prompt_ratio
  cargo test --lib on_host_range_parsing
  cargo test --lib spv_smem
  cargo test --lib vulkan_topk_rows_matches_cpu -- --nocapture
  cargo test --lib vulkan_hc_fusions_bit_exact -- --nocapture
  cargo test --lib vulkan_moe_gemv_q_bit_exact -- --nocapture
  cargo test --lib vulkan_attn_decode_gqa_matches_g1 -- --nocapture
  cargo test --lib vulkan_qsa_select_bit_exact -- --nocapture
fi

echo "[5/5] Building native release binary..."
cargo build --release
"$INSTALL_DIR/target/release/rustingstrata" --version
