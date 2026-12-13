#!/usr/bin/env bash
# Clone/update RustingStrata, install the Vulkan 1.3 GPU topk_rows shader + RDNA2 patch,
# run the GPU bit-exactness test, and build a native release binary on Linux (Mesa RADV).
set -euo pipefail

INSTALL_DIR="${1:-$HOME/rustingstrata-main}"
COMMIT="${COMMIT:-ca1ec6f62bf5f8623d67531ed8e1d572570932ba}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
PATCH_FILE="$REPO_ROOT/patches/rustingstrata-rdna2.patch"
TOPK_COMP="$REPO_ROOT/shaders/topk_rows.comp"
TOPK_SPV="$REPO_ROOT/shaders/topk_rows.spv"
COMBINE_SPV="$REPO_ROOT/shaders/moe_combine.spv"
ROUTE_SPV="$REPO_ROOT/shaders/moe_route.spv"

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

echo "[3/5] Installing Vulkan shaders (topk_rows, moe_combine, moe_route) and applying patches/rustingstrata-rdna2.patch..."
cp -f "$TOPK_COMP"   "$INSTALL_DIR/src/vulkan/shaders/topk_rows.comp"
cp -f "$TOPK_SPV"    "$INSTALL_DIR/src/vulkan/spv/topk_rows.spv"
cp -f "$COMBINE_SPV" "$INSTALL_DIR/src/vulkan/spv/moe_combine.spv"
cp -f "$ROUTE_SPV"   "$INSTALL_DIR/src/vulkan/spv/moe_route.spv"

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
  echo "[4/5] Running unit & live Vulkan GPU tests (chat, spv_smem, vulkan_topk_rows_matches_cpu)..."
  cargo test --lib chat
  cargo test --lib spv_smem
  cargo test --lib vulkan_topk_rows_matches_cpu -- --nocapture
fi

echo "[5/5] Building native release binary..."
cargo build --release
"$INSTALL_DIR/target/release/rustingstrata" --version
