#!/usr/bin/env bash
# Build the 100% static self-contained consumer `nc2000-bot` release binary for
# generic x86_64 Linux (`x86_64-unknown-linux-musl`, portable baseline `x86-64`,
# zero glibc / shared-library dependencies, zero AVX2/SIGILL assumptions), then
# verify ELF64 header, absence of PT_INTERP / DT_NEEDED, and emit manifest + SHA256SUMS.
#
# Works natively on Linux (with `musl-tools`) or cross-compiling from macOS (with `cargo-zigbuild`).
#
# Output:
#   dist/nc2000-bot-linux-x86_64-musl/nc2000-bot
#   dist/nc2000-bot-linux-x86_64-musl/manifest.json
#   dist/nc2000-bot-linux-x86_64-musl/BOT-BINARY-BOUNDARY.md
#   dist/nc2000-bot-linux-x86_64-musl/SHA256SUMS
#
# Usage:
#   tools/build-bot-release.sh [--out DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="$ROOT/dist/nc2000-bot-linux-x86_64-musl"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

TARGET_TRIPLE="x86_64-unknown-linux-musl"
TARGET_CPU="x86-64"

if command -v rustup >/dev/null 2>&1; then
  RUSTUP_BIN="$(dirname "$(rustup which rustc)")"
  export PATH="${RUSTUP_BIN}:${PATH}"
  export RUSTC="${RUSTUP_BIN}/rustc"
fi

# Keep panic=unwind (default) so std::panic::catch_unwind isolates per-service threads cleanly.
export CFLAGS_x86_64_unknown_linux_musl="-O3 -march=${TARGET_CPU} -mtune=${TARGET_CPU}"
export RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C target-feature=+crt-static"
export CARGO_PROFILE_RELEASE_STRIP="symbols"
export CARGO_INCREMENTAL=0

t0="$(python3 -c 'import time; print(time.time())')"

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"

if [ "$HOST_OS" = "Linux" ] && [ "$HOST_ARCH" = "x86_64" ] && command -v musl-gcc >/dev/null 2>&1; then
  export CC_x86_64_unknown_linux_musl="musl-gcc"
  export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="musl-gcc"
  cargo build \
    --locked \
    --release \
    -p nc2000-bot-cli \
    --target-dir "$ROOT/target/bot-cli-musl" \
    --target "$TARGET_TRIPLE" \
    --bin nc2000-bot >/dev/null
elif command -v cargo-zigbuild >/dev/null 2>&1; then
  cargo zigbuild \
    --locked \
    --release \
    -p nc2000-bot-cli \
    --target-dir "$ROOT/target/bot-cli-musl" \
    --target "$TARGET_TRIPLE" \
    --bin nc2000-bot >/dev/null
else
  echo "error: need either native Linux musl-gcc or cargo-zigbuild for $TARGET_TRIPLE" >&2
  exit 1
fi

BIN_SRC="$ROOT/target/bot-cli-musl/${TARGET_TRIPLE}/release/nc2000-bot"
if [ ! -f "$BIN_SRC" ]; then
  echo "error: built binary not found at $BIN_SRC" >&2
  exit 1
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
BIN_DST="$OUT_DIR/nc2000-bot"
cp "$BIN_SRC" "$BIN_DST"
chmod 0755 "$BIN_DST"
cp "$ROOT/docs/BOT-BINARY-BOUNDARY.md" "$OUT_DIR/BOT-BINARY-BOUNDARY.md"

# Verify static ELF64 (EM_X86_64, no PT_INTERP, no DT_NEEDED) and emit manifest.json + SHA256SUMS
python3 - "$BIN_DST" "$OUT_DIR/manifest.json" "$t0" "$TARGET_TRIPLE" "$TARGET_CPU" <<'PY'
import hashlib, json, os, re, shutil, struct, subprocess, sys, time

bin_path, manifest_path, t0_s, target, cpu = sys.argv[1:6]
t0 = float(t0_s)
raw = open(bin_path, "rb").read()
sha256 = hashlib.sha256(raw).hexdigest()

# 1. Pure-Python ELF64 header + PT_INTERP absence check
assert raw[:4] == b"\x7fELF", "not an ELF binary"
assert raw[4] == 2, f"expected ELFCLASS64, got {raw[4]}"
assert raw[5] == 1, f"expected little-endian, got {raw[5]}"
e_machine = struct.unpack_from("<H", raw, 18)[0]
assert e_machine == 62, f"expected EM_X86_64 (62), got {e_machine}"
e_phoff = struct.unpack_from("<Q", raw, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
interp = None
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz = struct.unpack_from("<IIQQQQ", raw, off)
    if p_type == 3:  # PT_INTERP
        interp = raw[p_offset : p_offset + p_filesz].rstrip(b"\x00").decode("ascii", "replace")
assert interp is None, f"expected statically linked binary with no PT_INTERP, got {interp!r}"

# 2. Check DT_NEEDED is empty via llvm-readelf / readelf if available
readelf = None
for cand in [
    shutil.which("llvm-readelf"),
    shutil.which("readelf"),
    "/opt/homebrew/opt/llvm/bin/llvm-readelf",
]:
    if cand and os.path.isfile(cand):
        readelf = cand
        break
if not readelf:
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    for root, _, files in os.walk(sysroot):
        if "llvm-readelf" in files:
            readelf = os.path.join(root, "llvm-readelf")
            break

needed = []
if readelf:
    dyn_out = subprocess.check_output([readelf, "-d", bin_path], text=True)
    for m in re.finditer(r"Shared library:\s*\[([^\]]+)\]", dyn_out):
        needed.append(m.group(1))
assert not needed, f"expected zero DT_NEEDED for static musl binary, got: {needed}"

git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
commit_ts = int(subprocess.check_output(["git", "log", "-1", "--format=%ct"], text=True).strip())
manifest = {
    "schema": "nc2000-bot-release-v2",
    "binary": "nc2000-bot",
    "size_bytes": len(raw),
    "sha256": sha256,
    "engine_git_sha": git_sha,
    "commit_timestamp": commit_ts,
    "target": target,
    "target_cpu": cpu,
    "elf_class": "ELF64",
    "static": True,
    "needed_libs": [],
    "verified_with": os.path.basename(readelf) if readelf else "raw-elf-header",
}
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

out_dir = os.path.dirname(bin_path)
bundle_files = sorted(
    name for name in os.listdir(out_dir)
    if os.path.isfile(os.path.join(out_dir, name)) and name != "SHA256SUMS"
)
sums_path = os.path.join(out_dir, "SHA256SUMS")
with open(sums_path, "w") as f:
    for name in bundle_files:
        h = hashlib.sha256(open(os.path.join(out_dir, name), "rb").read()).hexdigest()
        f.write(f"{h}  {name}\n")

summary = {
    "ok": True,
    "out": bin_path,
    "size_mb": round(len(raw) / (1024 * 1024), 2),
    "sha256": sha256[:16],
    "commit_timestamp": commit_ts,
    "target": target,
    "target_cpu": cpu,
    "static": True,
    "build_s": round(time.time() - t0, 1),
}
print(json.dumps(summary))
PY
