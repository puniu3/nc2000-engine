#!/usr/bin/env bash
# Cross-build the self-contained native `nc2000-bot` release binary tuned for
# Debian 12 (bookworm, glibc <= 2.36) / Intel Haswell (x86_64, AVX2/FMA/BMI2, no AVX-512),
# then verify ELF64 header, dynamic linker, DT_NEEDED libs, and max GLIBC symbol version.
#
# Output:
#   dist/nc2000-bot-linux-x86_64-haswell/nc2000-bot
#   dist/nc2000-bot-linux-x86_64-haswell/manifest.json
#   dist/nc2000-bot-linux-x86_64-haswell/pbs-discord-bot.js
#   dist/nc2000-bot-linux-x86_64-haswell/OPERATOR-MIGRATION-HANDOFF.md
#   dist/nc2000-bot-linux-x86_64-haswell/BOT-BINARY-BOUNDARY.md
#   dist/nc2000-bot-linux-x86_64-haswell/SHA256SUMS
#   dist/nc2000-bot-linux-x86_64-haswell.tar.gz
#
# Usage:
#   tools/build-bot-release.sh [--out DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="$ROOT/dist/nc2000-bot-linux-x86_64-haswell"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) OUT_DIR="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

TARGET_TRIPLE="x86_64-unknown-linux-gnu"
GLIBC_CAP="2.36"
TARGET_CPU="haswell"

if ! command -v cargo-zigbuild >/dev/null 2>&1; then
  echo "error: cargo-zigbuild not found" >&2
  exit 1
fi

if command -v rustup >/dev/null 2>&1; then
  RUSTUP_BIN="$(dirname "$(rustup which rustc)")"
  export PATH="${RUSTUP_BIN}:${PATH}"
  export RUSTC="${RUSTUP_BIN}/rustc"
fi

export CFLAGS_x86_64_unknown_linux_gnu="-O3 -march=${TARGET_CPU} -mtune=${TARGET_CPU}"
export RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C panic=abort"
export CARGO_INCREMENTAL=0

t0="$(python3 -c 'import time; print(time.time())')"

cargo zigbuild \
  --release \
  --manifest-path "$ROOT/crates/bot-cli/Cargo.toml" \
  --target-dir "$ROOT/target/bot-cli" \
  --target "${TARGET_TRIPLE}.${GLIBC_CAP}" \
  --bin nc2000-bot >/dev/null

BIN_SRC="$ROOT/target/bot-cli/${TARGET_TRIPLE}/release/nc2000-bot"
if [ ! -f "$BIN_SRC" ]; then
  echo "error: built binary not found at $BIN_SRC" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
BIN_DST="$OUT_DIR/nc2000-bot"
cp "$BIN_SRC" "$BIN_DST"
chmod 0755 "$BIN_DST"
cp "$ROOT/tools/pbs-discord-bot.thin.js" "$OUT_DIR/pbs-discord-bot.js"
chmod 0755 "$OUT_DIR/pbs-discord-bot.js"
cp "$ROOT/docs/BOT-BINARY-BOUNDARY.md" "$OUT_DIR/BOT-BINARY-BOUNDARY.md"
if [ -f "$ROOT/docs/OPERATOR-MIGRATION-HANDOFF.md" ]; then
  cp "$ROOT/docs/OPERATOR-MIGRATION-HANDOFF.md" "$OUT_DIR/OPERATOR-MIGRATION-HANDOFF.md"
fi

# Verify ELF64, dynamic linker, DT_NEEDED, and max GLIBC symbol version <= 2.36
python3 - "$BIN_DST" "$OUT_DIR/manifest.json" "$t0" "$TARGET_TRIPLE" "$TARGET_CPU" "$GLIBC_CAP" <<'PY'
import hashlib, json, os, re, shutil, struct, subprocess, sys, time

bin_path, manifest_path, t0_s, target, cpu, glibc_cap = sys.argv[1:7]
t0 = float(t0_s)
raw = open(bin_path, "rb").read()
sha256 = hashlib.sha256(raw).hexdigest()

# 1. Pure-Python ELF64 header + PT_INTERP check
assert raw[:4] == b"\x7fELF", "not an ELF binary"
assert raw[4] == 2, f"expected ELFCLASS64, got {raw[4]}"
assert raw[5] == 1, f"expected little-endian, got {raw[5]}"
e_machine = struct.unpack_from("<H", raw, 18)[0]
assert e_machine == 62, f"expected EM_X86_64 (62), got {e_machine}"
e_phoff = struct.unpack_from("<Q", raw, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
interp = ""
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz = struct.unpack_from("<IIQQQQ", raw, off)
    if p_type == 3:  # PT_INTERP
        interp = raw[p_offset : p_offset + p_filesz].rstrip(b"\x00").decode("ascii", "replace")
assert interp == "/lib64/ld-linux-x86-64.so.2", f"unexpected PT_INTERP: {interp!r}"

# 2. Check DT_NEEDED and GLIBC symbol versions via llvm-readelf / readelf if available, else raw strings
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
    # Check rustc sysroot llvm-readobj
    sysroot = subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip()
    for root, _, files in os.walk(sysroot):
        if "llvm-readelf" in files:
            readelf = os.path.join(root, "llvm-readelf")
            break

needed = []
glibc_versions = set()
if readelf:
    dyn_out = subprocess.check_output([readelf, "-d", bin_path], text=True)
    for m in re.finditer(r"Shared library:\s*\[([^\]]+)\]", dyn_out):
        needed.append(m.group(1))
    ver_out = subprocess.check_output([readelf, "-V", bin_path], text=True)
    for m in re.finditer(r"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?", ver_out):
        glibc_versions.add((int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)))
else:
    for m in re.finditer(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?", raw):
        glibc_versions.add((int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)))
    for lib in [b"libc.so.6", b"libm.so.6", b"libgcc_s.so.1", b"libssl.so", b"libcrypto.so"]:
        if lib in raw:
            needed.append(lib.decode("ascii"))

allowed_libs = {"libc.so.6", "libm.so.6", "libgcc_s.so.1", "libpthread.so.0", "libdl.so.2", "librt.so.1"}
unexpected_libs = [l for l in needed if l not in allowed_libs]
assert not unexpected_libs, f"unexpected shared libraries: {unexpected_libs}"

cap_tuple = tuple(int(x) for x in glibc_cap.split(".")) + (0,)
max_glibc = max(glibc_versions) if glibc_versions else (0, 0, 0)
assert max_glibc <= cap_tuple, f"GLIBC symbol {max_glibc} exceeds cap {cap_tuple}"
max_glibc_str = f"GLIBC_{max_glibc[0]}.{max_glibc[1]}" + (f".{max_glibc[2]}" if max_glibc[2] else "")

git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
manifest = {
    "schema": "nc2000-bot-release-v1",
    "binary": "nc2000-bot",
    "size_bytes": len(raw),
    "sha256": sha256,
    "engine_git_sha": git_sha,
    "target": target,
    "target_cpu": cpu,
    "elf_class": "ELF64",
    "dynamic_linker": interp,
    "needed_libs": needed,
    "max_glibc_symbol": max_glibc_str,
    "glibc_cap": f"GLIBC_{glibc_cap}",
    "verified_with": os.path.basename(readelf) if readelf else "raw-elf-scan",
}
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

# Generate SHA256SUMS for every bundle file in OUT_DIR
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

# Create reproducible distributable tarball alongside OUT_DIR
tar_path = out_dir.rstrip("/") + ".tar.gz"
subprocess.check_call(
    ["tar", "-czf", tar_path, "-C", os.path.dirname(out_dir), os.path.basename(out_dir)]
)
tar_sha256 = hashlib.sha256(open(tar_path, "rb").read()).hexdigest()

summary = {
    "ok": True,
    "out": bin_path,
    "tarball": tar_path,
    "tar_sha256": tar_sha256[:16],
    "size_mb": round(len(raw) / (1024 * 1024), 2),
    "sha256": sha256[:16],
    "needed_libs": needed,
    "max_glibc": max_glibc_str,
    "build_s": round(time.time() - t0, 1),
}
print(json.dumps(summary))
PY
