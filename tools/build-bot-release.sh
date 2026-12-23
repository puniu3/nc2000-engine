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
    --out)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "error: --out requires a non-empty directory argument" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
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
BASE_RUSTFLAGS="-C target-cpu=${TARGET_CPU} -C target-feature=+crt-static"
export CARGO_PROFILE_RELEASE_STRIP="symbols"
export CARGO_INCREMENTAL=0

t0="$(python3 -c 'import time; print(time.time())')"

HOST_OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
PGO_MODE="${NC2000_PGO:-auto}"
PGO_USED="false"

find_llvm_profdata() {
  local sysroot host cand
  sysroot="$(rustc --print sysroot 2>/dev/null || true)"
  host="$(rustc -vV 2>/dev/null | awk '/^host:/{print $2}')"
  if [ -n "$sysroot" ] && [ -n "$host" ]; then
    cand="${sysroot}/lib/rustlib/${host}/bin/llvm-profdata"
    if [ -x "$cand" ]; then
      printf '%s\n' "$cand"
      return 0
    fi
  fi
  if command -v llvm-profdata >/dev/null 2>&1; then
    command -v llvm-profdata
    return 0
  fi
  return 1
}

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/nc2000-bot-release.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

if [ "$HOST_OS" = "Linux" ] && [ "$HOST_ARCH" = "x86_64" ] && command -v musl-gcc >/dev/null 2>&1; then
  export CC_x86_64_unknown_linux_musl="musl-gcc"
  export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="musl-gcc"

  LLVM_PROFDATA=""
  if [ "$PGO_MODE" != "0" ]; then
    LLVM_PROFDATA="$(find_llvm_profdata || true)"
    if [ "$PGO_MODE" = "1" ] && [ -z "$LLVM_PROFDATA" ]; then
      echo "error: NC2000_PGO=1 requested but llvm-profdata was not found (install rustup component llvm-tools)" >&2
      exit 1
    fi
  fi

  FINAL_RUSTFLAGS="$BASE_RUSTFLAGS"
  if [ "$PGO_MODE" != "0" ] && [ -n "$LLVM_PROFDATA" ]; then
    PGO_RAW_DIR="$STAGE_DIR/pgo-raw"
    PGO_MERGED="$STAGE_DIR/merged.profdata"
    PGO_TARGET_DIR="$ROOT/target/bot-cli-musl-pgo-gen"
    mkdir -p "$PGO_RAW_DIR"

    # Pass 1: build instrumented static musl binary + Castle Digital Twin trainer
    RUSTFLAGS="${BASE_RUSTFLAGS} -C profile-generate=${PGO_RAW_DIR}" \
      cargo build \
        --locked \
        --release \
        -p nc2000-bot-cli \
        --target-dir "$PGO_TARGET_DIR" \
        --target "$TARGET_TRIPLE" \
        --bin nc2000-bot \
        --example castle_twin_fuzz >/dev/null

    PGO_BIN="${PGO_TARGET_DIR}/${TARGET_TRIPLE}/release/nc2000-bot"
    PGO_FUZZ="${PGO_TARGET_DIR}/${TARGET_TRIPLE}/release/examples/castle_twin_fuzz"

    # Collect representative hot-path profiles (Preview + CfV8 opening + V9_G endgame + IS-DUCT + Belief + Wire)
    LLVM_PROFILE_FILE="${PGO_RAW_DIR}/selftest-%p-%m.profraw" \
      "$PGO_BIN" --internal-selftest 65536 >/dev/null
    LLVM_PROFILE_FILE="${PGO_RAW_DIR}/twin-%p-%m.profraw" \
      "$PGO_FUZZ" --games 4 --threads 2 --lturn 0 --search-iters 24000 >/dev/null

    "$LLVM_PROFDATA" merge -o "$PGO_MERGED" "$PGO_RAW_DIR"
    FINAL_RUSTFLAGS="${BASE_RUSTFLAGS} -C profile-use=${PGO_MERGED}"
    PGO_USED="true"
  fi

  RUSTFLAGS="$FINAL_RUSTFLAGS" \
    cargo build \
      --locked \
      --release \
      -p nc2000-bot-cli \
      --target-dir "$ROOT/target/bot-cli-musl" \
      --target "$TARGET_TRIPLE" \
      --bin nc2000-bot >/dev/null
elif command -v cargo-zigbuild >/dev/null 2>&1; then
  if [ "$PGO_MODE" = "1" ]; then
    echo "error: NC2000_PGO=1 requires native Linux x86_64 execution" >&2
    exit 1
  fi
  RUSTFLAGS="$BASE_RUSTFLAGS" \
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

STAGE_BIN="$STAGE_DIR/nc2000-bot"
cp "$BIN_SRC" "$STAGE_BIN"
chmod 0755 "$STAGE_BIN"
cp "$ROOT/docs/BOT-BINARY-BOUNDARY.md" "$STAGE_DIR/BOT-BINARY-BOUNDARY.md"

# Verify static ELF64 (EM_X86_64, no PT_INTERP, no DT_NEEDED) in staging dir
# and emit manifest.json + SHA256SUMS before touching OUT_DIR.
SUMMARY_JSON="$(python3 - "$STAGE_BIN" "$STAGE_DIR/manifest.json" "$t0" "$TARGET_TRIPLE" "$TARGET_CPU" "$OUT_DIR/nc2000-bot" "$PGO_USED" <<'PY'
import hashlib, json, os, re, shutil, struct, subprocess, sys, time

bin_path, manifest_path, t0_s, target, cpu, final_bin_path, pgo_s = sys.argv[1:8]
pgo_used = (pgo_s == "true")
t0 = float(t0_s)
with open(bin_path, "rb") as f:
    raw = f.read()
sha256 = hashlib.sha256(raw).hexdigest()

def fail(msg):
    raise SystemExit(f"ELF64 verification failed: {msg}")

# 1. Pure-Python ELF64 header, PT_INTERP, and PT_DYNAMIC/DT_NEEDED verification
if len(raw) < 64:
    fail(f"file too small for ELF64 header ({len(raw)} bytes)")
if raw[:4] != b"\x7fELF":
    fail("not an ELF binary")
if raw[4] != 2:
    fail(f"expected ELFCLASS64 (2), got {raw[4]}")
if raw[5] != 1:
    fail(f"expected little-endian ELFDATA2LSB (1), got {raw[5]}")
e_machine = struct.unpack_from("<H", raw, 18)[0]
if e_machine != 62:
    fail(f"expected EM_X86_64 (62), got {e_machine}")
e_phoff = struct.unpack_from("<Q", raw, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", raw, 54)
if e_phentsize < 56 or e_phnum == 0:
    fail(f"invalid ELF64 program header table (entsize={e_phentsize}, num={e_phnum})")
if e_phoff + e_phentsize * e_phnum > len(raw):
    fail("program header table extends past EOF")

pt_loads = []
pt_dynamics = []
for i in range(e_phnum):
    off = e_phoff + i * e_phentsize
    p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz = struct.unpack_from(
        "<IIQQQQQ", raw, off
    )
    if p_offset + p_filesz > len(raw):
        fail(f"program header {i} (type={p_type}) extends past EOF")
    if p_type == 1:  # PT_LOAD
        pt_loads.append((p_offset, p_vaddr, p_filesz))
    elif p_type == 2:  # PT_DYNAMIC
        pt_dynamics.append((p_offset, p_filesz))
    elif p_type == 3:  # PT_INTERP
        interp = raw[p_offset : p_offset + p_filesz].rstrip(b"\x00").decode("ascii", "replace")
        fail(f"expected statically linked binary with no PT_INTERP, got {interp!r}")

def vaddr_to_offset(vaddr):
    for p_offset, p_vaddr, p_filesz in pt_loads:
        if p_vaddr <= vaddr < p_vaddr + p_filesz:
            return p_offset + (vaddr - p_vaddr)
    return None

needed = []
for dyn_off, dyn_sz in pt_dynamics:
    needed_offs = []
    strtab_vaddr = None
    strsz = None
    pos = dyn_off
    end = dyn_off + dyn_sz
    while pos + 16 <= end:
        d_tag, d_val = struct.unpack_from("<qQ", raw, pos)
        pos += 16
        if d_tag == 0:  # DT_NULL
            break
        elif d_tag == 1:  # DT_NEEDED
            needed_offs.append(d_val)
        elif d_tag == 5:  # DT_STRTAB
            strtab_vaddr = d_val
        elif d_tag == 10:  # DT_STRSZ
            strsz = d_val
    strtab_off = vaddr_to_offset(strtab_vaddr) if strtab_vaddr is not None else None
    for noff in needed_offs:
        name = f"<DT_NEEDED offset {noff}>"
        if strtab_off is not None:
            start = strtab_off + noff
            limit = min(len(raw), strtab_off + strsz) if strsz else len(raw)
            if 0 <= start < limit:
                nul = raw.find(b"\x00", start, limit)
                slice_end = nul if nul != -1 else limit
                name = raw[start:slice_end].decode("utf-8", "replace")
        needed.append(name)

if needed:
    fail(f"expected zero DT_NEEDED for static musl binary, got: {needed}")

# 2. Optional secondary cross-check via llvm-readelf / readelf if available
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

if readelf:
    dyn_out = subprocess.check_output([readelf, "-d", bin_path], text=True)
    tool_needed = [m.group(1) for m in re.finditer(r"Shared library:\s*\[([^\]]+)\]", dyn_out)]
    if tool_needed:
        fail(f"{os.path.basename(readelf)} reported DT_NEEDED: {tool_needed}")

git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
commit_ts = int(subprocess.check_output(["git", "log", "-1", "--format=%ct"], text=True).strip())
verified_with = (
    f"python-elf64+{os.path.basename(readelf)}" if readelf else "python-elf64"
)
manifest = {
    "schema": "nc2000-bot-release-v2",
    "binary": "nc2000-bot",
    "size_bytes": len(raw),
    "sha256": sha256,
    "engine_git_sha": git_sha,
    "commit_timestamp": commit_ts,
    "target": target,
    "target_cpu": cpu,
    "pgo": pgo_used,
    "elf_class": "ELF64",
    "static": True,
    "needed_libs": [],
    "verified_with": verified_with,
}
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")

stage_dir = os.path.dirname(bin_path)
bundle_files = sorted(["BOT-BINARY-BOUNDARY.md", "manifest.json", "nc2000-bot"])
sums_path = os.path.join(stage_dir, "SHA256SUMS")
with open(sums_path, "w") as f:
    for name in bundle_files:
        with open(os.path.join(stage_dir, name), "rb") as bf:
            h = hashlib.sha256(bf.read()).hexdigest()
        f.write(f"{h}  {name}\n")

summary = {
    "ok": True,
    "out": final_bin_path,
    "size_mb": round(len(raw) / (1024 * 1024), 2),
    "sha256": sha256[:16],
    "commit_timestamp": commit_ts,
    "target": target,
    "target_cpu": cpu,
    "pgo": pgo_used,
    "static": True,
    "build_s": round(time.time() - t0, 1),
}
print(json.dumps(summary))
PY
)"

# Install only the 4 owned release artifacts into OUT_DIR without deleting unrelated files.
mkdir -p "$OUT_DIR"
for name in nc2000-bot BOT-BINARY-BOUNDARY.md manifest.json SHA256SUMS; do
  tmp_dst="$OUT_DIR/.${name}.tmp.$$"
  cp "$STAGE_DIR/$name" "$tmp_dst"
  if [ "$name" = "nc2000-bot" ]; then
    chmod 0755 "$tmp_dst"
  fi
  mv -f "$tmp_dst" "$OUT_DIR/$name"
done

printf '%s\n' "$SUMMARY_JSON"
